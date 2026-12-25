"""Postgres store — the reference implementation for multi-host deployments.

Requires the ``postgres`` extra::

    pip install justonce[postgres]

The atomic claim is `INSERT ... ON CONFLICT (key) DO NOTHING RETURNING key`.
Postgres decides the winner; a returned row means we were it. Reclaiming an
expired lease is a conditional `UPDATE` with the expiry in the `WHERE` clause,
so two reclaimers cannot both succeed.

Note the deliberate absence of `SELECT ... FOR UPDATE` anywhere: taking a lock
to decide who holds a lock just moves the race.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from ..errors import StoreError
from ._connections import DEFAULT_MAX_IDLE, Connections, KeepsConnections, readable
from ._contention import run_statement
from .base import (
    LIKE_ESCAPE,
    Claim,
    Record,
    State,
    check_key_length,
    decode_response,
    like_prefix,
)

try:  # pragma: no cover - import guard
    import psycopg
    from psycopg.pq import ExecStatus, TransactionStatus
    from psycopg.rows import dict_row
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PostgresStore requires psycopg. Install with: pip install justonce[postgres]"
    ) from exc

#: Must stay identical to the Postgres DDL in `django_store` — same table, same
#: column types. Both are `CREATE TABLE IF NOT EXISTS`, so whichever store runs
#: first in a shared database decides the shape and the other inherits it.
#: Postgres's clock, as a Unix timestamp.
#:
#: `clock_timestamp()` rather than `now()`/`CURRENT_TIMESTAMP` on purpose: those
#: return the *transaction's* start time and are constant for its duration, so a
#: claim taken inside a long-running transaction would measure its lease from
#: whenever that transaction opened. `DjangoStore` shares the caller's ambient
#: transaction by default, which makes that a real deployment rather than a
#: hypothetical one.
_NOW = "EXTRACT(EPOCH FROM clock_timestamp())"

SCHEMA = """
CREATE TABLE IF NOT EXISTS justonce_keys (
    key           TEXT        PRIMARY KEY,
    state         TEXT        NOT NULL,
    request_hash  TEXT        NOT NULL,
    response      JSONB,
    attempts      INTEGER     NOT NULL DEFAULT 1,
    created_at    DOUBLE PRECISION NOT NULL,
    updated_at    DOUBLE PRECISION NOT NULL,
    expires_at    DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS justonce_keys_state_updated
    ON justonce_keys (state, updated_at);
"""

#: `response::text` is the point of this list, and the reason it exists instead
#: of `SELECT *`. psycopg decodes a `jsonb` column for us, which sounds helpful
#: until the recorded payload is itself a string: `"done"` comes back as
#: `'done'`, indistinguishable from JSON text that still needs parsing. Asking
#: Postgres for text means every row arrives encoded and is decoded exactly
#: once — and it reads a table this store did not create, whatever type the
#: `response` column happens to be.
_COLUMNS = (
    "key, state, request_hash, response::text AS response, "
    "attempts, created_at, updated_at, expires_at"
)


#: Holds while a record is the one that was read. See `FencedStore`.
_UNCHANGED = "AND state = %s AND attempts = %s AND updated_at = %s"


class _Psycopg:
    """What `Connections` needs to know about psycopg."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def connect(self) -> Any:
        try:
            # No server-side prepared statements. psycopg would start using them
            # on a connection that runs the same statement often, and behind
            # PgBouncer in transaction mode the next statement can reach a
            # server that has never seen them.
            return psycopg.connect(
                self.dsn, autocommit=True, row_factory=dict_row, prepare_threshold=None
            )
        except psycopg.Error as exc:
            raise StoreError(f"could not connect to postgres: {exc}") from exc

    def hung_up(self, connection: Any) -> bool:
        return bool(connection.closed) or readable(connection.fileno(), 0)

    def ping(self, connection: Any, timeout: float) -> bool:
        # Through libpq, because psycopg's own `execute` waits without a limit.
        pgconn, deadline = connection.pgconn, time.monotonic() + timeout
        pgconn.send_query(b"SELECT 1")
        pgconn.flush()
        answered = False
        while True:
            while pgconn.is_busy():
                if not readable(connection.fileno(), max(0, deadline - time.monotonic())):
                    return False
                pgconn.consume_input()
            result = pgconn.get_result()
            if result is None:
                return answered
            answered = result.status == ExecStatus.TUPLES_OK

    def clean(self, connection: Any) -> bool:
        return bool(connection.info.transaction_status == TransactionStatus.IDLE)


class PostgresStore(KeepsConnections):
    """Postgres-backed store.

    Args:
        dsn: libpq connection string.
        create_schema: run `SCHEMA` on construction. Set False and manage the
            table through your own migrations in production — the unique
            constraint on `key` is the mechanism, so it belongs under review.
        max_idle_connections: how many connections to keep open between
            operations, for all threads together. This is not a limit on how
            many are open at once: an operation that finds none opens its own.
            0 connects for every operation. See the README on what the server
            sees.
    """

    #: Times come from the Postgres server, which is the one clock every host
    #: talking to it shares.
    clock = "store"

    #: Postgres `TEXT` has no declared width. Very long keys are still bounded
    #: by the btree index limit (~2704 bytes), which Postgres reports as an
    #: error rather than by truncating, so there is nothing to guard here.
    max_key_length: int | None = None

    def __init__(
        self,
        dsn: str,
        *,
        create_schema: bool = True,
        max_idle_connections: int = DEFAULT_MAX_IDLE,
    ) -> None:
        self._driver = _Psycopg(dsn)
        self._connections = Connections(self._driver, max_idle_connections)
        if create_schema:
            # Not kept: a process that only builds the store, such as a server
            # about to fork its workers, should not hold a connection.
            with self._connect() as conn:
                conn.execute(SCHEMA)

    def _connect(self) -> Any:
        return self._driver.connect()

    # -- contract -----------------------------------------------------------

    def now(self) -> float:
        """The Postgres server's clock. See `justonce.stores.base.Store.now`."""
        with self._connections.use() as conn:
            row = conn.execute(f"SELECT {_NOW} AS now").fetchone()
        return float(row["now"])

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        check_key_length(key, self.max_key_length, "postgres")
        try:
            with self._connections.use() as conn:
                what = f"postgres claim of {key!r}"
                row = run_statement(
                    lambda: conn.execute(
                        f"""
                        INSERT INTO justonce_keys
                            (key, state, request_hash, created_at, updated_at, expires_at)
                        VALUES (%s, %s, %s, {_NOW}, {_NOW}, {_NOW} + %s)
                        ON CONFLICT (key) DO NOTHING
                        RETURNING key
                        """,
                        (key, State.IN_PROGRESS.value, request_hash, ttl_seconds),
                    ).fetchone(),
                    what,
                )
                if row is not None:
                    record = run_statement(lambda: self._get(conn, key), what)
                    return Claim(won=True, record=record)

                # `request_hash = %s` here is the divergence guard, not an
                # optimisation. Without it this UPDATE overwrites the stored
                # hash and a *different* payload inherits the key and executes.
                # A caller whose hash differs must lose and meet the original
                # hash on the record.
                row = run_statement(
                    lambda: conn.execute(
                        f"""
                        UPDATE justonce_keys
                           SET state = %s, request_hash = %s, updated_at = {_NOW},
                               expires_at = {_NOW} + %s, attempts = attempts + 1,
                               response = NULL
                         WHERE key = %s
                           AND state = %s
                           AND request_hash = %s
                           AND expires_at IS NOT NULL
                           AND expires_at < {_NOW}
                        RETURNING key
                        """,
                        (
                            State.IN_PROGRESS.value, request_hash, ttl_seconds,
                            key, State.IN_PROGRESS.value, request_hash,
                        ),
                    ).fetchone(),
                    what,
                )
                record = run_statement(lambda: self._get(conn, key), what)
                return Claim(won=row is not None, record=record)
        except psycopg.Error as exc:
            raise StoreError(f"postgres claim failed for {key!r}: {exc}") from exc

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        try:
            with self._connections.use() as conn:
                cur = conn.execute(
                    f"""
                    UPDATE justonce_keys SET expires_at = {_NOW} + %s
                     WHERE key = %s AND state = %s AND attempts = %s AND updated_at = %s
                    """,
                    (
                        ttl_seconds, claimed.key, State.IN_PROGRESS.value,
                        claimed.attempts, claimed.updated_at,
                    ),
                )
                return bool(cur.rowcount == 1)
        except psycopg.Error as exc:
            raise StoreError(f"postgres renewal failed for {claimed.key!r}: {exc}") from exc

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        self._terminal(key, State.SUCCEEDED, response, retention_seconds)

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        if terminal:
            self._terminal(key, State.FAILED, None, retention_seconds)
            return
        with self._connections.use() as conn:
            conn.execute("DELETE FROM justonce_keys WHERE key = %s", (key,))

    def write_outcome(
        self,
        seen: Record,
        state: State | None,
        response: Any = None,
        *,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.FencedStore`."""
        if state is None:
            with self._connections.use() as conn:
                cur = conn.execute(
                    f"DELETE FROM justonce_keys WHERE key = %s {_UNCHANGED}",
                    (seen.key, seen.state.value, seen.attempts, seen.updated_at),
                )
            return bool(cur.rowcount == 1)
        return self._terminal(seen.key, state, response, retention_seconds, seen=seen)

    def complete_unknown(
        self,
        key: str,
        response: Any,
        *,
        updated_at: float,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        return self._terminal(
            key, State.SUCCEEDED, response, retention_seconds, unknown_since=updated_at
        )

    def release_unknown(self, key: str, *, updated_at: float) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        with self._connections.use() as conn:
            cur = conn.execute(
                "DELETE FROM justonce_keys WHERE key = %s AND state = %s AND updated_at = %s",
                (key, State.UNKNOWN.value, updated_at),
            )
        return bool(cur.rowcount == 1)

    def mark_unknown(self, key: str) -> None:
        with self._connections.use() as conn:
            conn.execute(
                f"""
                UPDATE justonce_keys
                   SET state = %s, updated_at = {_NOW}, expires_at = NULL
                 WHERE key = %s
                """,
                (State.UNKNOWN.value, key),
            )

    def lookup(self, key: str) -> Record | None:
        with self._connections.use() as conn:
            return self._get(conn, key)

    def sweep(self, *, before: float | None = None) -> int:
        cutoff = _NOW if before is None else "%s"
        params: list[Any] = [State.SUCCEEDED.value, State.FAILED.value]
        if before is not None:
            params.append(before)
        with self._connections.use() as conn:
            cur = conn.execute(
                f"""
                DELETE FROM justonce_keys
                 WHERE state IN (%s, %s)
                   AND expires_at IS NOT NULL
                   AND expires_at < {cutoff}
                """,
                params,
            )
            return int(cur.rowcount)

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        cutoff = _NOW if older_than is None else "%s"
        params: list[Any] = [State.UNKNOWN.value]
        if older_than is not None:
            params.append(older_than)
        params.append(limit)
        with self._connections.use() as conn:
            rows = conn.execute(
                f"""
                SELECT {_COLUMNS} FROM justonce_keys
                 WHERE state = %s AND updated_at <= {cutoff}
                 ORDER BY updated_at ASC LIMIT %s
                """,
                params,
            ).fetchall()
        return [self._row(r) for r in rows]

    # -- ledger query (#27) --------------------------------------------------

    def _filters(
        self,
        prefix: str | None,
        states: Sequence[State] | None,
        since: float | None,
        until: float | None,
    ) -> tuple[str, list[Any]]:
        """Shared WHERE clause for `query` and `count_by_state`.

        One builder for both, so the list and the count above it cannot be
        answering slightly different questions.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if prefix is not None:
            # ESCAPE is not optional here: `like_prefix` inserts backslashes,
            # and Postgres's default escape for LIKE is already backslash only
            # when `standard_conforming_strings` is on. Naming it is the
            # difference between a pattern that matches and one that silently
            # matches nothing.
            clauses.append(f"key LIKE %s ESCAPE '{LIKE_ESCAPE}'")
            params.append(like_prefix(prefix))
        if states is not None:
            if not states:
                # "No states" is not "every state", and `IN ()` will not parse.
                return "WHERE false", []
            clauses.append("state = ANY(%s)")
            params.append([State(s).value for s in states])
        if since is not None:
            clauses.append("created_at >= %s")
            params.append(since)
        if until is not None:
            clauses.append("created_at < %s")
            params.append(until)
        return ("WHERE " + " AND ".join(clauses)) if clauses else "", params

    def query(
        self,
        *,
        prefix: str | None = None,
        states: Sequence[State] | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> list[Record]:
        """See `justonce.stores.base.LedgerQueryStore.query`."""
        where, params = self._filters(prefix, states, since, until)
        with self._connections.use() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM justonce_keys {where} "
                "ORDER BY created_at ASC, key ASC LIMIT %s",
                [*params, limit],
            ).fetchall()
        return [self._row(r) for r in rows]

    def count_by_state(
        self,
        *,
        prefix: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> dict[State, int]:
        """See `justonce.stores.base.LedgerQueryStore.count_by_state`."""
        where, params = self._filters(prefix, None, since, until)
        with self._connections.use() as conn:
            rows = conn.execute(
                f"SELECT state, COUNT(*) AS n FROM justonce_keys {where} GROUP BY state",
                params,
            ).fetchall()
        counts = {state: 0 for state in State}
        for row in rows:
            counts[State(row["state"])] = int(row["n"])
        return counts

    # -- internals ----------------------------------------------------------

    def _terminal(
        self,
        key: str,
        state: State,
        response: Any,
        retention_seconds: float | None = None,
        unknown_since: float | None = None,
        seen: Record | None = None,
    ) -> bool:
        # `expires_at` is replaced, never left alone — see the note in the
        # SQLite store. A terminal record still holding its claim lease gets
        # swept one claim-TTL after it was written, whatever retention says.
        encoded = json.dumps(response) if response is not None else None
        expiry = "NULL" if retention_seconds is None else f"{_NOW} + %s"
        params: list[Any] = [state.value, encoded]
        if retention_seconds is not None:
            params.append(retention_seconds)
        params.append(key)
        guard = ""
        if unknown_since is not None:
            guard = "AND state = %s AND updated_at = %s"
            params += [State.UNKNOWN.value, unknown_since]
        elif seen is not None:
            guard = _UNCHANGED
            params += [seen.state.value, seen.attempts, seen.updated_at]
        with self._connections.use() as conn:
            cur = conn.execute(
                f"""
                UPDATE justonce_keys
                   SET state = %s, response = %s, updated_at = {_NOW}, expires_at = {expiry}
                 WHERE key = %s {guard}
                """,
                params,
            )
        return bool(cur.rowcount == 1)

    @staticmethod
    def _get(conn: Any, key: str) -> Record | None:
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM justonce_keys WHERE key = %s", (key,)
        ).fetchone()
        return PostgresStore._row(row) if row else None

    @staticmethod
    def _row(row: dict[str, Any]) -> Record:
        return Record(
            key=row["key"],
            state=State(row["state"]),
            request_hash=row["request_hash"],
            response=decode_response(row["response"]),
            attempts=row["attempts"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )
