"""MySQL store, with no ORM (#1, #42).

Requires the ``mysql`` extra and MySQL 8.0 or newer::

    pip install justonce[mysql]

    from justonce.stores import MySQLStore
    justonce.configure(MySQLStore("mysql://app:secret@db.internal:3306/payments"))

PyMySQL, a pure-Python driver, with an idle connection kept for the next
operation, as `PostgresStore` does. `DjangoStore` and `SQLAlchemyStore` also
reach MySQL; this is for an application that uses neither.

Four things are MySQL's own, and each one breaks the obvious version.

**The claim is a plain `INSERT`, and a duplicate-key error means "lost".** MySQL
has no ``ON CONFLICT DO NOTHING``. ``INSERT IGNORE`` reports the same 0 rows, but
it turns *every* error into a warning, not only the duplicate key: a value too
long for its column is truncated, a ``NULL`` becomes a default, and the claim
goes ahead on a row that is not what was written. ``INSERT … ON DUPLICATE KEY
UPDATE`` reports 0 for an untouched duplicate only without ``CLIENT_FOUND_ROWS``;
with it, a duplicate reports 1, which reads as a win. Catching error 1062 lets
only the duplicate through and lets anything else fail loudly.

**The key column compares bytes.** A ``VARCHAR`` key compares under its
collation, and MySQL's default, ``utf8mb4_0900_ai_ci``, treats
``charge:v1:Order-1`` and ``charge:v1:order-1`` as one key, so the second intent
is read as a replay of the first. ``utf8mb4_bin`` fixes case and accents but pads
spaces. The key is ``VARBINARY(764)``: 191 characters at four bytes each, under
the 767-byte index limit of the older row formats. An existing table whose key
column has a collation is refused at construction, with the statement that
converts it.

**Every connection runs in UTC.** Timestamps are ``UNIX_TIMESTAMP(NOW(6))``,
taken by the server inside the statement that uses them. ``NOW()`` is a local
time in the session's time zone, and ``UNIX_TIMESTAMP`` converts it back. In a
zone with daylight saving, the hour the clocks go back happens twice, and the
conversion picks one of them, so a lease can be off by an hour for an hour a
year. Setting the session to ``+00:00`` removes the ambiguity.

**Every statement autocommits.** InnoDB's default isolation is
``REPEATABLE READ``, under which a transaction keeps reading the snapshot taken
by its first read. A claim that lost, then looked up the winner's record inside
the same transaction, could read a snapshot from before the winner committed.
Autocommit makes each statement its own transaction, so every read is current.

The table shape matches `SQLAlchemyStore`'s MySQL schema, so the two can share
one database: both create it with ``CREATE TABLE IF NOT EXISTS``, and whichever
runs first decides.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import unquote, urlsplit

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
    import pymysql
    from pymysql.constants import ER, SERVER_STATUS
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "MySQLStore requires PyMySQL. Install with: pip install justonce[mysql]"
    ) from exc

__all__ = ["MYSQL_KEY_LENGTH", "SCHEMA", "MySQLStore"]

#: Longest key the ``VARBINARY(764)`` column holds, in characters.
MYSQL_KEY_LENGTH = 191

#: The server's clock as a Unix timestamp. Exact only because every connection
#: sets ``time_zone = '+00:00'``; see the module docstring.
_NOW = "UNIX_TIMESTAMP(NOW(6))"

#: Must stay compatible with `SQLAlchemyStore`'s MySQL schema: same table, same
#: column types. The index is declared inside the table because MySQL has no
#: ``CREATE INDEX IF NOT EXISTS``.
SCHEMA = """
CREATE TABLE IF NOT EXISTS justonce_keys (
    `key`         VARBINARY(764) PRIMARY KEY,
    state         VARCHAR(16) NOT NULL,
    request_hash  VARCHAR(128) NOT NULL,
    response      JSON,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    DOUBLE NOT NULL,
    updated_at    DOUBLE NOT NULL,
    expires_at    DOUBLE,
    KEY justonce_keys_state_updated (state, updated_at)
)
"""

#: PyMySQL returns a ``JSON`` column as its text, so `decode_response` decodes
#: it exactly once. (A driver that decoded JSON itself would need a
#: ``CAST(response AS CHAR)`` here, as `SQLAlchemyStore` has.)
_COLUMNS = "`key`, state, request_hash, response, attempts, created_at, updated_at, expires_at"

#: `LIKE_ESCAPE` as it must be written inside a MySQL string literal, where a
#: backslash is itself an escape. Under ``NO_BACKSLASH_ESCAPES`` this would name
#: two characters and MySQL would reject the statement, rather than quietly
#: matching the wrong prefix.
_ESCAPE_LITERAL = "'" + LIKE_ESCAPE * 2 + "'"


#: Holds while a record is the one that was read. See `FencedStore`. MySQL counts
#: the rows an update changed, not the ones it matched. An outcome always moves
#: the state away from the one matched here, so the two are the same.
_UNCHANGED = "AND state = %s AND attempts = %s AND updated_at = %s"


class _PyMySQL:
    """What `Connections` needs to know about PyMySQL.

    The driver has no public way to look at its socket or to limit one read.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def connect(self) -> Any:
        try:
            return pymysql.connect(**self.params)
        except pymysql.err.Error as exc:
            raise StoreError(f"could not connect to mysql: {exc}") from exc

    def hung_up(self, connection: Any) -> bool:
        return not connection.open or readable(connection._sock.fileno(), 0)

    def ping(self, connection: Any, timeout: float) -> bool:
        usual = connection._read_timeout
        connection._read_timeout = timeout if usual is None else min(usual, timeout)
        connection.ping(reconnect=False)  # raises when there is no answer
        connection._read_timeout = usual
        return True

    def clean(self, connection: Any) -> bool:
        in_transaction = connection.server_status & SERVER_STATUS.SERVER_STATUS_IN_TRANS
        return bool(connection.open) and not in_transaction


class MySQLStore(KeepsConnections):
    """MySQL-backed store.

    Args:
        dsn: ``mysql://user:password@host:port/database``. User and password
            are percent-decoded.
        create_schema: run `SCHEMA` on construction. Set False when migrations
            own the table.
        connect_args: extra keyword arguments for ``pymysql.connect``, such as
            ``ssl``. ``autocommit``, ``init_command`` and ``charset`` are set by
            the store and cannot be overridden; each is part of its correctness.
        max_idle_connections: how many connections to keep open between
            operations, for all threads together. This is not a limit on how
            many are open at once: an operation that finds none opens its own.
            0 connects for every operation. See the README on what the server
            sees.

    Raises:
        StoreError: if the existing table's key column compares under a
            collation.
    """

    #: Times come from the MySQL server, the one clock every host shares.
    clock = "store"

    #: See `MYSQL_KEY_LENGTH`. A longer key is refused, not truncated.
    max_key_length: int | None = MYSQL_KEY_LENGTH

    def __init__(
        self,
        dsn: str,
        *,
        create_schema: bool = True,
        connect_args: dict[str, Any] | None = None,
        max_idle_connections: int = DEFAULT_MAX_IDLE,
    ) -> None:
        self._params = _parse_dsn(dsn)
        self._params.update(connect_args or {})
        self._params.update(
            autocommit=True,
            charset="utf8mb4",
            init_command="SET time_zone = '+00:00'",
        )
        self._driver = _PyMySQL(self._params)
        self._connections = Connections(self._driver, max_idle_connections)
        # Not kept: a process that only builds the store, such as a server about
        # to fork its workers, should not hold a connection.
        with self._connect() as conn, conn.cursor() as cur:
            if create_schema:
                cur.execute(SCHEMA)
            self._refuse_an_inexact_key_column(cur)

    def _connect(self) -> Any:
        return self._driver.connect()

    @staticmethod
    def _refuse_an_inexact_key_column(cur: Any) -> None:
        cur.execute(
            "SELECT DATA_TYPE, COLLATION_NAME FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'justonce_keys' "
            "AND COLUMN_NAME = 'key'"
        )
        row = cur.fetchone()
        if row is None:
            return  # no table yet; the shipped DDL is exact
        data_type, collation = (_text(v) if v is not None else None for v in row)
        if data_type in ("varbinary", "binary") or collation is None:
            return
        raise StoreError(
            f"justonce_keys.key is {data_type} with collation {collation}, which can treat "
            "two different keys as one (case, accents or trailing spaces), so a distinct "
            "effect would be read as a replay and never run. Convert it once: "
            "ALTER TABLE justonce_keys MODIFY `key` VARBINARY(764) NOT NULL"
        )

    # -- contract -----------------------------------------------------------

    def now(self) -> float:
        """The MySQL server's clock. See `justonce.stores.base.Store.now`."""
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT {_NOW}")
            return float(cur.fetchone()[0])

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        check_key_length(key, self.max_key_length, "mysql")
        try:
            with self._connections.use() as conn, conn.cursor() as cur:
                what = f"mysql claim of {key!r}"
                if run_statement(lambda: self._inserted(cur, key, request_hash, ttl_seconds), what):
                    record = run_statement(lambda: self._get(cur, key), what)
                    return Claim(won=True, record=record)

                # `request_hash = %s` is the divergence guard: without it this
                # UPDATE overwrites the stored hash and a different payload
                # inherits the key. The version bump in `attempts` also means
                # the row always changes, so the count is 1 for a winner whether
                # or not the connection counts found rows or changed rows.
                run_statement(
                    lambda: cur.execute(
                        "UPDATE justonce_keys "
                        f"SET state = %s, request_hash = %s, updated_at = {_NOW}, "
                        f"expires_at = {_NOW} + %s, attempts = attempts + 1, response = NULL "
                        "WHERE `key` = %s AND state = %s AND request_hash = %s "
                        f"AND expires_at IS NOT NULL AND expires_at < {_NOW}",
                        (
                            State.IN_PROGRESS.value,
                            request_hash,
                            ttl_seconds,
                            key,
                            State.IN_PROGRESS.value,
                            request_hash,
                        ),
                    ),
                    what,
                )
                won = cur.rowcount == 1
                # A plain read waits on no row lock, but an `ALTER TABLE` holds
                # it up all the same, and that times out as 1205 too.
                record = run_statement(lambda: self._get(cur, key), what)
                return Claim(won=won, record=record)
        except pymysql.err.Error as exc:
            raise StoreError(f"mysql claim failed for {key!r}: {exc}") from exc

    @staticmethod
    def _inserted(cur: Any, key: str, request_hash: str, ttl_seconds: float) -> bool:
        """Try the claiming insert. False when the key is already taken."""
        try:
            cur.execute(
                "INSERT INTO justonce_keys "
                "(`key`, state, request_hash, created_at, updated_at, expires_at) "
                f"VALUES (%s, %s, %s, {_NOW}, {_NOW}, {_NOW} + %s)",
                (key, State.IN_PROGRESS.value, request_hash, ttl_seconds),
            )
        except pymysql.err.IntegrityError as exc:
            if exc.args[0] != ER.DUP_ENTRY:
                raise
            return False
        return True

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        try:
            with self._connections.use() as conn, conn.cursor() as cur:
                cur.execute(
                    f"UPDATE justonce_keys SET expires_at = {_NOW} + %s "
                    "WHERE `key` = %s AND state = %s AND attempts = %s AND updated_at = %s",
                    (
                        ttl_seconds,
                        claimed.key,
                        State.IN_PROGRESS.value,
                        claimed.attempts,
                        claimed.updated_at,
                    ),
                )
                return bool(cur.rowcount == 1)
        except pymysql.err.Error as exc:
            raise StoreError(f"mysql renewal failed for {claimed.key!r}: {exc}") from exc

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        self._terminal(key, State.SUCCEEDED, response, retention_seconds)

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        if terminal:
            self._terminal(key, State.FAILED, None, retention_seconds)
            return
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM justonce_keys WHERE `key` = %s", (key,))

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
            with self._connections.use() as conn, conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM justonce_keys WHERE `key` = %s {_UNCHANGED}",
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
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM justonce_keys WHERE `key` = %s AND state = %s AND updated_at = %s",
                (key, State.UNKNOWN.value, updated_at),
            )
            return bool(cur.rowcount == 1)

    def mark_unknown(self, key: str) -> None:
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE justonce_keys SET state = %s, updated_at = {_NOW}, expires_at = NULL "
                "WHERE `key` = %s",
                (State.UNKNOWN.value, key),
            )

    def lookup(self, key: str) -> Record | None:
        with self._connections.use() as conn, conn.cursor() as cur:
            return self._get(cur, key)

    def sweep(self, *, before: float | None = None) -> int:
        cutoff = _NOW if before is None else "%s"
        params: list[Any] = [State.SUCCEEDED.value, State.FAILED.value]
        if before is not None:
            params.append(before)
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM justonce_keys WHERE state IN (%s, %s) "
                f"AND expires_at IS NOT NULL AND expires_at < {cutoff}",
                params,
            )
            return int(cur.rowcount)

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        cutoff = _NOW if older_than is None else "%s"
        params: list[Any] = [State.UNKNOWN.value]
        if older_than is not None:
            params.append(older_than)
        params.append(limit)
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_COLUMNS} FROM justonce_keys WHERE state = %s "
                f"AND updated_at <= {cutoff} ORDER BY updated_at ASC LIMIT %s",
                params,
            )
            return [self._row(r) for r in cur.fetchall()]

    # -- ledger query (#27) --------------------------------------------------

    def _filters(
        self,
        prefix: str | None,
        states: Sequence[State] | None,
        since: float | None,
        until: float | None,
    ) -> tuple[str, list[Any]]:
        """Shared WHERE clause for `query` and `count_by_state`."""
        clauses: list[str] = []
        params: list[Any] = []
        if prefix is not None:
            clauses.append(f"`key` LIKE %s ESCAPE {_ESCAPE_LITERAL}")
            params.append(like_prefix(prefix))
        if states is not None:
            if not states:
                # "No states" is not "every state", and `IN ()` will not parse.
                return "WHERE 1 = 0", []
            clauses.append(f"state IN ({', '.join(['%s'] * len(states))})")
            params.extend(State(s).value for s in states)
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
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_COLUMNS} FROM justonce_keys {where} "
                "ORDER BY created_at ASC, `key` ASC LIMIT %s",
                [*params, limit],
            )
            return [self._row(r) for r in cur.fetchall()]

    def count_by_state(
        self,
        *,
        prefix: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> dict[State, int]:
        """See `justonce.stores.base.LedgerQueryStore.count_by_state`."""
        where, params = self._filters(prefix, None, since, until)
        counts = {state: 0 for state in State}
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT state, COUNT(*) FROM justonce_keys {where} GROUP BY state", params)
            for state, n in cur.fetchall():
                counts[State(state)] = int(n)
        return counts

    # -- internals ----------------------------------------------------------

    def _terminal(
        self,
        key: str,
        state: State,
        response: Any,
        retention_seconds: float | None,
        unknown_since: float | None = None,
        seen: Record | None = None,
    ) -> bool:
        # `expires_at` is replaced, never left alone: a terminal record still
        # holding its claim lease would be swept one claim-TTL after it was
        # written, whatever retention says.
        expiry = "NULL" if retention_seconds is None else f"{_NOW} + %s"
        params: list[Any] = [state.value, json.dumps(response) if response is not None else None]
        if retention_seconds is not None:
            params.append(retention_seconds)
        params.append(key)
        guard = ""
        if unknown_since is not None:
            guard = " AND state = %s AND updated_at = %s"
            params += [State.UNKNOWN.value, unknown_since]
        elif seen is not None:
            guard = f" {_UNCHANGED}"
            params += [seen.state.value, seen.attempts, seen.updated_at]
        with self._connections.use() as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE justonce_keys SET state = %s, response = %s, updated_at = {_NOW}, "
                f"expires_at = {expiry} WHERE `key` = %s{guard}",
                params,
            )
            return bool(cur.rowcount == 1)

    @classmethod
    def _get(cls, cur: Any, key: str) -> Record | None:
        cur.execute(f"SELECT {_COLUMNS} FROM justonce_keys WHERE `key` = %s", (key,))
        row = cur.fetchone()
        return cls._row(row) if row else None

    @staticmethod
    def _row(row: Sequence[Any]) -> Record:
        return Record(
            # VARBINARY comes back as bytes.
            key=_text(row[0]),
            state=State(row[1]),
            request_hash=row[2],
            response=decode_response(row[3]),
            attempts=row[4],
            created_at=row[5],
            updated_at=row[6],
            expires_at=row[7],
        )


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)


def _parse_dsn(dsn: str) -> dict[str, Any]:
    """``mysql://user:password@host:port/database`` as ``pymysql.connect`` arguments."""
    parts = urlsplit(dsn)
    if parts.scheme not in ("mysql", "mysql+pymysql"):
        raise ValueError(f"expected a mysql:// DSN, got scheme {parts.scheme!r}")
    database = parts.path.lstrip("/")
    if not database:
        raise ValueError("the DSN must name a database: mysql://user:pass@host/database")
    params: dict[str, Any] = {
        "host": parts.hostname or "localhost",
        "port": parts.port or 3306,
        "database": database,
    }
    if parts.username:
        params["user"] = unquote(parts.username)
    if parts.password:
        params["password"] = unquote(parts.password)
    return params
