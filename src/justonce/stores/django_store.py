"""Django store — uses the connection your project already has.

    from justonce.stores.django_store import DjangoStore
    justonce.configure(DjangoStore())

No app to install, no migration to run through `INSTALLED_APPS`, and no second
connection pool. It borrows `django.db.connections[alias]` and issues
parameterised SQL, so it works on every backend Django supports.

Create the table once with `DjangoStore.create_table()`, or paste
`DjangoStore.ddl(vendor)` into your own migration — which is the better habit,
because the unique constraint on `key` *is* the correctness mechanism and
belongs somewhere a reviewer will see it.

## The transaction question

This is the decision that matters, and it has no single right answer:

* **Effect is an external call** (charging a card, sending an email). The claim
  must outlive a rollback. If it shares your `transaction.atomic()` block and
  that block rolls back, the claim disappears while the charge stands — and the
  retry charges again. Point the store at a **separate database alias** so its
  writes commit independently.

* **Effect is a local write in the same transaction.** Sharing the transaction
  is correct: claim and effect roll back together, which is exactly what you
  want, and the default `using=None` gives you that.

Silently picking one would be wrong, so the store makes you choose and says so
loudly in `__init__` when it detects the risky combination.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Callable, Literal, TypeVar

from ..errors import AmbientTransactionError, StoreBusyError, StoreError, UnsupportedByStore
from ._contention import Contention, contention, run_statement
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
    from django.db import IntegrityError, connections
    from django.db import transaction as django_transaction
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "DjangoStore requires Django. Install with: pip install justonce[django]"
    ) from exc

T = TypeVar("T")

TABLE = "justonce_keys"

#: MySQL's error number for a duplicate key (`ER_DUP_ENTRY`).
_MYSQL_DUP_ENTRY = 1062

#: Longest key, in characters, that the MySQL `key` column holds whole.
#:
#: MySQL is the only bundled backend with a *declared* key width; Postgres and
#: SQLite use unbounded `TEXT`. The column is `VARBINARY(764)`: 191 characters
#: at utf8mb4's four bytes each, under the 767-byte index limit of InnoDB's
#: older COMPACT row format. It is the same column `MySQLStore` and
#: `SQLAlchemyStore` create, so the three can share one table.
#:
#: If 191 is too tight, widen the column and tell the store::
#:
#:     ALTER TABLE justonce_keys MODIFY `key` VARBINARY(3072) NOT NULL;
#:     DjangoStore(max_key_length=768)
#:
#: 3072 bytes is InnoDB's index limit on the DYNAMIC row format. The store
#: cannot infer this: the DDL is `CREATE TABLE IF NOT EXISTS`, so an existing
#: table keeps whatever width it was created with.
MYSQL_KEY_LENGTH = 191

#: DDL per vendor.
#:
#: The Postgres shape must stay byte-for-byte compatible with
#: `PostgresStore.SCHEMA` — same table name, same column types. Both DDLs are
#: `CREATE TABLE IF NOT EXISTS`, so in a database where both stores are used the
#: one that runs first wins and the other silently inherits its shape. When the
#: two disagreed on `response` (`JSONB` here, `TEXT` there) the loser read back
#: a JSON string where the contract promises the response object. The MySQL
#: shape is `MySQLStore.SCHEMA` for the same reason, and a test holds both to it.
#:
#: The MySQL key is `VARBINARY`, not `VARCHAR`, because a key is the same key
#: only if it is the same string. A `VARCHAR` compares under its collation, and
#: MySQL's default (`utf8mb4_0900_ai_ci`) ignores case and accents, so
#: `charge:v1:Order-1` and `charge:v1:order-1` were one key and the second
#: intent was read as a replay of the first. `utf8mb4_bin` fixes those two but
#: pads spaces. Bytes compare exactly.
_DDL = {
    "postgresql": f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    key           TEXT PRIMARY KEY,
    state         TEXT NOT NULL,
    request_hash  TEXT NOT NULL,
    response      JSONB,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    DOUBLE PRECISION NOT NULL,
    updated_at    DOUBLE PRECISION NOT NULL,
    expires_at    DOUBLE PRECISION
)""",
    "mysql": f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    `key`         VARBINARY({MYSQL_KEY_LENGTH * 4}) PRIMARY KEY,
    state         VARCHAR(16) NOT NULL,
    request_hash  VARCHAR(128) NOT NULL,
    response      JSON,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    DOUBLE NOT NULL,
    updated_at    DOUBLE NOT NULL,
    expires_at    DOUBLE,
    KEY justonce_keys_state_updated (state, updated_at)
)
""",
    "sqlite": f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    key           TEXT PRIMARY KEY,
    state         TEXT NOT NULL,
    request_hash  TEXT NOT NULL,
    response      TEXT,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    expires_at    REAL
)""",
}

#: Each vendor's own clock, as a Unix timestamp. Never the caller's — see
#: `justonce.stores.base.Store.now` for why that distinction is the whole point.
#:
#: Postgres uses `clock_timestamp()`, not `now()`/`CURRENT_TIMESTAMP`: those are
#: the *transaction's* start time and stay constant for its duration, and this
#: store shares the caller's ambient transaction by default, so a claim taken
#: inside a long-running transaction would measure its lease from whenever that
#: transaction opened.
#:
#: On MySQL the statement's start time, which is replication-safe in a way
#: `SYSDATE(6)` is not, read in UTC. Django leaves the session in the server's
#: time zone, and `UNIX_TIMESTAMP(NOW(6))` in a zone with daylight saving is an
#: hour early for the hour the clocks go back, so a lease taken then expires an
#: hour too soon. `UTC_TIMESTAMP(6)` has no zone in it, and `TIMESTAMPDIFF`
#: counts from the epoch in plain arithmetic.
_NOW = {
    "postgresql": "EXTRACT(EPOCH FROM clock_timestamp())",
    "mysql": "TIMESTAMPDIFF(MICROSECOND, '1970-01-01', UTC_TIMESTAMP(6)) / 1e6",
    "sqlite": "((julianday('now') - 2440587.5) * 86400.0)",
}

#: The atomic claim, per vendor. Every one of these is a single statement whose
#: winner is decided by the unique constraint — never a SELECT then an INSERT.
def _insert(vendor: str) -> str:
    """The atomic claim for `vendor`, with the timestamps taken server-side.

    Built per call rather than held in a dict because the clock expression is
    interpolated into it, and a `{TABLE}`-style constant that also carries SQL
    from `_NOW` is easier to read as a function than as a formatted literal.
    """
    now = _NOW[vendor]
    cols = "created_at, updated_at, expires_at"
    times = f"{now}, {now}, {now} + %s"
    if vendor == "mysql":
        # MySQL has no ON CONFLICT DO NOTHING, so a lost claim is the
        # duplicate-key error, caught in `claim`. Not INSERT IGNORE: that turns
        # every error into a warning, so an overlong key was cut to the column
        # width and claimed as some other key.
        return (
            f"INSERT INTO {TABLE} (`key`, state, request_hash, {cols}) "
            f"VALUES (%s, %s, %s, {times})"
        )
    conflict = (
        "ON CONFLICT (key) DO NOTHING" if vendor == "postgresql" else "ON CONFLICT(key) DO NOTHING"
    )
    return (
        f"INSERT INTO {TABLE} (key, state, request_hash, {cols}) "
        f"VALUES (%s, %s, %s, {times}) {conflict}"
    )


#: Holds while a record is the one that was read. See `FencedStore`.
_UNCHANGED = "AND state = %s AND attempts = %s AND updated_at = %s"


class DjangoStore:
    """Store backed by a Django database connection.

    Args:
        using: database alias from `settings.DATABASES`. Leave `None` to use the
            default connection and share the ambient transaction. Pass a
            separate alias when the effect is an external call, so the claim
            commits independently of a rollback.
        create_table: issue the DDL on construction. Convenient in development;
            prefer a real migration in production.
        max_key_length: longest key the `key` column holds whole. Leave
            `"auto"` to follow the shipped DDL — `MYSQL_KEY_LENGTH` on MySQL,
            unbounded elsewhere. Pass an int if you widened the column, or
            `None` to leave the width to the database. MySQL in its default
            strict mode then refuses an overlong key; outside strict mode it
            truncates it.
    """

    def __init__(
        self,
        using: str | None = None,
        *,
        create_table: bool = False,
        max_key_length: int | Literal["auto"] | None = "auto",
        external_effects: bool = False,
    ) -> None:
        self.using = using or "default"
        self._max_key_length = max_key_length
        # #44: the caller asserting "the effect this store guards is not in this
        # transaction". Only they can make that claim — `claim()` cannot tell a
        # local write from an external call — but once made, it is exact rather
        # than heuristic, so it can be enforced with no false positives.
        self.external_effects = external_effects
        # Checked on first use rather than here: settings often build the store
        # before the database is reachable.
        self._key_column_checked = False
        if create_table:
            self.create_table()

    #: Times come from the database server, which is the one clock every host
    #: talking to it shares.
    clock = "store"

    def now(self) -> float:
        """The database server's clock. See `justonce.stores.base.Store.now`."""
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT {_NOW[self.vendor]}")
            row = cur.fetchone()
        return float(row[0])

    @property
    def max_key_length(self) -> int | None:
        """Longest key this backend stores whole; `None` when unbounded.

        `"auto"` reports `MYSQL_KEY_LENGTH` on MySQL and `None` elsewhere,
        matching the DDL this store ships. Pass an explicit value after
        widening the column yourself.
        """
        if isinstance(self._max_key_length, str):
            return MYSQL_KEY_LENGTH if self.vendor == "mysql" else None
        return self._max_key_length

    # -- helpers ------------------------------------------------------------

    @property
    def _conn(self) -> Any:
        return connections[self.using]

    @property
    def vendor(self) -> str:
        v: str = self._conn.vendor
        if v not in _NOW:
            raise StoreError(
                f"DjangoStore has no atomic-claim statement for the {v!r} backend. "
                "A store without an atomic claim is not a store — please open an "
                "issue rather than working around this."
            )
        return v

    @classmethod
    def ddl(cls, vendor: str) -> str:
        """Table DDL for a vendor, to paste into your own migration."""
        try:
            return _DDL[vendor]
        except KeyError:
            raise StoreError(f"no DDL for backend {vendor!r}") from None

    def create_table(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(self.ddl(self.vendor))
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS justonce_keys_state_updated "
                f"ON {TABLE} (state, updated_at)"
                if self.vendor != "mysql"
                # MySQL rejects IF NOT EXISTS on CREATE INDEX, so its DDL
                # declares the index inside the table.
                else "SELECT 1"
            )
            self._check_key_column(cur)

    def _check_key_column(self, cur: Any) -> None:
        """Refuse a MySQL table whose `key` column does not compare exactly.

        `CREATE TABLE IF NOT EXISTS` leaves a table from before the key became
        `VARBINARY` as it was, and its `VARCHAR` key compares under a collation
        that can treat two different keys as one. Postgres and SQLite compare
        `TEXT` exactly, so there is nothing to check there.
        """
        if self._key_column_checked or self.vendor != "mysql":
            return
        cur.execute(
            "SELECT DATA_TYPE, COLLATION_NAME FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND COLUMN_NAME = 'key'",
            [TABLE],
        )
        row = cur.fetchone()
        if row is not None:
            data_type, collation = (_text(v) if v is not None else None for v in row)
            if data_type not in ("varbinary", "binary") and collation is not None:
                raise StoreError(
                    f"{TABLE}.key is {data_type} with collation {collation}, which can treat "
                    "two different keys as one (case, accents or trailing spaces), so a "
                    "distinct effect would be read as a replay and never run. Convert it "
                    f"once: ALTER TABLE {TABLE} MODIFY `key` "
                    f"VARBINARY({MYSQL_KEY_LENGTH * 4}) NOT NULL"
                )
            # A missing table is not marked checked: it may be created later.
            self._key_column_checked = True

    def in_ambient_transaction(self) -> bool:
        """True when this store's writes would roll back with the caller's block.

        Use it to assert the mode you intended:

            assert not store.in_ambient_transaction(), \\
                "claim would roll back with the surrounding atomic() block"
        """
        return not django_transaction.get_autocommit(using=self.using)

    # -- contract -----------------------------------------------------------

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        # Before the try: a key this store cannot hold is the caller's bug, not
        # a store failure, and must not be reported as `StoreError`.
        check_key_length(key, self.max_key_length, self.vendor)
        # Also before any write, so a refused claim leaves nothing behind.
        if self.external_effects and self.in_ambient_transaction():
            raise AmbientTransactionError(key, self.using)
        now_sql = _NOW[self.vendor]
        try:
            with self._conn.cursor() as cur:
                self._check_key_column(cur)
                if self._claiming(
                    key, lambda: self._inserted(cur, key, request_hash, ttl_seconds)
                ):
                    return Claim(won=True, record=self._claiming(key, lambda: self._get(cur, key)))

                # Lost the insert. Reclaim only if the holder's lease expired,
                # and only through a conditional UPDATE so two reclaimers cannot
                # both succeed.
                #
                # `request_hash = %s` is the divergence guard, not an
                # optimisation. Without it this UPDATE overwrites the stored
                # hash and a *different* payload inherits the key and executes.
                self._claiming(
                    key,
                    lambda: cur.execute(
                        f"UPDATE {TABLE} SET state = %s, request_hash = %s, "
                        f"updated_at = {now_sql}, expires_at = {now_sql} + %s, "
                        "attempts = attempts + 1, response = NULL "
                        f"WHERE {self._key_col} = %s AND state = %s AND request_hash = %s "
                        f"AND expires_at IS NOT NULL AND expires_at < {now_sql}",
                        [
                            State.IN_PROGRESS.value, request_hash, ttl_seconds,
                            key, State.IN_PROGRESS.value, request_hash,
                        ],
                    ),
                )
                won = cur.rowcount == 1
                return Claim(won=won, record=self._claiming(key, lambda: self._get(cur, key)))
        except StoreBusyError:
            raise
        except Exception as exc:
            raise StoreError(f"django claim failed for {key!r}: {exc}") from exc

    def _claiming(self, key: str, run: Callable[[], T]) -> T:
        """Run one of `claim`'s statements, retrying only outside a transaction.

        Inside the caller's ``atomic()`` block a deadlock has undone the
        caller's earlier writes too. Postgres refuses to go on after one. MySQL
        carries on in a new transaction, and a caller that caught the error
        would commit the second half of its block without the first, so the
        block is marked for rollback.
        """
        try:
            return run_statement(
                run,
                f"django claim of {key!r}",
                driver_error=lambda exc: exc.__cause__,
                own_transaction=not self.in_ambient_transaction(),
            )
        except StoreBusyError as exc:
            cause = exc.__cause__.__cause__ if exc.__cause__ is not None else None
            if contention(cause) is Contention.ROLLED_BACK and self._conn.in_atomic_block:
                django_transaction.set_rollback(True, using=self.using)
            raise

    def _inserted(self, cur: Any, key: str, request_hash: str, ttl_seconds: float) -> bool:
        """Try the claiming insert. False when the key is already taken."""
        params = [key, State.IN_PROGRESS.value, request_hash, ttl_seconds]
        if self.vendor != "mysql":
            cur.execute(_insert(self.vendor), params)
            return bool(cur.rowcount == 1)
        try:
            cur.execute(_insert("mysql"), params)
        except IntegrityError as exc:
            # Only a duplicate key means "lost". Django raises IntegrityError
            # for some other MySQL errors too, such as a NULL in a NOT NULL
            # column, and those must fail loudly.
            if exc.args[0] != _MYSQL_DUP_ENTRY:
                raise
            return False
        return True

    def check_renewable(self) -> None:
        """Refuse the two cases where another thread cannot see the claim.

        Django gives each thread a connection of its own, and the renewal runs
        beside the effect. Inside ``atomic()`` the claim is not committed yet,
        and an in-memory SQLite database belongs to one connection.

        Not `in_ambient_transaction`, which opens the connection to find out.
        This runs when the engine is built, often before the database is
        reachable, and a connection that is not open has no transaction.
        """
        conn = self._conn
        autocommit = conn.autocommit if conn.connection else conn.settings_dict["AUTOCOMMIT"]
        if not autocommit:  # `atomic()` turns it off too
            raise UnsupportedByStore(
                self,
                f"lease renewal inside a transaction on {self.using!r}",
                reason="The claim is not committed, so the renewal, on a connection of its "
                "own, cannot see it. Until then no other caller can take the key over "
                "either. Use an engine without renew_for_seconds here, or a separate "
                "database alias.",
            )
        if self.vendor == "sqlite" and conn.is_in_memory_db():
            raise UnsupportedByStore(
                self,
                "lease renewal on in-memory SQLite",
                reason="Every thread would get a database of its own. Use a file.",
            )

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        conn = self._conn
        # A thread the engine started has no connection until this opens one,
        # and nobody would close it: Django does that at the end of a request,
        # on the request's own thread.
        opened_here = conn.connection is None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {TABLE} SET expires_at = {_NOW[self.vendor]} + %s "
                    f"WHERE {self._key_col} = %s AND state = %s "
                    "AND attempts = %s AND updated_at = %s",
                    [
                        ttl_seconds, claimed.key, State.IN_PROGRESS.value,
                        claimed.attempts, claimed.updated_at,
                    ],
                )
                return bool(cur.rowcount == 1)
        except Exception as exc:
            raise StoreError(f"django renewal failed for {claimed.key!r}: {exc}") from exc
        finally:
            if opened_here:
                conn.close()

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        self._terminal(key, State.SUCCEEDED, response, retention_seconds)

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        if terminal:
            self._terminal(key, State.FAILED, None, retention_seconds)
            return
        with self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM {TABLE} WHERE {self._key_col} = %s", [key])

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
            with self._conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {TABLE} WHERE {self._key_col} = %s {_UNCHANGED}",
                    [seen.key, seen.state.value, seen.attempts, seen.updated_at],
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
        with self._conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {TABLE} WHERE {self._key_col} = %s "
                "AND state = %s AND updated_at = %s",
                [key, State.UNKNOWN.value, updated_at],
            )
            return bool(cur.rowcount == 1)

    def mark_unknown(self, key: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                f"UPDATE {TABLE} SET state = %s, updated_at = {_NOW[self.vendor]}, "
                f"expires_at = NULL WHERE {self._key_col} = %s",
                [State.UNKNOWN.value, key],
            )

    def lookup(self, key: str) -> Record | None:
        with self._conn.cursor() as cur:
            return self._get(cur, key)

    def sweep(self, *, before: float | None = None) -> int:
        cutoff = _NOW[self.vendor] if before is None else "%s"
        params: list[Any] = [State.SUCCEEDED.value, State.FAILED.value]
        if before is not None:
            params.append(before)
        with self._conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {TABLE} WHERE state IN (%s, %s) "
                f"AND expires_at IS NOT NULL AND expires_at < {cutoff}",
                params,
            )
            return int(cur.rowcount)

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        cutoff = _NOW[self.vendor] if older_than is None else "%s"
        params: list[Any] = [State.UNKNOWN.value]
        if older_than is not None:
            params.append(older_than)
        params.append(limit)
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT {self._cols} FROM {TABLE} WHERE state = %s "
                f"AND updated_at <= {cutoff} ORDER BY updated_at ASC LIMIT %s",
                params,
            )
            return [self._row(r) for r in cur.fetchall()]

    # -- ledger query (#27) --------------------------------------------------

    @property
    def _escape_literal(self) -> str:
        """The escape character as each vendor's parser must see it written.

        MySQL processes backslash escapes *inside* string literals unless
        `NO_BACKSLASH_ESCAPES` is set, so `ESCAPE '\\'` written once escapes the
        closing quote and the statement fails to parse. Postgres with
        `standard_conforming_strings` on (the default) and SQLite both take the
        backslash literally and must see exactly one.

        A doubled backslash on those two would set the escape character *to* a
        backslash-backslash, which is not one character, and Postgres rejects
        it outright.
        """
        return LIKE_ESCAPE * 2 if self.vendor == "mysql" else LIKE_ESCAPE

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
            clauses.append(f"{self._key_col} LIKE %s ESCAPE '{self._escape_literal}'")
            params.append(like_prefix(prefix))
        if states is not None:
            if not states:
                # "No states" is not "every state"; `IN ()` will not parse.
                return "WHERE 1 = 0", []
            clauses.append(f"state IN ({','.join(['%s'] * len(states))})")
            params.extend(State(st).value for st in states)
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
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT {self._cols} FROM {TABLE} {where} "
                f"ORDER BY created_at ASC, {self._key_col} ASC LIMIT %s",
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
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT state, COUNT(*) FROM {TABLE} {where} GROUP BY state", params)
            for row in cur.fetchall():
                counts[State(row[0])] = int(row[1])
        return counts

    # -- internals ----------------------------------------------------------

    @property
    def _key_col(self) -> str:
        """MySQL reserves `key`, so it has to be quoted there."""
        return "`key`" if self.vendor == "mysql" else "key"

    @property
    def _cols(self) -> str:
        """Column list for reads.

        Postgres gets an explicit `::text` on `response` for the same reason
        `PostgresStore` does: the column may be `jsonb`, drivers disagree about
        whether they decode it, and a recorded payload of `"done"` is
        indistinguishable from JSON text once something has decoded it. Asking
        for text makes the decode happen exactly once, here.
        """
        response = "response::text AS response" if self.vendor == "postgresql" else "response"
        return (
            f"{self._key_col}, state, request_hash, {response}, attempts, "
            "created_at, updated_at, expires_at"
        )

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
        now_sql = _NOW[self.vendor]
        expiry = "NULL" if retention_seconds is None else f"{now_sql} + %s"
        params: list[Any] = [
            state.value,
            json.dumps(response) if response is not None else None,
        ]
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
        with self._conn.cursor() as cur:
            cur.execute(
                f"UPDATE {TABLE} SET state = %s, response = %s, updated_at = {now_sql}, "
                f"expires_at = {expiry} WHERE {self._key_col} = %s{guard}",
                params,
            )
            return bool(cur.rowcount == 1)

    def _get(self, cur: Any, key: str) -> Record | None:
        cur.execute(
            f"SELECT {self._cols} FROM {TABLE} WHERE {self._key_col} = %s", [key]
        )
        row = cur.fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row: Any) -> Record:
        return Record(
            # MySQL's VARBINARY key comes back as bytes.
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
