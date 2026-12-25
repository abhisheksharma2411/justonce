"""SQLAlchemy store — one store for every SQL backend SQLAlchemy can reach.

Requires the ``sqlalchemy`` extra::

    pip install justonce[sqlalchemy]

Use it when the application already owns a SQLAlchemy ``Engine`` and you would
rather justonce borrow it than open a second pool to the same database::

    from sqlalchemy import create_engine
    from justonce.stores import SQLAlchemyStore

    store = SQLAlchemyStore(create_engine("postgresql+psycopg://localhost/app"))

`PostgresStore` and `SqliteStore` stay the reference implementations and have no
dependency on this one. This exists for reach, not to replace them: if you are
on Postgres and have no Engine already, the driver-level store is one less layer
between you and the statement that decides the winner.

**What is dialect-specific, and why there is no generic fallback.**

Everything here is ordinary SQL except the one statement that matters, and that
one cannot be written portably. "Insert this row unless the key is already
there, and tell me whether I was the one who inserted it" is spelled differently
by every engine, and the portable-looking spellings are all wrong:

- ``SELECT`` then ``INSERT`` is the check-then-act race the library exists to
  prevent. Two callers both see nothing and both believe they won.
- A caught ``IntegrityError`` looks atomic and is not, in the way that counts:
  on Postgres the failed ``INSERT`` aborts the surrounding transaction, so a
  store sharing the caller's transaction poisons it on every lost claim — which
  is the *normal* path, not an error path.

So the claim is written per dialect, and an unrecognised dialect is refused at
construction rather than served by a generic statement that races. A store that
is wrong only under concurrency is worse than one that will not start.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from ..errors import StoreError, UnsupportedByStore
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
    from sqlalchemy import text
    from sqlalchemy.engine import Engine
    from sqlalchemy.exc import SQLAlchemyError
    from sqlalchemy.pool import SingletonThreadPool, StaticPool
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "SQLAlchemyStore requires SQLAlchemy. Install with: pip install justonce[sqlalchemy]"
    ) from exc

T = TypeVar("T")


class _Dialect:
    """What one SQL engine needs spelled its own way.

    `now` is an expression evaluated by the database, never a value this
    process computes. A lease measured against the caller's clock is a lease
    two hosts disagree about, and the one whose clock is fast reclaims a key
    another host is still working on.
    """

    def __init__(
        self,
        *,
        name: str,
        now: str,
        key_type: str,
        response_type: str,
        float_type: str,
        claim: str,
        max_key_length: int | None,
        quote: str,
        inline_index: bool,
        like_escape_sql: str,
    ) -> None:
        self.name = name
        self.now = now
        self.key_type = key_type
        self.response_type = response_type
        self.float_type = float_type
        self.claim = claim
        self.max_key_length = max_key_length
        #: `key` is a reserved word in MySQL, so the column cannot be named
        #: unquoted there -- the CREATE TABLE fails outright with a syntax
        #: error. Postgres and SQLite accept it bare, but quoting everywhere
        #: keeps one spelling of the statements rather than two.
        self.quote = quote
        #: MySQL 8 has no `CREATE INDEX IF NOT EXISTS`, so its index is declared
        #: inside the table instead of as a second statement.
        self.inline_index = inline_index
        #: How `LIKE_ESCAPE` has to be written *inside a string literal* for
        #: this engine. Standard SQL gives a backslash no special meaning in a
        #: literal, so Postgres and SQLite take `'\\'` verbatim. MySQL reads
        #: backslash as an escape inside literals, so the same clause is a
        #: syntax error there and the character has to be doubled.
        #:
        #: MySQL's `NO_BACKSLASH_ESCAPES` sql_mode turns that back off, which
        #: would make the doubled form match two literal backslashes instead.
        #: That is a session variable, and the prefix query is what an operator
        #: runs during an incident to find out who was affected, so it says so
        #: here rather than quietly returning the wrong blast radius.
        self.like_escape_sql = like_escape_sql

    def q(self, identifier: str) -> str:
        return f"{self.quote}{identifier}{self.quote}"

    def schema(self) -> list[str]:
        index = ", KEY justonce_keys_state_updated (state, updated_at)" if self.inline_index else ""
        statements = [
            f"""
            CREATE TABLE IF NOT EXISTS justonce_keys (
                {self.q("key")}  {self.key_type} PRIMARY KEY,
                state         VARCHAR(16) NOT NULL,
                request_hash  VARCHAR(128) NOT NULL,
                response      {self.response_type},
                attempts      INTEGER NOT NULL DEFAULT 1,
                created_at    {self.float_type} NOT NULL,
                updated_at    {self.float_type} NOT NULL,
                expires_at    {self.float_type}{index}
            )
            """
        ]
        if not self.inline_index:
            statements.append(
                """
                CREATE INDEX IF NOT EXISTS justonce_keys_state_updated
                    ON justonce_keys (state, updated_at)
                """
            )
        return statements


#: `clock_timestamp()` rather than `now()`: `now()` is the transaction's start
#: time and is constant for its duration, so a claim taken inside a long
#: transaction would measure its lease from whenever that transaction opened.
_POSTGRES = _Dialect(
    name="postgresql",
    now="EXTRACT(EPOCH FROM clock_timestamp())",
    key_type="TEXT",
    response_type="JSONB",
    float_type="DOUBLE PRECISION",
    quote='"',
    inline_index=False,
    like_escape_sql="'" + LIKE_ESCAPE + "'",
    # RETURNING names exactly the row that landed. Reading the state back
    # instead would be attribution by guesswork: a row another process inserted
    # between our write and our read looks identical, and crediting ourselves
    # with a claim we did not win is a double execution.
    claim=(
        "INSERT INTO justonce_keys "
        "({key}, state, request_hash, attempts, created_at, updated_at, expires_at) "
        "VALUES (:key, :state, :request_hash, 1, {now}, {now}, {now} + :ttl) "
        "ON CONFLICT ({key}) DO NOTHING RETURNING {key}"
    ),
    max_key_length=None,
)

#: SQLite's julian-day conversion rather than `unixepoch('now','subsec')`, which
#: landed in SQLite 3.42 (2023); this package supports Python 3.9, whose bundled
#: SQLite can predate that.
_SQLITE = _Dialect(
    name="sqlite",
    now="((julianday('now') - 2440587.5) * 86400.0)",
    key_type="TEXT",
    response_type="TEXT",
    float_type="REAL",
    quote='"',
    inline_index=False,
    like_escape_sql="'" + LIKE_ESCAPE + "'",
    claim=(
        "INSERT INTO justonce_keys "
        "({key}, state, request_hash, attempts, created_at, updated_at, expires_at) "
        "VALUES (:key, :state, :request_hash, 1, {now}, {now}, {now} + :ttl) "
        "ON CONFLICT ({key}) DO NOTHING RETURNING {key}"
    ),
    max_key_length=None,
)

#: MySQL's clock as a Unix timestamp, without the session's time zone.
#:
#: `UNIX_TIMESTAMP(NOW(6))` reads like that, but `NOW()` is a local time in the
#: session's zone and `UNIX_TIMESTAMP` converts it back. In a zone with daylight
#: saving the hour the clocks go back happens twice, both readings convert to
#: the first, and for that hour every timestamp is an hour early. A lease taken
#: then and running past the end of the hour has already expired, so a second
#: worker reclaims it while the first is still running the effect. This store
#: borrows the application's engine, whose session zone is the application's
#: business, so the fix cannot be `SET time_zone`. `UTC_TIMESTAMP(6)` is the
#: same instant with no zone in it, and `TIMESTAMPDIFF` counts from the epoch
#: in plain arithmetic. `MySQLStore` owns its connections and sets them to UTC.
MYSQL_NOW = "TIMESTAMPDIFF(MICROSECOND, '1970-01-01', UTC_TIMESTAMP(6)) / 1e6"

#: MySQL cannot index an unbounded `TEXT` as a primary key, so the key column is
#: a bounded `VARCHAR` and `max_key_length` refuses anything longer. That refusal
#: is the point: MySQL otherwise truncates or errors depending on `sql_mode`, and
#: a truncated key is a *collided* key — the second intent is read as a replay of
#: the first and its effect never runs. A correctness guarantee cannot rest on a
#: session variable.
#:
#: 191 rather than 255: utf8mb4 is four bytes per character and the InnoDB index
#: prefix limit is 767 bytes on the older row formats still in the field.
#:
#: `VARBINARY`, not `VARCHAR`, because a key is the same key only if it is the
#: same string. A `VARCHAR` takes the table's collation, and MySQL's default
#: (`utf8mb4_0900_ai_ci`) is case- and accent-insensitive: `charge:v1:Order-1`
#: and `charge:v1:order-1` hit one primary key, and the second intent is read as
#: a replay of the first. `utf8mb4_bin` fixes case and accents but pads with
#: spaces, so `k` and `k ` still collide. Bytes compare exactly. 764 bytes holds
#: 191 characters of utf8mb4 at four bytes each, under the same 767-byte limit.
_MYSQL = _Dialect(
    name="mysql",
    # The statement's time in UTC, counted from the epoch, so the session's
    # time zone never enters it. See `MYSQL_NOW`.
    now=MYSQL_NOW,
    key_type="VARBINARY(764)",
    response_type="JSON",
    float_type="DOUBLE",
    quote="`",
    inline_index=True,
    like_escape_sql="'" + LIKE_ESCAPE + LIKE_ESCAPE + "'",
    # MySQL has no `ON CONFLICT ... RETURNING`. `INSERT IGNORE` gives rowcount 1
    # when the row landed and 0 when it did not, which is the same question.
    # It also suppresses other errors, which is why every column is either NOT
    # NULL with a value supplied here or nullable: there is no third outcome for
    # IGNORE to hide.
    claim=(
        "INSERT IGNORE INTO justonce_keys "
        "({key}, state, request_hash, attempts, created_at, updated_at, expires_at) "
        "VALUES (:key, :state, :request_hash, 1, {now}, {now}, {now} + :ttl)"
    ),
    max_key_length=191,
)


def _text(value: Any) -> str:
    """A column value as `str`, decoding the bytes a binary column returns."""
    return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)


_DIALECTS = {
    "postgresql": _POSTGRES,
    "sqlite": _SQLITE,
    "mysql": _MYSQL,
    "mariadb": _MYSQL,
}


@dataclass(frozen=True)
class _Result:
    """One statement's answer, read before its transaction closed."""

    rows: list[Any]
    rowcount: int


class SQLAlchemyStore:
    """Store backed by any SQLAlchemy `Engine` whose dialect is supported.

    Args:
        engine: a SQLAlchemy `Engine`. Not a `Session` and not a `Connection`:
            the store takes a connection per operation and commits it, because
            a claim that is not durable when `claim` returns is not a claim.
        create_schema: run `CREATE TABLE IF NOT EXISTS` at construction. Set
            `False` where migrations own the schema.

    Raises:
        StoreError: if the engine's dialect has no audited atomic claim here.
    """

    #: Times come from the database, not this process. See `_Dialect`.
    clock = "store"

    def __init__(self, engine: Engine, *, create_schema: bool = True) -> None:
        name = engine.dialect.name
        dialect = _DIALECTS.get(name)
        if dialect is None:
            raise StoreError(
                f"SQLAlchemyStore has no audited atomic claim for the {name!r} dialect. "
                f"Supported: {', '.join(sorted(_DIALECTS))}. "
                "Deciding the winner is the one thing a store must do, and a generic "
                "statement cannot do it, so this refuses rather than racing."
            )
        self._engine = engine
        self._d = dialect
        self.max_key_length: int | None = dialect.max_key_length
        if create_schema:
            with self._engine.begin() as conn:
                for statement in dialect.schema():
                    conn.execute(text(statement))
        if dialect is _MYSQL:
            self._refuse_an_inexact_key_column()

    def _refuse_an_inexact_key_column(self) -> None:
        """Refuse a MySQL table whose `key` column does not compare exactly.

        `CREATE TABLE IF NOT EXISTS` leaves a table created before the key
        became `VARBINARY` as it was, so the DDL fix alone does not reach it.
        Its `VARCHAR` key takes a collation, and the default one treats two
        keys that differ in case or accents as one. Running on it would read a
        distinct intent as a replay. Refusing at construction, with the
        statement that fixes it, is louder than that and cheaper to recover from.
        """
        row = self._fetchone(
            "SELECT DATA_TYPE AS data_type, COLLATION_NAME AS collation_name "
            "FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() "
            "AND TABLE_NAME = 'justonce_keys' AND COLUMN_NAME = 'key'"
        )
        if row is None:
            return  # no table yet; whoever creates it decides, and the DDL here is exact
        mapping = row._mapping
        data_type = _text(mapping["data_type"]).lower()
        collation = mapping["collation_name"]
        if data_type in ("varbinary", "binary") or collation is None:
            return
        raise StoreError(
            f"justonce_keys.key is {data_type} with collation {_text(collation)}, which can "
            "treat two different keys as one (case, accents or trailing spaces), so a "
            "distinct effect would be read as a replay and never run. Convert it once: "
            "ALTER TABLE justonce_keys MODIFY `key` VARBINARY(764) NOT NULL"
        )

    # -- helpers ------------------------------------------------------------

    def _sql(self, template: str) -> Any:
        return text(template.format(now=self._d.now, key=self._d.q("key")))

    def _execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        """Run one statement in its own transaction and materialise the answer.

        The rows and the row count are read *inside* the transaction on
        purpose. A `CursorResult` handed out of the `begin()` block is not
        usable: the commit happens on the way out, and a statement whose
        `RETURNING` rows have not been consumed fails there with "cannot commit
        transaction - SQL statements in progress". Materialising keeps the
        caller from having to know which statements return rows.
        """
        try:
            with self._engine.begin() as conn:
                result = conn.execute(statement, params or {})
                rows = list(result) if result.returns_rows else []
                return _Result(rows=rows, rowcount=result.rowcount)
        except SQLAlchemyError as exc:
            raise StoreError(str(exc)) from exc

    def _claiming(self, key: str, run: Callable[[], T]) -> T:
        """Run one of `claim`'s statements. See `justonce.stores._contention`.

        Only `claim` goes through here. `StoreBusyError` promises that the
        effect has not run, and by the time an outcome is written it has.
        """
        return run_statement(
            run,
            f"{self._d.name} claim of {key!r}",
            driver_error=lambda exc: getattr(exc.__cause__, "orig", None),
        )

    def _fetchone(self, template: str, params: dict[str, Any] | None = None) -> Any:
        rows = self._execute(self._sql(template), params).rows
        return rows[0] if rows else None

    def _fetchall(self, template: str, params: dict[str, Any] | None = None) -> list[Any]:
        return self._execute(self._sql(template), params).rows

    def _record(self, row: Any) -> Record:
        mapping = row._mapping
        return Record(
            # A `VARBINARY` key comes back as bytes on MySQL.
            key=_text(mapping["key"]),
            state=State(mapping["state"]),
            request_hash=mapping["request_hash"],
            response=decode_response(mapping["response"]),
            attempts=mapping["attempts"],
            created_at=mapping["created_at"],
            updated_at=mapping["updated_at"],
            expires_at=mapping["expires_at"],
        )

    # -- contract -----------------------------------------------------------

    def now(self) -> float:
        """The database's clock. See `justonce.stores.base.Store.now`."""
        row = self._fetchone("SELECT {now} AS t")
        return float(row._mapping["t"])

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        """Claim `key`, or report who holds it. See the base protocol.

        Two statements, each atomic on its own, and never a read used to decide
        a write. The first takes the key if it is free. The second reclaims a
        lease that has *already* expired, with the expiry still in the `WHERE`
        clause so that two reclaimers racing cannot both match.
        """
        check_key_length(key, self.max_key_length, self._d.name)
        params = {
            "key": key,
            "state": State.IN_PROGRESS.value,
            "request_hash": request_hash,
            "ttl": float(ttl_seconds),
        }
        result = self._claiming(key, lambda: self._execute(self._sql(self._d.claim), params))
        if self._won(result):
            return Claim(won=True, record=self._claiming(key, lambda: self.lookup(key)))

        # Not free. Either someone holds it, or their lease lapsed and nobody
        # has taken it back yet.
        reclaim = self._sql(
            "UPDATE justonce_keys SET "
            "  state = :state, request_hash = :request_hash, response = NULL, "
            "  attempts = attempts + 1, updated_at = {now}, expires_at = {now} + :ttl "
            "WHERE {key} = :key "
            # The expiry test belongs in the statement, not around it: read
            # it first and two reclaimers both see a lapsed lease.
            "  AND expires_at IS NOT NULL AND expires_at <= {now} "
            "  AND state = :in_progress "
            # A lapsed lease is only reclaimable for the *same* request. A
            # different payload under the same key is the caller reusing a
            # key for a new intent, which must surface as reuse rather than
            # quietly overwrite the first.
            "  AND request_hash = :request_hash"
        )
        reclaim_params = {**params, "in_progress": State.IN_PROGRESS.value}
        reclaimed = self._claiming(key, lambda: self._execute(reclaim, reclaim_params))
        record = self._claiming(key, lambda: self.lookup(key))
        return Claim(won=reclaimed.rowcount == 1, record=record)

    def _won(self, result: _Result) -> bool:
        """Did our INSERT land?

        Postgres and SQLite answer with `RETURNING`; MySQL has no such clause
        and answers with the row count from `INSERT IGNORE`. Both are the
        database's own account of what it did, not an inference from a later
        read.
        """
        if self._d is _MYSQL:
            return bool(result.rowcount == 1)
        return bool(result.rows)

    def check_renewable(self) -> None:
        """Refuse an engine that gives another thread the wrong connection.

        The renewal runs beside the effect. `SingletonThreadPool`, the default
        for in-memory SQLite, opens a database per thread, and the claim is not
        in the new one. `StaticPool` hands every thread the same connection,
        where one thread's commit ends the other's transaction.
        """
        if isinstance(self._engine.pool, (SingletonThreadPool, StaticPool)):
            pool = type(self._engine.pool).__name__
            raise UnsupportedByStore(
                self,
                f"lease renewal on an engine with a {pool}",
                reason="It needs a connection of its own to the same database, on another "
                "thread. For SQLite, use a file.",
            )

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        result = self._execute(
            self._sql(
                "UPDATE justonce_keys SET expires_at = {now} + :ttl "
                "WHERE {key} = :key AND state = :in_progress "
                "AND attempts = :attempts AND updated_at = :claimed_at"
            ),
            {
                "ttl": float(ttl_seconds),
                "key": claimed.key,
                "in_progress": State.IN_PROGRESS.value,
                "attempts": claimed.attempts,
                "claimed_at": claimed.updated_at,
            },
        )
        return result.rowcount == 1

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        """Record success. See the base protocol."""
        expiry = "NULL" if retention_seconds is None else "{now} + :retention"
        params: dict[str, Any] = {
            "key": key,
            "state": State.SUCCEEDED.value,
            "response": json.dumps(response),
        }
        if retention_seconds is not None:
            params["retention"] = float(retention_seconds)
        self._execute(
            self._sql(
                "UPDATE justonce_keys SET state = :state, response = :response, "
                f"updated_at = {{now}}, expires_at = {expiry} WHERE {{key}} = :key"
            ),
            params,
        )

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        """Record failure. See the base protocol.

        A transient failure deletes the row, which is what releases the key:
        the next caller takes a fresh claim rather than reclaiming a lease.
        """
        if not terminal:
            self._execute(self._sql("DELETE FROM justonce_keys WHERE {key} = :key"), {"key": key})
            return
        expiry = "NULL" if retention_seconds is None else "{now} + :retention"
        params: dict[str, Any] = {"key": key, "state": State.FAILED.value}
        if retention_seconds is not None:
            params["retention"] = float(retention_seconds)
        self._execute(
            self._sql(
                "UPDATE justonce_keys SET state = :state, "
                f"updated_at = {{now}}, expires_at = {expiry} WHERE {{key}} = :key"
            ),
            params,
        )

    def write_outcome(
        self,
        seen: Record,
        state: State | None,
        response: Any = None,
        *,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.FencedStore`."""
        unchanged = (
            "WHERE {key} = :key AND state = :seen_state "
            "AND attempts = :seen_attempts AND updated_at = :seen_at"
        )
        params: dict[str, Any] = {
            "key": seen.key,
            "seen_state": seen.state.value,
            "seen_attempts": seen.attempts,
            "seen_at": seen.updated_at,
        }
        if state is None:
            statement = f"DELETE FROM justonce_keys {unchanged}"
        else:
            expiry = "NULL" if retention_seconds is None else "{now} + :retention"
            statement = (
                "UPDATE justonce_keys SET state = :state, response = :response, "
                f"updated_at = {{now}}, expires_at = {expiry} {unchanged}"
            )
            params["state"] = state.value
            params["response"] = json.dumps(response) if response is not None else None
            if retention_seconds is not None:
                params["retention"] = float(retention_seconds)
        return self._execute(self._sql(statement), params).rowcount == 1

    def complete_unknown(
        self,
        key: str,
        response: Any,
        *,
        updated_at: float,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        expiry = "NULL" if retention_seconds is None else "{now} + :retention"
        params: dict[str, Any] = {
            "key": key,
            "state": State.SUCCEEDED.value,
            "response": json.dumps(response),
            "unknown": State.UNKNOWN.value,
            "seen": updated_at,
        }
        if retention_seconds is not None:
            params["retention"] = float(retention_seconds)
        result = self._execute(
            self._sql(
                "UPDATE justonce_keys SET state = :state, response = :response, "
                f"updated_at = {{now}}, expires_at = {expiry} "
                "WHERE {key} = :key AND state = :unknown AND updated_at = :seen"
            ),
            params,
        )
        return result.rowcount == 1

    def release_unknown(self, key: str, *, updated_at: float) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        result = self._execute(
            self._sql(
                "DELETE FROM justonce_keys "
                "WHERE {key} = :key AND state = :unknown AND updated_at = :seen"
            ),
            {"key": key, "unknown": State.UNKNOWN.value, "seen": updated_at},
        )
        return result.rowcount == 1

    def mark_unknown(self, key: str) -> None:
        """Record that the outcome was never learned. See the base protocol.

        `expires_at = NULL` so no sweep can remove it. An UNKNOWN record is the
        only evidence that something may have happened, and deleting it turns
        "go and look" into "nothing to see".
        """
        self._execute(
            self._sql(
                "UPDATE justonce_keys SET state = :state, updated_at = {now}, "
                "expires_at = NULL WHERE {key} = :key"
            ),
            {"key": key, "state": State.UNKNOWN.value},
        )

    def lookup(self, key: str) -> Record | None:
        """See the base protocol."""
        row = self._fetchone(
            "SELECT {key}, state, request_hash, "
            # Selected as text explicitly: a driver that has already decoded
            # JSON for us hands back `'done'` where the encoded form is
            # `'\"done\"'`, and only the second can be parsed. Which one arrives
            # is a driver detail, so the ambiguity is removed here rather than
            # guessed at in `decode_response`.
            f"{self._response_as_text()} AS response, "
            "attempts, created_at, updated_at, expires_at "
            "FROM justonce_keys WHERE {key} = :key",
            {"key": key},
        )
        return self._record(row) if row is not None else None

    def _response_as_text(self) -> str:
        if self._d is _POSTGRES:
            return "response::text"
        if self._d is _MYSQL:
            return "CAST(response AS CHAR)"
        return "response"

    def sweep(self, *, before: float | None = None) -> int:
        """Delete terminal records past their retention. See the base protocol.

        Only SUCCEEDED and FAILED are eligible. IN_PROGRESS is someone's live
        work and UNKNOWN is the record reconciliation exists to resolve, so
        neither is ever swept however old it is.
        """
        cutoff = "{now}" if before is None else ":before"
        params: dict[str, Any] = {
            "succeeded": State.SUCCEEDED.value,
            "failed": State.FAILED.value,
        }
        if before is not None:
            params["before"] = float(before)
        result = self._execute(
            self._sql(
                "DELETE FROM justonce_keys WHERE state IN (:succeeded, :failed) "
                f"AND expires_at IS NOT NULL AND expires_at <= {cutoff}"
            ),
            params,
        )
        return int(result.rowcount)

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        """UNKNOWN records, oldest first. See the base protocol."""
        clause = "" if older_than is None else "AND updated_at <= :older_than "
        params: dict[str, Any] = {"state": State.UNKNOWN.value, "limit": int(limit)}
        if older_than is not None:
            params["older_than"] = float(older_than)
        rows = self._fetchall(
            "SELECT {key}, state, request_hash, "
            f"{self._response_as_text()} AS response, "
            "attempts, created_at, updated_at, expires_at "
            f"FROM justonce_keys WHERE state = :state {clause}"
            "ORDER BY updated_at ASC LIMIT :limit",
            params,
        )
        return [self._record(row) for row in rows]

    # -- ledger query (LedgerQueryStore) ------------------------------------

    def query(
        self,
        *,
        prefix: str | None = None,
        states: tuple[State, ...] | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> list[Record]:
        """Read the ledger back. See `justonce.stores.base.LedgerQueryStore`."""
        where, params = self._ledger_filter(prefix, states, since, until)
        if where is None:
            return []
        params["limit"] = int(limit)
        rows = self._fetchall(
            "SELECT {key}, state, request_hash, "
            f"{self._response_as_text()} AS response, "
            "attempts, created_at, updated_at, expires_at "
            f"FROM justonce_keys {where} ORDER BY updated_at ASC, {{key}} ASC LIMIT :limit",
            params,
        )
        return [self._record(row) for row in rows]

    def count_by_state(
        self,
        *,
        prefix: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> dict[State, int]:
        """Count by state. See `justonce.stores.base.LedgerQueryStore`.

        Every state is present in the result, zeros included: an operator
        reading "0 unknown" has been told something, where a missing key leaves
        them to decide whether it means none or means the query was wrong.
        """
        where, params = self._ledger_filter(prefix, None, since, until)
        assert where is not None  # states=None never empties the filter
        rows = self._fetchall(
            f"SELECT state, COUNT(*) AS n FROM justonce_keys {where} GROUP BY state", params
        )
        counts = {state: 0 for state in State}
        for row in rows:
            counts[State(row._mapping["state"])] = int(row._mapping["n"])
        return counts

    def _ledger_filter(
        self,
        prefix: str | None,
        states: tuple[State, ...] | None,
        since: float | None,
        until: float | None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Build the shared WHERE clause, or `None` when it can match nothing."""
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if prefix:
            # LIKE reads `%` and `_` as wildcards and justonce keys are built
            # from user data, so the literal prefix is escaped rather than
            # interpolated. See `like_prefix`.
            clauses.append(f"{{key}} LIKE :prefix ESCAPE {self._d.like_escape_sql}")
            params["prefix"] = like_prefix(prefix)
        if states is not None:
            if not states:
                # An empty tuple asks for no states. Returning everything would
                # be the opposite of what was asked.
                return None, params
            names = []
            for index, state in enumerate(states):
                name = f"state_{index}"
                names.append(f":{name}")
                params[name] = state.value
            clauses.append(f"state IN ({', '.join(names)})")
        # Half-open [since, until): a record exactly on `until` belongs to the
        # next window, so paging through windows neither repeats nor drops one.
        if since is not None:
            clauses.append("updated_at >= :since")
            params["since"] = float(since)
        if until is not None:
            clauses.append("updated_at < :until")
            params["until"] = float(until)
        return ("WHERE " + " AND ".join(clauses) if clauses else ""), params
