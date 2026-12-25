"""SQLite store.

Correct for single-process and multi-process-on-one-host use, and the default
for local development and tests because it needs no setup. For a fleet, use the
Postgres store — SQLite's writer lock does not span machines.

The atomic claim is `INSERT ... ON CONFLICT DO NOTHING` plus `changes()`: the
database decides the winner, and we ask it whether we were the one who inserted.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..errors import StoreBusyError, StoreError
from ._contention import contention
from .base import (
    LIKE_ESCAPE,
    Claim,
    Record,
    State,
    check_key_length,
    decode_response,
    like_prefix,
)

#: SQLite's clock, as a Unix timestamp with subsecond resolution.
#:
#: `unixepoch('now','subsec')` would be tidier but landed in SQLite 3.42 (2023),
#: and this package supports Python 3.9, whose bundled SQLite can predate that.
#: The julian-day conversion works on every version and agrees with
#: `time.time()` to well under a millisecond.
#:
#: Evaluated by SQLite rather than passed in, so the value cannot come from a
#: caller whose clock is wrong. For a file-backed database every process shares
#: one host clock, so this is the shared authority; `:memory:` is single-process
#: and has nobody to disagree with.
_NOW = "((julianday('now') - 2440587.5) * 86400.0)"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS justonce_keys (
    key           TEXT    PRIMARY KEY,
    state         TEXT    NOT NULL,
    request_hash  TEXT    NOT NULL,
    response      TEXT,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    REAL    NOT NULL,
    updated_at    REAL    NOT NULL,
    expires_at    REAL
);
CREATE INDEX IF NOT EXISTS justonce_keys_state_updated
    ON justonce_keys (state, updated_at);
"""


#: Holds while a record is the one that was read. See `FencedStore`.
_UNCHANGED = "AND state = ? AND attempts = ? AND updated_at = ?"


class SqliteStore:
    """SQLite-backed store. Pass ``":memory:"`` for an ephemeral store."""

    #: Times come from SQLite, not the caller. For a file-backed database every
    #: process shares one host clock, which is the authority they have in common.
    clock = "store"

    #: SQLite's `TEXT` has no declared width, so no key is ever truncated.
    max_key_length: int | None = None

    def __init__(self, path: str | Path = ":memory:", *, timeout: float = 5.0) -> None:
        self._path = str(path)
        self._lock = threading.Lock()
        # check_same_thread=False + our own lock: the conformance suite drives
        # this from a thread pool to prove the claim is genuinely atomic.
        self._conn = sqlite3.connect(
            self._path, timeout=timeout, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    # -- contract -----------------------------------------------------------

    def now(self) -> float:
        """SQLite's clock. See `justonce.stores.base.Store.now`."""
        with self._lock:
            value: float = self._conn.execute(f"SELECT {_NOW}").fetchone()[0]
        return value

    #: `INSERT ... RETURNING` landed in SQLite 3.35. Python 3.9 can be linked
    #: against older, so the batch path is a capability, not an assumption.
    _RETURNING_MIN = (3, 35, 0)

    @staticmethod
    def _supports_returning() -> bool:
        version = tuple(int(part) for part in sqlite3.sqlite_version.split("."))
        return version >= SqliteStore._RETURNING_MIN

    def claim_many(
        self, items: Sequence[tuple[str, str]], ttl_seconds: float
    ) -> dict[str, Claim]:
        """Claim many keys, with one INSERT for the ones that are simply free.

        The fresh-claim path is the whole win: a bulk run is overwhelmingly
        keys nobody has seen, and those collapse into a single multi-row INSERT
        instead of N round trips.

        Everything that INSERT does not win goes to `claim` one key at a time.
        That path carries the expired-lease reclaim and its `request_hash`
        divergence guard — the property the library exists to provide.
        Reimplementing it in set-based SQL to save round trips on the *uncommon*
        case would trade the core guarantee for a speedup on contended keys, so
        the audited implementation is reused instead.

        Winners come from `RETURNING`, which names exactly the rows that landed.
        Inferring them by reading state back would be attribution by guesswork:
        a row inserted by another process between the write and the read looks
        identical, and crediting ourselves with a claim we did not win is a
        double execution. Without `RETURNING` the whole batch falls back to
        `claim`, because a slower correct answer beats a faster wrong one.
        """
        for key, _ in items:
            check_key_length(key, self.max_key_length, "sqlite")
        if not items:
            return {}

        results: dict[str, Claim] = {}
        if self._supports_returning():
            with self._lock:
                placeholders = ", ".join(
                    f"(?, ?, ?, {_NOW}, {_NOW}, {_NOW} + ?)" for _ in items
                )
                params: list[Any] = []
                for key, request_hash in items:
                    params.extend(
                        (key, State.IN_PROGRESS.value, request_hash, ttl_seconds)
                    )
                rows = self._conn.execute(
                    f"""
                    INSERT INTO justonce_keys
                        (key, state, request_hash, created_at, updated_at, expires_at)
                    VALUES {placeholders}
                    ON CONFLICT(key) DO NOTHING
                    RETURNING key
                    """,
                    params,
                ).fetchall()
                for (key,) in rows:
                    record = self._get(key)
                    if record is not None:
                        results[key] = Claim(won=True, record=record)

        for key, request_hash in items:
            if key not in results:
                results[key] = self.claim(key, request_hash, ttl_seconds)
        return results

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        check_key_length(key, self.max_key_length, "sqlite")
        with self._lock:
            try:
                cur = self._conn.execute(
                    f"""
                    INSERT INTO justonce_keys
                        (key, state, request_hash, created_at, updated_at, expires_at)
                    VALUES (?, ?, ?, {_NOW}, {_NOW}, {_NOW} + ?)
                    ON CONFLICT(key) DO NOTHING
                    """,
                    (key, State.IN_PROGRESS.value, request_hash, ttl_seconds),
                )
                if cur.rowcount == 1:
                    return Claim(won=True, record=self._get(key))

                # Lost the insert. The holder may be dead — reclaim only if its
                # lease expired, and only via a conditional UPDATE so two
                # reclaimers cannot both succeed.
                #
                # `request_hash = ?` in the WHERE clause is the divergence
                # guard, not an optimisation. Without it the UPDATE overwrites
                # the stored hash, and a *different* payload inherits the key
                # and executes — the exact thing an idempotency key exists to
                # prevent. A caller whose hash differs must lose here and meet
                # the original hash in `_resolve_loser`.
                cur = self._conn.execute(
                    f"""
                    UPDATE justonce_keys
                       SET state = ?, request_hash = ?, updated_at = {_NOW},
                           expires_at = {_NOW} + ?, attempts = attempts + 1,
                           response = NULL
                     WHERE key = ?
                       AND state = ?
                       AND request_hash = ?
                       AND expires_at IS NOT NULL
                       AND expires_at < {_NOW}
                    """,
                    (
                        State.IN_PROGRESS.value, request_hash, ttl_seconds,
                        key, State.IN_PROGRESS.value, request_hash,
                    ),
                )
                if cur.rowcount == 1:
                    return Claim(won=True, record=self._get(key))
                return Claim(won=False, record=self._get(key))
            except sqlite3.Error as exc:
                # Locked means another process is writing, after `timeout` had
                # already been spent waiting for it. The file is there.
                error = StoreBusyError if contention(exc) else StoreError
                raise error(f"sqlite claim failed for {key!r}: {exc}") from exc

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        with self._lock:
            try:
                cur = self._conn.execute(
                    f"""
                    UPDATE justonce_keys SET expires_at = {_NOW} + ?
                     WHERE key = ? AND state = ? AND attempts = ? AND updated_at = ?
                    """,
                    (
                        ttl_seconds, claimed.key, State.IN_PROGRESS.value,
                        claimed.attempts, claimed.updated_at,
                    ),
                )
            except sqlite3.Error as exc:
                raise StoreError(f"sqlite renewal failed for {claimed.key!r}: {exc}") from exc
        return cur.rowcount == 1

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        self._set_terminal(key, State.SUCCEEDED, response, retention_seconds)

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        if terminal:
            self._set_terminal(key, State.FAILED, None, retention_seconds)
            return
        # Transient: drop the claim so a later attempt can retry cleanly.
        with self._lock:
            self._conn.execute("DELETE FROM justonce_keys WHERE key = ?", (key,))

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
            with self._lock:
                cur = self._conn.execute(
                    f"DELETE FROM justonce_keys WHERE key = ? {_UNCHANGED}",
                    (seen.key, seen.state.value, seen.attempts, seen.updated_at),
                )
            return cur.rowcount == 1
        return self._set_terminal(seen.key, state, response, retention_seconds, seen=seen)

    def complete_unknown(
        self,
        key: str,
        response: Any,
        *,
        updated_at: float,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        return self._set_terminal(
            key, State.SUCCEEDED, response, retention_seconds, unknown_since=updated_at
        )

    def release_unknown(self, key: str, *, updated_at: float) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM justonce_keys WHERE key = ? AND state = ? AND updated_at = ?",
                (key, State.UNKNOWN.value, updated_at),
            )
        return cur.rowcount == 1

    def mark_unknown(self, key: str) -> None:
        with self._lock:
            self._conn.execute(
                f"""
                UPDATE justonce_keys SET state = ?, updated_at = {_NOW}, expires_at = NULL
                 WHERE key = ?
                """,
                (State.UNKNOWN.value, key),
            )

    def lookup(self, key: str) -> Record | None:
        with self._lock:
            return self._get(key)

    def sweep(self, *, before: float | None = None) -> int:
        # `before=None` means "the store's clock" rather than the caller's, so a
        # skewed sweeper cannot delete a record that has not actually expired.
        cutoff = _NOW if before is None else "?"
        params: list[Any] = [State.SUCCEEDED.value, State.FAILED.value]
        if before is not None:
            params.append(before)
        with self._lock:
            cur = self._conn.execute(
                f"""
                DELETE FROM justonce_keys
                 WHERE state IN (?, ?)
                   AND expires_at IS NOT NULL
                   AND expires_at < {cutoff}
                """,
                params,
            )
            return cur.rowcount

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        cutoff = _NOW if older_than is None else "?"
        params: list[Any] = [State.UNKNOWN.value]
        if older_than is not None:
            params.append(older_than)
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM justonce_keys
                 WHERE state = ? AND updated_at <= {cutoff}
                 ORDER BY updated_at ASC LIMIT ?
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

        One builder for both so a filter cannot mean one thing in the list and
        another in the count — an operator reading "3 unknown" above a list of
        two is being told the window is still moving when it is not.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if prefix is not None:
            # `like_prefix` escapes `%` and `_`; without the ESCAPE clause
            # SQLite treats the backslash it inserts as a literal character and
            # the pattern silently stops matching anything.
            clauses.append(f"key LIKE ? ESCAPE '{LIKE_ESCAPE}'")
            params.append(like_prefix(prefix))
        if states is not None:
            if not states:
                # An empty sequence means "no states", not "every state". A
                # `WHERE state IN ()` is a syntax error in SQLite, and dropping
                # the clause would widen the query to everything.
                return "WHERE 0", []
            clauses.append(f"state IN ({','.join('?' * len(states))})")
            params.extend(State(s).value for s in states)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("created_at < ?")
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
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM justonce_keys {where} ORDER BY created_at ASC, key ASC LIMIT ?",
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
        with self._lock:
            rows = self._conn.execute(
                f"SELECT state, COUNT(*) AS n FROM justonce_keys {where} GROUP BY state",
                params,
            ).fetchall()
        counts = {state: 0 for state in State}
        for row in rows:
            counts[State(row["state"])] = row["n"]
        return counts

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- internals ----------------------------------------------------------

    def _set_terminal(
        self,
        key: str,
        state: State,
        response: Any,
        retention_seconds: float | None = None,
        unknown_since: float | None = None,
        seen: Record | None = None,
    ) -> bool:
        # `expires_at` is replaced, never left alone. Until it is, the row still
        # carries the *claim lease's* deadline, and `sweep` reads that column
        # for terminal records too — so a completed record would be deleted one
        # claim-TTL after it was written, however long retention was set to.
        encoded = json.dumps(response) if response is not None else None
        expiry = "NULL" if retention_seconds is None else f"{_NOW} + ?"
        params: list[Any] = [state.value, encoded]
        if retention_seconds is not None:
            params.append(retention_seconds)
        params.append(key)
        guard = ""
        if unknown_since is not None:
            guard = "AND state = ? AND updated_at = ?"
            params += [State.UNKNOWN.value, unknown_since]
        elif seen is not None:
            guard = _UNCHANGED
            params += [seen.state.value, seen.attempts, seen.updated_at]
        with self._lock:
            cur = self._conn.execute(
                f"""
                UPDATE justonce_keys
                   SET state = ?, response = ?, updated_at = {_NOW}, expires_at = {expiry}
                 WHERE key = ? {guard}
                """,
                params,
            )
        return cur.rowcount == 1

    def _get(self, key: str) -> Record | None:
        row = self._conn.execute(
            "SELECT * FROM justonce_keys WHERE key = ?", (key,)
        ).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row: sqlite3.Row) -> Record:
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
