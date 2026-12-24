"""Telling "the database is busy with this key" from "the database is gone".

Both reach a store as a driver exception, and `OnStoreUnavailable.FAIL_OPEN`
treats them oppositely. When the database is gone nobody can hold the key. When
it reports a deadlock or a lock timeout, somebody else is claiming the key right
now, and running the effect unguarded puts it beside theirs.

A deadlock on a claim is ordinary on MySQL. An ``INSERT`` that meets an existing
key takes a shared lock on it. When a released key is deleted, every ``INSERT``
waiting on it gets that shared lock at once, and then each needs an exclusive
one the others are blocking. InnoDB picks a victim. (MySQL manual, "Locks Set by
Different SQL Statements in InnoDB".)

Only an error after which the database guarantees the **whole transaction** is
gone is retried. After a lock timeout MySQL rolls back the statement alone, and
the wait has already been long, so that is reported and not retried.
"""

from __future__ import annotations

import enum
import random
import sqlite3
import time
from typing import Callable, TypeVar

from ..errors import StoreBusyError

T = TypeVar("T")

#: How many times a statement is tried in all.
ATTEMPTS = 5

#: The first wait is up to this long, and doubles. Random, because the callers
#: that deadlocked did so by arriving together.
BACKOFF_SECONDS = 0.005


class Contention(enum.Enum):
    """What another session holding a lock did to this statement."""

    ROLLED_BACK = "rolled back"
    """The database undid the whole transaction. Safe to run again."""

    TIMED_OUT = "timed out"
    """The wait for a lock ran out. What was undone depends on the server."""


#: ER_LOCK_DEADLOCK and ER_LOCK_WAIT_TIMEOUT.
_MYSQL = {1213: Contention.ROLLED_BACK, 1205: Contention.TIMED_OUT}

#: deadlock_detected, serialization_failure and lock_not_available.
_POSTGRES = {
    "40P01": Contention.ROLLED_BACK,
    "40001": Contention.ROLLED_BACK,
    "55P03": Contention.TIMED_OUT,
}

#: The primary result codes SQLITE_BUSY and SQLITE_LOCKED.
_SQLITE = {5, 6}


def contention(exc: BaseException | None) -> Contention | None:
    """Classify a driver's own exception. `None`: not contention.

    Covers PyMySQL, mysqlclient, psycopg, psycopg2 and `sqlite3`. An exception
    from any other driver is `None`, which leaves it an ordinary `StoreError`.
    """
    if isinstance(exc, sqlite3.OperationalError):
        # `sqlite_errorcode` is Python 3.11's; before that there is the text.
        code = getattr(exc, "sqlite_errorcode", None)
        busy = "is locked" in str(exc) if code is None else (code & 0xFF) in _SQLITE
        return Contention.TIMED_OUT if busy else None
    # The MySQL number first. Newer PyMySQL sets `sqlstate` as well, and for a
    # lock wait timeout that is the catch-all HY000.
    number = exc.args[0] if exc is not None and exc.args else None
    if isinstance(number, int):
        return _MYSQL.get(number)
    # psycopg says `sqlstate`, psycopg2 `pgcode`.
    state = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
    return _POSTGRES.get(state) if isinstance(state, str) else None


def run_statement(
    run: Callable[[], T],
    what: str,
    *,
    driver_error: Callable[[Exception], BaseException | None] = lambda exc: exc,
    own_transaction: bool = True,
) -> T:
    """Run one statement, again if the database undid it for someone else.

    Args:
        run: executes the statement **in a transaction of its own**. One
            statement, not a whole claim: running a claim again after its
            ``INSERT`` committed would find that row and report the key lost.
        what: names the operation in the error.
        driver_error: gets the driver's exception out of a wrapper's.
        own_transaction: `False` inside a transaction the caller opened. A
            deadlock there undid the caller's earlier work as well, which
            nothing here can redo, so it is raised at once.

    Raises:
        StoreBusyError: still contended after `ATTEMPTS`, or not retryable.
    """
    attempt = 1
    while True:
        try:
            return run()
        except Exception as exc:
            kind = contention(driver_error(exc))
            if kind is None:
                raise
            if not own_transaction and kind is Contention.ROLLED_BACK:
                raise StoreBusyError(
                    f"{what}: {exc}. The database rolled back the surrounding "
                    "transaction, so everything written in it is gone; run it again"
                ) from exc
            if kind is Contention.TIMED_OUT or attempt >= ATTEMPTS:
                raise StoreBusyError(f"{what}: {exc}") from exc
        time.sleep(random.uniform(0, BACKOFF_SECONDS * 2 ** (attempt - 1)))
        attempt += 1
