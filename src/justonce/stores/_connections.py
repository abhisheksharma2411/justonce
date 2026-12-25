"""Idle connections, kept for the next operation.

`PostgresStore` and `MySQLStore` run every operation on a connection nobody
else is using, in autocommit. This keeps a few of them open in between, so that
the next operation, on whatever thread, does not have to connect again.

It is not a pool. There is no maximum to run into and nothing to wait for: when
no idle connection is there, an operation opens its own, as it would without
this module. Only the number kept *afterwards* is limited.

Two rules carry the rest:

**A connection is checked before it is used, never after.** Before anything was
sent, a dead one can be swapped for a new one and nobody can tell. Once a
statement was sent and the connection dropped, nobody can tell whether the
server ran it, so nothing here sends it again. The error reaches the caller.

**A connection that saw an error is closed.** Whatever state it was left in,
an open transaction or half an answer, ends there.
"""

from __future__ import annotations

import contextlib
import os
import select
import time
import weakref
from collections import deque
from collections.abc import Iterator
from typing import Any, Protocol, TypeVar

from ..errors import StoreBusyError

#: How many idle connections a store keeps, for all of its threads together.
DEFAULT_MAX_IDLE = 1

#: Not used again after this long without use. Firewalls and load balancers
#: forget a quiet connection, commonly after a few minutes, and tell nobody:
#: the next statement then waits for an answer that never comes.
MAX_IDLE_SECONDS = 60.0

#: Not used again at this age, so that connections follow a DNS change without
#: waiting for an error. Both are checked when the store is used, not on a timer.
MAX_AGE_SECONDS = 600.0

#: A connection used more recently than this is not asked whether it is there.
#: Its socket is still looked at, which notices a server that hung up.
PING_AFTER_SECONDS = 1.0

#: How long a server may take to say it is there. After that the operation
#: opens a new connection, which is what it would have done anyway.
PING_TIMEOUT_SECONDS = 2.0


def readable(fd: int, timeout: float) -> bool:
    """Whether `fd` has something to read, or was closed, within `timeout`."""
    if hasattr(select, "poll"):
        # Not `select()`, which cannot take a descriptor above 1023.
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        return bool(poll.poll(timeout * 1000))
    return bool(select.select([fd], [], [], timeout)[0])  # pragma: no cover - Windows


class Driver(Protocol):
    """What this module needs to know about a database driver."""

    def connect(self) -> Any:
        """A new connection, in autocommit. Raises `StoreError`."""

    def hung_up(self, connection: Any) -> bool:
        """Whether the server has closed it, or said something unasked."""

    def ping(self, connection: Any, timeout: float) -> bool:
        """Whether the server answers within `timeout`."""

    def clean(self, connection: Any) -> bool:
        """Whether it is open, in no transaction, and fit for the next operation."""


class _Kept:
    """A connection and what decides whether it may be used again."""

    __slots__ = ("connection", "opened", "pid", "returned", "returned_wall")

    def __init__(self, connection: Any) -> None:
        self.connection = connection
        self.pid = os.getpid()
        self.opened = self.returned = time.monotonic()
        self.returned_wall = time.time()

    def expired(self) -> bool:
        now = time.monotonic()
        # Both clocks: the monotonic one may stand still while a laptop sleeps
        # or a function is frozen, and the wall clock can be set back.
        idle = max(now - self.returned, time.time() - self.returned_wall)
        return idle > MAX_IDLE_SECONDS or now - self.opened > MAX_AGE_SECONDS

    def close(self) -> None:
        # After a fork both processes have the same socket. A child that closed
        # it properly would send "goodbye" in the middle of the parent's work.
        if self.pid == os.getpid():
            with contextlib.suppress(Exception):
                self.connection.close()


def _close_all(idle: deque[_Kept]) -> None:
    while True:
        try:
            idle.pop().close()
        except IndexError:
            return


class Connections:
    """The idle connections of one store.

    No lock: a `deque` appends and pops atomically, and a lock held by another
    thread while the process forks would stay held in the child for good.
    """

    def __init__(self, driver: Driver, max_idle: int) -> None:
        if max_idle < 0:
            raise ValueError(f"max_idle_connections cannot be negative: {max_idle}")
        self._driver = driver
        self._max_idle = max_idle
        self._idle: deque[_Kept] = deque()
        self._closed = False
        # Runs when the store is collected and when the interpreter exits.
        weakref.finalize(self, _close_all, self._idle)

    def __reduce__(self) -> tuple[Any, ...]:
        # A store can be pickled, and copied; its connections cannot.
        return type(self), (self._driver, self._max_idle)

    @contextlib.contextmanager
    def use(self) -> Iterator[Any]:
        """A connection for one operation."""
        kept = self._take()
        try:
            yield kept.connection
        except BaseException as exc:
            # Also reached in a forked child, for an operation another thread of
            # the parent was in the middle of. `_Kept.close` leaves that alone.
            self._give_up(kept, exc)
            raise
        self._give_back(kept)

    def close(self) -> None:
        """Close the idle ones, and keep none from now on."""
        self._closed = True
        _close_all(self._idle)

    def _take(self) -> _Kept:
        while True:
            try:
                kept = self._idle.pop()
            except IndexError:
                return _Kept(self._driver.connect())
            if kept.pid != os.getpid():
                continue  # the parent's
            if kept.expired():
                kept.close()
            elif self._answers(kept):
                return kept
            else:
                # Whatever happened to this one, a restart or a failover,
                # happened to the others.
                kept.close()
                _close_all(self._idle)

    def _answers(self, kept: _Kept) -> bool:
        try:
            if self._driver.hung_up(kept.connection):
                return False
            if time.monotonic() - kept.returned <= PING_AFTER_SECONDS:
                return True
            return self._driver.ping(kept.connection, PING_TIMEOUT_SECONDS)
        except Exception:
            return False
        except BaseException:
            kept.close()
            raise

    def _give_back(self, kept: _Kept) -> None:
        if not self._driver.clean(kept.connection):
            kept.close()
            return
        kept.returned, kept.returned_wall = time.monotonic(), time.time()
        self._idle.append(kept)
        # Used from the right, so the ones on the left are the ones not needed.
        while len(self._idle) > self._max_idle or self._closed or self._oldest_expired():
            try:
                self._idle.popleft().close()
            except IndexError:
                return

    def _oldest_expired(self) -> bool:
        try:
            return self._idle[0].expired()
        except IndexError:
            return False

    def _give_up(self, kept: _Kept, exc: BaseException) -> None:
        kept.close()
        if not isinstance(exc, StoreBusyError):
            # Not only broken connections: after a failover the old server can
            # answer every one of them with "read-only".
            _close_all(self._idle)


S = TypeVar("S", bound="KeepsConnections")


class KeepsConnections:
    """`close()` and ``with``, for a store that keeps idle connections."""

    _connections: Connections

    def close(self) -> None:
        """Close the idle connections, and keep none from now on.

        Optional: they are closed when the store is garbage collected and when
        the interpreter exits. The store goes on working, on a connection per
        operation, so an effect that is still running can record its outcome.
        """
        self._connections.close()

    def __enter__(self: S) -> S:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
