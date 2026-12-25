"""Keeping a claim's lease alive while its effect is still running.

Off unless an engine is given `renew_for_seconds`. While the effect runs, the
lease is renewed every third of `ttl_seconds`, so a caller arriving late finds
a live claim however long the effect takes. If the process dies the renewals
stop with it, and the key is free again within one `ttl_seconds`.

`Schedule` decides when to renew and when to give up. The two classes below it
carry that out, on a thread or on an event loop.
"""

from __future__ import annotations

import asyncio
import contextvars
import math
import threading
import time
from collections.abc import Awaitable
from typing import Any, Callable, Protocol

from .errors import UnsupportedByStore
from .hooks import Hooks, emit
from .stores.base import Claim, Record

#: The longest pause before a renewal that failed is tried again.
_RETRY_SECONDS = 5.0


def check_renew_for(store: Any, renew_for_seconds: float | None, ttl_seconds: float) -> None:
    """Refuse, when the engine is built, a renewal that could not work.

    There has to be a bound. A process whose effect hangs is alive, so without
    one it would hold the key until somebody noticed.
    """
    if renew_for_seconds is None:
        return
    if not math.isfinite(renew_for_seconds) or renew_for_seconds <= ttl_seconds:
        raise ValueError(
            f"renew_for_seconds must be finite and longer than ttl_seconds ({ttl_seconds!r}), "
            f"got {renew_for_seconds!r}; it is the longest the lease may be kept alive"
        )
    if not callable(getattr(store, "renew", None)):
        raise UnsupportedByStore(store, "lease renewal (renew)")
    check_renewable(store)


def check_renewable(store: Any) -> None:
    """Let the store refuse a mode it cannot renew in. See `RenewableStore`."""
    check = getattr(store, "check_renewable", None)
    if callable(check):
        check()


def claimed_in_time(claim: Claim, asked_at: float, ttl_seconds: float) -> Record | None:
    """The record of the claim just won, or None if it may be somebody else's.

    Call it as soon as the claim is answered. Some stores read the record back
    after winning it. Once the lease could have run out in between, that can be
    the next holder's record, and renewing it would extend their lease.
    """
    if time.monotonic() - asked_at >= ttl_seconds:
        return None
    return claim.record


class Schedule:
    """When to renew, for how long, and when to stop. No clock and no I/O.

    Times are the caller's monotonic clock. The store measures the lease on its
    own, so `valid_until` counts from *before* each request was sent: it can
    only be too early, never later than the store's idea of it.
    """

    def __init__(self, ttl: float, renew_for: float, claimed_at: float) -> None:
        self._ttl = ttl
        self._end = claimed_at + renew_for
        self.valid_until = claimed_at + ttl
        self._next = claimed_at + ttl / 3
        self._over = False

    def delay(self, now: float) -> float:
        return min(max(self._next - now, 0.0), threading.TIMEOUT_MAX)

    def request(self, now: float) -> float | None:
        """How long a lease to ask for, or None when the lease is over."""
        remaining = self._end - now
        if self._over or remaining <= 0:
            return None
        return min(self._ttl, remaining)

    def renewed(self, asked_at: float, seconds: float) -> None:
        self.valid_until = asked_at + seconds
        if seconds < self._ttl:
            # That was the last one `renew_for_seconds` allows.
            self._next = self.valid_until
        else:
            self._next = asked_at + self._ttl / 3

    def failed(self, now: float) -> None:
        """The store did not answer. Try again for as long as the lease lasts."""
        if now >= self.valid_until:
            self._over = True
        self._next = min(now + min(self._ttl / 10, _RETRY_SECONDS), self.valid_until)


class Renewal:
    """No renewal. What the engine holds when the feature is off."""

    #: True once this attempt no longer holds the lease: somebody else took the
    #: key over, or it ran out. The effect was still running at that point.
    lost = False

    def stop(self) -> None:
        """Stop renewing, and wait until no renewal can still be on its way.

        A renewal the store is slow to answer holds this up. The outcome write
        that comes next would wait for the same store.
        """


class AsyncRenewal:
    """`Renewal` for the async engine."""

    lost = False

    async def stop(self) -> None:
        """See `Renewal.stop`."""


class ThreadRenewal(Renewal):
    """Renews from a daemon thread, so an effect that blocks cannot starve it.

    Daemon, because an effect still running when the interpreter exits must not
    keep it alive.
    """

    def __init__(
        self,
        renew: Callable[[Record, float], bool],
        claimed: Record | None,
        schedule: Schedule,
        hooks: Hooks | None,
        key: str,
    ) -> None:
        self._renew = renew
        self._claimed = claimed
        self._schedule = schedule
        self._hooks = hooks
        self._key = key
        self._stopped = threading.Event()
        # In a copy of the caller's context, so that a tracing hook finds the
        # caller's span.
        self._thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(self._loop,),
            name="justonce-renewal",
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            # Interrupted while waiting for it to start, it is running and has
            # nobody to stop it.
            self._stopped.set()
            raise

    def signal(self) -> None:
        self._stopped.set()

    def join(self) -> None:
        self._thread.join()

    def stop(self) -> None:
        self.signal()
        self.join()

    def _loop(self) -> None:
        schedule = self._schedule
        if self._claimed is None:
            # Won, and gone or run out before it could be read back.
            return self._lose()
        while not self._stopped.wait(schedule.delay(time.monotonic())):
            asked_at = time.monotonic()
            seconds = schedule.request(asked_at)
            if seconds is None:
                return self._lose()
            try:
                held = self._renew(self._claimed, seconds)
            except Exception:
                schedule.failed(time.monotonic())
                continue
            if not held:
                return self._lose()
            schedule.renewed(asked_at, seconds)
        # Stopped while the last renewal was failing, or was never answered.
        if time.monotonic() >= schedule.valid_until:
            self._lose()

    def _lose(self) -> None:
        self.lost = True
        emit(self._hooks, "lease_lost", self._key)


class AsyncThreadRenewal(AsyncRenewal):
    """A `ThreadRenewal` under the async engine, for a store with a sync driver.

    Not a task that uses `asyncio.to_thread`: effects that run there too can
    fill the default executor, and the renewals would queue behind the very
    effects they are for.
    """

    def __init__(self, renewal: ThreadRenewal) -> None:
        self._renewal = renewal

    @property
    def lost(self) -> bool:  # type: ignore[override]
        return self._renewal.lost

    async def stop(self) -> None:
        # Signalled first and here, so that a cancellation while waiting for
        # the join still leaves a thread that is on its way out.
        self._renewal.signal()
        await asyncio.to_thread(self._renewal.join)


class _Renew(Protocol):
    def __call__(self, claimed: Record, ttl_seconds: float, /) -> Awaitable[bool]: ...


class TaskRenewal(AsyncRenewal):
    """Renews from a task on the running loop, for a store with an async driver.

    An effect that blocks the loop also blocks its own renewals.
    """

    def __init__(
        self,
        renew: _Renew,
        claimed: Record | None,
        schedule: Schedule,
        hooks: Hooks | None,
        key: str,
    ) -> None:
        self._renew = renew
        self._claimed = claimed
        self._schedule = schedule
        self._hooks = hooks
        self._key = key
        self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self) -> None:
        # A renewal cut off half way may still reach the store. It is
        # conditional on the claim, so it can only extend this lease or do
        # nothing.
        self._task.cancel()
        await asyncio.wait({self._task})
        # The loop may have been cut off before it could tell, or before it ran
        # at all.
        if not self.lost and (
            self._claimed is None or time.monotonic() >= self._schedule.valid_until
        ):
            self._lose()

    async def _loop(self) -> None:
        schedule = self._schedule
        if self._claimed is None:
            return self._lose()
        while True:
            await asyncio.sleep(schedule.delay(time.monotonic()))
            asked_at = time.monotonic()
            seconds = schedule.request(asked_at)
            if seconds is None:
                return self._lose()
            try:
                held = await self._renew(self._claimed, seconds)
            except Exception:
                schedule.failed(time.monotonic())
                continue
            if not held:
                return self._lose()
            schedule.renewed(asked_at, seconds)

    def _lose(self) -> None:
        self.lost = True
        emit(self._hooks, "lease_lost", self._key)
