"""Async engine.

`async def` effects are the common case in modern Python web stacks, and a
blocking claim in an event loop stalls every other request on that worker.

Two pieces:

  * `AsyncStore` — the async form of the store contract. Native async drivers
    (asyncpg, aiosqlite, motor) implement this directly.
  * `ThreadedStore` — wraps any sync `Store` and runs it on a worker thread, so
    every existing store works under the async engine today. Correctness is
    unchanged: the atomicity guarantee lives in the database, not in how we
    reach it.

The state machine is not merely identical to the sync engine's — it is the
same code. Both engines call `justonce.machine.settle`, so there is nothing
left to drift. Only the await points below are async-specific.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import math
import time
from collections.abc import Awaitable
from dataclasses import replace
from typing import Any, Callable, Protocol, TypeVar, cast, runtime_checkable

from ._outcome import Held, fenced_write, may_replace
from ._renewal import (
    AsyncRenewal,
    AsyncThreadRenewal,
    Schedule,
    TaskRenewal,
    ThreadRenewal,
    check_renew_for,
    claimed_in_time,
)
from ._unfinished import check_finished, is_async, name_of, refuse_effect
from .codecs import ResponseCodec
from .context import await_with_key
from .core import DEFAULT_RETENTION_SECONDS, DEFAULT_TTL_SECONDS
from .errors import InFlightTimeout, KeyReuseError, ResponseDecodeError
from .hooks import Hooks, emit
from .keys import fingerprint
from .machine import (
    OnInFlight,
    OnStoreUnavailable,
    Result,
    check_windows,
    settle,
    unguarded_run_allowed,
)
from .migration import LegacyLookup, Prior, as_prior
from .namespacing import belongs, check_namespace, scoped, unscoped
from .stores.base import Claim, Record, State, Store

T = TypeVar("T")


@runtime_checkable
class AsyncStore(Protocol):
    """Async form of `justonce.stores.base.Store`.

    Same contract, same guarantees — in particular `claim` must still be a
    single atomic operation. Making it async does not make check-then-act safe;
    it just gives the race more opportunities to interleave.
    """

    async def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim: ...
    async def complete(
        self, key: str, response: Any, *, retention_seconds: float | None = None
    ) -> None: ...
    async def fail(
        self, key: str, *, terminal: bool, retention_seconds: float | None = None
    ) -> None: ...
    async def mark_unknown(self, key: str) -> None: ...
    async def lookup(self, key: str) -> Record | None: ...
    async def sweep(self, *, before: float | None = None) -> int: ...
    async def unresolved(
        self, *, older_than: float | None = None, limit: int = 100
    ) -> list[Record]: ...


class ThreadedStore:
    """Adapt a sync `Store` to `AsyncStore` by running it off the event loop.

    Every bundled store works under the async engine through this, with no new
    dependency and no second implementation to keep in step. A native async
    driver will be faster under load; this is correct today.

    The wrapped store must be safe to call from multiple threads — the bundled
    ones are, and the conformance suite proves it with a 24-thread claim race.
    """

    def __init__(self, store: Store) -> None:
        self._store = store

    @property
    def inner(self) -> Store:
        return self._store

    async def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        return await asyncio.to_thread(self._store.claim, key, request_hash, ttl_seconds)

    async def complete(
        self, key: str, response: Any, *, retention_seconds: float | None = None
    ) -> None:
        await asyncio.to_thread(
            functools.partial(
                self._store.complete, key, response, retention_seconds=retention_seconds
            )
        )

    async def fail(
        self, key: str, *, terminal: bool, retention_seconds: float | None = None
    ) -> None:
        await asyncio.to_thread(
            functools.partial(
                self._store.fail, key, terminal=terminal, retention_seconds=retention_seconds
            )
        )

    async def mark_unknown(self, key: str) -> None:
        await asyncio.to_thread(self._store.mark_unknown, key)

    async def lookup(self, key: str) -> Record | None:
        return await asyncio.to_thread(self._store.lookup, key)

    async def sweep(self, *, before: float | None = None) -> int:
        return await asyncio.to_thread(functools.partial(self._store.sweep, before=before))

    async def unresolved(
        self, *, older_than: float | None = None, limit: int = 100
    ) -> list[Record]:
        return await asyncio.to_thread(
            functools.partial(self._store.unresolved, older_than=older_than, limit=limit)
        )


class AsyncIdempotent:
    """Runs async effects at most once per key.

    Mirrors `justonce.core.Idempotent`. Accepts an `AsyncStore`, or a sync
    `Store` which is wrapped in `ThreadedStore` automatically.

    `legacy` may be a coroutine function as well as a plain one; its result is
    awaited when it is awaitable. See `justonce.migration`.

    `renew_for_seconds` works as it does there. For a sync store the renewals
    run on a thread, so an effect that blocks the event loop cannot hold them
    up; for a native `AsyncStore`, which needs an ``async def renew``, they run
    on the loop.
    """

    def __init__(
        self,
        store: AsyncStore | Store,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        on_in_flight: OnInFlight = OnInFlight.RAISE,
        wait_timeout: float = 30.0,
        poll_interval: float = 0.05,
        retention_seconds: float = DEFAULT_RETENTION_SECONDS,
        on_store_unavailable: OnStoreUnavailable = OnStoreUnavailable.FAIL_CLOSED,
        hooks: Hooks | None = None,
        namespace: str | None = None,
        codec: ResponseCodec | None = None,
        store_response: bool = True,
        legacy: LegacyLookup | None = None,
        renew_for_seconds: float | None = None,
    ) -> None:
        check_windows(ttl_seconds, retention_seconds)
        check_namespace(namespace)
        check_renew_for(_unwrapped(store), renew_for_seconds, ttl_seconds)
        self.renew_for_seconds = renew_for_seconds
        self.legacy = legacy
        if _is_async_store(store):
            self.store: AsyncStore = cast("AsyncStore", store)
        else:
            self.store = ThreadedStore(cast("Store", store))
        self.ttl_seconds = ttl_seconds
        self.on_in_flight = on_in_flight
        self.wait_timeout = wait_timeout
        self.poll_interval = poll_interval
        self.retention_seconds = retention_seconds
        self.on_store_unavailable = on_store_unavailable
        self.hooks = hooks
        self.namespace = namespace
        self.codec = codec or ResponseCodec()
        self.store_response = store_response

    async def run(
        self,
        key: str,
        effect: Callable[[], Awaitable[T]],
        *,
        payload: Any = None,
        retry_on_failure: bool = True,
        ttl_seconds: float | None = None,
        retention_seconds: float | None = None,
    ) -> Result:
        """Run `effect` at most once for `key`. See `Idempotent.run`.

        An effect that turns out to be sync is recorded like any other: when its
        result is there, it has already happened. It blocks the event loop while
        it runs, so an ``async def`` is what this is for.

        Raises:
            TypeError: `effect` has a ``yield`` and nothing would iterate it.
                Nothing is recorded. Or its result still has to be awaited a
                second time, and the key is left ``UNKNOWN``.
        """
        refuse_effect(effect, "AsyncIdempotent.run", self.codec, self.store_response)
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        retention = (
            self.retention_seconds if retention_seconds is None else retention_seconds
        )
        check_windows(ttl, retention)

        request_hash = fingerprint(payload)
        stored = scoped(self.namespace, key)
        renewing = self.renew_for_seconds is not None and ttl < self.renew_for_seconds
        asked_at = time.monotonic()
        try:
            claim = await self.store.claim(stored, request_hash, ttl)
        except BaseException as exc:
            # Same predicate as the sync engine, deliberately: "the store is
            # unavailable" must not mean one thing here and another there.
            if not unguarded_run_allowed(exc, self.on_store_unavailable):
                raise
            emit(self.hooks, "ran_unguarded", key)
            return Result(
                value=check_finished(await await_with_key(stored, effect), recorded=False),
                executed=True,
                record=None,
                guarded=False,
            )

        if claim.lost:
            emit(self.hooks, "claim_conflict", key)
            return await self._resolve_loser(stored, key, request_hash, claim.record)
        claimed = claimed_in_time(claim, asked_at, ttl)
        held = Held(key, stored, request_hash, claimed, lease_ends=asked_at + ttl)

        if self.legacy is not None:
            prior = await self._ask_legacy(held)
            if prior is not None:
                return await self._record_prior(held, prior, retention)

        renewal = await self._renew(held, ttl, asked_at) if renewing else AsyncRenewal()
        started = time.monotonic()
        try:
            value = await await_with_key(stored, effect)
        except BaseException:
            await renewal.stop()
            # Includes asyncio.CancelledError: a cancelled effect may have
            # already applied, so the caller's retry_on_failure choice governs
            # here exactly as it does for any other failure. A lost lease keeps
            # the key from being released, as in the sync engine.
            held.reported = renewal.lost
            if not (renewal.lost and retry_on_failure):
                await self._record_outcome(
                    held, None if retry_on_failure else State.FAILED, retention=retention
                )
            emit(self.hooks, "effect_finished", key, time.monotonic() - started, False)
            raise

        try:
            await renewal.stop()
            held.reported = renewal.lost
            check_finished(value)
            await self._record_outcome(
                held,
                State.SUCCEEDED,
                self.codec.encode(value) if self.store_response else None,
                retention,
            )
        except BaseException:
            # The effect DID happen and we could not record it. Leave the key
            # unresolved — releasing it would let a retry apply the effect twice.
            if await self._record_outcome(held, State.UNKNOWN):
                emit(self.hooks, "unknown_recorded", key)
            raise

        emit(self.hooks, "effect_finished", key, time.monotonic() - started, True)
        return Result(
            value=value,
            executed=True,
            record=self._strip(await self.store.lookup(stored)),
        )

    async def sweep(self, *, now: float | None = None) -> int:
        """See `Idempotent.sweep`. `now=None` defers to the store's clock."""
        return await self.store.sweep(before=now)

    async def unresolved(self, *, limit: int = 100) -> list[Record]:
        """See `Idempotent.unresolved` — scoped, stripped, and paged forward."""
        if self.namespace is None:
            return await self.store.unresolved(limit=limit)

        found: list[Record] = []
        page = max(limit * 4, 100)
        seen = 0
        while len(found) < limit:
            batch = (await self.store.unresolved(limit=seen + page))[seen:]
            if not batch:
                break
            seen += len(batch)
            found.extend(
                self._rekey(r) for r in batch if belongs(self.namespace, r.key)
            )
        return found[:limit]

    # -- internals ----------------------------------------------------------

    async def _record_outcome(
        self,
        held: Held,
        state: State | None,
        response: Any = None,
        retention: float | None = None,
    ) -> bool:
        """See `Idempotent._record_outcome`."""
        write = self._fenced_write()
        if write is None:
            return await self._record_by_key(held, state, response, retention)

        try:
            if held.record is not None and await write(
                held.record, state, response, retention_seconds=retention
            ):
                return True
            current = await self.store.lookup(held.stored)
            if held.unanswered and held.is_mine(current) and current.state is State.SUCCEEDED:
                return False
            self._report_lost(held)
            return may_replace(current, state, held) and bool(
                await write(current, state, response, retention_seconds=retention)
            )
        except BaseException:
            held.unanswered = True
            raise

    def _fenced_write(self) -> Any:
        write = fenced_write(_unwrapped(self.store))
        if write is None or not isinstance(self.store, ThreadedStore):
            return write
        return functools.partial(asyncio.to_thread, write)

    async def _record_by_key(
        self, held: Held, state: State | None, response: Any, retention: float | None
    ) -> bool:
        """See `Idempotent._record_by_key`."""
        if state is State.SUCCEEDED:
            await self.store.complete(held.stored, response, retention_seconds=retention)
        elif state is State.UNKNOWN:
            await self.store.mark_unknown(held.stored)
        elif state is None and held.lease_over():
            self._report_lost(held)
            return False
        else:
            await self.store.fail(
                held.stored, terminal=state is not None, retention_seconds=retention
            )
        return True

    def _report_lost(self, held: Held) -> None:
        if not held.reported:
            held.reported = True
            emit(self.hooks, "lease_lost", held.key)

    async def _renew(self, held: Held, ttl: float, asked_at: float) -> AsyncRenewal:
        """See `Idempotent._renew`."""
        schedule = Schedule(ttl, cast("float", self.renew_for_seconds), asked_at)
        store = _unwrapped(self.store)
        renew = store.renew
        renewal: AsyncRenewal
        if store is self.store:
            renewal = TaskRenewal(renew, held.record, schedule, self.hooks, held.key)
        else:
            try:
                renewal = AsyncThreadRenewal(
                    ThreadRenewal(renew, held.record, schedule, self.hooks, held.key)
                )
            except BaseException:
                await self._record_outcome(held, None)
                raise
        held.lease_ends = math.inf
        return renewal

    async def _ask_legacy(self, held: Held) -> Prior | None:
        """See `Idempotent._ask_legacy`. Awaits the answer when it is awaitable."""
        legacy = cast("LegacyLookup", self.legacy)
        try:
            answer = legacy(held.key)
            if inspect.isawaitable(answer):
                answer = await answer
            return as_prior(answer)
        except BaseException:
            await self._record_outcome(held, None)
            raise

    async def _record_prior(self, held: Held, prior: Prior, retention: float) -> Result:
        """See `Idempotent._record_prior`."""
        body = prior.response if prior.has_response else None
        try:
            await self._record_outcome(
                held,
                State.SUCCEEDED,
                self.codec.encode(body) if self.store_response and prior.has_response else None,
                retention,
            )
        except BaseException:
            with contextlib.suppress(Exception):
                await self._record_outcome(held, None)
            raise
        emit(self.hooks, "legacy_duplicate_suppressed", held.key)
        return Result(
            value=body,
            executed=False,
            record=self._strip(await self.store.lookup(held.stored)),
            response_available=prior.has_response,
        )

    def _decoded(self, key: str, record: Record | None) -> Record | None:
        """See `Idempotent._decoded` — the loser's view goes through the codec."""
        if record is None or record.response is None or not self.store_response:
            return record
        try:
            return replace(record, response=self.codec.decode(record.response))
        except Exception as exc:
            raise ResponseDecodeError(key) from exc

    def _strip(self, record: Record | None) -> Record | None:
        """See `Idempotent._strip` — records go back in the caller's keyspace."""
        return record if record is None else self._rekey(record)

    def _rekey(self, record: Record) -> Record:
        """The same record, with the namespace prefix taken back off its key."""
        if self.namespace is None:
            return record
        return replace(record, key=unscoped(self.namespace, record.key))

    async def _resolve_loser(
        self, stored: str, key: str, request_hash: str, record: Record | None
    ) -> Result:
        try:
            settled = settle(
                key, self._decoded(key, record), request_hash, self.on_in_flight,
                self.store_response,
            )
        except KeyReuseError:
            emit(self.hooks, "key_reuse", key)
            raise
        if settled is not None:
            emit(self.hooks, "duplicate_suppressed", key, settled.record)
            return replace(settled, record=self._strip(settled.record))
        return await self._wait_for(stored, key, request_hash)

    async def _wait_for(self, stored: str, key: str, request_hash: str) -> Result:
        deadline = time.monotonic() + self.wait_timeout
        while time.monotonic() < deadline:
            # asyncio.sleep, never time.sleep: blocking here would stall every
            # other request sharing this event loop. This is the only line in
            # the whole decision path that differs from the sync engine.
            await asyncio.sleep(self.poll_interval)
            try:
                settled = settle(
                    key, self._decoded(key, await self.store.lookup(stored)),
                    request_hash, OnInFlight.WAIT, self.store_response,
                )
            except KeyReuseError:
                emit(self.hooks, "key_reuse", key)
                raise
            if settled is not None:
                emit(self.hooks, "duplicate_suppressed", key, settled.record)
                return replace(settled, record=self._strip(settled.record))
        raise InFlightTimeout(key, self.wait_timeout)


def _unwrapped(store: Any) -> Any:
    """The sync store behind a `ThreadedStore`; any other store as it is."""
    return store.inner if isinstance(store, ThreadedStore) else store


def _is_async_store(store: Any) -> bool:
    """True when `store.claim` is a coroutine function."""
    return asyncio.iscoroutinefunction(getattr(store, "claim", None))


_default: AsyncIdempotent | None = None


def configure_async(store: AsyncStore | Store, **kwargs: Any) -> AsyncIdempotent:
    """Set the engine used by `@async_idempotent` when none is passed."""
    global _default
    _default = AsyncIdempotent(store, **kwargs)
    return _default


def get_default_async() -> AsyncIdempotent:
    if _default is None:
        raise RuntimeError(
            "justonce async is not configured; call justonce.configure_async(store) "
            "at startup, or pass engine= to @async_idempotent"
        )
    return _default


def async_idempotent(
    *,
    key: Callable[..., str],
    payload: Callable[..., Any] | None = None,
    engine: AsyncIdempotent | None = None,
    retry_on_failure: bool = True,
    return_result: bool = False,
    ttl_seconds: float | None = None,
    retention_seconds: float | None = None,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """`@idempotent` for `async def` effects.

        @async_idempotent(key=lambda order: operation_key("charge", order.id))
        async def charge_customer(order):
            return await payments.charge(order.customer, order.total)
    """

    def decorate(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        if not (is_async(func) or asyncio.iscoroutinefunction(func)):
            raise TypeError(
                "@async_idempotent expects an async def function; "
                f"{name_of(func)} is synchronous — use @idempotent instead"
            )

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            eng = engine or get_default_async()
            from .decorators import _default_payload

            derived = key(*args, **kwargs)
            body = payload(*args, **kwargs) if payload else _default_payload(args, kwargs)
            result = await eng.run(
                derived,
                functools.partial(func, *args, **kwargs),
                payload=body,
                retry_on_failure=retry_on_failure,
                ttl_seconds=ttl_seconds,
                retention_seconds=retention_seconds,
            )
            return result if return_result else result.value

        wrapper.__justonce_key__ = key  # type: ignore[attr-defined]
        return wrapper

    return decorate
