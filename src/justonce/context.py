"""The key of the effect running right now.

An effect sometimes has to hand its key to someone else. The main case is a
provider with its own idempotency: if the retry of a charge reaches Stripe with
the same ``Idempotency-Key`` as the first attempt, Stripe deduplicates it too,
which covers the one duplicate a local ledger cannot stop — the one already
sent before our side timed out.

With ``engine.run(key, ...)`` the caller has the key. With ``@idempotent`` it is
built by a lambda the body never sees, so the engines publish it here for the
duration of the effect.
"""

from __future__ import annotations

import contextvars
import inspect
from collections.abc import Awaitable
from typing import Callable, TypeVar, cast

__all__ = ["current_key"]

T = TypeVar("T")

_current: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "justonce_current_key", default=None
)


def current_key() -> str | None:
    """The key of the effect running now, or `None` outside one.

    It is the key **as the store holds it**, namespace included. That is the
    identity to hand a provider: two tenants whose own numbering produced the
    same ``charge:v1:1001`` are two charges, and on a shared Stripe account they
    must not share an idempotency key either.

    Set for the whole of the effect, including when the store is down and the
    engine runs it unguarded under `OnStoreUnavailable.FAIL_OPEN` — then the
    provider's dedup is the only one left. Nested effects see their own key and
    the outer one is restored afterwards.
    """
    return _current.get()


def call_with_key(key: str, effect: Callable[[], T]) -> T:
    token = _current.set(key)
    try:
        return effect()
    finally:
        _current.reset(token)


async def await_with_key(key: str, effect: Callable[[], Awaitable[T]]) -> T:
    token = _current.set(key)
    try:
        value = effect()
        # A sync effect has already happened. Awaiting its result would raise, the
        # engine would release the key as for a failure, and the retry would
        # apply the effect again.
        return await value if inspect.isawaitable(value) else cast(T, value)
    finally:
        _current.reset(token)
