"""Dramatiq integration (#14).

    import dramatiq
    from dramatiq.middleware import CurrentMessage
    from justonce.integrations.dramatiq import idempotent_actor
    from justonce.keys import operation_key

    broker.add_middleware(CurrentMessage())   # only needed for the default key
    justonce.configure(PostgresStore(dsn))

    @dramatiq.actor(max_retries=5)
    @idempotent_actor(key=lambda order_id: operation_key("charge", order_id))
    def charge(order_id):
        provider.charge(order_id)

Dramatiq acknowledges a message only after the actor returns, so a worker that
dies mid-body leaves the message unacked and the broker hands it to another
worker, which runs the body again. The `Retries` middleware re-enqueues a
failed message with its original ``message_id``, and a consumer restart or a
lost connection redelivers whatever was in flight. All of that is correct
at-least-once behaviour, and none of it is safe for a body that moves money.

**Decorator order matters, and a wrong order fails at import.** The wrapper
goes *under* ``@dramatiq.actor`` so that Dramatiq registers the wrapped
function. Above it, the wrapper would receive an `Actor` instead of a function;
that is refused with a `TypeError` rather than left to run undeduplicated, so
the mistake cannot reach production silently. `register_check(broker)` covers
the other way to get it wrong — an actor that was never decorated at all.

**The module is named `dramatiq` and imports Dramatiq.** Python 3 resolves
``import dramatiq`` absolutely, so this is the real package, not itself.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

from ..core import Idempotent
from ..keys import operation_key

try:  # pragma: no cover - import guard
    from dramatiq import Actor
    from dramatiq.middleware import CurrentMessage
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "the Dramatiq integration requires dramatiq. Install with: "
        "pip install justonce[dramatiq]"
    ) from exc

__all__ = ["idempotent_actor", "message_delivery_key", "register_check"]

#: Set on every wrapper this module produces, so `register_check` can tell a
#: wrapped actor from a bare one without guessing from names.
_MARKER = "justonce_idempotent"


def message_delivery_key() -> str:
    """Key one *message*, from Dramatiq's own ``message_id``.

    The default when no `key=` is given, and the weaker of the two guarantees.
    It deduplicates every redelivery of one message — the worker that died
    before acking, the consumer that reconnected, the `Retries` middleware's
    re-enqueue — because Dramatiq keeps the ``message_id`` across all of them.

    It does **not** deduplicate two sends of the same intent: ``charge.send(
    order)`` called twice is two messages with two ids, and both run. If what
    you need is "this order is charged once however many times anything sends
    it", pass `key=` and build it from the order, not from the message.

    Needs the `CurrentMessage` middleware, which Dramatiq does not install by
    default. Without it there is no way to see the message from inside the
    actor body.

    Raises:
        RuntimeError: called outside an actor, or on a broker without the
            `CurrentMessage` middleware. Both look the same from here — there
            is no message — and both are the same fix from the caller's side.
    """
    message = CurrentMessage.get_current_message()
    if message is None:
        raise RuntimeError(
            "message_delivery_key() needs the message being processed, and there "
            "is none. Either this is not running inside a Dramatiq actor, or the "
            "broker lacks the CurrentMessage middleware: add it with "
            "broker.add_middleware(CurrentMessage()), or pass key= instead."
        )
    return operation_key("dramatiq", message.actor_name, message.message_id)


def idempotent_actor(
    func: Callable[..., Any] | None = None,
    *,
    key: Callable[..., str] | None = None,
    payload: Callable[..., Any] | None = None,
    engine: Idempotent | None = None,
    ttl_seconds: float | None = None,
    retention_seconds: float | None = None,
) -> Any:
    """Run this actor's body at most once per key.

    A later delivery with the same key does not run the body. It returns the
    recorded return value, so the `Results` middleware, if you use it, stores
    what the first run produced rather than `None`.

    Args:
        key: builds the key from the actor's own arguments. Omit it to key on
            the message — see `message_delivery_key` for what that does and
            does not promise.
        payload: fingerprinted to catch the same key used for a changed intent.
            Defaults to the actor's arguments, which is almost always right.
        engine: an `Idempotent`. Defaults to the one `justonce.configure` set.
        ttl_seconds: claim lease for this actor. Must exceed the actor's
            ``time_limit`` (Dramatiq's default is ten minutes): a lease that
            expires while the body is still running is a lease another worker
            can take. An engine with ``renew_for_seconds`` renews it instead.
        retention_seconds: how long the result stays replayable.

    **There is deliberately no "burn the key on failure" option.** Dramatiq
    owns the retry decision — ``max_retries``, ``retry_when``, the backoff, the
    dead-letter queue — and a key burned here would silently disable all of it:
    the retry `Retries` re-enqueues carries the same ``message_id``, would find
    a terminal record, and would return without running. So a raising body
    always releases the claim, and an actor that must stop retrying stops it
    with Dramatiq's own options, where the policy is visible.

    Raises:
        TypeError: at decoration time, when handed a Dramatiq `Actor` (the
            decorator is above ``@dramatiq.actor`` instead of below it) or an
            ``async def`` function, which this synchronous engine would "run"
            by recording an unawaited coroutine.
    """

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        if isinstance(target, Actor):
            raise TypeError(
                f"@idempotent_actor was applied to the Dramatiq actor "
                f"{target.actor_name!r}, so it is above @dramatiq.actor. Put it "
                "underneath: Dramatiq registers whatever function it is given, "
                "and from above, the function it registered is the bare one."
            )
        if inspect.iscoroutinefunction(target):
            raise TypeError(
                f"@idempotent_actor does not support async actors yet; "
                f"{target.__name__} is an async def. Wrapping it would record the "
                "unawaited coroutine as the effect's result, and the body would "
                "never run at all."
            )

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            active = engine if engine is not None else _default_engine()
            effect_key = key(*args, **kwargs) if key is not None else message_delivery_key()
            fingerprint = payload(*args, **kwargs) if payload is not None else [args, kwargs]

            # retry_on_failure=True: the claim is released when the body
            # raises, so the re-enqueue from `Retries`, which carries the very
            # message_id a delivery-keyed call is holding, can claim it again.
            result = active.run(
                effect_key,
                lambda: target(*args, **kwargs),
                payload=fingerprint,
                retry_on_failure=True,
                ttl_seconds=ttl_seconds,
                retention_seconds=retention_seconds,
            )
            return result.value

        setattr(wrapper, _MARKER, True)
        return wrapper

    if func is not None:
        return decorate(func)
    return decorate


def _default_engine() -> Idempotent:
    from ..decorators import get_default

    return get_default()


def register_check(broker: Any) -> list[str]:
    """Names of this broker's actors whose body is *not* wrapped.

    An actor nobody decorated runs exactly as it did before, and nothing says
    so. Call this at startup, after every actor module is imported, and log or
    raise on what comes back.

    Returns actor names in sorted order.
    """
    return sorted(
        name
        for name, actor in broker.actors.items()
        if not getattr(actor.fn, _MARKER, False)
    )
