"""Dramatiq integration — the redelivery this library exists for.

Driven through Dramatiq's own `StubBroker` and a real `Worker`, so a message
goes through the same middleware chain (`CurrentMessage`, `Retries`) it would
in production. A redelivery is arranged the way a broker produces one: the
same `Message`, with the same ``message_id``, enqueued a second time.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

dramatiq = pytest.importorskip("dramatiq", reason="pip install justonce[dramatiq]")

from dramatiq import Worker  # noqa: E402
from dramatiq.brokers.stub import StubBroker  # noqa: E402
from dramatiq.middleware import CurrentMessage  # noqa: E402

import justonce  # noqa: E402
from justonce.core import Idempotent  # noqa: E402
from justonce.errors import KeyReuseError  # noqa: E402
from justonce.integrations.dramatiq import (  # noqa: E402
    idempotent_actor,
    message_delivery_key,
    register_check,
)
from justonce.keys import operation_key  # noqa: E402
from justonce.stores import MemoryStore  # noqa: E402


@pytest.fixture()
def broker() -> Iterator[StubBroker]:
    stub = StubBroker()
    stub.add_middleware(CurrentMessage())
    stub.emit_after("process_boot")
    worker = Worker(stub, worker_timeout=50)
    worker.start()
    try:
        yield stub
    finally:
        worker.stop()
        stub.close()


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


def drain(broker: StubBroker) -> None:
    broker.join("default", fail_fast=True)


def test_a_redelivered_message_runs_the_body_once(
    broker: StubBroker, engine: Idempotent
) -> None:
    """The whole point: the broker delivers one message twice, the effect happens once.

    No `key=`, so this is keyed on the message id — the redelivery a worker
    crash before ack produces.
    """
    runs: list[str] = []

    @dramatiq.actor(broker=broker)
    @idempotent_actor(engine=engine)
    def charge(order_id: str) -> None:
        runs.append(order_id)

    message = charge.send("order-1")
    drain(broker)
    broker.enqueue(message)  # same message_id: a redelivery, not a new send
    drain(broker)

    assert runs == ["order-1"]


def test_the_delivery_key_does_not_dedupe_two_sends_of_one_intent(
    broker: StubBroker, engine: Idempotent
) -> None:
    """Documented weakness of the default: two sends are two messages, two ids, two runs."""
    runs: list[str] = []

    @dramatiq.actor(broker=broker)
    @idempotent_actor(engine=engine)
    def charge(order_id: str) -> None:
        runs.append(order_id)

    charge.send("order-1")
    charge.send("order-1")
    drain(broker)

    assert runs == ["order-1", "order-1"]


def test_an_intent_key_dedupes_two_sends_of_one_order(
    broker: StubBroker, engine: Idempotent
) -> None:
    """With `key=` built from the order, it no longer matters who sent it how often."""
    runs: list[str] = []

    @dramatiq.actor(broker=broker)
    @idempotent_actor(key=lambda order_id: operation_key("charge", order_id), engine=engine)
    def charge(order_id: str) -> None:
        runs.append(order_id)

    charge.send("order-1")
    charge.send("order-1")
    charge.send("order-2")
    drain(broker)

    assert sorted(runs) == ["order-1", "order-2"]


def test_a_retry_after_a_failure_runs_the_body_again(
    broker: StubBroker, engine: Idempotent
) -> None:
    """`Retries` re-enqueues with the same message_id, so the claim must be released.

    If a raising body burned the key, the retry would find a terminal record
    and return without running: the actor would look retried and never be.
    """
    attempts: list[int] = []

    @dramatiq.actor(broker=broker, max_retries=3, min_backoff=1, max_backoff=10)
    @idempotent_actor(engine=engine)
    def flaky(order_id: str) -> None:
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise ConnectionError("provider timed out")

    message = flaky.send("order-1")
    drain(broker)
    assert attempts == [0, 1], "the retry must run the body"

    broker.enqueue(message)  # a late redelivery after the success
    drain(broker)
    assert attempts == [0, 1], "a delivery after success must not run it again"


def test_a_replay_returns_the_recorded_value(engine: Idempotent) -> None:
    """The second delivery sees the first run's return value, not None."""
    runs: list[str] = []

    @idempotent_actor(key=lambda order_id: operation_key("charge", order_id), engine=engine)
    def charge(order_id: str) -> str:
        runs.append(order_id)
        return f"receipt-{order_id}"

    assert charge("order-1") == "receipt-order-1"
    assert charge("order-1") == "receipt-order-1"
    assert runs == ["order-1"]


def test_the_same_key_with_a_changed_payload_is_refused(engine: Idempotent) -> None:
    """A key built from the order alone, reused with a different amount, is a bug to surface."""

    @idempotent_actor(key=lambda order_id, amount: operation_key("charge", order_id), engine=engine)
    def charge(order_id: str, amount: int) -> int:
        return amount

    charge("order-1", 100)
    with pytest.raises(KeyReuseError):
        charge("order-1", 250)


def test_decorating_above_the_actor_fails_at_import_time(broker: StubBroker) -> None:
    """The silent trap, made loud: above @dramatiq.actor the wrapper would see an Actor."""
    with pytest.raises(TypeError, match=r"above @dramatiq\.actor"):

        @idempotent_actor
        @dramatiq.actor(broker=broker)
        def charge(order_id: str) -> None:  # pragma: no cover - never registered
            pass


def test_an_async_actor_is_refused_rather_than_never_run() -> None:
    """A sync engine would record an unawaited coroutine as the result."""
    with pytest.raises(TypeError, match="async"):

        @idempotent_actor
        async def charge(order_id: str) -> None:  # pragma: no cover - never called
            pass


def test_the_delivery_key_outside_an_actor_says_what_is_missing() -> None:
    with pytest.raises(RuntimeError, match="CurrentMessage"):
        message_delivery_key()


def test_the_delivery_key_names_the_actor_and_the_message(
    broker: StubBroker, engine: Idempotent
) -> None:
    seen: list[str] = []

    @dramatiq.actor(broker=broker, actor_name="charge_card")
    def charge() -> None:
        seen.append(message_delivery_key())

    message = charge.send()
    drain(broker)

    assert seen == [f"dramatiq:v1:charge_card:{message.message_id}"]


def test_the_engine_comes_from_configure_by_default() -> None:
    runs: list[str] = []
    previous = justonce.decorators._default
    try:
        justonce.configure(MemoryStore())

        @idempotent_actor(key=lambda order_id: operation_key("charge", order_id))
        def charge(order_id: str) -> None:
            runs.append(order_id)

        charge("order-1")
        charge("order-1")
    finally:
        justonce.decorators._default = previous

    assert runs == ["order-1"]


def test_register_check_names_actors_that_were_never_wrapped(
    broker: StubBroker, engine: Idempotent
) -> None:
    @dramatiq.actor(broker=broker)
    @idempotent_actor(engine=engine)
    def guarded(order_id: str) -> None:  # pragma: no cover - not sent
        pass

    @dramatiq.actor(broker=broker)
    def refund(order_id: str) -> None:  # pragma: no cover - not sent
        pass

    @dramatiq.actor(broker=broker)
    def payout(order_id: str) -> None:  # pragma: no cover - not sent
        pass

    assert register_check(broker) == ["payout", "refund"]
