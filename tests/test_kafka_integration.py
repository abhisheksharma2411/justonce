"""Kafka integration: what a consumer sees again, and what it must not lose.

Two layers. The first needs no broker: records in the shape each client gives
them, and a consumer that only remembers what it was told to commit and where it
was sent back to. The second drives the real clients against a real broker,
because "a committed offset covers everything before it" and "a consumer that was
moved back gets the message again" are Kafka's promises, not ours to imitate.
Set JUSTONCE_TEST_KAFKA_BOOTSTRAP to run it.
"""

from __future__ import annotations

import asyncio
import functools
import os
import time
import uuid
from collections import namedtuple
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from justonce.asyncio import AsyncIdempotent
from justonce.codecs import ResponseCodec
from justonce.core import Idempotent
from justonce.errors import KeyReuseError, OperationInFlightError
from justonce.integrations.kafka import (
    Failed,
    idempotent_consumer,
    kafka_message_key,
    process,
    process_async,
    skip,
    skip_async,
)
from justonce.keys import fingerprint, operation_key
from justonce.stores import MemoryStore

Record = namedtuple("Record", "topic partition offset timestamp key value")


class ConfluentMessage:
    """confluent-kafka's shape: methods, and a (type, milliseconds) timestamp."""

    def __init__(self, record: Record, error: Any = None) -> None:
        self._record, self._error = record, error

    def __getattr__(self, name: str) -> Any:
        if name not in Record._fields:
            raise AttributeError(name)
        value = getattr(self._record, name)
        return lambda: (1, value) if name == "timestamp" else value

    def error(self) -> Any:
        return self._error


def record(offset: int, *, partition: int = 0, value: bytes = b"", ts: int = 1_000) -> Record:
    return Record("orders", partition, offset, ts, None, value or b"m%d" % offset)


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


# --- the key -----------------------------------------------------------------


def test_a_redelivered_record_runs_the_body_once(engine: Idempotent) -> None:
    runs: list[bytes] = []

    @idempotent_consumer(group="billing", engine=engine)
    def charge(message: Record) -> str:
        runs.append(message.value)
        return f"ch_{len(runs)}"

    assert [charge(record(5)), charge(record(5))] == ["ch_1", "ch_1"]
    assert runs == [b"m5"]


def test_two_groups_each_run_their_own_effect_for_one_record(engine: Idempotent) -> None:
    """Without the group in the key, the receipt would never be sent."""
    runs: list[str] = []
    charge = idempotent_consumer(group="billing", engine=engine)(lambda m: runs.append("charge"))
    receipt = idempotent_consumer(group="mail", engine=engine)(lambda m: runs.append("receipt"))

    charge(record(5))
    receipt(record(5))

    assert runs == ["charge", "receipt"]


def test_a_topic_created_again_does_not_hide_its_new_records(engine: Idempotent) -> None:
    """Offsets start at 0 again, so only the timestamp tells the two records apart."""
    runs: list[int] = []

    @idempotent_consumer(group="billing", engine=engine)
    def charge(message: Record) -> None:
        runs.append(message.timestamp)

    charge(record(0, value=b"same bytes", ts=1_000))
    charge(record(0, value=b"same bytes", ts=2_000))

    assert runs == [1_000, 2_000]


def test_an_event_the_producer_sent_twice_needs_a_business_key(engine: Idempotent) -> None:
    """Documented weakness of the group key: two records are two offsets, and both run."""
    by_place: list[int] = []
    by_order: list[int] = []
    placed = idempotent_consumer(group="billing", engine=engine)(
        lambda m: by_place.append(m.offset)
    )
    ordered = idempotent_consumer(
        key=lambda m: operation_key("charge", m.value.decode()), engine=engine
    )(lambda m: by_order.append(m.offset))

    for sent in (record(5, value=b"order-1"), record(9, value=b"order-1")):
        placed(sent)
        ordered(sent)

    assert by_place == [5, 9]
    assert by_order == [5]


def test_every_client_gives_one_record_the_same_key() -> None:
    """A fleet moving from one client to another must not run everything again."""
    plain = kafka_message_key(record(5), group="billing")

    assert plain == "kafka:v1:billing:orders:0:5:1000"
    assert kafka_message_key(ConfluentMessage(record(5)), group="billing") == plain


@pytest.mark.parametrize("options", [{}, {"group": "g", "key": lambda m: "k"}])
def test_the_key_must_be_chosen(options: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match="exactly one of key="):
        idempotent_consumer(**options)


def test_an_empty_group_is_refused(engine: Idempotent) -> None:
    """An unset environment variable must not put every group on one key."""
    with pytest.raises(ValueError, match="consumer group"):
        idempotent_consumer(group="", engine=engine)(lambda m: None)(record(5))


def test_one_key_for_two_different_messages_is_an_error(engine: Idempotent) -> None:
    charge = idempotent_consumer(key=lambda m: "charge:1", engine=engine)(lambda m: None)
    charge(record(5, value=b"10 EUR"))

    with pytest.raises(KeyReuseError):
        charge(record(6, value=b"99 EUR"))


def test_payload_can_ignore_what_changes_when_an_event_is_sent_again(engine: Idempotent) -> None:
    runs: list[int] = []
    charge = idempotent_consumer(
        key=lambda m: "charge:1", payload=lambda m: m.value.split(b"@")[0], engine=engine
    )(lambda m: runs.append(m.offset))

    charge(record(5, value=b"10 EUR@09:00"))
    charge(record(6, value=b"10 EUR@09:01"))

    assert runs == [5]


def test_an_async_handler_needs_the_async_engine(engine: Idempotent) -> None:
    async def charge(message: Any) -> None: ...

    with pytest.raises(TypeError, match="use AsyncIdempotent"):
        idempotent_consumer(group="billing", engine=engine)(charge)


# --- the batch, without a broker ---------------------------------------------


class FakeConsumer:
    """Remembers commits and moves, in confluent-kafka's calling convention."""

    def __init__(self, assigned: Callable[[], list[Any]] = list) -> None:
        self.committed: dict[int, int] = {}
        self.moved_to: dict[int, int] = {}
        self.assignment = assigned
        self.seek_error: Exception | None = None

    def commit(self, *, message: Any, asynchronous: bool) -> None:
        assert asynchronous is False  # an unconfirmed commit proves nothing
        self.committed[message.partition()] = message.offset() + 1

    def seek(self, place: Any) -> None:
        if self.seek_error:
            raise self.seek_error
        self.moved_to[place.partition] = place.offset


def batch(*places: tuple[int, int]) -> list[ConfluentMessage]:
    return [ConfluentMessage(record(offset, partition=part)) for part, offset in places]


def failing_at(*offsets: int, seen: list[tuple[int, int]]) -> Callable[[Any], None]:
    def handler(message: Any) -> None:
        seen.append((message.partition(), message.offset()))
        if message.offset() in offsets:
            raise RuntimeError("provider down")

    return handler


@pytest.fixture()
def confluent() -> Any:
    return pytest.importorskip("confluent_kafka", reason="pip install confluent-kafka")


def test_a_failure_in_the_middle_is_never_committed_past(confluent: Any) -> None:
    """The bug this loop exists for: 6 succeeds, its commit says 7, and 5 is gone."""
    consumer, seen = FakeConsumer(), []
    messages = batch((0, 4), (0, 5), (0, 6))

    failed = process(consumer, messages, failing_at(5, seen=seen))

    assert seen == [(0, 4), (0, 5)]
    assert consumer.committed == {0: 5}
    assert consumer.moved_to == {0: 5}
    assert [f.message for f in failed] == [messages[1]]
    assert str(failed[0].error) == "provider down"


def test_a_failure_holds_only_its_own_partition(confluent: Any) -> None:
    consumer, seen = FakeConsumer(), []

    process(consumer, batch((0, 5), (1, 8), (0, 6), (1, 9)), failing_at(5, seen=seen))

    assert seen == [(0, 5), (1, 8), (1, 9)]
    assert consumer.committed == {1: 10}
    assert consumer.moved_to == {0: 5}


def test_an_interrupted_batch_starts_again_at_the_message_it_was_on(confluent: Any) -> None:
    """A loop that catches KeyboardInterrupt to finish up must not lose the rest."""
    consumer = FakeConsumer()

    def handler(message: Any) -> None:
        if message.offset() == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        process(consumer, batch((0, 4), (0, 5), (1, 8)), handler)

    assert consumer.moved_to == {0: 5, 1: 8}
    assert consumer.committed == {}  # 4 is recorded, so its redelivery is a replay


def test_a_client_event_is_reported_and_holds_nothing(confluent: Any) -> None:
    consumer = FakeConsumer()
    event = ConfluentMessage(record(0, partition=7), error="partition EOF")

    failed = process(consumer, [None, event, *batch((0, 5))], lambda m: None)

    assert failed == [Failed(event, "partition EOF")]
    assert consumer.committed == {0: 6}
    assert consumer.moved_to == {}


def test_a_partition_that_was_taken_away_cannot_be_moved_back(confluent: Any) -> None:
    """Its new owner starts from the committed offset, so there is nothing to do."""
    consumer = FakeConsumer(assigned=lambda: [confluent.TopicPartition("orders", 1)])
    consumer.seek_error = RuntimeError("Erroneous state")

    failed = process(consumer, batch((0, 5)), failing_at(5, seen=[]))

    assert len(failed) == 1


def test_a_consumer_that_cannot_go_back_stops_instead_of_losing_a_message(confluent: Any) -> None:
    consumer = FakeConsumer(assigned=lambda: [confluent.TopicPartition("orders", 0)])
    consumer.seek_error = RuntimeError("Erroneous state")

    with pytest.raises(RuntimeError, match="Erroneous state"):
        process(consumer, batch((0, 5), (1, 8)), failing_at(5, seen=[]))

    assert consumer.committed == {}


def test_a_commit_refused_for_one_partition_is_not_ignored(confluent: Any) -> None:
    """confluent-kafka returns this error inside the result instead of raising it."""
    consumer = FakeConsumer()
    refused = confluent.KafkaError(confluent.KafkaError.UNKNOWN_MEMBER_ID)
    place = namedtuple("place", "error")(refused)
    consumer.commit = lambda **_: [place]  # type: ignore[method-assign,assignment]

    with pytest.raises(confluent.KafkaException):
        process(consumer, batch((0, 5)), lambda m: None)


class FakeAsyncConsumer(FakeConsumer):
    """aiokafka's shape: `commit` is a coroutine function, and `seek` is not."""

    async def commit(self, offsets: Any) -> None:  # type: ignore[override]
        self.committed.update({place.partition: offset for place, offset in offsets.items()})


def test_auto_commit_is_refused_where_it_can_be_seen() -> None:
    kafka_python, aiokafka = FakeConsumer(), FakeAsyncConsumer()
    kafka_python.config = {"enable_auto_commit": True}  # type: ignore[attr-defined]
    aiokafka._enable_auto_commit = True  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="enable_auto_commit=False"):
        process(kafka_python, [record(5)], lambda m: None)
    with pytest.raises(ValueError, match="enable_auto_commit=False"):
        asyncio.run(process_async(aiokafka, [record(5)], nothing))


# --- sync and async, mixed up -------------------------------------------------
#
# Calling an async function runs none of it. It returns a coroutine and raises
# nothing, so a loop that does not look commits a message nobody handled.


def no_coroutine_left(test: Any) -> Any:
    """Fail `test` if a coroutine was left that nobody awaited or closed.

    Python reports it while it frees the coroutine, where an exception cannot be
    raised, so pytest turns it into a warning of its own and that needs a filter
    too. Only this one: something another test left open must not fail a test here.
    """
    for category in ("RuntimeWarning", "pytest.PytestUnraisableExceptionWarning"):
        test = pytest.mark.filterwarnings(f"error:(?s).*was never awaited:{category}")(test)
    return test


async def nothing(message: Any) -> None: ...


class AsyncCall:
    def __init__(self, seen: list[int]) -> None:
        self.seen = seen

    async def __call__(self, message: Any) -> None:
        self.seen.append(message.offset())


def yields(message: Any) -> Any:
    yield message


async def yields_async(message: Any) -> Any:
    yield message


@no_coroutine_left
@pytest.mark.parametrize(
    "handler",
    [
        nothing,
        functools.partial(nothing),
        AsyncCall([]),
        functools.partial(AsyncCall([])),
        yields,
        yields_async,
    ],
    ids=["async def", "partial", "__call__", "partial __call__", "generator", "async generator"],
)
def test_process_refuses_an_async_handler_before_anything_runs(handler: Any) -> None:
    consumer = FakeConsumer()

    with pytest.raises(TypeError, match="process_async"):
        process(consumer, batch((0, 5)), handler)
    with pytest.raises(TypeError, match="process_async"):
        process(consumer, [], handler)  # at the first poll, not at the first message

    assert (consumer.committed, consumer.moved_to) == ({}, {})


@no_coroutine_left
@pytest.mark.parametrize("returned", [nothing, yields, yields_async], ids=lambda f: f.__name__)
def test_a_handler_that_only_returns_a_coroutine_did_not_handle_the_message(
    confluent: Any, returned: Any
) -> None:
    """What the check at the start cannot see: a plain function that hands one back."""
    consumer = FakeConsumer()

    def handler(message: Any) -> Any:
        return returned(message) if message.offset() == 5 else None

    with pytest.raises(TypeError, match="may have done a part of its work"):
        process(consumer, batch((0, 4), (0, 5), (0, 6), (1, 8)), handler)

    assert consumer.committed == {}
    assert consumer.moved_to == {0: 5, 1: 8}


@pytest.mark.parametrize(
    "handler", [lambda m: None, lambda m: nothing(m)], ids=["sync", "returns a coroutine"]
)
def test_process_async_refuses_a_handler_that_is_not_async(handler: Any) -> None:
    """A sync one would have its effect and then fail, again and again."""
    ran: list[int] = []

    def counted(message: Any) -> Any:
        ran.append(1)
        return handler(message)

    with pytest.raises(TypeError, match="async def"):
        asyncio.run(process_async(FakeAsyncConsumer(), [record(5)], counted))

    assert ran == []


@no_coroutine_left
def test_an_async_consumer_needs_process_async(engine: Idempotent) -> None:
    """Its commit would return a coroutine, and the offset would never move."""
    ran: list[int] = []

    with pytest.raises(TypeError, match="process_async"):
        process(FakeAsyncConsumer(), [record(5)], lambda m: ran.append(1))
    with pytest.raises(TypeError, match="skip_async"):
        skip(FakeAsyncConsumer(), record(5))

    assert ran == []


def test_a_sync_consumer_needs_process() -> None:
    ran: list[int] = []

    async def handler(message: Any) -> None:
        ran.append(1)

    with pytest.raises(TypeError, match="use process"):
        asyncio.run(process_async(FakeConsumer(), [record(5)], handler))
    with pytest.raises(TypeError, match="use skip"):
        asyncio.run(skip_async(FakeConsumer(), record(5)))

    assert ran == []


def test_the_asyncio_consumer_of_confluent_kafka_is_refused() -> None:
    """Its messages and its seek are not aiokafka's, so nothing here would fit."""
    kind = type("AIOConsumer", (FakeAsyncConsumer,), {"__module__": "confluent_kafka.aio"})

    with pytest.raises(TypeError, match="not supported"):
        asyncio.run(process_async(kind(), [], nothing))


@pytest.mark.parametrize("store_response", [True, False])
@pytest.mark.parametrize("shape", ["async __call__", "partial"])
async def test_an_async_callable_is_guarded_by_the_async_engine(
    shape: str, store_response: bool
) -> None:
    """Taken for a sync one, its key would be marked done without the effect."""
    seen: list[int] = []
    target: Any = AsyncCall(seen)
    if shape == "partial":

        async def two(seen: list[int], message: Any) -> None:
            seen.append(message.offset())

        target = functools.partial(two, seen)
    engine = AsyncIdempotent(MemoryStore(), store_response=store_response)
    charge = idempotent_consumer(group="billing", engine=engine)(target)

    await charge(ConfluentMessage(record(5)))
    await charge(ConfluentMessage(record(5)))

    assert seen == [5]


@no_coroutine_left
@pytest.mark.parametrize("store_response", [True, False])
def test_a_handler_that_forgot_an_await_holds_its_message_and_is_not_repeated(
    confluent: Any, store_response: bool
) -> None:
    """It may have charged before it returned the coroutine, so the key is UNKNOWN."""
    engine = Idempotent(MemoryStore(), store_response=store_response)
    consumer, charges = FakeConsumer(), []

    @idempotent_consumer(key=lambda m: "k", engine=engine)
    def charge(message: Any) -> Any:
        charges.append(1)
        return nothing(message)

    first = process(consumer, batch((0, 5)), charge)
    again = process(consumer, batch((0, 5)), charge)

    assert "may have done a part of its work" in str(first[0].error)
    assert isinstance(again[0].error, OperationInFlightError)
    assert charges == [1]
    assert (consumer.committed, consumer.moved_to) == ({}, {0: 5})


@no_coroutine_left
def test_process_async_looks_at_what_the_handler_returned_too() -> None:
    consumer = FakeAsyncConsumer()

    async def handler(message: Any) -> Any:
        return nothing(message)

    with pytest.raises(TypeError, match="may have done a part of its work"):
        asyncio.run(process_async(consumer, [record(5)], handler))

    assert consumer.committed == {}


def test_a_task_is_not_called_done_and_not_cancelled(confluent: Any) -> None:
    async def scenario() -> None:
        consumer, done, tasks = FakeConsumer(), [], []

        async def charge() -> None:
            done.append(1)

        def handler(message: Any) -> Any:
            tasks.append(asyncio.ensure_future(charge()))
            return tasks[0]

        with pytest.raises(TypeError, match="returned a Task"):
            process(consumer, batch((0, 5)), handler)
        await tasks[0]

        assert (done, consumer.committed) == ([1], {})

    asyncio.run(scenario())


def test_a_generator_that_the_codec_used_up_is_finished(confluent: Any) -> None:
    """The body ran, inside the claim. Only one that never started is missing."""

    class ListCodec(ResponseCodec):
        def encode(self, value: Any) -> Any:
            return list(value)

    def offsets(message: Any) -> Any:
        yield message.offset()

    consumer = FakeConsumer()
    engine = Idempotent(MemoryStore(), codec=ListCodec())
    handler = idempotent_consumer(key=lambda m: "k", engine=engine)(offsets)

    assert process(consumer, batch((0, 5)), handler) == []
    assert consumer.committed == {0: 6}


# --- a real broker -----------------------------------------------------------

BOOTSTRAP = os.environ.get("JUSTONCE_TEST_KAFKA_BOOTSTRAP")
needs_broker = pytest.mark.skipif(not BOOTSTRAP, reason="set JUSTONCE_TEST_KAFKA_BOOTSTRAP")


class Confluent:
    name = "confluent_kafka"

    def __init__(self, topic: str, group: str) -> None:
        from confluent_kafka import Consumer

        self.raw = Consumer(
            {
                "bootstrap.servers": BOOTSTRAP,
                "group.id": group,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
                "session.timeout.ms": 6000,
            }
        )
        self.raw.subscribe([topic])
        self.topic = topic

    def poll(self) -> Any:
        return self.raw.consume(10, timeout=0.5)

    def process(self, messages: Any, handler: Any) -> list[Failed]:
        return process(self.raw, messages, handler)

    def skip(self, message: Any) -> None:
        skip(self.raw, message)

    def committed(self, partition: int = 0) -> int | None:
        from confluent_kafka import TopicPartition

        offset = self.raw.committed([TopicPartition(self.topic, partition)], timeout=10)[0].offset
        return offset if offset >= 0 else None

    def close(self) -> None:
        self.raw.close()


class KafkaPython:
    name = "kafka"

    def __init__(self, topic: str, group: str) -> None:
        from kafka import KafkaConsumer

        self.raw = KafkaConsumer(
            topic,
            bootstrap_servers=BOOTSTRAP,
            group_id=group,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
        )
        self.topic = topic

    def poll(self) -> Any:
        return self.raw.poll(timeout_ms=500)

    process = Confluent.process
    skip = Confluent.skip

    def committed(self, partition: int = 0) -> int | None:
        from kafka import TopicPartition

        return self.raw.committed(TopicPartition(self.topic, partition))

    def close(self) -> None:
        self.raw.close()


@pytest.fixture(params=[Confluent, KafkaPython], ids=lambda c: c.name)
def client(request: pytest.FixtureRequest) -> Any:
    pytest.importorskip(request.param.name)
    return request.param


@pytest.fixture()
def topic() -> Iterator[Callable[..., str]]:
    """Creates a topic with one record for each value, in partition 0."""
    pytest.importorskip("confluent_kafka")
    from confluent_kafka import KafkaError, KafkaException, Producer
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    names: list[str] = []

    def create(*values: str, name: str | None = None) -> str:
        name = name or f"justonce-{uuid.uuid4().hex[:12]}"
        deadline = time.monotonic() + 30
        while True:
            try:
                admin.create_topics([NewTopic(name, 1, 1)])[name].result(20)
                break
            except KafkaException as exc:  # a deleted topic goes away a little later
                gone = exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS
                if gone or time.monotonic() > deadline:
                    raise
                time.sleep(0.2)
        names.append(name)
        producer = Producer({"bootstrap.servers": BOOTSTRAP})
        for value in values:
            producer.produce(name, value.encode(), partition=0)
        assert producer.flush(20) == 0
        return name

    yield create
    if names:
        for future in admin.delete_topics(sorted(set(names))).values():
            future.result(20)


def until(condition: Callable[[], bool], step: Callable[[], Any], seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the broker did not deliver in time"
        step()


def text(message: Any) -> str:
    value = message.value
    return (value() if callable(value) else value).decode()


@needs_broker
def test_a_failed_message_comes_again_and_nothing_after_it_is_lost(
    client: Any, topic: Any, engine: Idempotent
) -> None:
    consumer = client(topic("a", "b", "c", "d"), "billing")
    seen: list[str] = []
    down = True

    @idempotent_consumer(group="billing", engine=engine)
    def charge(message: Any) -> None:
        seen.append(text(message))
        if text(message) == "b" and down:
            raise RuntimeError("provider down")

    try:
        failed: list[Failed] = []
        until(
            lambda: bool(failed),
            lambda: failed.extend(consumer.process(consumer.poll(), charge)),
        )
        assert text(failed[0].message) == "b"
        assert consumer.committed() == 1

        down = False
        until(lambda: "d" in seen, lambda: consumer.process(consumer.poll(), charge))
        assert seen == ["a", "b", "b", "c", "d"]
        assert consumer.committed() == 4
    finally:
        consumer.close()


@needs_broker
def test_a_consumer_that_died_before_its_commit_does_not_repeat_the_effect(
    client: Any, topic: Any, engine: Idempotent
) -> None:
    name, runs = topic("a", "b"), []
    charge = idempotent_consumer(group="billing", engine=engine)(lambda m: runs.append(text(m)))

    first = client(name, "billing")
    until(
        lambda: len(runs) == 2,
        lambda: [charge(m) for m in flat(first.poll())],  # handled, never committed
    )
    first.close()

    second = client(name, "billing")
    try:
        until(
            lambda: second.committed() == 2,
            lambda: second.process(second.poll(), charge),
        )
    finally:
        second.close()
    assert runs == ["a", "b"]


def flat(messages: Any) -> list[Any]:
    if isinstance(messages, dict):
        return [m for part in messages.values() for m in part]
    return list(messages)


@needs_broker
@pytest.mark.parametrize("state", ["in progress", "unknown"])
def test_an_effect_that_is_not_settled_holds_the_offset(
    client: Any, topic: Any, engine: Idempotent, state: str
) -> None:
    """After a rebalance the old owner may still be running the message we now have.

    Committing past it would lose the effect if that owner then failed.
    """
    consumer = client(topic("a", "b"), "billing")
    runs: list[str] = []

    @idempotent_consumer(key=lambda m: operation_key("charge", text(m)), engine=engine)
    def charge(message: Any) -> None:
        runs.append(text(message))

    other = fingerprint([None, b"a"])
    engine.store.claim("charge:v1:a", other, 60)
    if state == "unknown":
        engine.store.mark_unknown("charge:v1:a")

    try:
        failed: list[Failed] = []
        until(
            lambda: bool(failed),
            lambda: failed.extend(consumer.process(consumer.poll(), charge)),
        )
        assert isinstance(failed[0].error, OperationInFlightError)
        assert runs == []
        assert consumer.committed() is None

        engine.store.complete("charge:v1:a", None)  # the owner finished, or it was resolved
        until(lambda: "b" in runs, lambda: consumer.process(consumer.poll(), charge))
        assert runs == ["b"]
        assert consumer.committed() == 2
    finally:
        consumer.close()


@needs_broker
def test_a_message_that_can_never_succeed_can_be_skipped(
    client: Any, topic: Any, engine: Idempotent
) -> None:
    name = topic("bad", "good")
    consumer = client(name, "billing")
    seen: list[str] = []

    def handler(message: Any) -> None:
        seen.append(text(message))
        if text(message) == "bad":
            raise ValueError("no such account")

    try:

        def step() -> None:
            for failure in consumer.process(consumer.poll(), handler):
                consumer.skip(failure.message)
                # Now, not with the next message: there may not be one for days.
                assert consumer.committed() == 1

        until(lambda: "good" in seen, step)
        assert seen == ["bad", "good"]
        assert consumer.committed() == 2
    finally:
        consumer.close()


@needs_broker
def test_a_recreated_topic_is_read_as_new(topic: Any, engine: Idempotent) -> None:
    """Same name, same offsets, same bytes. Only the broker's timestamp differs."""
    from confluent_kafka.admin import AdminClient

    runs: list[str] = []
    charge = idempotent_consumer(group="billing", engine=engine)(lambda m: runs.append(text(m)))

    def read(name: str, expected: int) -> None:
        consumer = Confluent(name, f"billing-{uuid.uuid4().hex[:6]}")
        try:
            until(lambda: len(runs) >= expected, lambda: consumer.process(consumer.poll(), charge))
        finally:
            consumer.close()

    name = topic("a")
    read(name, 1)
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    admin.delete_topics([name])[name].result(20)
    topic("a", name=name)
    read(name, 2)

    assert runs == ["a", "a"]


@needs_broker
async def test_the_async_loop_goes_back_to_a_failed_message_and_can_skip_one(topic: Any) -> None:
    aiokafka = pytest.importorskip("aiokafka")
    name = topic("a", "b", "c", "bad", "d")
    consumer = aiokafka.AIOKafkaConsumer(
        name,
        bootstrap_servers=BOOTSTRAP,
        group_id="billing",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )
    seen: list[str] = []
    failures: list[Failed] = []

    @idempotent_consumer(group="billing", engine=AsyncIdempotent(MemoryStore()))
    async def charge(message: Any) -> None:
        seen.append(text(message))
        if text(message) == "bad" or (text(message) == "b" and not failures):
            raise RuntimeError("provider down")

    await consumer.start()
    try:
        place = aiokafka.TopicPartition(name, 0)
        async with asyncio.timeout(30) if hasattr(asyncio, "timeout") else _no_limit():
            while not failures:
                got = await consumer.getmany(timeout_ms=500)
                failures += await process_async(consumer, got, charge)
            assert await consumer.committed(place) == 1
            while "d" not in seen:
                got = await consumer.getmany(timeout_ms=500)
                for failure in await process_async(consumer, got, charge):
                    assert await consumer.committed(place) == 3
                    await skip_async(consumer, failure.message)
                    assert await consumer.committed(place) == 4
        assert seen == ["a", "b", "b", "c", "bad", "d"]
        assert await consumer.committed(place) == 5
    finally:
        await consumer.stop()


class _no_limit:
    """asyncio.timeout is 3.11 and later."""

    async def __aenter__(self) -> None: ...
    async def __aexit__(self, *_: Any) -> None: ...
