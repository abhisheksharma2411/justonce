"""Kafka consumers.

    import justonce
    from justonce.integrations.kafka import idempotent_consumer, process
    from justonce.keys import operation_key

    justonce.configure(PostgresStore(dsn))

    @idempotent_consumer(key=lambda m: operation_key("charge", order_id(m)))
    def charge(message):
        provider.charge(order_id(message))

    # enable.auto.commit must be False
    while running:
        failed = process(consumer, consumer.consume(100, timeout=1.0), charge)
        if failed:
            log.error("will be delivered again: %s", failed)
            time.sleep(5)

A consumer sees a message again whenever it handled it and did not get to commit
its offset: a crash, a deploy, a rebalance that moved the partition while a slow
handler was running, an offset reset. That is ordinary at-least-once behaviour,
and it is not safe for a handler that moves money.

**Kafka has no acknowledgement for one message.** A commit is a position in the
partition, and it covers everything before it. So the usual loop loses messages:
the handler fails on offset 5, the error is logged, offset 6 succeeds, its commit
says 7, and 5 is never seen again. `process` is the loop that does not do that:
it commits a partition only up to its first message that is not done, and moves
the consumer back to that message so that it is delivered again.

**Works with** ``confluent-kafka``, ``kafka-python`` and, through
`process_async`, ``aiokafka``. This module imports none of them until it has one
of their consumers in hand.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Callable, Union, cast

from ..asyncio import AsyncIdempotent, get_default_async
from ..core import Idempotent
from ..keys import operation_key

__all__ = [
    "Failed",
    "idempotent_consumer",
    "kafka_message_key",
    "process",
    "process_async",
    "skip",
    "skip_async",
]

#: What the clients' poll calls return: messages, or messages by partition.
Messages = Union[Iterable[Any], Mapping[Any, Iterable[Any]]]


def _calls(func: Any, *kinds: Callable[[Any], bool]) -> bool:
    """Whether calling `func` calls a function of one of these kinds."""
    while isinstance(func, functools.partial):
        func = func.func
    # An object's own __call__ is what runs, and inspect does not look there.
    return any(kind(func) or kind(type(func).__call__) for kind in kinds)


def _refuse_unrun(returned: Any) -> None:
    """Raise if a sync handler gave back something that still has to be run.

    Calling an async function, or one with a ``yield`` in it, runs none of its
    body and raises nothing. Taken for a result, that is an effect recorded as
    done, or an offset committed, for a message that nobody handled.
    """
    if not (
        inspect.isawaitable(returned)
        or inspect.isgenerator(returned)
        or inspect.isasyncgen(returned)
    ):
        return
    if inspect.iscoroutine(returned):
        returned.close()  # it never will be awaited, and Python would warn about that
    raise TypeError(
        f"the handler returned a {type(returned).__name__}, so its body never ran and "
        "the message is not done. Make the handler an async def and use process_async, "
        "or return only after the work is finished."
    )


def _field(message: Any, name: str) -> Any:
    # confluent-kafka has methods where kafka-python and aiokafka have attributes.
    value = getattr(message, name)
    return value() if callable(value) else value


def _timestamp(message: Any) -> int:
    value = _field(message, "timestamp")
    # confluent-kafka returns (type, milliseconds).
    return cast(int, value[1] if isinstance(value, tuple) else value)


def kafka_message_key(message: Any, *, group: str) -> str:
    """Key one *record* for one consumer group: its place in the log.

    The default when no `key=` is given, and the weaker of the two guarantees.
    It deduplicates every redelivery of one record, because topic, partition and
    offset never change.

    It does **not** deduplicate two records for the same intent. A producer that
    sends an order twice, after a restart or from an outbox that was replayed,
    writes two records with two offsets, and both run. If what you need is "this
    order is charged once however many times it is published", pass `key=` and
    build it from the order.

    `group` is part of the key because every group gets every record. Without it,
    the group that sends the receipt would find the record already handled by the
    group that charges the card, and no receipt would ever be sent.

    The record's timestamp is part of it because offsets start at 0 again when a
    topic is deleted and created again. Without it, the new topic's first records
    would be taken for the old topic's and skipped. The timestamp is stored with
    the record, so a redelivery has the same one. Records of a producer that sets
    the timestamp itself, to a constant, are not told apart this way.
    """
    if not group:
        raise ValueError("group must be the consumer group's id")
    return operation_key(
        "kafka",
        group,
        _field(message, "topic"),
        _field(message, "partition"),
        _field(message, "offset"),
        _timestamp(message),
    )


def _content(message: Any) -> list[Any]:
    return [_field(message, "key"), _field(message, "value")]


def idempotent_consumer(
    func: Callable[..., Any] | None = None,
    *,
    group: str | None = None,
    key: Callable[[Any], str] | None = None,
    payload: Callable[[Any], Any] | None = None,
    engine: Idempotent | AsyncIdempotent | None = None,
    ttl_seconds: float | None = None,
    retention_seconds: float | None = None,
) -> Any:
    """Run this message handler's body at most once per key.

    The handler takes one message. A later delivery with the same key does not
    run the body; it returns the recorded return value. Works on ``def`` and
    ``async def`` handlers; an async one is guarded by the async engine.

    Give exactly one of `key` and `group`.

    Args:
        key: builds the key from the message. Prefer it whenever the message
            carries a business id, because only that deduplicates an event the
            producer sent twice. Two groups with different effects need
            different keys: name the effect in it, as in
            ``operation_key("charge", order_id)``.
        group: the consumer group's id, to key on the record's place in the log.
            See `kafka_message_key` for what that does and does not promise.
        payload: fingerprinted to catch the same key used for a changed intent.
            Defaults to the message's key and value. With `key=`, a producer that
            resends an event with a new timestamp inside the value changes the
            fingerprint, which raises `KeyReuseError` and holds the partition;
            return only the fields that make up the intent, for example
            ``lambda m: order(m)["amount"]``.
        engine: an `Idempotent` for a sync handler, an `AsyncIdempotent` for an
            async one. Defaults to the one `justonce.configure` or
            `justonce.configure_async` set.
        ttl_seconds: claim lease. Must exceed the longest the body can run. After
            a crash the partition's next owner waits for it to run out, so with
            the engine's default the partition can stand still for fifteen
            minutes. A short lease on an engine with ``renew_for_seconds``
            avoids both.
        retention_seconds: how long the result stays replayable. It must outlive
            the oldest record that can be read again: an offset reset replays
            everything the topic still holds.

    **A raising body always releases the key**, so the redelivery runs it. To
    give up on a message, use `skip`.

    Raises:
        TypeError: at decoration time, when neither or both of `key` and `group`
            are given, or `engine` is the wrong kind for the handler.
    """
    if (key is None) == (group is None):
        raise TypeError(
            "pass exactly one of key= (from the message's business id) and group= "
            "(the consumer group's id, to key on topic, partition and offset). The "
            "group cannot be guessed from a message, and without it two groups "
            "reading one topic would skip each other's work."
        )

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        is_async = _calls(target, inspect.iscoroutinefunction)
        if engine is not None and isinstance(engine, AsyncIdempotent) != is_async:
            raise TypeError(
                f"{getattr(target, '__name__', target)!s} is "
                f"{'async' if is_async else 'sync'} but engine= is "
                f"{type(engine).__name__}; use "
                f"{'AsyncIdempotent' if is_async else 'Idempotent'}"
            )

        def plan(message: Any) -> tuple[str, Any]:
            effect_key = (
                key(message) if key is not None else kafka_message_key(message, group=group or "")
            )
            return effect_key, payload(message) if payload is not None else _content(message)

        if is_async:

            @functools.wraps(target)
            async def async_wrapper(message: Any) -> Any:
                effect_key, fingerprint = plan(message)
                active = (
                    cast(AsyncIdempotent, engine) if engine is not None else get_default_async()
                )
                result = await active.run(
                    effect_key,
                    lambda: target(message),
                    payload=fingerprint,
                    retry_on_failure=True,
                    ttl_seconds=ttl_seconds,
                    retention_seconds=retention_seconds,
                )
                return result.value

            return async_wrapper

        @functools.wraps(target)
        def wrapper(message: Any) -> Any:
            effect_key, fingerprint = plan(message)
            active = cast(Idempotent, engine) if engine is not None else _default_engine()

            def effect() -> Any:
                value = target(message)
                # In here, so that the key is released and not marked as done.
                _refuse_unrun(value)
                return value

            result = active.run(
                effect_key,
                effect,
                payload=fingerprint,
                retry_on_failure=True,
                ttl_seconds=ttl_seconds,
                retention_seconds=retention_seconds,
            )
            return result.value

        return wrapper

    if func is not None:
        return decorate(func)
    return decorate


def _default_engine() -> Idempotent:
    from ..decorators import get_default

    return get_default()


@dataclass(frozen=True)
class Failed:
    """A message that is not done, and why.

    `error` is the exception the handler raised, or the client's own error for a
    confluent-kafka event that carries one instead of a record.
    """

    message: Any
    error: Any


def _place(message: Any) -> tuple[str, int]:
    return _field(message, "topic"), _field(message, "partition")


class _Batch:
    """How far each partition of one batch got. Shared by the sync and async loops."""

    def __init__(self, messages: Messages) -> None:
        if isinstance(messages, Mapping):  # kafka-python's poll, aiokafka's getmany
            messages = [message for part in messages.values() for message in part]
        self.failed: list[Failed] = []
        self._messages: list[Any] = []
        #: Per partition, the last message that is done.
        self.done: dict[tuple[str, int], Any] = {}
        #: Per partition, the messages that are not done, oldest first.
        self._left: dict[tuple[str, int], list[Any]] = {}
        for message in messages:
            if message is None:  # confluent-kafka's poll, when nothing arrived
                continue
            event = message.error() if callable(getattr(message, "error", None)) else None
            if event:
                self.failed.append(Failed(message, event))
                continue
            self._messages.append(message)
            self._left.setdefault(_place(message), []).append(message)

    def pending(self) -> Iterator[Any]:
        """Each message to handle now, in order. Report it with `finish` or `fail`."""
        for message in self._messages:
            # Not the oldest one left: an earlier one of its partition failed.
            if self._left[_place(message)][0] is message:
                yield message

    def finish(self, message: Any) -> None:
        self.done[_place(message)] = message
        self._left[_place(message)].pop(0)

    def fail(self, message: Any, error: Exception) -> None:
        self.failed.append(Failed(message, error))

    def resume_at(self) -> list[Any]:
        """The oldest message that is not done, for each partition that has one."""
        return [left[0] for left in self._left.values() if left]


def _is_confluent(message: Any) -> bool:
    return callable(getattr(message, "offset", None))


def _check_consumer(consumer: Any, *, is_async: bool, name: str) -> None:
    if _calls(consumer.commit, inspect.iscoroutinefunction) != is_async:
        other = name[: -len("_async")] if is_async else f"{name}_async"
        raise TypeError(
            f"{name} needs {'an async' if is_async else 'a sync'} consumer, and this one "
            f"is not, so its offsets would not be committed. For this consumer, use {other}."
        )
    if is_async and type(consumer).__module__.startswith("confluent_kafka"):
        raise TypeError(
            f"{name} works with aiokafka. The asyncio consumer of confluent-kafka is not "
            "supported."
        )


def _refuse_auto_commit(consumer: Any) -> None:
    # confluent-kafka does not let anybody read its configuration back.
    config = getattr(consumer, "config", None)
    enabled = (
        config.get("enable_auto_commit")
        if isinstance(config, Mapping)
        else getattr(consumer, "_enable_auto_commit", None)
    )
    if enabled is True:
        raise ValueError(
            "this consumer commits offsets by itself (enable_auto_commit=True), also "
            "those of messages whose effect did not run. Create it with "
            "enable_auto_commit=False."
        )


def _seek(consumer: Any, message: Any, offset: int) -> None:
    topic, partition = _field(message, "topic"), _field(message, "partition")
    try:
        if _is_confluent(message):
            from confluent_kafka import TopicPartition

            consumer.seek(TopicPartition(topic, partition, offset))
        else:
            consumer.seek(_record_partition(consumer, topic, partition), offset)
    except Exception:
        # Revoked: its new owner starts from the committed offset, which is what
        # going back is for. Still ours: going on would commit past the message.
        if any((p.topic, p.partition) == (topic, partition) for p in consumer.assignment()):
            raise


def _record_partition(consumer: Any, topic: str, partition: int) -> Any:
    if type(consumer).__module__.startswith("aiokafka"):
        from aiokafka import TopicPartition as AioTopicPartition

        return AioTopicPartition(topic, partition)
    from kafka import TopicPartition

    return TopicPartition(topic, partition)


def _commit(consumer: Any, done: Iterable[Any]) -> None:
    offsets = {}
    for message in done:
        if _is_confluent(message):
            for part in consumer.commit(message=message, asynchronous=False) or ():
                if part.error:
                    from confluent_kafka import KafkaException

                    raise KafkaException(part.error)
        else:
            from kafka.structs import OffsetAndMetadata

            # leader_epoch was added to this tuple in kafka-python 2.1.
            values = (message.offset + 1, "", getattr(message, "leader_epoch", None))
            place = _record_partition(consumer, message.topic, message.partition)
            offsets[place] = OffsetAndMetadata(*values[: len(OffsetAndMetadata._fields)])
    if offsets:
        consumer.commit(offsets)


def process(
    consumer: Any, messages: Messages, handler: Callable[[Any], Any]
) -> list[Failed]:
    """Handle a batch, then commit each partition up to its first message that is not done.

    Takes what the client's poll call returned: ``consumer.consume(100, timeout=1.0)``
    or ``[consumer.poll(1.0)]`` with confluent-kafka, ``consumer.poll(timeout_ms=1000)``
    with kafka-python.

    When the handler raises, the rest of that partition's messages are left alone,
    because a commit for any of them would cover the failed one too, and the
    consumer is moved back so that the next poll returns the failed message again.
    The other partitions go on.

    The handler is a normal function, and **a message is done when it returns**. One
    that only starts the work, in a thread or a task, loses the message if that
    work fails. An async handler is refused; see `process_async`.

    Returns the messages that failed, at most one for each partition. **Wait a
    little before polling again when there are any**, or a handler that fails at
    once becomes a busy loop. A message that can never succeed holds its partition
    until somebody fixes the cause or calls `skip`.

    An effect that another consumer is still running, after a rebalance, and one
    whose outcome is `UNKNOWN` are failures too: their handler raises
    `OperationInFlightError` and the offset stays where it is. The first resolves
    itself. The second waits for `justonce resolve` or a reconciler.

    **Auto-commit must be off.** With ``enable.auto.commit`` the client commits
    what it has *delivered*, handled or not. A crash in the middle of a batch then
    loses the rest of it, and confluent-kafka keeps that commit even after the
    consumer was moved back. kafka-python's setting is checked here;
    confluent-kafka's can't be read, so that one is yours to get right.

    Raises:
        TypeError: the handler or the consumer is async. If only a handler's
            return value shows it, the batch stops there: nothing is committed
            and the consumer is moved back to that message.
        ValueError: the consumer has auto-commit on.
        Exception: whatever the client raises when the commit fails, most often
            because the partition was taken away while the batch ran. Nothing is
            lost: the messages come again and those that are done are not repeated.
    """
    if _calls(
        handler,
        inspect.iscoroutinefunction,
        inspect.isgeneratorfunction,
        inspect.isasyncgenfunction,
    ):
        raise TypeError(
            "process calls the handler and does not await it, so none of this handler's "
            "body would run. Use process_async for an async def handler, and no yield."
        )
    _check_consumer(consumer, is_async=False, name="process")
    _refuse_auto_commit(consumer)
    batch = _Batch(messages)
    try:
        for message in batch.pending():
            try:
                returned = handler(message)
            except Exception as exc:
                batch.fail(message, exc)
            else:
                _refuse_unrun(returned)
                batch.finish(message)
    finally:
        # Also when interrupted: whoever catches a KeyboardInterrupt and polls
        # again must not start after the messages that were left.
        for message in batch.resume_at():
            _seek(consumer, message, _field(message, "offset"))
    _commit(consumer, batch.done.values())
    return batch.failed


async def process_async(
    consumer: Any, messages: Messages, handler: Callable[[Any], Awaitable[Any]]
) -> list[Failed]:
    """`process` for ``aiokafka``, with an ``async def`` handler.

    Takes what ``await consumer.getmany(timeout_ms=1000)`` returned.

    Raises:
        TypeError: the handler is not an ``async def``, or the consumer is not an
            async one. A lambda that returns a coroutine is refused too, because
            that can't be told from a sync handler before it has run.
        ValueError: the consumer has auto-commit on.
        Exception: whatever the client raises when the commit fails, as in `process`.
    """
    if not _calls(handler, inspect.iscoroutinefunction):
        raise TypeError(
            "process_async needs an async def handler. A sync one would block the event "
            "loop, have its effect, and then fail when its result is awaited."
        )
    _check_consumer(consumer, is_async=True, name="process_async")
    _refuse_auto_commit(consumer)
    batch = _Batch(messages)
    try:
        for message in batch.pending():
            try:
                await handler(message)
            except Exception as exc:
                batch.fail(message, exc)
            else:
                batch.finish(message)
    finally:
        for message in batch.resume_at():
            _seek(consumer, message, message.offset)
    await _commit_async(consumer, batch.done.values())
    return batch.failed


async def _commit_async(consumer: Any, done: Iterable[Any]) -> None:
    offsets = {
        _record_partition(consumer, message.topic, message.partition): message.offset + 1
        for message in done
    }
    if offsets:
        await consumer.commit(offsets)


def skip(consumer: Any, message: Any) -> None:
    """Give up on a message: commit past it and go on with the next one.

    For a message `process` keeps returning and that can never succeed. Send it to
    a dead-letter topic first. **Its effect did not run, or, if its record is
    `UNKNOWN`, may have run**, and Kafka will not deliver it again.
    """
    _check_consumer(consumer, is_async=False, name="skip")
    _commit(consumer, [message])
    _seek(consumer, message, _field(message, "offset") + 1)


async def skip_async(consumer: Any, message: Any) -> None:
    """`skip` for ``aiokafka``."""
    _check_consumer(consumer, is_async=True, name="skip_async")
    await _commit_async(consumer, [message])
    _seek(consumer, message, message.offset + 1)
