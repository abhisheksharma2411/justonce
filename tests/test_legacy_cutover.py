"""Moving off a hand-rolled dedup table without a window (#55).

Most teams that need this already have something: a `processed_ids` table
checked with a `SELECT` before the effect. On the day justonce goes in, the
ledger is empty, so the first retry of anything the old code already did finds
no record, wins the claim and runs the effect again. That is a duplicate
caused by the migration itself.

`legacy=` asks the old system, once, after the claim is won and before the
effect runs. These tests pin that order, what is recorded, and that every way
the lookup can go wrong fails closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import justonce
from justonce import (
    AsyncIdempotent,
    Hooks,
    Idempotent,
    KeyReuseError,
    Prior,
    ResponseCodec,
    State,
    idempotent,
)
from justonce.stores import MemoryStore, SqliteStore

KEY = "charge:v1:order_1"


class Legacy:
    """A stand-in for the old `processed_ids` table, counting every question."""

    def __init__(self, answers: dict[str, object] | None = None) -> None:
        self.answers = answers or {}
        self.asked: list[str] = []

    def __call__(self, key: str) -> object:
        self.asked.append(key)
        return self.answers.get(key)


class Effect:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> dict[str, str]:
        self.calls += 1
        return {"id": f"ch_new_{self.calls}"}


# ─── the old system already did it ───────────────────────────────────────────


def test_an_intent_the_old_system_applied_is_not_applied_again():
    store = SqliteStore(":memory:")
    engine = Idempotent(store, legacy=Legacy({KEY: True}))
    effect = Effect()

    result = engine.run(KEY, effect)

    assert effect.calls == 0, "the effect ran for an intent the old system had already applied"
    assert result.deduplicated
    assert result.value is None
    assert result.response_available is False, (
        "the old table kept no body; a None here is an absence, not an answer"
    )
    record = store.lookup(KEY)
    assert record is not None and record.state is State.SUCCEEDED


def test_the_old_systems_response_is_returned_and_kept():
    store = MemoryStore()
    legacy = Legacy({KEY: Prior({"id": "ch_legacy"})})
    engine = Idempotent(store, legacy=legacy)

    first = engine.run(KEY, Effect())
    second = engine.run(KEY, Effect())

    assert first.value == {"id": "ch_legacy"}
    assert first.response_available is True
    assert second.value == {"id": "ch_legacy"}, "the ledger did not keep what the old system said"
    assert legacy.asked == [KEY], "the old system was asked again for a key the ledger holds"


def test_a_prior_of_none_is_a_body_of_none_not_an_absence():
    # An effect may genuinely return None, and the old system may have
    # recorded exactly that. Prior(None) says so; Prior() says it kept nothing.
    engine = Idempotent(MemoryStore(), legacy=Legacy({KEY: Prior(None)}))

    result = engine.run(KEY, Effect())

    assert result.value is None
    assert result.response_available is True


def test_the_record_is_written_under_the_callers_payload_so_divergence_still_raises():
    engine = Idempotent(MemoryStore(), legacy=Legacy({KEY: True}))
    engine.run(KEY, Effect(), payload={"amount": 500})

    with pytest.raises(KeyReuseError):
        engine.run(KEY, Effect(), payload={"amount": 900})


def test_the_old_systems_response_goes_through_the_codec():
    class Tagging(ResponseCodec):
        def encode(self, value):
            return {"enc": value}

        def decode(self, stored):
            return stored["enc"]

    store = MemoryStore()
    engine = Idempotent(store, codec=Tagging(), legacy=Legacy({KEY: Prior({"id": "ch_legacy"})}))

    engine.run(KEY, Effect())

    record = store.lookup(KEY)
    assert record is not None and record.response == {"enc": {"id": "ch_legacy"}}, (
        "the old system's body reached the store without the codec, so it skipped encryption"
    )
    assert engine.run(KEY, Effect()).value == {"id": "ch_legacy"}


def test_store_response_false_keeps_no_body_from_the_old_system_either():
    store = MemoryStore()
    engine = Idempotent(store, store_response=False, legacy=Legacy({KEY: Prior({"pan": "4111"})}))

    engine.run(KEY, Effect())

    record = store.lookup(KEY)
    assert record is not None and record.response is None


def test_a_legacy_hit_honours_the_calls_retention():
    store = MemoryStore()
    engine = Idempotent(store, legacy=Legacy({KEY: True}))

    engine.run(KEY, Effect(), retention_seconds=0)

    assert store.sweep(before=time.time() + 1) == 1


# ─── the old system has not seen it ──────────────────────────────────────────


@pytest.mark.parametrize("not_seen", [None, False])
def test_an_intent_the_old_system_never_saw_runs_once(not_seen):
    legacy = Legacy({KEY: not_seen})
    engine = Idempotent(MemoryStore(), legacy=legacy)
    effect = Effect()

    first = engine.run(KEY, effect)
    second = engine.run(KEY, effect)

    assert effect.calls == 1
    assert first.executed and second.deduplicated
    assert legacy.asked == [KEY], "the ledger held the key and the old system was still asked"


def test_the_old_system_is_asked_only_by_the_caller_that_won_the_claim():
    # Asked before the claim, every concurrent duplicate would read "not seen"
    # and the claim would be the only guard; asked by losers, the old table
    # takes the full retry storm. After the claim, it is asked once.
    legacy = Legacy()
    lock = threading.Lock()
    ran = 0

    def effect() -> str:
        nonlocal ran
        with lock:
            ran += 1
        time.sleep(0.05)
        return "ok"

    engine = Idempotent(SqliteStore(":memory:"), legacy=legacy)
    barrier = threading.Barrier(16)

    def attempt(_: int) -> None:
        barrier.wait()
        with contextlib.suppress(justonce.OperationInFlightError):
            engine.run(KEY, effect)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(attempt, range(16)))

    assert ran == 1
    assert legacy.asked == [KEY]


def test_the_old_system_hears_the_callers_key_not_the_namespaced_one():
    legacy = Legacy()
    Idempotent(MemoryStore(), namespace="tenant-7", legacy=legacy).run(KEY, Effect())

    assert legacy.asked == [KEY]


# ─── every way the lookup can go wrong fails closed ──────────────────────────


def test_a_lookup_that_raises_runs_nothing_and_releases_the_claim():
    store = MemoryStore()
    effect = Effect()

    def down(key: str) -> object:
        raise ConnectionError("legacy db unreachable")

    with pytest.raises(ConnectionError):
        Idempotent(store, legacy=down).run(KEY, effect)

    assert effect.calls == 0, "an unreadable old table is not evidence the effect never ran"
    # Released, so the retry asks again once the old table is back.
    retry = Idempotent(store, legacy=Legacy()).run(KEY, effect)
    assert retry.executed and effect.calls == 1


@pytest.mark.parametrize("answer", [1, "yes", {"order_id": 1}, ("row",), 0])
def test_a_lookup_answer_that_is_not_a_yes_or_no_is_refused(answer):
    # A row object is truthy and a count of 0 is falsy; reading either as an
    # answer guesses in one direction or the other. Only True, False, None and
    # Prior mean something.
    store = MemoryStore()
    effect = Effect()

    with pytest.raises(TypeError, match="legacy"):
        Idempotent(store, legacy=Legacy({KEY: answer})).run(KEY, effect)

    assert effect.calls == 0
    assert store.lookup(KEY) is None, "the claim was left held after the lookup was refused"


def test_an_async_lookup_on_the_sync_engine_is_refused_not_read_as_a_yes():
    # A coroutine object is truthy. Read as an answer it would record every
    # key as already done and never run a single effect.
    store = MemoryStore()
    effect = Effect()

    async def lookup(key: str) -> bool:
        return False

    with pytest.raises(TypeError, match="AsyncIdempotent"):
        Idempotent(store, legacy=lookup).run(KEY, effect)

    assert effect.calls == 0
    assert store.lookup(KEY) is None


def test_a_failed_write_after_a_legacy_hit_releases_the_claim():
    class CannotComplete(MemoryStore):
        def complete(self, key, response, *, retention_seconds=None):
            raise justonce.StoreError("disk full")

    store = CannotComplete()
    effect = Effect()

    with pytest.raises(justonce.StoreError):
        Idempotent(store, legacy=Legacy({KEY: True})).run(KEY, effect)

    assert effect.calls == 0
    assert store.lookup(KEY) is None, (
        "the key was left IN_PROGRESS; every retry would be refused until the lease ran out"
    )


# ─── telling the two systems agree ───────────────────────────────────────────


def test_a_legacy_hit_is_reported_to_hooks_with_the_callers_key():
    heard: list[tuple[str, str]] = []

    class Recorder(Hooks):
        def legacy_duplicate_suppressed(self, key):
            heard.append(("legacy", key))

        def duplicate_suppressed(self, key, record):
            heard.append(("ledger", key))

    engine = Idempotent(
        MemoryStore(), namespace="tenant-7", hooks=Recorder(), legacy=Legacy({KEY: True})
    )
    engine.run(KEY, Effect())
    engine.run(KEY, Effect())

    # The first is the old table catching what the ledger had no record of;
    # the second is the ledger answering on its own. Counted apart, the first
    # going to zero is how you know the old table can go.
    assert heard == [("legacy", KEY), ("ledger", KEY)]


def test_the_default_hooks_have_a_no_op_for_it():
    Hooks().legacy_duplicate_suppressed(KEY)


# ─── wiring ─────────────────────────────────────────────────────────────────


def test_configure_passes_it_to_the_decorator():
    legacy = Legacy({"charge:v1:o1": True})
    justonce.configure(MemoryStore(), legacy=legacy)
    effect = Effect()

    @idempotent(key=lambda order_id: justonce.operation_key("charge", order_id))
    def charge(order_id: str) -> dict[str, str]:
        return effect()

    assert charge("o1") is None
    assert charge("o2") == {"id": "ch_new_1"}
    assert effect.calls == 1


def test_no_legacy_lookup_is_the_engine_as_it_was():
    engine = Idempotent(MemoryStore())
    assert engine.legacy is None
    assert engine.run(KEY, Effect()).executed


# ─── the async engine, which must agree ──────────────────────────────────────


def test_async_engine_accepts_a_sync_lookup():
    effect = Effect()

    async def go():
        async def body():
            return effect()

        engine = AsyncIdempotent(MemoryStore(), legacy=Legacy({KEY: Prior({"id": "ch_legacy"})}))
        return await engine.run(KEY, body)

    result = asyncio.run(go())
    assert effect.calls == 0
    assert result.value == {"id": "ch_legacy"}
    assert result.deduplicated


def test_async_engine_awaits_an_async_lookup():
    effect = Effect()
    asked: list[str] = []

    async def lookup(key: str) -> object:
        asked.append(key)
        await asyncio.sleep(0)
        return key == KEY

    async def go():
        async def body():
            return effect()

        engine = AsyncIdempotent(MemoryStore(), legacy=lookup)
        hit = await engine.run(KEY, body)
        miss = await engine.run("charge:v1:order_2", body)
        return hit, miss

    hit, miss = asyncio.run(go())
    assert hit.deduplicated and hit.response_available is False
    assert miss.executed
    assert effect.calls == 1
    assert asked == [KEY, "charge:v1:order_2"]


def test_async_engine_releases_the_claim_when_the_lookup_raises():
    store = MemoryStore()

    async def down(key: str) -> object:
        raise ConnectionError("legacy db unreachable")

    async def go():
        async def body():
            return "ran"

        with pytest.raises(ConnectionError):
            await AsyncIdempotent(store, legacy=down).run(KEY, body)

    asyncio.run(go())
    assert store.lookup(KEY) is None


def test_async_engine_refuses_an_ambiguous_answer():
    store = MemoryStore()

    async def go():
        async def body():
            return "ran"

        with pytest.raises(TypeError, match="legacy"):
            await AsyncIdempotent(store, legacy=Legacy({KEY: 1})).run(KEY, body)

    asyncio.run(go())
    assert store.lookup(KEY) is None


def test_async_engine_releases_the_claim_when_the_write_after_a_hit_fails():
    class CannotComplete(MemoryStore):
        def complete(self, key, response, *, retention_seconds=None):
            raise justonce.StoreError("disk full")

    store = CannotComplete()

    async def go():
        async def body():
            return "ran"

        with pytest.raises(justonce.StoreError):
            await AsyncIdempotent(store, legacy=Legacy({KEY: True})).run(KEY, body)

    asyncio.run(go())
    assert store.lookup(KEY) is None


def test_async_engine_puts_the_old_body_through_the_codec_and_keeps_it():
    class Tagging(ResponseCodec):
        def encode(self, value):
            return {"enc": value}

        def decode(self, stored):
            return stored["enc"]

    store = MemoryStore()
    legacy = Legacy({KEY: Prior({"id": "ch_legacy"})})

    async def go():
        async def body():
            return "ran"

        engine = AsyncIdempotent(store, codec=Tagging(), legacy=legacy)
        await engine.run(KEY, body, retention_seconds=0)
        return await engine.run(KEY, body)

    replay = asyncio.run(go())
    record = store.lookup(KEY)
    assert record is not None and record.response == {"enc": {"id": "ch_legacy"}}
    assert replay.value == {"id": "ch_legacy"}
    assert legacy.asked == [KEY]
    assert store.sweep(before=time.time() + 1) == 1, "the call's retention was not applied"


def test_a_prior_with_no_body_says_so_when_printed():
    # It ends up in logs and debugger output during a cutover; "None" there
    # would read as a recorded body of None, which is the other case.
    assert repr(Prior()) == "Prior(response=NO_RESPONSE)"
    assert repr(Prior(None)) == "Prior(response=None)"
