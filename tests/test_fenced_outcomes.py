"""What a job may still write when its lease ran out before it did.

Nothing here waits for a lease. `renew` with a negative time ends one at once,
on every bundled store, and that is how the next holder gets in.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from typing import Any, Callable

import pytest

from justonce import (
    AsyncIdempotent,
    Hooks,
    Idempotent,
    OperationInFlightError,
    State,
    StoreError,
)
from justonce import _renewal as renewal_module
from justonce._outcome import fenced_write
from justonce.keys import fingerprint
from justonce.stores import MemoryStore
from test_lease_renewal import AsyncMemoryStore, any_store  # noqa: F401 - a fixture

DEADLINE = 60.0


class Heard(Hooks):
    def __init__(self) -> None:
        self.lost: list[str] = []
        self.unknown: list[str] = []
        self.finished: list[bool] = []

    def lease_lost(self, key: str) -> None:
        self.lost.append(key)

    def unknown_recorded(self, key: str) -> None:
        self.unknown.append(key)

    def effect_finished(self, key: str, duration_seconds: float, ok: bool) -> None:
        self.finished.append(ok)


@pytest.fixture
def heard() -> Heard:
    return Heard()


def run(kind: str, store: Any, effect: Callable[[], Any], key: str = "k", **options: Any) -> Any:
    """One call through either engine."""
    per_call = {n: options.pop(n) for n in ("payload", "retry_on_failure") if n in options}
    options.setdefault("ttl_seconds", 600)
    if kind == "sync":
        return Idempotent(store, **options).run(key, effect, **per_call)

    async def main() -> Any:
        async def in_a_thread() -> Any:
            return await asyncio.to_thread(effect)

        return await AsyncIdempotent(store, **options).run(key, in_a_thread, **per_call)

    return asyncio.run(main())


def end_the_lease(store: Any, key: str = "k") -> None:
    record = store.lookup(key)
    assert store.renew(record, -1)


def take_over(store: Any, key: str = "k", payload: Any = None) -> Any:
    """What the next caller does. Returns the claim it won."""
    end_the_lease(store, key)
    claim = store.claim(key, fingerprint(payload), 600)
    assert claim.won
    return claim.record


both = pytest.mark.parametrize("kind", ["sync", "async"])


# -- on every bundled store ------------------------------------------------------


@both
def test_a_late_failure_leaves_the_next_holders_claim_alone(
    any_store: Any, kind: str, heard: Heard  # noqa: F811
) -> None:
    """It used to delete it, and the next caller ran the effect beside them."""
    second: list[Any] = []

    def effect() -> None:
        second.append(take_over(any_store))
        raise ValueError("declined")

    with pytest.raises(ValueError, match="declined"):
        run(kind, any_store, effect, hooks=heard)
    assert any_store.lookup("k") == second[0]
    with pytest.raises(OperationInFlightError):
        run(kind, any_store, lambda: pytest.fail("a third caller got in"))
    assert (heard.lost, heard.finished) == (["k"], [False])


@both
def test_a_late_success_is_recorded_and_outlives_the_next_holder(
    any_store: Any, kind: str, heard: Heard  # noqa: F811
) -> None:
    second: list[Any] = []

    def effect() -> str:
        second.append(take_over(any_store))
        return "charged"

    result = run(kind, any_store, effect, hooks=heard)
    assert (result.value, result.executed) == ("charged", True)
    assert heard.lost == ["k"]
    # The next holder fails, and cannot release what is recorded now.
    assert not any_store.write_outcome(second[0], None)
    replayed = run(kind, any_store, lambda: pytest.fail("ran again"))
    assert replayed.value == "charged"


@both
@pytest.mark.parametrize("fails", [False, True])
def test_a_lease_nobody_took_is_still_ours(
    any_store: Any, kind: str, fails: bool, heard: Heard  # noqa: F811
) -> None:
    def effect() -> str:
        end_the_lease(any_store)
        if fails:
            raise ValueError
        return "ok"

    if fails:
        with pytest.raises(ValueError):
            run(kind, any_store, effect, hooks=heard)
        assert any_store.lookup("k") is None
    else:
        assert run(kind, any_store, effect, hooks=heard).record.response == "ok"
    assert heard.lost == []


@both
def test_a_late_success_leaves_another_request_alone(
    any_store: Any, kind: str  # noqa: F811
) -> None:
    """Released by the next holder and claimed again, for something else."""
    other: list[Any] = []

    def effect() -> str:
        any_store.fail("k", terminal=False)
        time.sleep(0.01)  # some of these clocks tick in milliseconds
        other.append(any_store.claim("k", fingerprint("another payload"), 600).record)
        return "charged"

    assert run(kind, any_store, effect).value == "charged"
    assert any_store.lookup("k") == other[0]


# -- every combination ---------------------------------------------------------------


class Job:
    """A call whose effect starts, waits, and then ends as told."""

    def __init__(self, kind: str, store: Any, name: str, ending: str, hooks: Any = None) -> None:
        self._on, self._go = threading.Event(), threading.Event()
        self.raised: BaseException | None = None

        def effect() -> Any:
            self._on.set()
            assert self._go.wait(DEADLINE)
            if ending in ("raises", "burns"):
                raise ValueError(name)
            # A response that is not JSON cannot be recorded: UNKNOWN.
            return name if ending == "succeeds" else object()

        def call() -> None:
            try:
                run(kind, store, effect, hooks=hooks, retry_on_failure=ending != "burns")
            except Exception as exc:
                self.raised = exc

        self._thread = threading.Thread(target=call, daemon=True)
        self._thread.start()
        assert self._on.wait(DEADLINE)

    def end(self) -> None:
        self._go.set()
        self._thread.join(DEADLINE)
        assert not self._thread.is_alive()


ENDINGS = {
    "succeeds": State.SUCCEEDED,
    "unknown": State.UNKNOWN,
    "burns": State.FAILED,
    "raises": None,
}
RANK = [State.FAILED, State.UNKNOWN, State.SUCCEEDED]


@both
@pytest.mark.parametrize("order", ["first job ends first", "second job ends first"])
@pytest.mark.parametrize("second", ENDINGS)
@pytest.mark.parametrize("first", ENDINGS)
def test_two_jobs_on_one_key(kind: str, first: str, second: str, order: str, heard: Heard) -> None:
    store = MemoryStore()
    a = Job(kind, store, "a", first, heard)
    end_the_lease(store)
    b = Job(kind, store, "b", second, heard)
    for job in (a, b) if order.startswith("first") else (b, a):
        job.end()

    outcomes = [o for o in (ENDINGS[first], ENDINGS[second]) if o is not None]
    record = store.lookup("k")
    if order.startswith("second") and second == "raises":
        # The key was released by the one who held it. Nothing is left to write to.
        assert record is None
    elif not outcomes:
        assert record is None
    else:
        # What says most stays, whoever wrote it and whenever.
        assert record is not None and record.state is max(outcomes, key=RANK.index)
    if first == second == "succeeds":
        assert record is not None
        assert record.response == ("a" if order.startswith("first") else "b")
    # The first one always lost the key. The second one did if the first ended
    # it by recording something. The exception is one whose own success could not
    # be written: it cannot tell the first one's from its own.
    ended = order.startswith("first") and ENDINGS[first] is not None
    if (first, second) == ("succeeds", "unknown"):
        ended = False
    assert heard.lost == ["k"] * (2 if ended else 1)


# -- when the store does not answer ------------------------------------------------------


class Answers(MemoryStore):
    """Does what it is told, and may not say so."""

    def __init__(self) -> None:
        super().__init__()
        self.lose_answer_to: State | None = None
        self.break_on: State | None = None
        self.asked: list[State | None] = []

    def write_outcome(self, seen: Any, state: Any, response: Any = None, **kw: Any) -> bool:
        self.asked.append(state)
        if state is not None and state is self.break_on:
            raise StoreError("down")
        written = super().write_outcome(seen, state, response, **kw)
        if state is not None and state is self.lose_answer_to:
            self.lose_answer_to = None
            raise StoreError("the connection dropped")
        return written


@both
def test_an_outcome_that_was_written_unheard_is_kept(kind: str, heard: Heard) -> None:
    store = Answers()
    store.lose_answer_to = State.SUCCEEDED
    with pytest.raises(StoreError, match="dropped"):
        run(kind, store, lambda: "charged", hooks=heard)
    assert store.asked == [State.SUCCEEDED, State.UNKNOWN], "it was sent twice"
    record = store.lookup("k")
    assert record is not None and (record.state, record.response) == (State.SUCCEEDED, "charged")
    # Neither happened: the key was not lost, and nothing unknown was recorded.
    assert (heard.lost, heard.unknown) == ([], [])


@both
def test_an_outcome_that_was_not_written_is_unknown(kind: str, heard: Heard) -> None:
    store = Answers()
    store.break_on = State.SUCCEEDED
    with pytest.raises(StoreError, match="down"):
        run(kind, store, lambda: "charged", hooks=heard)
    record = store.lookup("k")
    assert record is not None and record.state is State.UNKNOWN
    assert (heard.lost, heard.unknown) == ([], ["k"])


@both
def test_somebody_elses_success_is_not_taken_for_our_own(kind: str, heard: Heard) -> None:
    store = Answers()

    def effect() -> str:
        store.fail("k", terminal=False)
        time.sleep(0.01)
        store.claim("k", fingerprint(None), 600)
        store.complete("k", "theirs")
        store.break_on = State.SUCCEEDED
        return "ours"

    with pytest.raises(StoreError, match="down"):
        run(kind, store, effect, hooks=heard)
    record = store.lookup("k")
    assert record is not None and (record.attempts, record.response) == (1, "theirs")
    assert (heard.lost, heard.unknown) == (["k"], [])


@both
def test_a_late_outcome_whose_answer_is_lost_is_not_sent_again(kind: str, heard: Heard) -> None:
    store = Answers()

    def effect() -> str:
        take_over(store)
        store.lose_answer_to = State.SUCCEEDED
        store.asked.clear()
        return "charged"

    # Refused for our own claim, which answers. The one over the next holder's is lost.
    real = store.lookup

    def lookup(key: str) -> Any:
        store.lose_answer_to = State.SUCCEEDED
        return real(key)

    def armed() -> str:
        value = effect()
        store.lose_answer_to = None
        store.lookup = lookup  # type: ignore[method-assign]
        return value

    with pytest.raises(StoreError, match="dropped"):
        run(kind, store, armed, hooks=heard)
    assert store.asked == [State.SUCCEEDED, State.SUCCEEDED, State.UNKNOWN]
    record = real("k")
    assert record is not None and (record.state, record.response) == (State.SUCCEEDED, "charged")
    assert (heard.lost, heard.unknown) == (["k"], [])


@both
def test_a_record_that_changes_while_we_look_is_left_alone(kind: str) -> None:
    store = MemoryStore()
    third: list[Any] = []

    def effect() -> str:
        take_over(store)
        real = store.lookup

        def lookup(key: str) -> Any:
            seen = real(key)
            if not third:
                third.append(None)
                third[0] = take_over(store)
            return seen

        store.lookup = lookup  # type: ignore[method-assign]
        return "charged"

    assert run(kind, store, effect).value == "charged"
    assert store._get("k") == third[0]


# -- claims we know less about --------------------------------------------------------------


@both
def test_a_claim_answered_after_its_lease_is_never_released(kind: str, heard: Heard) -> None:
    """The record it came with may be the next holder's, so nothing is sure."""
    store = MemoryStore()

    def fails() -> None:
        raise ValueError

    with pytest.raises(ValueError):
        run(kind, store, fails, ttl_seconds=1e-9, hooks=heard)
    assert store.lookup("k") is not None and heard.lost == ["k"]
    # A retry takes it as it is, and a success is recorded all the same.
    assert run(kind, store, lambda: "ok", ttl_seconds=1e-9).record.response == "ok"


@both
def test_a_key_lost_while_asking_the_old_system(kind: str, heard: Heard) -> None:
    store = MemoryStore()
    second: list[Any] = []

    def broken(_key: str) -> bool:
        second.append(take_over(store))
        raise LookupError("no such table")

    with pytest.raises(LookupError):
        run(kind, store, lambda: pytest.fail("ran"), legacy=broken, hooks=heard)
    assert store.lookup("k") == second[0] and heard.lost == ["k"]

    def applied(_key: str) -> bool:
        take_over(store)
        return True

    end_the_lease(store)
    assert not run(kind, store, lambda: pytest.fail("ran"), legacy=applied).executed
    record = store.lookup("k")
    assert record is not None and record.state is State.SUCCEEDED


@both
def test_a_key_lost_before_the_renewal_thread_started(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore()
    second: list[Any] = []

    def no_thread(*_: Any) -> Any:
        second.append(take_over(store))
        raise RuntimeError("can't start new thread")

    module = "justonce.core" if kind == "sync" else "justonce.asyncio"
    monkeypatch.setattr(f"{module}.ThreadRenewal", no_thread)
    with pytest.raises(RuntimeError):
        run(kind, store, lambda: pytest.fail("ran"), renew_for_seconds=3600)
    assert store.lookup("k") == second[0]


@both
@pytest.mark.parametrize("ending", ["succeeds", "raises", "burns"])
def test_a_loss_the_renewal_noticed_is_reported_once(
    kind: str, ending: str, heard: Heard, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(renewal_module.Schedule, "delay", lambda self, now: 0.005)
    store = MemoryStore()

    def effect() -> str:
        # The renewal can move the lease between the two steps of a takeover.
        with store._lock:
            take_over(store)
        for _ in range(int(DEADLINE / 0.01)):
            if heard.lost:
                break
            threading.Event().wait(0.01)
        if ending != "succeeds":
            raise ValueError
        return "ok"

    options = {"renew_for_seconds": 3600, "retry_on_failure": ending != "burns"}
    if ending == "succeeds":
        run(kind, store, effect, hooks=heard, **options)
    else:
        with pytest.raises(ValueError):
            run(kind, store, effect, hooks=heard, **options)
    assert heard.lost == ["k"]


@both
def test_with_a_namespace(kind: str, heard: Heard) -> None:
    store = MemoryStore()
    second: list[Any] = []

    def effect() -> None:
        second.append(take_over(store, "tenant:k"))
        raise ValueError

    with pytest.raises(ValueError):
        run(kind, store, effect, namespace="tenant", hooks=heard)
    assert store.lookup("tenant:k") == second[0]
    assert heard.lost == ["k"], "a hook gets the caller's key"


def test_a_native_async_store() -> None:
    store = AsyncMemoryStore()
    second: list[Any] = []

    async def effect() -> None:
        second.append(take_over(store.inner_store))
        raise ValueError

    with pytest.raises(ValueError):
        asyncio.run(AsyncIdempotent(store).run("k", effect))
    assert store.inner_store.lookup("k") == second[0]


# -- stores without it ------------------------------------------------------------------------


class Older(MemoryStore):
    """As a store written before `write_outcome` existed looks to the engine."""

    write_outcome = None  # type: ignore[assignment]


@both
def test_an_older_store_does_not_release_once_the_lease_is_over(kind: str, heard: Heard) -> None:
    store = Older()
    second: list[Any] = []

    def late() -> None:
        # The lease is measured here, from before the claim was sent.
        threading.Event().wait(0.06)
        second.append(take_over(store))
        raise ValueError

    with pytest.raises(ValueError):
        run(kind, store, late, ttl_seconds=0.05, hooks=heard)
    assert store.lookup("k") == second[0] and heard.lost == ["k"]


@both
@pytest.mark.parametrize("options", [{}, {"renew_for_seconds": 3600}])
def test_an_older_store_works_as_before(kind: str, options: Any) -> None:
    store = Older()

    def fails() -> None:
        raise ValueError

    with pytest.raises(ValueError):
        run(kind, store, fails, **options)
    assert store.lookup("k") is None
    with pytest.raises(ValueError):
        run(kind, store, fails, key="burned", retry_on_failure=False)
    record = store.lookup("burned")
    assert record is not None and record.state is State.FAILED
    with pytest.raises(TypeError):
        run(kind, store, object, key="unknown")
    record = store.lookup("unknown")
    assert record is not None and record.state is State.UNKNOWN
    assert run(kind, store, lambda: "ok", **options).record.response == "ok"


@both
def test_an_older_store_that_renews_is_released_after_its_first_lease(kind: str) -> None:
    store = Older()

    def fails() -> None:
        threading.Event().wait(0.1)
        raise ValueError

    with pytest.raises(ValueError):
        run(kind, store, fails, ttl_seconds=0.05, renew_for_seconds=3600)
    assert store.lookup("k") is None


def test_a_subclass_that_overrides_an_older_method_is_still_called() -> None:
    class Audited(MemoryStore):
        def __init__(self) -> None:
            super().__init__()
            self.completed: list[str] = []

        def complete(self, key: str, *args: Any, **kwargs: Any) -> None:
            self.completed.append(key)
            super().complete(key, *args, **kwargs)

    class Both(Audited):
        def write_outcome(self, *args: Any, **kwargs: Any) -> bool:
            return super().write_outcome(*args, **kwargs)

    store = Audited()
    run("sync", store, lambda: "ok")
    run("async", store, lambda: "ok", key="k2")
    assert store.completed == ["k", "k2"]
    assert fenced_write(store) is None and fenced_write(Both()) is not None

    patched = MemoryStore()
    assert fenced_write(patched) is not None
    patched.mark_unknown = lambda key: None  # type: ignore[method-assign]
    assert fenced_write(patched) is None


@pytest.fixture(autouse=True)
def no_thread_is_left_behind() -> Iterator[None]:
    yield
    assert [t for t in threading.enumerate() if t.name == "justonce-renewal"] == []
