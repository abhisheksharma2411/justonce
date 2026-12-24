"""Settling one UNKNOWN record from an operator's own answer: `justonce resolve`.

The store tests run on every backend whose URL is set, because the race they
are about is between two clients of one database:

    JUSTONCE_POSTGRES_DSN, JUSTONCE_TEST_MYSQL_URL, JUSTONCE_TEST_REDIS_URL
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
import types
import uuid
from typing import Any

import pytest

from justonce.cli import main
from justonce.codecs import ResponseCodec
from justonce.core import Idempotent
from justonce.errors import OperationInFlightError, StoreError
from justonce.keys import fingerprint
from justonce.reconcile import Action, Outcome, Plan, Step
from justonce.stores.base import State
from justonce.stores.memory import MemoryStore
from justonce.stores.sqlite import SqliteStore

HASH = fingerprint(None)


@pytest.fixture
def engine():
    return Idempotent(store=MemoryStore())


@pytest.fixture(params=["memory", "sqlite", "postgres", "mysql", "redis"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    if request.param == "sqlite":
        return SqliteStore(str(tmp_path / "ledger.db"))
    variable = {
        "postgres": "JUSTONCE_POSTGRES_DSN",
        "mysql": "JUSTONCE_TEST_MYSQL_URL",
        "redis": "JUSTONCE_TEST_REDIS_URL",
    }[request.param]
    url = os.environ.get(variable)
    if not url:
        pytest.skip(f"set {variable} to run this on {request.param}")
    if request.param == "postgres":
        from justonce.stores.postgres import PostgresStore

        return PostgresStore(url)
    if request.param == "mysql":
        from justonce.stores.mysql_store import MySQLStore

        return MySQLStore(url.replace("mysql+pymysql://", "mysql://"))
    from justonce.stores.redis_store import RedisStore

    return RedisStore(url, namespace=f"resolve-{uuid.uuid4().hex}")


@pytest.fixture
def key():
    return f"pay:{uuid.uuid4().hex}"


def make_unknown(engine, key, value=None):
    """Produce UNKNOWN the way production does: effect ran, outcome write died."""
    store = engine.store
    real = store.complete

    def exploding(*_: object, **__: object) -> None:
        raise RuntimeError("the outcome could not be written")

    store.complete = exploding
    try:
        with pytest.raises(RuntimeError):
            engine.run(key, lambda: value)
    finally:
        store.complete = real


class Interleaved:
    """Run `action` once, right after the record has been re-read as UNKNOWN."""

    def __init__(self, store, action):
        self.store, self.action, self.real = store, action, store.lookup

    def __enter__(self):
        self.store.lookup = self
        return self

    def __exit__(self, *_: object) -> None:
        self.store.lookup = self.real

    def __call__(self, key):
        record = self.real(key)
        self.store.lookup = self.real
        self.action()
        return record


# -- what a retry gets after each answer --------------------------------------


def test_planning_writes_nothing(store, key):
    engine = Idempotent(store)
    make_unknown(engine, key)
    before = engine.lookup(key)

    plan = engine.plan_resolution(key, Outcome.APPLIED, {"id": "ch_1"})

    assert [(s.key, s.action) for s in plan.steps] == [(key, Action.COMPLETE)]
    assert engine.lookup(key) == before


def test_until_it_is_resolved_a_retry_is_refused(store, key):
    engine = Idempotent(store)
    make_unknown(engine, key)
    with pytest.raises(OperationInFlightError):
        engine.run(key, lambda: pytest.fail("the effect ran again"))


def test_applied_gives_a_retry_the_response_and_never_runs_the_effect(store, key):
    engine = Idempotent(store)
    make_unknown(engine, key)

    result = engine.apply_reconciliation(engine.plan_resolution(key, "applied", {"id": "ch_1"}))

    assert (result.completed, result.released, result.stale, result.failed) == (1, 0, [], [])
    retry = engine.run(key, lambda: pytest.fail("the effect ran again"))
    assert retry.value == {"id": "ch_1"} and not retry.executed


def test_applied_without_a_response_still_never_runs_the_effect(store, key):
    engine = Idempotent(store)
    make_unknown(engine, key)
    engine.apply_reconciliation(engine.plan_resolution(key, "applied"))
    retry = engine.run(key, lambda: pytest.fail("the effect ran again"))
    assert retry.value is None and not retry.executed


def test_not_applied_lets_exactly_one_retry_run(store, key):
    engine = Idempotent(store)
    make_unknown(engine, key)

    result = engine.apply_reconciliation(engine.plan_resolution(key, "not_applied"))

    assert (result.completed, result.released) == (0, 1)
    runs: list[str] = []
    for _ in range(3):
        assert engine.run(key, lambda: runs.append("paid") or "ch_2").value == "ch_2"
    assert runs == ["paid"]


# -- the race: the record changes between the read and the write --------------


def test_a_second_answer_does_not_release_a_retry_that_is_running(store, key):
    """The double payment. Two operators answer; a retry starts in between."""
    first, second = Idempotent(store), Idempotent(store)
    make_unknown(first, key)
    plan = first.plan_resolution(key, "not_applied")
    payments: list[str] = []

    def released_and_retried() -> None:
        second.apply_reconciliation(second.plan_resolution(key, "not_applied"))
        assert store.claim(key, HASH, 60).won
        payments.append("retry 1, still running")

    with Interleaved(store, released_and_retried):
        result = first.apply_reconciliation(plan)

    assert (result.released, result.stale) == (0, [key])
    with pytest.raises(OperationInFlightError):
        second.run(key, lambda: payments.append("retry 2"))
    assert payments == ["retry 1, still running"]


def test_a_late_applied_does_not_overwrite_what_a_retry_recorded(store, key):
    engine = Idempotent(store)
    make_unknown(engine, key)
    plan = engine.plan_resolution(key, "applied", {"id": "what the operator believed"})

    def released_and_finished() -> None:
        store.fail(key, terminal=False)
        engine.run(key, lambda: {"id": "what happened"})

    with Interleaved(store, released_and_finished):
        result = engine.apply_reconciliation(plan)

    assert (result.completed, result.stale) == (0, [key])
    assert engine.lookup(key).response == {"id": "what happened"}


@pytest.mark.parametrize("answer", ["applied", "not_applied"])
def test_an_answer_about_the_first_attempt_does_not_settle_the_second(store, key, answer):
    """UNKNOWN again is not the same UNKNOWN."""
    engine = Idempotent(store)
    make_unknown(engine, key)
    plan = engine.plan_resolution(key, answer)
    engine.apply_reconciliation(engine.plan_resolution(key, "not_applied"))
    time.sleep(0.01)
    make_unknown(engine, key)

    result = engine.apply_reconciliation(plan)

    assert (result.completed, result.released, result.stale) == (0, 0, [key])
    assert engine.lookup(key).state is State.UNKNOWN


def test_answers_racing_retries_release_the_key_once(store):
    """Four operators answer "not applied" while eight retries hammer the key.

    One answer is written, so the effect runs once.
    """
    for _ in range(5):
        released, runs = race(Idempotent(store), f"pay:{uuid.uuid4().hex}")
        assert released == 1
        assert runs == 1, f"the effect ran {runs} times for one release"


def race(engine: Idempotent, key: str) -> tuple[int, int]:
    make_unknown(engine, key)
    plans = [engine.plan_resolution(key, "not_applied") for _ in range(4)]
    released: list[int] = []
    runs: list[int] = []
    barrier = threading.Barrier(12)

    def effect() -> None:
        runs.append(1)
        time.sleep(0.03)

    def operator(plan: Any) -> None:
        barrier.wait()
        released.append(engine.apply_reconciliation(plan).released)

    def retry() -> None:
        barrier.wait()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                engine.run(key, effect)
                return
            except (OperationInFlightError, StoreError):
                # StoreError: MySQL can pick a claim as a deadlock victim while
                # others release and claim the same key. Nothing ran.
                time.sleep(0.005)

    threads = [threading.Thread(target=operator, args=(plan,)) for plan in plans]
    threads += [threading.Thread(target=retry) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sum(released), len(runs)


class Plain:
    """A third-party store: the `Store` contract and nothing more."""

    def __init__(self, inner: MemoryStore) -> None:
        for name in ("now", "claim", "complete", "fail", "mark_unknown", "lookup",
                     "sweep", "unresolved"):
            setattr(self, name, getattr(inner, name))


@pytest.mark.parametrize("wrap", [lambda s: s, Plain], ids=["bundled", "third-party"])
@pytest.mark.parametrize("action", [Action.COMPLETE, Action.RELEASE])
def test_a_step_built_by_hand_still_only_settles_unknown(engine, wrap, action):
    """It carries no `updated_at`, so the state is the only thing to go by."""
    engine.run("a", lambda: "real")
    step = Step(key="a", state=State.UNKNOWN, outcome=None, action=action, response="guess")
    result = Idempotent(wrap(engine.store)).apply_reconciliation(Plan(steps=[step]))
    assert result.stale == ["a"]
    assert engine.lookup("a").response == "real"


def test_a_store_without_the_conditional_write_still_rereads(engine):
    """Third-party stores keep working, with the narrower guarantee."""
    plain = Idempotent(Plain(engine.store))
    for name, answer in (("a", "applied"), ("b", "not_applied")):
        make_unknown(engine, name)
        result = plain.apply_reconciliation(plain.plan_resolution(name, answer))
        assert result.completed + result.released == 1

    make_unknown(engine, "c")
    plan = plain.plan_resolution("c", "not_applied")
    engine.store.complete("c", "real")
    assert plain.apply_reconciliation(plan).stale == ["c"]
    assert engine.lookup("c").response == "real"


# -- what may be resolved, and how it is stored -------------------------------


@pytest.mark.parametrize("answer", ["applied", "not_applied"])
@pytest.mark.parametrize("state", ["succeeded", "failed", "in_progress"])
def test_a_record_that_is_not_unknown_is_refused(engine, state, answer):
    engine.store.claim("a", HASH, 60)
    if state == "succeeded":
        engine.store.complete("a", {"id": "real"})
    if state == "failed":
        engine.store.fail("a", terminal=True)
    before = engine.lookup("a")

    with pytest.raises(ValueError, match=f"is {state}, not unknown"):
        engine.plan_resolution("a", answer)
    assert engine.lookup("a") == before


def test_a_missing_key_is_refused(engine):
    with pytest.raises(LookupError, match="no record"):
        engine.plan_resolution("missing", Outcome.APPLIED)


def test_unresolved_is_not_an_answer(engine):
    make_unknown(engine, "a")
    with pytest.raises(ValueError, match="applied or not_applied"):
        engine.plan_resolution("a", Outcome.UNRESOLVED)


def test_a_response_for_not_applied_is_refused(engine):
    make_unknown(engine, "a")
    with pytest.raises(ValueError, match="only an applied"):
        engine.plan_resolution("a", Outcome.NOT_APPLIED, {"id": "ch_1"})


def test_another_namespaces_key_is_not_there():
    store = MemoryStore()
    ours, theirs = Idempotent(store, namespace="a"), Idempotent(store, namespace="b")
    make_unknown(theirs, "order_1")

    with pytest.raises(LookupError):
        ours.plan_resolution("order_1", "not_applied")

    make_unknown(ours, "order_1")
    ours.apply_reconciliation(ours.plan_resolution("order_1", "not_applied"))
    assert ours.lookup("order_1") is None
    assert theirs.lookup("order_1").state is State.UNKNOWN


class Sealed(ResponseCodec):
    """Stands in for encryption at rest."""

    def encode(self, value: Any) -> Any:
        return {"sealed": json.dumps(value)[::-1]}

    def decode(self, stored: Any) -> Any:
        return json.loads(stored["sealed"][::-1])


def test_the_response_goes_through_the_engines_codec():
    engine = Idempotent(MemoryStore(), codec=Sealed())
    make_unknown(engine, "a")
    engine.apply_reconciliation(engine.plan_resolution("a", "applied", {"last4": "4242"}))
    assert "4242" not in json.dumps(engine.store.lookup("a").response)
    assert engine.run("a", lambda: pytest.fail("ran again")).value == {"last4": "4242"}


def test_a_reconcilers_response_goes_through_the_codec_too():
    class Provider:
        def outcome_for(self, record: Any) -> tuple[Outcome, Any]:
            return Outcome.APPLIED, {"last4": "4242"}

    sealed = Idempotent(MemoryStore(), codec=Sealed())
    make_unknown(sealed, "a")
    sealed.apply_reconciliation(sealed.plan_reconciliation(Provider()))
    assert sealed.run("a", lambda: pytest.fail("ran again")).value == {"last4": "4242"}

    silent = Idempotent(MemoryStore(), store_response=False)
    make_unknown(silent, "a")
    silent.apply_reconciliation(silent.plan_reconciliation(Provider()))
    assert silent.store.lookup("a").response is None


def test_a_response_that_would_be_dropped_is_refused():
    engine = Idempotent(MemoryStore(), store_response=False)
    make_unknown(engine, "a")
    with pytest.raises(ValueError, match="store_response=False"):
        engine.plan_resolution("a", "applied", {"id": "ch_1"})


def test_a_write_that_raises_is_reported_and_leaves_the_record(engine):
    make_unknown(engine, "a")
    plan = engine.plan_resolution("a", "not_applied")

    def down(*_: object, **__: object) -> bool:
        raise StoreError("connection refused")

    engine.store.release_unknown = down
    result = engine.apply_reconciliation(plan)
    assert result.failed == [("a", "StoreError: connection refused")]
    assert engine.lookup("a").state is State.UNKNOWN


# -- justonce resolve ---------------------------------------------------------


@pytest.fixture
def cli(monkeypatch, engine, capsys):
    """Run the command against `engine`; returns (exit code, stdout, stderr)."""
    module = types.ModuleType("resolve_app")
    module.engine = engine
    monkeypatch.setitem(sys.modules, "resolve_app", module)

    def run(*args: str) -> tuple[int, str, str]:
        out = io.StringIO()
        code = main(["resolve", "--engine", "resolve_app:engine", *args], out=out)
        return code, out.getvalue(), capsys.readouterr().err

    return run


def test_the_default_is_a_dry_run(engine, cli):
    make_unknown(engine, "a")
    before = engine.lookup("a")

    code, out, err = cli("a", "--not-applied")

    assert code == 0
    assert out.startswith("a\trelease\tnot_applied\tseen=")
    assert "will run the effect" in err and "dry run: nothing written" in err
    assert engine.lookup("a") == before


def test_applied_with_a_response(engine, cli):
    make_unknown(engine, "a")
    code, _, err = cli("a", "--applied", "--response", '{"id": "ch_1"}', "--apply")
    assert code == 0 and "applied: completed=1 released=0" in err
    assert engine.run("a", lambda: pytest.fail("ran again")).value == {"id": "ch_1"}


def test_applied_with_no_response_says_what_a_retry_gets(engine, cli):
    make_unknown(engine, "a")
    code, _, err = cli("a", "--applied")
    assert code == 0 and "will get None back" in err


def test_not_applied_releases(engine, cli):
    make_unknown(engine, "a")
    code, _, err = cli("a", "--not-applied", "--apply")
    assert code == 0 and "released=1" in err
    assert engine.lookup("a") is None


def test_the_seen_value_from_the_dry_run_is_accepted(engine, cli):
    make_unknown(engine, "a")
    seen = re.search(r"--apply --seen (\S+)", cli("a", "--not-applied")[2]).group(1)
    assert cli("a", "--not-applied", "--apply", "--seen", seen)[0] == 0
    assert engine.lookup("a") is None


def test_an_answer_given_after_the_key_was_retried_is_refused(engine, cli):
    """Checked in the morning, applied in the afternoon, retried in between."""
    make_unknown(engine, "a")
    seen = re.search(r"--apply --seen (\S+)", cli("a", "--not-applied")[2]).group(1)
    engine.store.fail("a", terminal=False)
    time.sleep(0.01)
    make_unknown(engine, "a")

    code, out, err = cli("a", "--not-applied", "--apply", "--seen", seen)

    assert code == 1 and out == "" and "changed since you looked" in err
    assert engine.lookup("a").state is State.UNKNOWN


def test_a_record_that_changes_during_apply_exits_one(engine, cli, monkeypatch):
    make_unknown(engine, "a")
    monkeypatch.setattr(engine.store, "release_unknown", lambda *_, **__: False)
    code, _, err = cli("a", "--not-applied", "--apply")
    assert code == 1 and "changed after it was read; nothing written" in err


@pytest.mark.parametrize("state", ["succeeded", "in_progress"])
def test_a_record_that_is_not_unknown_exits_one(engine, cli, state):
    engine.store.claim("a", HASH, 60)
    if state == "succeeded":
        engine.store.complete("a", "real")
    before = engine.lookup("a")
    code, out, err = cli("a", "--not-applied", "--apply")
    assert code == 1 and out == "" and f"is {state}, not unknown" in err
    assert engine.lookup("a") == before


def test_a_missing_key_exits_one(cli):
    code, _, err = cli("nope", "--applied", "--apply")
    assert code == 1 and "no record for 'nope'" in err


@pytest.mark.parametrize("bad", ["{nope", "", "NaN", "[Infinity]", "1e999"])
def test_a_response_that_is_not_json_exits_two(engine, cli, bad):
    make_unknown(engine, "a")
    code, _, err = cli("a", "--applied", "--response", bad, "--apply")
    assert code == 2 and "--response is not JSON" in err
    assert engine.lookup("a").state is State.UNKNOWN


def test_a_response_with_not_applied_exits_two(engine, cli):
    make_unknown(engine, "a")
    code, _, err = cli("a", "--not-applied", "--response", "{}", "--apply")
    assert code == 2 and "--response goes with --applied" in err
    assert engine.lookup("a").state is State.UNKNOWN


@pytest.mark.parametrize("flags", [[], ["--applied", "--not-applied"]])
def test_exactly_one_answer_is_required(engine, cli, flags):
    make_unknown(engine, "a")
    with pytest.raises(SystemExit) as stopped:
        cli("a", *flags, "--apply")
    assert stopped.value.code == 2
    assert engine.lookup("a").state is State.UNKNOWN


def test_an_unreachable_store_exits_two(engine, cli, monkeypatch):
    def down(_key: str) -> None:
        raise StoreError("connection refused")

    monkeypatch.setattr(engine.store, "lookup", down)
    code, _, err = cli("a", "--applied")
    assert code == 2 and "connection refused" in err


def test_an_engine_that_cannot_resolve_exits_two(cli, monkeypatch):
    monkeypatch.setattr(sys.modules["resolve_app"], "engine", object())
    code, _, err = cli("a", "--applied")
    assert code == 2 and "plan_resolution" in err
