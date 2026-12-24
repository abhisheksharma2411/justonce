"""Resolving one UNKNOWN record from an operator's own answer: `justonce resolve`."""

from __future__ import annotations

import io
import json
import sys
import types

import pytest

from justonce.cli import main
from justonce.core import Idempotent
from justonce.reconcile import Action, Outcome
from justonce.stores.base import State
from justonce.stores.memory import MemoryStore


@pytest.fixture
def engine():
    return Idempotent(store=MemoryStore())


def make_unknown(engine, *keys):
    """Produce UNKNOWN the way production does: effect ran, outcome write died."""
    store = engine.store
    real = store.complete

    def exploding(*_: object, **__: object) -> None:
        raise RuntimeError("process died before the outcome was written")

    store.complete = exploding  # type: ignore[method-assign]
    for key in keys:
        with pytest.raises(RuntimeError):
            engine.run(key, lambda: {"charged": True})
    store.complete = real  # type: ignore[method-assign]


# -- engine.plan_resolution ---------------------------------------------------


def test_planning_a_resolution_writes_nothing(engine):
    make_unknown(engine, "a")

    plan = engine.plan_resolution("a", Outcome.APPLIED, {"id": "ch_1"})

    assert [(s.key, s.action) for s in plan.steps] == [("a", Action.COMPLETE)]
    assert engine.lookup("a").state is State.UNKNOWN


def test_applied_completes_the_record_and_replays_the_given_response(engine):
    make_unknown(engine, "a")

    applied = engine.apply_reconciliation(engine.plan_resolution("a", Outcome.APPLIED, {"id": "ch_1"}))

    assert applied.completed == 1
    assert engine.lookup("a").state is State.SUCCEEDED
    result = engine.run("a", lambda: {"id": "second charge"})
    assert result.value == {"id": "ch_1"}
    assert not result.executed, "a resolved key replays; the effect must not run again"


def test_not_applied_releases_the_key_so_a_retry_runs(engine):
    make_unknown(engine, "a")

    applied = engine.apply_reconciliation(engine.plan_resolution("a", Outcome.NOT_APPLIED))

    assert applied.released == 1
    result = engine.run("a", lambda: "ran")
    assert result.executed and result.value == "ran"


@pytest.mark.parametrize("state", ["succeeded", "in_progress"])
def test_a_record_that_is_not_unknown_is_refused(engine, state):
    if state == "succeeded":
        engine.run("a", lambda: {"id": "real"})
    else:
        engine.store.claim("a", "h", 60)

    with pytest.raises(ValueError, match=f"is {state}, not unknown"):
        engine.plan_resolution("a", Outcome.NOT_APPLIED)
    assert engine.lookup("a").state.value == state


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


def test_a_record_resolved_between_plan_and_apply_is_left_alone(engine):
    make_unknown(engine, "a")
    plan = engine.plan_resolution("a", Outcome.NOT_APPLIED)
    engine.store.complete("a", {"id": "real"}, retention_seconds=3600)

    applied = engine.apply_reconciliation(plan)

    assert applied.stale == ["a"]
    assert engine.lookup("a").state is State.SUCCEEDED


def test_resolution_is_namespaced():
    store = MemoryStore()
    tenant_a = Idempotent(store=store, namespace="tenant-a")
    tenant_b = Idempotent(store=store, namespace="tenant-b")
    make_unknown(tenant_a, "order_1")

    with pytest.raises(LookupError):
        tenant_b.plan_resolution("order_1", Outcome.NOT_APPLIED)
    tenant_a.apply_reconciliation(tenant_a.plan_resolution("order_1", Outcome.NOT_APPLIED))
    assert tenant_a.lookup("order_1") is None or tenant_a.lookup("order_1").state is not State.UNKNOWN


# -- justonce resolve -----------------------------------------------------------


def _install(monkeypatch, engine):
    module = types.ModuleType("resolve_app")
    module.engine = engine  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "resolve_app", module)


def test_resolve_defaults_to_a_dry_run(monkeypatch, engine, capsys):
    make_unknown(engine, "a")
    _install(monkeypatch, engine)
    out = io.StringIO()

    code = main(["resolve", "--engine", "resolve_app:engine", "a", "--not-applied"], out=out)

    assert code == 0
    assert engine.lookup("a").state is State.UNKNOWN
    assert "a\trelease\tnot_applied" in out.getvalue()
    assert "dry run: nothing written" in capsys.readouterr().err


def test_resolve_applied_with_a_response(monkeypatch, engine, capsys):
    make_unknown(engine, "a")
    _install(monkeypatch, engine)

    code = main(
        ["resolve", "--engine", "resolve_app:engine", "a", "--applied",
         "--response", json.dumps({"id": "ch_1"}), "--apply"],
        out=io.StringIO(),
    )

    assert code == 0
    assert engine.lookup("a").state is State.SUCCEEDED
    assert engine.run("a", lambda: None).value == {"id": "ch_1"}
    assert "applied: completed=1 released=0" in capsys.readouterr().err


def test_resolve_refuses_a_completed_record_without_writing(monkeypatch, engine, capsys):
    engine.run("a", lambda: {"id": "real"})
    _install(monkeypatch, engine)

    code = main(
        ["resolve", "--engine", "resolve_app:engine", "a", "--not-applied", "--apply"],
        out=io.StringIO(),
    )

    assert code == 1
    assert engine.lookup("a").state is State.SUCCEEDED
    assert "is succeeded, not unknown" in capsys.readouterr().err


def test_resolve_exits_one_for_a_missing_key(monkeypatch, engine, capsys):
    _install(monkeypatch, engine)

    code = main(["resolve", "--engine", "resolve_app:engine", "nope", "--applied"], out=io.StringIO())

    assert code == 1
    assert "no record" in capsys.readouterr().err


def test_resolve_rejects_a_response_that_is_not_json(monkeypatch, engine, capsys):
    make_unknown(engine, "a")
    _install(monkeypatch, engine)

    code = main(
        ["resolve", "--engine", "resolve_app:engine", "a", "--applied", "--response", "{nope", "--apply"],
        out=io.StringIO(),
    )

    assert code == 2
    assert engine.lookup("a").state is State.UNKNOWN
    assert "--response is not JSON" in capsys.readouterr().err


def test_resolve_needs_exactly_one_answer(monkeypatch, engine):
    _install(monkeypatch, engine)
    with pytest.raises(SystemExit):
        main(["resolve", "--engine", "resolve_app:engine", "a"], out=io.StringIO())
    with pytest.raises(SystemExit):
        main(["resolve", "--engine", "resolve_app:engine", "a", "--applied", "--not-applied"], out=io.StringIO())
