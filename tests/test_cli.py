"""Tests for the `justonce` console script (#45)."""

from __future__ import annotations

import io
import sys
import types

import pytest

from justonce.cli import EngineLoadError, load_engine, main


class FakeEngine:
    """Minimal stand-in: the CLI only needs sweep() and oldest_unresolved_age()."""

    def __init__(self, removed: int = 0, age: float | None = None) -> None:
        self._removed = removed
        self._age = age
        self.swept = 0

    def sweep(self) -> int:
        self.swept += 1
        return self._removed

    def oldest_unresolved_age(self) -> float | None:
        return self._age


def _install(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> None:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


def test_sweep_reports_the_count_and_the_unresolved_age(monkeypatch):
    engine = FakeEngine(removed=7, age=125.4)
    _install(monkeypatch, "fake_app", engine=engine)
    out = io.StringIO()

    assert main(["sweep", "--engine", "fake_app:engine"], out=out) == 0

    assert engine.swept == 1
    assert "swept 7 record(s)" in out.getvalue()
    # Reported beside the count on purpose: a healthy-looking removal count can
    # sit in front of a backlog sweep is forbidden to touch.
    assert "oldest unresolved: 125s" in out.getvalue()


def test_no_unresolved_backlog_reads_as_none_not_zero(monkeypatch):
    # "0s" would mean something was written this instant, which is the opposite
    # of an empty backlog.
    _install(monkeypatch, "fake_empty", engine=FakeEngine(removed=0, age=None))
    out = io.StringIO()

    assert main(["sweep", "--engine", "fake_empty:engine"], out=out) == 0
    assert "oldest unresolved: none" in out.getvalue()


@pytest.mark.parametrize(
    "target",
    ["no_colon", "too:many:colons", ":missing_module", "missing_attr:"],
)
def test_a_malformed_target_is_rejected_with_its_shape(target):
    with pytest.raises(EngineLoadError) as excinfo:
        load_engine(target)
    assert "package.module:attribute" in str(excinfo.value)


def test_an_unimportable_module_names_the_module(monkeypatch):
    with pytest.raises(EngineLoadError) as excinfo:
        load_engine("justonce_no_such_module:engine")
    assert "justonce_no_such_module" in str(excinfo.value)


def test_a_missing_attribute_names_the_attribute(monkeypatch):
    _install(monkeypatch, "fake_bare")
    with pytest.raises(EngineLoadError) as excinfo:
        load_engine("fake_bare:engine")
    assert "engine" in str(excinfo.value)


def test_pointing_at_something_that_is_not_an_engine_says_so(monkeypatch):
    _install(monkeypatch, "fake_wrong", engine="a string")
    with pytest.raises(EngineLoadError) as excinfo:
        load_engine("fake_wrong:engine")
    assert "point this at a justonce engine" in str(excinfo.value)


def test_pointing_at_a_store_is_rejected_rather_than_crashing(monkeypatch):
    # Found by running the real command: a Store has `sweep` too, so a guard
    # that checked only that accepted the store and then died on an unbound
    # `MemoryStore.sweep() missing 1 required positional argument` traceback
    # from inside cron. `oldest_unresolved_age` is what separates them.
    from justonce.stores.memory import MemoryStore

    _install(monkeypatch, "fake_store_mod", store=MemoryStore(), cls=MemoryStore)

    for attribute in ("store", "cls"):
        with pytest.raises(EngineLoadError) as excinfo:
            load_engine(f"fake_store_mod:{attribute}")
        assert "oldest_unresolved_age" in str(excinfo.value)
        assert "not at a store" in str(excinfo.value)


def test_attributes_that_are_not_callable_are_rejected(monkeypatch):
    # `callable()` rather than `hasattr()`: a config object carrying a `sweep`
    # value would otherwise pass the guard and fail at the call, which is the
    # same class of late failure the store case produced.
    class NotAnEngine:
        sweep = "nightly"
        oldest_unresolved_age = None

    _install(monkeypatch, "fake_not_callable", engine=NotAnEngine())
    with pytest.raises(EngineLoadError) as excinfo:
        load_engine("fake_not_callable:engine")
    assert "sweep" in str(excinfo.value)


def test_a_real_engine_is_accepted():
    # The other side of the guard: it must not reject the thing it exists for.
    import sys
    import types

    from justonce import Idempotent
    from justonce.stores.memory import MemoryStore

    module = types.ModuleType("fake_real_engine")
    module.engine = Idempotent(MemoryStore())
    sys.modules["fake_real_engine"] = module
    try:
        assert load_engine("fake_real_engine:engine") is module.engine
    finally:
        del sys.modules["fake_real_engine"]


def test_a_bad_target_exits_non_zero_without_sweeping(monkeypatch, capsys):
    engine = FakeEngine(removed=3)
    _install(monkeypatch, "fake_guard", engine=engine)
    out = io.StringIO()

    assert main(["sweep", "--engine", "fake_guard:nope"], out=out) == 2

    assert engine.swept == 0
    assert "justonce sweep:" in capsys.readouterr().err


# ─── unresolved / inspect (#23) ──────────────────────────────────────────────


def _engine_with(tmp_path):
    from justonce import Idempotent
    from justonce.stores.memory import MemoryStore

    engine = Idempotent(MemoryStore())
    engine.store.claim("order_1", "h1", 60)
    engine.store.mark_unknown("order_1")
    engine.store.claim("order_2", "h2", 60)
    engine.store.complete("order_2", {"id": "ch_2"}, retention_seconds=3600)
    return engine


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("90", 90), ("30s", 30), ("15m", 900), ("1h", 3600), ("7d", 604800), ("1.5h", 5400)],
)
def test_durations_parse(text, seconds):
    from justonce.cli import parse_duration

    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["1hr", "", "abc", "h", "-1h"])
def test_a_duration_that_is_not_understood_is_refused_not_guessed(text):
    # An operator typing `1hr` mid-incident must be told, not handed one second
    # and an empty list that reads like good news.
    from justonce.cli import parse_duration

    with pytest.raises(ValueError):
        parse_duration(text)


def test_unresolved_lists_only_unknown_records(monkeypatch, tmp_path, capsys):
    _install(monkeypatch, "recon_mod", engine=_engine_with(tmp_path))
    out = io.StringIO()

    assert main(["unresolved", "--engine", "recon_mod:engine"], out=out) == 0

    body = out.getvalue()
    assert "order_1" in body          # UNKNOWN
    assert "order_2" not in body      # SUCCEEDED is not reconciliation's problem
    # Count on stderr so stdout stays pipeable.
    assert "1 unresolved record(s)" in capsys.readouterr().err


def _store_two_hours_ahead():
    """A MemoryStore whose clock reads two hours after the one it writes with.

    Every record in it looks two hours old to anything that asks the store for
    the time, which is how the engine measures `older_than`. That ages records
    without sleeping and without editing them.
    """
    import time

    from justonce.stores.memory import MemoryStore

    store = MemoryStore()
    store.now = lambda: time.time() + 7200  # type: ignore[method-assign]
    return store


def _aged_engine():
    from justonce import Idempotent

    engine = Idempotent(_store_two_hours_ahead())
    engine.store.claim("order_1", "h1", 60)
    engine.store.mark_unknown("order_1")
    return engine


def test_older_than_lists_records_past_the_window_and_hides_fresh_ones(monkeypatch):
    # Both halves. The old version of this test checked only that a fresh
    # record was hidden, which an `--older-than` that hid everything also did:
    # the CLI passed 3600 and every store read it as a timestamp in 1970.
    _install(monkeypatch, "recon_aged", engine=_aged_engine())

    out = io.StringIO()
    assert main(
        ["unresolved", "--engine", "recon_aged:engine", "--older-than", "1h"], out=out
    ) == 0
    assert "order_1" in out.getvalue(), "a record two hours old was hidden by --older-than 1h"

    out = io.StringIO()
    assert main(
        ["unresolved", "--engine", "recon_aged:engine", "--older-than", "3h"], out=out
    ) == 0
    assert out.getvalue() == "", "a record two hours old was listed by --older-than 3h"


def test_a_bad_duration_exits_two_without_listing(monkeypatch, tmp_path, capsys):
    _install(monkeypatch, "recon_bad", engine=_engine_with(tmp_path))
    out = io.StringIO()

    assert main(
        ["unresolved", "--engine", "recon_bad:engine", "--older-than", "1hr"], out=out
    ) == 2
    assert out.getvalue() == ""
    assert "30s, 15m, 1h, 7d" in capsys.readouterr().err


def test_inspect_prints_the_record(monkeypatch, tmp_path):
    _install(monkeypatch, "inspect_mod", engine=_engine_with(tmp_path))
    out = io.StringIO()

    assert main(["inspect", "--engine", "inspect_mod:engine", "order_2"], out=out) == 0

    body = out.getvalue()
    assert "state:        succeeded" in body
    assert "has_response: True" in body


def test_inspect_exits_one_for_a_missing_key(monkeypatch, tmp_path, capsys):
    # A script must be able to tell "no such key" from "the key is fine"
    # without parsing text, so this is 1 rather than 0.
    _install(monkeypatch, "inspect_missing", engine=_engine_with(tmp_path))
    out = io.StringIO()

    assert main(["inspect", "--engine", "inspect_missing:engine", "nope"], out=out) == 1
    assert out.getvalue() == ""
    assert "no record for" in capsys.readouterr().err


def test_inspect_is_namespaced(monkeypatch):
    # A per-tenant engine must not read another tenant's record by guessing the
    # stored key, which is the boundary `unresolved` already enforces for lists.
    from justonce import Idempotent
    from justonce.stores.memory import MemoryStore

    engine = Idempotent(MemoryStore(), namespace="tenant")
    engine.store.claim("tenant:k1", "h", 60)
    _install(monkeypatch, "ns_mod", engine=engine)

    out = io.StringIO()
    assert main(["inspect", "--engine", "ns_mod:engine", "k1"], out=out) == 0
    assert "key:          k1" in out.getvalue()

    # The stored form must not resolve.
    assert main(["inspect", "--engine", "ns_mod:engine", "tenant:k1"], out=io.StringIO()) == 1


def test_sweep_does_not_demand_methods_it_never_calls(monkeypatch):
    # Requiring every method any subcommand might want would reject a
    # legitimate minimal engine from a command that never calls them.
    _install(monkeypatch, "minimal_mod", engine=FakeEngine(removed=1))
    out = io.StringIO()
    assert main(["sweep", "--engine", "minimal_mod:engine"], out=out) == 0


# -- reconcile (#23) ---------------------------------------------------------


class _ReconEngine:
    """Engine stand-in for the reconcile command."""

    def __init__(self, plan, applied=None):
        self._plan = plan
        self._applied = applied
        self.planned = 0
        self.applied_calls = 0
        self.older_than = "not called"

    def unresolved(self, **_):  # pragma: no cover - load_engine only checks callable
        return []

    def now(self):
        return 0.0

    def lookup(self, key):  # pragma: no cover - same
        return None

    def plan_reconciliation(self, provider, *, older_than=None, limit=100):
        self.planned += 1
        self.older_than = older_than
        return self._plan

    def apply_reconciliation(self, plan):
        self.applied_calls += 1
        return self._applied


class _Provider:
    def outcome_for(self, record):  # pragma: no cover - never called by the stub
        raise AssertionError("not reached")


def _plan_of(*steps):
    from justonce.reconcile import Plan

    return Plan(steps=list(steps))


def _step(key, action, outcome=None, error=None):
    from justonce.reconcile import Step
    from justonce.stores.base import State

    return Step(key=key, state=State.UNKNOWN, outcome=outcome, action=action, error=error)


def test_reconcile_defaults_to_a_dry_run(monkeypatch, capsys):
    """No --apply means nothing is written, whatever the plan says."""
    from justonce.reconcile import Action, Outcome

    plan = _plan_of(_step("a", Action.COMPLETE, Outcome.APPLIED))
    engine = _ReconEngine(plan)
    _install(monkeypatch, "recon_app", engine=engine, provider=_Provider())
    out = io.StringIO()

    code = main(
        ["reconcile", "--engine", "recon_app:engine", "--provider", "recon_app:provider"],
        out=out,
    )

    assert code == 0
    assert engine.planned == 1
    assert engine.applied_calls == 0, "a dry run must not apply anything"
    assert "dry run: nothing written" in capsys.readouterr().err
    assert "a\tcomplete\tapplied" in out.getvalue()


def test_reconcile_applies_only_when_asked(monkeypatch, capsys):
    from justonce.reconcile import Action, Applied, Outcome

    plan = _plan_of(_step("a", Action.COMPLETE, Outcome.APPLIED))
    engine = _ReconEngine(plan, applied=Applied(completed=1))
    _install(monkeypatch, "recon_app", engine=engine, provider=_Provider())

    code = main(
        [
            "reconcile",
            "--engine", "recon_app:engine",
            "--provider", "recon_app:provider",
            "--apply",
        ],
        out=io.StringIO(),
    )

    assert code == 0
    assert engine.applied_calls == 1
    assert "completed=1" in capsys.readouterr().err


def test_reconcile_exits_nonzero_when_a_write_failed(monkeypatch, capsys):
    """Some keys landing is not a successful run."""
    from justonce.reconcile import Action, Applied, Outcome

    plan = _plan_of(_step("a", Action.COMPLETE, Outcome.APPLIED))
    engine = _ReconEngine(plan, applied=Applied(completed=0, failed=[("a", "StoreError: down")]))
    _install(monkeypatch, "recon_app", engine=engine, provider=_Provider())

    code = main(
        [
            "reconcile",
            "--engine", "recon_app:engine",
            "--provider", "recon_app:provider",
            "--apply",
        ],
        out=io.StringIO(),
    )

    assert code == 1
    assert "failed: a: StoreError: down" in capsys.readouterr().err


def test_reconcile_rejects_a_provider_that_is_not_an_adapter(monkeypatch, capsys):
    """Pointing --provider at the engine is the likeliest mistake."""
    engine = _ReconEngine(_plan_of())
    _install(monkeypatch, "recon_app", engine=engine)

    code = main(
        ["reconcile", "--engine", "recon_app:engine", "--provider", "recon_app:engine"],
        out=io.StringIO(),
    )

    assert code == 2
    assert "outcome_for" in capsys.readouterr().err


def test_reconcile_parses_older_than(monkeypatch):
    engine = _ReconEngine(_plan_of())
    _install(monkeypatch, "recon_app", engine=engine, provider=_Provider())

    main(
        [
            "reconcile",
            "--engine", "recon_app:engine",
            "--provider", "recon_app:provider",
            "--older-than", "15m",
        ],
        out=io.StringIO(),
    )

    assert engine.older_than == 900.0


def test_reconcile_rejects_a_bad_duration(monkeypatch, capsys):
    engine = _ReconEngine(_plan_of())
    _install(monkeypatch, "recon_app", engine=engine, provider=_Provider())

    code = main(
        [
            "reconcile",
            "--engine", "recon_app:engine",
            "--provider", "recon_app:provider",
            "--older-than", "1hr",
        ],
        out=io.StringIO(),
    )

    assert code == 2
    assert "30s, 15m, 1h, 7d" in capsys.readouterr().err
