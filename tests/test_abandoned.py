"""Claims whose holder died and nobody came back for.

A worker killed mid-effect (OOM, SIGKILL, a deploy) leaves its record
IN_PROGRESS. Nothing writes UNKNOWN, because the process that would have
written it is gone. If a retry arrives, it reclaims the key once the lease
expires. If none ever does, the record sits there: `unresolved` lists only
UNKNOWN, `sweep` never deletes IN_PROGRESS, and the effect may have run.
`abandoned` is the list of those.
"""

from __future__ import annotations

import io
import sys
import time
import types

import pytest

from justonce import Idempotent, State
from justonce.cli import main
from justonce.errors import UnsupportedByStore
from justonce.stores.memory import MemoryStore
from justonce.stores.sqlite import SqliteStore


@pytest.fixture(params=["memory", "sqlite"])
def store(request):
    return MemoryStore() if request.param == "memory" else SqliteStore(":memory:")


def _died_holding(store, key: str, *, expired_seconds_ago: float = 1.0) -> None:
    """A claim whose holder died: IN_PROGRESS, lease already over."""
    store.claim(key, "h", -expired_seconds_ago)


def test_a_claim_whose_holder_died_is_listed(store):
    engine = Idempotent(store=store)
    _died_holding(store, "charge:order_1")

    assert [r.key for r in engine.abandoned()] == ["charge:order_1"]
    (record,) = engine.abandoned()
    assert record.state is State.IN_PROGRESS


def test_unresolved_does_not_see_it_which_is_why_this_exists(store):
    engine = Idempotent(store=store)
    _died_holding(store, "charge:order_1")

    assert engine.unresolved() == []
    assert engine.oldest_unresolved_age() is None
    assert len(engine.abandoned()) == 1


def test_a_live_claim_is_not_abandoned(store):
    engine = Idempotent(store=store)
    store.claim("charge:order_1", "h", 3600)

    assert engine.abandoned() == []


def test_only_in_progress_records_are_listed(store):
    engine = Idempotent(store=store)
    _died_holding(store, "dead")
    # Terminal and past its retention, so only the state tells it apart: it is
    # waiting for `sweep`, and its outcome is known.
    store.claim("done", "h", -1)
    store.complete("done", {"ok": True}, retention_seconds=-60)
    store.claim("unknown", "h", -1)
    store.mark_unknown("unknown")

    assert [r.key for r in engine.abandoned()] == ["dead"]


def test_a_reclaimed_key_is_no_longer_abandoned(store):
    engine = Idempotent(store=store)
    _died_holding(store, "k")
    assert store.claim("k", "h", 3600).won

    assert engine.abandoned() == []


def test_expired_for_skips_leases_that_only_just_ran_out(store):
    """A lease that ran out a second ago may belong to a retry about to land."""
    engine = Idempotent(store=store)
    _died_holding(store, "recent", expired_seconds_ago=1)
    _died_holding(store, "old", expired_seconds_ago=7200)

    assert [r.key for r in engine.abandoned(expired_for=3600)] == ["old"]
    assert sorted(r.key for r in engine.abandoned()) == ["old", "recent"]


def test_a_negative_expired_for_is_refused(store):
    with pytest.raises(ValueError):
        Idempotent(store=store).abandoned(expired_for=-1)


def test_live_claims_ahead_of_it_do_not_hide_it(store):
    """Filtering one page would report an empty list behind a busy queue."""
    engine = Idempotent(store=store)
    for i in range(250):
        store.claim(f"live_{i:03}", "h", 3600)
    time.sleep(0.01)
    _died_holding(store, "dead")

    assert [r.key for r in engine.abandoned(limit=1)] == ["dead"]


def test_the_limit_is_honoured(store):
    engine = Idempotent(store=store)
    for key in ("a", "b", "c"):
        _died_holding(store, key)

    assert len(engine.abandoned(limit=2)) == 2


def test_a_tenant_sees_only_its_own(store):
    a = Idempotent(store=store, namespace="tenant-a")
    b = Idempotent(store=store, namespace="tenant-b")
    _died_holding(store, "tenant-a:order_1")
    _died_holding(store, "tenant-b:order_1")
    _died_holding(store, "tenant-b:order_2")

    assert [r.key for r in a.abandoned()] == ["order_1"]
    assert sorted(r.key for r in b.abandoned()) == ["order_1", "order_2"]
    assert len(Idempotent(store=store).abandoned()) == 3


def test_expiry_is_judged_on_the_stores_clock_not_the_callers():
    """A host running an hour fast must not call a live claim abandoned."""
    store = SqliteStore(":memory:")
    engine = Idempotent(store=store)
    store.claim("k", "h", 60)

    real = time.time
    try:
        time.time = lambda: real() + 3600
        assert engine.abandoned() == []
    finally:
        time.time = real


def test_a_store_without_query_support_raises_rather_than_returning_nothing():
    class Bare:
        def now(self) -> float:
            return 0.0

    with pytest.raises(UnsupportedByStore):
        Idempotent(store=Bare()).abandoned()  # type: ignore[arg-type]


# -- the command ---------------------------------------------------------------


def _install(monkeypatch: pytest.MonkeyPatch, name: str, engine: object) -> None:
    module = types.ModuleType(name)
    module.engine = engine  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, module)


def test_the_command_lists_abandoned_claims(monkeypatch, capsys):
    store = MemoryStore()
    _died_holding(store, "charge:order_1", expired_seconds_ago=120)
    store.claim("charge:order_2", "h", 3600)
    _install(monkeypatch, "abandoned_app", Idempotent(store=store))
    out = io.StringIO()

    assert main(["abandoned", "--engine", "abandoned_app:engine"], out=out) == 0

    body = out.getvalue()
    assert "charge:order_1\tin_progress\tattempts=1\tlease_expired=120s ago" in body
    assert "charge:order_2" not in body
    assert "1 abandoned claim(s)" in capsys.readouterr().err


def test_the_command_honours_expired_for(monkeypatch):
    store = MemoryStore()
    _died_holding(store, "recent", expired_seconds_ago=5)
    _install(monkeypatch, "abandoned_recent", Idempotent(store=store))
    out = io.StringIO()

    assert main(
        ["abandoned", "--engine", "abandoned_recent:engine", "--expired-for", "15m"], out=out
    ) == 0
    assert out.getvalue() == ""


def test_the_command_refuses_a_duration_it_does_not_understand(monkeypatch, capsys):
    _install(monkeypatch, "abandoned_bad", Idempotent(store=MemoryStore()))
    out = io.StringIO()

    assert main(
        ["abandoned", "--engine", "abandoned_bad:engine", "--expired-for", "1hr"], out=out
    ) == 2
    assert out.getvalue() == ""
    assert "30s, 15m, 1h, 7d" in capsys.readouterr().err


def test_the_command_says_when_the_store_cannot_answer(monkeypatch, capsys):
    class Bare:
        def now(self) -> float:
            return 0.0

    _install(monkeypatch, "abandoned_bare", Idempotent(store=Bare()))  # type: ignore[arg-type]

    assert main(["abandoned", "--engine", "abandoned_bare:engine"], out=io.StringIO()) == 2
    assert "Bare" in capsys.readouterr().err


def test_the_command_refuses_a_store_named_in_place_of_the_engine(monkeypatch, capsys):
    _install(monkeypatch, "abandoned_store", MemoryStore())

    assert main(["abandoned", "--engine", "abandoned_store:engine"], out=io.StringIO()) == 2
    assert "abandoned()" in capsys.readouterr().err
