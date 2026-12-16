"""`older_than` on the engine is a window in seconds, measured on the store's clock.

The CLI's `--older-than 15m` and `plan_reconciliation(older_than=900)` both
mean "UNKNOWN for at least fifteen minutes". Every store reads its own
`older_than` as a point in time, so the engine converts once, here, with the
store's clock, the way `abandoned()` turns `expired_for` into a cutoff.
"""

from __future__ import annotations

import time

import pytest

from justonce import Idempotent
from justonce.namespacing import scoped
from justonce.stores.memory import MemoryStore


def _store_ahead_by(seconds: float) -> MemoryStore:
    store = MemoryStore()
    store.now = lambda: time.time() + seconds  # type: ignore[method-assign]
    return store


def _unknown(engine: Idempotent, key: str) -> None:
    stored = scoped(engine.namespace, key)
    engine.store.claim(stored, "h", 60)
    engine.store.mark_unknown(stored)


def test_a_record_older_than_the_window_is_listed():
    # The report, as reproduced: a record two seconds old, a one-second window.
    # Before the fix 1 reached the store as a timestamp in 1970 and nothing was
    # listed.
    engine = Idempotent(MemoryStore())
    _unknown(engine, "order_1")
    time.sleep(1.2)

    assert [r.key for r in engine.unresolved(older_than=1)] == ["order_1"]


def test_a_record_younger_than_the_window_is_not():
    engine = Idempotent(_store_ahead_by(7200))
    _unknown(engine, "order_1")

    assert engine.unresolved(older_than=3 * 3600) == []


def test_the_window_is_measured_on_the_stores_clock_not_the_callers():
    # The store's clock is two hours ahead of this process. Measured on this
    # process's clock the record is seconds old and a one-hour window hides it;
    # measured on the store's, which is what leases and `abandoned` use, it is
    # two hours old and listed.
    engine = Idempotent(_store_ahead_by(7200))
    _unknown(engine, "order_1")

    assert [r.key for r in engine.unresolved(older_than=3600)] == ["order_1"]
    assert engine.unresolved(older_than=3600 * 3) == []


def test_the_window_applies_to_a_namespaced_engine_too():
    # The namespaced path pages through the store itself, so it has its own
    # call to convert.
    store = _store_ahead_by(7200)
    tenant = Idempotent(store, namespace="t1")
    other = Idempotent(store, namespace="t2")
    _unknown(tenant, "order_1")
    _unknown(other, "order_2")

    assert [r.key for r in tenant.unresolved(older_than=3600)] == ["order_1"]
    assert tenant.unresolved(older_than=3 * 3600) == []


def test_no_window_still_lists_everything_unknown():
    engine = Idempotent(MemoryStore())
    _unknown(engine, "order_1")

    assert [r.key for r in engine.unresolved()] == ["order_1"]


def test_a_negative_window_is_refused():
    engine = Idempotent(MemoryStore())
    with pytest.raises(ValueError, match="older_than"):
        engine.unresolved(older_than=-1)


def test_a_timestamp_passed_as_the_window_is_refused_not_answered_with_nothing():
    # Before this fix the engine forwarded `older_than` untouched, so a caller
    # may have learned to pass `time.time() - 900`. As a window that is 56 years
    # and would list nothing, which reads as an empty queue. Say so instead.
    engine = Idempotent(MemoryStore())
    _unknown(engine, "order_1")

    with pytest.raises(ValueError, match="seconds"):
        engine.unresolved(older_than=time.time() - 900)


def test_reconciliation_uses_the_same_window():
    engine = Idempotent(_store_ahead_by(7200))
    _unknown(engine, "order_1")

    class Provider:
        def __init__(self) -> None:
            self.asked: list[str] = []

        def outcome_for(self, record):
            from justonce.reconcile import Outcome

            self.asked.append(record.key)
            return Outcome.UNRESOLVED, None

    provider = Provider()
    engine.plan_reconciliation(provider, older_than=3600)
    assert provider.asked == ["order_1"]
