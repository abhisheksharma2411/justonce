"""Prometheus metrics for the events `Hooks` reports, and the backlog age.

Driven through a real engine and the real `prometheus_client`, each test with
its own registry, so a counter wired to the wrong event shows up as the wrong
number rather than as a mock that was called.
"""

from __future__ import annotations

import time

import pytest

from justonce import Idempotent, KeyReuseError, OnStoreUnavailable, StoreError
from justonce.stores import MemoryStore, SqliteStore

prometheus_client = pytest.importorskip("prometheus_client")

from justonce.prometheus import LedgerCollector, PrometheusHooks  # noqa: E402

COUNTERS = (
    "justonce_duplicates_suppressed_total",
    "justonce_legacy_duplicates_suppressed_total",
    "justonce_claim_conflicts_total",
    "justonce_key_reuse_total",
    "justonce_unknown_recorded_total",
    "justonce_ran_unguarded_total",
)


@pytest.fixture
def registry():
    return prometheus_client.CollectorRegistry()


def _value(registry, name, **labels):
    return registry.get_sample_value(name, labels) or 0.0


def _counts(registry):
    return {name: _value(registry, name) for name in COUNTERS}


def _effects(registry, outcome):
    return _value(registry, "justonce_effect_duration_seconds_count", outcome=outcome)


def test_a_first_run_is_one_effect_and_nothing_else(registry):
    engine = Idempotent(MemoryStore(), hooks=PrometheusHooks(registry=registry))
    engine.run("charge:order_1", lambda: "ch_1")

    assert _effects(registry, "ok") == 1
    assert _effects(registry, "error") == 0
    assert set(_counts(registry).values()) == {0.0}


def test_a_replay_counts_as_a_suppressed_duplicate(registry):
    engine = Idempotent(MemoryStore(), hooks=PrometheusHooks(registry=registry))
    engine.run("charge:order_1", lambda: "ch_1")
    engine.run("charge:order_1", lambda: "ch_1")

    assert _value(registry, "justonce_duplicates_suppressed_total") == 1
    assert _value(registry, "justonce_claim_conflicts_total") == 1
    assert _effects(registry, "ok") == 1, "the replay did not run the effect"


def test_a_different_payload_counts_as_key_reuse(registry):
    engine = Idempotent(MemoryStore(), hooks=PrometheusHooks(registry=registry))
    engine.run("charge:order_1", lambda: "ch_1", payload={"amount": 500})
    with pytest.raises(KeyReuseError):
        engine.run("charge:order_1", lambda: "ch_2", payload={"amount": 9999})

    assert _value(registry, "justonce_key_reuse_total") == 1
    assert _value(registry, "justonce_duplicates_suppressed_total") == 0


def test_an_effect_that_raised_is_labelled_error(registry):
    engine = Idempotent(MemoryStore(), hooks=PrometheusHooks(registry=registry))

    def declined():
        raise RuntimeError("card declined")

    with pytest.raises(RuntimeError):
        engine.run("charge:order_1", declined)

    assert _effects(registry, "error") == 1
    assert _effects(registry, "ok") == 0


def test_an_outcome_that_could_not_be_written_counts_as_unknown(registry):
    store = MemoryStore()
    engine = Idempotent(store, hooks=PrometheusHooks(registry=registry))

    def disk_full(*_args, **_kwargs):
        raise StoreError("disk full")

    store.complete = disk_full  # type: ignore[method-assign]
    with pytest.raises(StoreError):
        engine.run("charge:order_1", lambda: "ch_1")

    assert _value(registry, "justonce_unknown_recorded_total") == 1


def test_running_with_no_claim_is_counted(registry):
    class Down(MemoryStore):
        def claim(self, *_args, **_kwargs):
            raise StoreError("connection refused")

    engine = Idempotent(
        Down(),
        hooks=PrometheusHooks(registry=registry),
        on_store_unavailable=OnStoreUnavailable.FAIL_OPEN,
    )
    engine.run("charge:order_1", lambda: "ch_1")

    assert _value(registry, "justonce_ran_unguarded_total") == 1


def test_a_legacy_hit_is_counted_apart_from_ledger_replays(registry):
    engine = Idempotent(
        MemoryStore(), hooks=PrometheusHooks(registry=registry), legacy=lambda key: True
    )
    engine.run("charge:order_1", lambda: "ch_1")

    assert _value(registry, "justonce_legacy_duplicates_suppressed_total") == 1
    assert _value(registry, "justonce_duplicates_suppressed_total") == 0


def test_no_key_ever_reaches_a_label(registry):
    """A label per key is a new time series per request, and keys carry customer ids."""
    engine = Idempotent(MemoryStore(), hooks=PrometheusHooks(registry=registry))
    engine.run("charge:customer-4242", lambda: "ch_1")
    engine.run("charge:customer-4242", lambda: "ch_1")

    # Not the digits alone: the scrape holds `_created` timestamps, and one of
    # them contains "4242" about once in 400 runs.
    assert "customer-" not in prometheus_client.generate_latest(registry).decode()


def test_the_prefix_names_the_metrics(registry):
    engine = Idempotent(
        MemoryStore(), hooks=PrometheusHooks(registry=registry, prefix="payments")
    )
    engine.run("k", lambda: 1)
    engine.run("k", lambda: 1)

    assert _value(registry, "payments_duplicates_suppressed_total") == 1
    assert _value(registry, "justonce_duplicates_suppressed_total") == 0


def test_buckets_can_be_set(registry):
    engine = Idempotent(
        MemoryStore(), hooks=PrometheusHooks(registry=registry, buckets=(0.5, 30.0))
    )
    engine.run("k", lambda: 1)

    assert _value(registry, "justonce_effect_duration_seconds_bucket", outcome="ok", le="30.0") == 1


# -- the backlog age, read at scrape time --------------------------------------


def test_an_empty_backlog_reads_as_zero(registry):
    LedgerCollector(Idempotent(MemoryStore()), registry=registry)

    assert _value(registry, "justonce_ledger_up") == 1
    assert registry.get_sample_value("justonce_oldest_unresolved_age_seconds") == 0


def test_the_age_of_the_oldest_unknown_is_exported(registry):
    store = SqliteStore(":memory:")
    store.claim("charge:order_1", "h", 60)
    store.mark_unknown("charge:order_1")
    time.sleep(0.05)
    LedgerCollector(Idempotent(store), registry=registry)

    age = registry.get_sample_value("justonce_oldest_unresolved_age_seconds")
    assert age is not None and 0.0 < age < 60


def test_the_age_is_measured_on_the_stores_clock(registry):
    """A scraper on a host an hour fast must not page anyone about an hour-old backlog."""
    store = SqliteStore(":memory:")
    store.claim("charge:order_1", "h", 60)
    store.mark_unknown("charge:order_1")
    LedgerCollector(Idempotent(store), registry=registry)

    real = time.time
    try:
        time.time = lambda: real() + 3600
        age = registry.get_sample_value("justonce_oldest_unresolved_age_seconds")
    finally:
        time.time = real
    assert age is not None and age < 60


def test_a_store_that_cannot_answer_does_not_break_the_scrape(registry):
    """The scrape carries every other metric too; it must still be served."""

    class Down(MemoryStore):
        def unresolved(self, **_kwargs):
            raise StoreError("connection refused")

    LedgerCollector(Idempotent(Down()), registry=registry)
    body = prometheus_client.generate_latest(registry).decode()

    assert _value(registry, "justonce_ledger_up") == 0
    assert "justonce_oldest_unresolved_age_seconds " not in body


def test_the_collector_is_scoped_to_the_engines_namespace(registry):
    store = MemoryStore()
    store.claim("tenant-b:order_1", "h", 60)
    store.mark_unknown("tenant-b:order_1")
    LedgerCollector(Idempotent(store, namespace="tenant-a"), registry=registry)

    assert registry.get_sample_value("justonce_oldest_unresolved_age_seconds") == 0


async def test_the_async_engine_reports_the_same_events(registry):
    from justonce import AsyncIdempotent

    engine = AsyncIdempotent(MemoryStore(), hooks=PrometheusHooks(registry=registry))

    async def charge():
        return "ch_1"

    await engine.run("charge:order_1", charge)
    await engine.run("charge:order_1", charge)

    assert _effects(registry, "ok") == 1
    assert _value(registry, "justonce_duplicates_suppressed_total") == 1
