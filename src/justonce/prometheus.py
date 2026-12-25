"""Prometheus metrics for justonce.

    from prometheus_client import start_http_server
    from justonce import Idempotent
    from justonce.prometheus import LedgerCollector, PrometheusHooks

    engine = Idempotent(store, hooks=PrometheusHooks())
    LedgerCollector(engine)
    start_http_server(9100)

`PrometheusHooks` turns each `Hooks` event into a counter, and the effect's
duration into a histogram labelled `outcome="ok"` or `"error"`. It is a `Hooks`
subclass like `LoggingHooks` and `TracingHooks`, so the engine's guarantee
holds: a hook cannot change an outcome, and anything it raises is swallowed.

`LedgerCollector` exports the number the README says to alert on, the age of
the oldest unresolved outcome. A count of unknowns stays flat while a stuck
reconciliation gets older; the age moves every second. It is read from the
engine at scrape time, measured on the store's clock, and scoped to the
engine's namespace. A store that cannot answer sets `justonce_ledger_up` to 0
and leaves the age out, rather than failing the whole scrape.

**No key is ever a label.** A label per key is a new time series per request,
which takes down the Prometheus server, and keys often carry a customer or an
order id. The counters are totals per process; use `LoggingHooks` or
`TracingHooks` when you need to know which key.

`prometheus_client` is an optional extra (`pip install justonce[prometheus]`).
Nothing here imports it until a class is built.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from .hooks import Hooks

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .stores.base import Record

__all__ = ["LedgerCollector", "PrometheusHooks"]


def _client() -> Any:
    try:
        import prometheus_client
        import prometheus_client.core
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ImportError(
            "justonce.prometheus needs prometheus_client: pip install justonce[prometheus]"
        ) from exc
    return prometheus_client


class PrometheusHooks(Hooks):
    """Count idempotency decisions and time effects in Prometheus.

    Args:
        registry: where the metrics are registered. Defaults to
            `prometheus_client.REGISTRY`. Build one `PrometheusHooks` per
            registry and pass that instance to every engine; a second one on
            the same registry raises, because the names are already taken.
        prefix: the start of every metric name, `justonce` by default.
        buckets: histogram buckets for the effect duration, in seconds.
            `prometheus_client`'s defaults (5 ms to 10 s) when not given.
    """

    def __init__(
        self,
        registry: Any = None,
        *,
        prefix: str = "justonce",
        buckets: Sequence[float] | None = None,
    ) -> None:
        client = _client()
        if registry is None:
            registry = client.REGISTRY

        def counter(name: str, documentation: str) -> Any:
            return client.Counter(f"{prefix}_{name}", documentation, registry=registry)

        self._duplicates_suppressed = counter(
            "duplicates_suppressed",
            "Calls handed a recorded outcome instead of running the effect.",
        )
        self._legacy_duplicates_suppressed = counter(
            "legacy_duplicates_suppressed",
            "Keys the replaced dedup table had already applied (legacy=).",
        )
        self._claim_conflicts = counter(
            "claim_conflicts",
            "Claims lost to another caller holding or having held the key.",
        )
        self._key_reuse = counter(
            "key_reuse",
            "Keys that arrived again with a different payload. Never routine.",
        )
        self._unknown_recorded = counter(
            "unknown_recorded",
            "Effects that ran with an outcome that could not be recorded.",
        )
        self._ran_unguarded = counter(
            "ran_unguarded",
            "Effects run with no claim because the store was down (FAIL_OPEN).",
        )
        self._lease_lost = counter(
            "lease_lost",
            "Effects still running when they stopped holding their key (renew_for_seconds).",
        )
        extra: dict[str, Any] = {} if buckets is None else {"buckets": tuple(buckets)}
        self.effect_duration = client.Histogram(
            f"{prefix}_effect_duration_seconds",
            "How long effects took, by whether they raised.",
            ["outcome"],
            registry=registry,
            **extra,
        )
        # Both series exist from the start, so a rate over `error` reads 0
        # rather than having no data until the first failure.
        self._ok = self.effect_duration.labels(outcome="ok")
        self._error = self.effect_duration.labels(outcome="error")

    # Counters live under private names: an attribute called `key_reuse` would
    # hide the hook method of the same name, and `emit` would call the counter.

    def duplicate_suppressed(self, key: str, record: Record) -> None:
        self._duplicates_suppressed.inc()

    def legacy_duplicate_suppressed(self, key: str) -> None:
        self._legacy_duplicates_suppressed.inc()

    def claim_conflict(self, key: str) -> None:
        self._claim_conflicts.inc()

    def key_reuse(self, key: str) -> None:
        self._key_reuse.inc()

    def unknown_recorded(self, key: str) -> None:
        self._unknown_recorded.inc()

    def ran_unguarded(self, key: str) -> None:
        self._ran_unguarded.inc()

    def lease_lost(self, key: str) -> None:
        self._lease_lost.inc()

    def effect_finished(self, key: str, duration_seconds: float, ok: bool) -> None:
        (self._ok if ok else self._error).observe(max(duration_seconds, 0.0))


class LedgerCollector:
    """Export the age of the oldest unresolved outcome, read at scrape time.

    Args:
        engine: the engine whose ledger to read. A namespaced engine reports
            its own tenant's backlog only.
        registry: where it registers itself on construction. Defaults to
            `prometheus_client.REGISTRY`.
        prefix: the start of every metric name, `justonce` by default.
        register: `False` to skip registering, for callers that do it
            themselves.

    Exports `<prefix>_oldest_unresolved_age_seconds`, 0 when nothing is
    unresolved, and `<prefix>_ledger_up`, 0 when the store could not be read.
    Alert on the age; alert separately on `ledger_up == 0`, because while the
    store is unreadable the age is not exported at all.
    """

    def __init__(
        self,
        engine: Any,
        registry: Any = None,
        *,
        prefix: str = "justonce",
        register: bool = True,
    ) -> None:
        self._client = _client()
        self.engine = engine
        self._age_name = f"{prefix}_oldest_unresolved_age_seconds"
        self._up_name = f"{prefix}_ledger_up"
        if register:
            (self._client.REGISTRY if registry is None else registry).register(self)

    def describe(self) -> Iterator[Any]:
        # Names only, so registering does not query the store.
        yield self._age_family()
        yield self._up_family()

    def collect(self) -> Iterator[Any]:
        age_family = self._age_family()
        up_family = self._up_family()
        try:
            age = self.engine.oldest_unresolved_age()
        except Exception:
            # The scrape carries every other metric in the process; one store
            # being down must not take them all with it.
            up_family.add_metric([], 0.0)
            yield up_family
            return
        age_family.add_metric([], 0.0 if age is None else float(age))
        up_family.add_metric([], 1.0)
        yield age_family
        yield up_family

    def _age_family(self) -> Any:
        return self._client.core.GaugeMetricFamily(
            self._age_name,
            "Seconds since the oldest unresolved (UNKNOWN) outcome was written; 0 when none.",
        )

    def _up_family(self) -> Any:
        return self._client.core.GaugeMetricFamily(
            self._up_name,
            "1 when the ledger could be read for this scrape, 0 when it could not.",
        )
