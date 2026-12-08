"""What a claim costs on your store, measured on your store (#54).

Anyone putting this library in a payment path will ask what it adds to every
call before they agree to it. A number from someone else's laptop answers a
different question: the cost is almost entirely the round trips to the store,
so it depends on the database, the network between it and the caller, and the
driver — none of which a published table knows about. So this measures the
engine the application already built, against the store it already writes to.

Four phases, each the path a real caller takes:

* **first run** — a fresh key: claim, run a no-op effect, record the outcome.
  This is the overhead on every effect that actually happens.
* **replay** — the same keys again, each one a lost claim answered from the
  record. This is the common path in a retry storm and the one #54 calls out
  as unmeasured.
* **contended** — `workers` callers released at once on one key, `rounds`
  times. Latency per caller, and a count of how many ran the effect.
* **throughput** — `iterations` fresh keys spread over `workers` threads.

The contended phase is also a correctness check, and the run fails on it. A
store whose claim is a `SELECT` then an `INSERT` is fast, and a benchmark that
reported that speed without noticing every caller ran the effect would be
grading the wrong thing.

**Where the records go.** Under a namespace made fresh for each run
(`justonce-bench-<random>`), so no key the application owns can be read or
rewritten — a namespace cannot contain `:`, so its prefix cannot be produced by
an application key on a namespaced engine, and the random part keeps it off an
unnamespaced one. Every record is terminal with zero retention, which means
the next `justonce sweep` removes all of them and nothing else. The run itself
does not sweep: `sweep` is store-wide by design, and a benchmark that deleted
an application's expired records as a side effect would be doing maintenance
nobody asked for.

The application's codec is used, because encryption at rest is a cost on
every record and leaving it out understates what the user pays. Its hooks are
not: bench replays are not production duplicates, and a dashboard that counted
them would be paging on a benchmark.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import platform
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, cast

from .core import Idempotent
from .errors import OperationInFlightError
from .machine import OnInFlight
from .stores.base import Store

__all__ = ["BenchReport", "Latency", "NotBenchable", "format_report", "percentile", "run_bench"]

#: The lease every bench claim takes. Long enough that no claim in a run can
#: expire under its holder, which would make a slow store look like a racy one.
LEASE_SECONDS = 60.0

#: How long a worker waits for the others at the start of a contended round.
#: A store hung on a lock should fail the run, not hang the terminal forever.
BARRIER_TIMEOUT = 60.0


class NotBenchable(TypeError):
    """The target is not a synchronous engine over a synchronous store."""


@dataclass(frozen=True)
class Latency:
    """Distribution of one phase's per-call times, in seconds."""

    samples: int
    p50: float
    p99: float
    max: float

    @classmethod
    def of(cls, samples: list[float]) -> Latency:
        return cls(
            samples=len(samples),
            p50=percentile(samples, 0.50),
            p99=percentile(samples, 0.99),
            max=max(samples),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "p50_ms": self.p50 * 1000,
            "p99_ms": self.p99 * 1000,
            "max_ms": self.max * 1000,
        }


@dataclass(frozen=True)
class BenchReport:
    """Everything one run measured, and whether the store behaved."""

    store: str
    clock: str
    namespace: str
    iterations: int
    workers: int
    rounds: int
    first_run: Latency
    replay: Latency
    contended: Latency
    first_run_executed: int
    replay_executed: int
    contended_rounds: int
    duplicate_rounds: int
    throughput_runs: int
    throughput_seconds: float
    records_written: int
    environment: dict[str, Any] = field(default_factory=dict)

    @property
    def throughput_per_second(self) -> float:
        return self.throughput_runs / self.throughput_seconds

    @property
    def ok(self) -> bool:
        """Did every phase do what the store contract says it must?

        Every fresh key ran its effect, no replay did, and no contended round
        ran it more than once. A report that is fast and not ok is a report
        about a store that is not a store.
        """
        return (
            self.duplicate_rounds == 0
            and self.first_run_executed == self.iterations
            and self.replay_executed == 0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "store": self.store,
            "clock": self.clock,
            "namespace": self.namespace,
            "iterations": self.iterations,
            "workers": self.workers,
            "rounds": self.rounds,
            "first_run": self.first_run.as_dict(),
            "replay": self.replay.as_dict(),
            "contended": self.contended.as_dict(),
            "first_run_executed": self.first_run_executed,
            "replay_executed": self.replay_executed,
            "contended_rounds": self.contended_rounds,
            "duplicate_rounds": self.duplicate_rounds,
            "throughput_per_second": self.throughput_per_second,
            "records_written": self.records_written,
            "ok": self.ok,
            "environment": self.environment,
        }


def percentile(samples: list[float], q: float) -> float:
    """The nearest-rank `q` quantile: the smallest sample with at least `q` at or below it.

    Nearest rank rather than interpolation, so every number reported is a call
    that actually took that long. An interpolated p99 between a 1 ms call and a
    500 ms one is a latency no caller ever saw.
    """
    if not samples:
        raise ValueError("no samples; a percentile of nothing is not zero")
    if not 0 < q <= 1:
        raise ValueError(f"q must be in (0, 1], got {q!r}")
    ordered = sorted(samples)
    # Rounded before the ceiling so 0.07 * 100 (7.000000000000001 in binary)
    # is rank 7, not 8.
    rank = math.ceil(round(q * len(ordered), 9))
    return ordered[max(rank, 1) - 1]


def _bench_engine(engine: Any) -> Idempotent:
    """A fresh engine over the application's store, isolated from its keys."""
    store = getattr(engine, "store", None)
    claim = getattr(store, "claim", None)
    if not callable(claim) or inspect.iscoroutinefunction(claim):
        raise NotBenchable(
            f"{type(engine).__name__} is not a synchronous engine; bench drives "
            "the synchronous claim path, so point it at an Idempotent"
        )
    return Idempotent(
        cast("Store", store),
        ttl_seconds=LEASE_SECONDS,
        retention_seconds=0,
        on_in_flight=OnInFlight.RAISE,
        namespace=f"justonce-bench-{secrets.token_hex(4)}",
        codec=getattr(engine, "codec", None),
        store_response=getattr(engine, "store_response", True),
    )


def _effect() -> dict[str, str]:
    # A small dict rather than None, so the codec and the store's JSON encoding
    # are on the measured path exactly as they are for a real response.
    return {"id": "bench"}


def _timed_run(bench: Idempotent, key: str) -> tuple[float, bool]:
    """One `run` on `key`: how long it took, and whether it ran the effect."""
    started = time.perf_counter()
    result = bench.run(key, _effect)
    return time.perf_counter() - started, result.executed


def _contended_round(
    bench: Idempotent, pool: ThreadPoolExecutor, key: str, workers: int
) -> tuple[list[float], int]:
    """Release `workers` callers on `key` at once; their times and how many ran it."""
    ran = 0
    lock = threading.Lock()
    barrier = threading.Barrier(workers)

    def counted() -> dict[str, str]:
        nonlocal ran
        with lock:
            ran += 1
        return _effect()

    def contend(_: int) -> float:
        barrier.wait(timeout=BARRIER_TIMEOUT)
        started = time.perf_counter()
        # A refusal means the holder had not finished. That is the default
        # policy and a correct answer, and it is still a timed call.
        with contextlib.suppress(OperationInFlightError):
            bench.run(key, counted)
        return time.perf_counter() - started

    times = list(pool.map(contend, range(workers)))
    return times, ran


def run_bench(
    engine: Any, *, iterations: int = 200, workers: int = 8, rounds: int = 20
) -> BenchReport:
    """Measure `engine`'s store. Writes `2 * iterations + rounds` sweepable records."""
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    if workers < 2:
        raise ValueError(f"workers must be at least 2 to contend, got {workers}")
    if rounds < 1:
        raise ValueError(f"rounds must be at least 1, got {rounds}")

    bench = _bench_engine(engine)

    first: list[float] = []
    first_executed = 0
    for i in range(iterations):
        elapsed, executed = _timed_run(bench, f"first:{i}")
        first.append(elapsed)
        first_executed += executed

    replays: list[float] = []
    replay_executed = 0
    for i in range(iterations):
        elapsed, executed = _timed_run(bench, f"first:{i}")
        replays.append(elapsed)
        replay_executed += executed

    contended: list[float] = []
    duplicate_rounds = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for r in range(rounds):
            times, ran = _contended_round(bench, pool, f"race:{r}", workers)
            contended.extend(times)
            if ran > 1:
                duplicate_rounds += 1

        started = time.perf_counter()
        list(pool.map(lambda i: _timed_run(bench, f"throughput:{i}"), range(iterations)))
        throughput_seconds = time.perf_counter() - started

    store = bench.store
    return BenchReport(
        store=type(store).__name__,
        clock=str(getattr(store, "clock", "store")),
        namespace=str(bench.namespace),
        iterations=iterations,
        workers=workers,
        rounds=rounds,
        first_run=Latency.of(first),
        replay=Latency.of(replays),
        contended=Latency.of(contended),
        first_run_executed=first_executed,
        replay_executed=replay_executed,
        contended_rounds=rounds,
        duplicate_rounds=duplicate_rounds,
        throughput_runs=iterations,
        # Floored at a nanosecond: a store fast enough to finish inside the
        # timer's resolution must not divide by zero on the way to the report.
        throughput_seconds=max(throughput_seconds, 1e-9),
        records_written=2 * iterations + rounds,
        environment={
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
        },
    )


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:9.3f} ms"


def format_report(report: BenchReport) -> str:
    """The report as an operator reads it. `as_dict` is the one to publish."""
    env = report.environment
    rows = [
        ("first run (claim + record)", report.first_run),
        ("replay (deduplicated)", report.replay),
        (f"contended ({report.workers} callers, 1 key)", report.contended),
    ]
    width = max(len(label) for label, _ in rows)
    lines = [
        f"justonce bench: {report.store} (clock: {report.clock})",
        f"python {env.get('python')} ({env.get('implementation')}) on "
        f"{env.get('platform')}, {env.get('cpus')} CPUs",
        f"{report.iterations} iterations, {report.workers} workers, "
        f"{report.rounds} contended rounds, namespace {report.namespace}",
        "",
        f"{'':{width}}  {'p50':>12} {'p99':>12} {'max':>12}",
    ]
    for label, latency in rows:
        lines.append(
            f"{label:{width}}  {_ms(latency.p50):>12} {_ms(latency.p99):>12} "
            f"{_ms(latency.max):>12}"
        )
    lines += [
        "",
        f"throughput: {report.throughput_per_second:,.0f} runs/s, "
        f"{report.workers} workers on distinct keys",
    ]
    if report.duplicate_rounds:
        lines.append(
            f"contended: {report.duplicate_rounds} of {report.contended_rounds} rounds "
            "ran the effect more than once"
        )
    else:
        lines.append(
            f"contended: {report.contended_rounds} rounds, each ran the effect exactly once"
        )
    lines.append(
        f"wrote {report.records_written} records with zero retention; "
        "the next `justonce sweep` removes them"
    )
    return "\n".join(lines)
