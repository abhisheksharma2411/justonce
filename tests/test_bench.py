"""Tests for `justonce bench` (#54): what a claim costs on *your* store.

The numbers themselves cannot be asserted — they depend on the machine. What
can be, and is here: that each phase measures the path it says it measures,
that the run cannot touch a key the application owns, that it leaves nothing
behind that `sweep` will not remove, and that a store whose claim is not atomic
fails the run instead of producing a fast-looking report.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import types

import pytest

from justonce import Hooks, Idempotent, State
from justonce.bench import BenchReport, percentile, run_bench
from justonce.cli import main
from justonce.stores import MemoryStore, SqliteStore
from justonce.stores.base import Claim


def _install(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> None:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


class NonAtomicStore(MemoryStore):
    """Claims by looking first and inserting second — the race the README opens with.

    The sleep is the round trip between the `SELECT` and the `INSERT`. Every
    caller that reads "not seen" inside it wins, so workers released together
    on one key all run the effect. A benchmark that reported this store's
    latency without noticing would be grading the wrong thing.
    """

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        existing = self.lookup(key)
        if existing is not None:
            return Claim(won=False, record=existing)
        time.sleep(0.005)
        with self._lock:
            self._rows.pop(key, None)
        super().claim(key, request_hash, ttl_seconds)
        return Claim(won=True, record=None)


# ─── percentile ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("samples", "q", "expected"),
    [
        ([5.0], 0.5, 5.0),
        ([5.0], 0.99, 5.0),
        ([1.0, 2.0, 3.0, 4.0], 0.5, 2.0),
        ([4.0, 3.0, 2.0, 1.0], 0.5, 2.0),            # order of arrival is irrelevant
        (list(range(1, 101)), 0.99, 99),
        (list(range(1, 101)), 0.5, 50),
        (list(range(1, 101)), 1.0, 100),
        ([1.0] * 99 + [500.0], 0.99, 1.0),            # nearest rank: the 99th of 100
        ([1.0] * 98 + [500.0, 500.0], 0.99, 500.0),   # ...so two slow calls do show
        ([1.0, 2.0, 3.0], 0.5, 2.0),                  # rank 1.5 rounds up, not down
        (list(range(1, 11)), 0.99, 10),               # rank 9.9 is the 10th, the slowest
        (list(range(1, 101)), 0.07, 7),               # 0.07 * 100 is 7.000...01 in binary
    ],
)
def test_percentile_is_nearest_rank(samples, q, expected):
    assert percentile(samples, q) == expected


@pytest.mark.parametrize("q", [0, -0.5, 1.01])
def test_a_quantile_outside_zero_to_one_is_refused(q):
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], q)


def test_percentile_of_nothing_is_refused():
    # A p99 of zero samples is not 0.0; printing it as one is how a broken run
    # gets published as a fast one.
    with pytest.raises(ValueError):
        percentile([], 0.5)


# ─── what each phase measures ────────────────────────────────────────────────


def test_every_phase_reports_as_many_samples_as_it_ran():
    report = run_bench(Idempotent(SqliteStore(":memory:")), iterations=30, workers=4, rounds=5)

    assert isinstance(report, BenchReport)
    assert report.first_run.samples == 30
    assert report.replay.samples == 30
    assert report.contended.samples == 4 * 5
    assert report.throughput_runs == 30
    for phase in (report.first_run, report.replay, report.contended):
        assert 0 <= phase.p50 <= phase.p99 <= phase.max
    assert report.throughput_per_second > 0


def test_the_replay_phase_measures_replays_not_first_runs():
    # The deduplicated path is the common one in a retry storm and the one #54
    # calls out as unmeasured. If the phase quietly ran fresh keys it would
    # report the claim cost twice under two names.
    report = run_bench(Idempotent(MemoryStore()), iterations=25, workers=2, rounds=2)

    assert report.first_run_executed == 25
    assert report.replay_executed == 0


def test_a_contended_round_runs_the_effect_exactly_once_on_an_atomic_store():
    report = run_bench(Idempotent(SqliteStore(":memory:")), iterations=5, workers=8, rounds=10)

    assert report.contended_rounds == 10
    assert report.duplicate_rounds == 0
    assert report.ok


def test_a_store_whose_claim_is_not_atomic_fails_the_run():
    report = run_bench(Idempotent(NonAtomicStore()), iterations=5, workers=8, rounds=10)

    assert report.duplicate_rounds > 0
    assert not report.ok


class ForgetfulStore(MemoryStore):
    """Loses the outcome of the first-run keys, so every replay runs the effect again.

    Only those keys: forgetting the contended ones too would fail the run on a
    duplicate round, and this test would pass without the replay check.
    """

    def complete(self, key, response, *, retention_seconds=None):
        if ":first:" in key:
            self.fail(key, terminal=False)
        else:
            super().complete(key, response, retention_seconds=retention_seconds)


def test_a_store_that_forgets_outcomes_fails_the_run():
    # Its claim is atomic, so the contended rounds look fine. The replay phase
    # is what catches it: every "deduplicated" call ran the effect.
    report = run_bench(Idempotent(ForgetfulStore()), iterations=6, workers=2, rounds=1)

    assert report.replay_executed == 6
    assert report.duplicate_rounds == 0
    assert not report.ok


# ─── the application's data is not the benchmark's ───────────────────────────


def test_the_benchmark_never_touches_the_applications_keys():
    store = MemoryStore()
    app = Idempotent(store)
    # Keys spelled exactly like the ones a naive benchmark would write.
    for key in ("first:0", "replay:0", "race:0", "throughput:0"):
        store.claim(key, "app-hash", 3600)
        store.complete(key, {"app": key}, retention_seconds=3600)
    before = {r.key: r for r in store.query(limit=1000)}

    run_bench(app, iterations=10, workers=2, rounds=2)

    for key, record in before.items():
        assert store.lookup(key) == record, f"the benchmark rewrote the application's {key!r}"


def test_everything_the_benchmark_writes_is_terminal_and_already_sweepable():
    store = MemoryStore()
    report = run_bench(Idempotent(store), iterations=10, workers=3, rounds=4)

    written = store.query(prefix=report.namespace + ":", limit=10_000)
    assert len(written) == report.records_written
    assert {r.state for r in written} == {State.SUCCEEDED}, (
        "an IN_PROGRESS or UNKNOWN record is one sweep may never delete"
    )

    assert store.sweep() == report.records_written
    assert store.query(prefix=report.namespace + ":", limit=10_000) == []


def test_two_runs_do_not_share_a_namespace():
    store = MemoryStore()
    first = run_bench(Idempotent(store), iterations=3, workers=2, rounds=1)
    second = run_bench(Idempotent(store), iterations=3, workers=2, rounds=1)

    assert first.namespace != second.namespace
    # A shared namespace would make the second run's "first runs" replays.
    assert second.first_run_executed == 3


def test_the_applications_hooks_hear_nothing():
    # Bench replays and conflicts are not production duplicates, and a
    # dashboard showing them as such would be paging on a benchmark.
    heard: list[str] = []

    class Recorder(Hooks):
        def duplicate_suppressed(self, key, record):
            heard.append(key)

        def claim_conflict(self, key):
            heard.append(key)

        def effect_finished(self, key, duration_seconds, ok):
            heard.append(key)

    run_bench(Idempotent(MemoryStore(), hooks=Recorder()), iterations=5, workers=2, rounds=2)

    assert heard == []


def test_the_engines_codec_is_part_of_what_is_measured():
    # Encryption at rest costs something on every record, and a benchmark
    # that skipped it would understate exactly what the user pays.
    from justonce import ResponseCodec

    calls: list[str] = []

    class Counting(ResponseCodec):
        def encode(self, value):
            calls.append("encode")
            return value

    run_bench(Idempotent(MemoryStore(), codec=Counting()), iterations=4, workers=2, rounds=1)

    assert calls, "the benchmark built its engine without the application's codec"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"iterations": 0}, "iterations"),
        ({"workers": 1}, "workers"),
        ({"rounds": 0}, "rounds"),
    ],
)
def test_settings_that_cannot_measure_anything_are_refused(kwargs, message):
    settings = {"iterations": 5, "workers": 2, "rounds": 1, **kwargs}
    with pytest.raises(ValueError, match=message):
        run_bench(Idempotent(MemoryStore()), **settings)


# ─── the command ─────────────────────────────────────────────────────────────


def test_bench_prints_every_phase_and_the_environment(monkeypatch):
    _install(monkeypatch, "bench_app", engine=Idempotent(SqliteStore(":memory:")))
    out = io.StringIO()

    code = main(
        ["bench", "--engine", "bench_app:engine", "--iterations", "20",
         "--workers", "3", "--rounds", "3"],
        out=out,
    )

    text = out.getvalue()
    assert code == 0, text
    for label in ("first run", "replay", "contended", "throughput", "SqliteStore", "python"):
        assert label in text, f"{label!r} missing from:\n{text}"
    assert "exactly once" in text


def test_bench_json_is_machine_readable(monkeypatch):
    _install(monkeypatch, "bench_json", engine=Idempotent(MemoryStore()))
    out = io.StringIO()

    assert main(
        ["bench", "--engine", "bench_json:engine", "--iterations", "10",
         "--workers", "2", "--rounds", "2", "--json"],
        out=out,
    ) == 0

    data = json.loads(out.getvalue())
    assert data["store"] == "MemoryStore"
    assert data["clock"] == "process"
    assert data["first_run"]["samples"] == 10
    assert data["duplicate_rounds"] == 0
    assert {"python", "platform"} <= set(data["environment"])


def test_bench_exits_1_when_a_round_runs_the_effect_twice(monkeypatch, capsys):
    _install(monkeypatch, "bench_racy", engine=Idempotent(NonAtomicStore()))
    out = io.StringIO()

    code = main(
        ["bench", "--engine", "bench_racy:engine", "--iterations", "5",
         "--workers", "8", "--rounds", "5"],
        out=out,
    )

    assert code == 1
    assert "more than once" in capsys.readouterr().err


def test_bench_refuses_an_async_engine(monkeypatch, capsys):
    # It drives the synchronous claim path; timing an event loop's scheduling
    # and reporting it as the store's cost would be a different benchmark.
    from justonce import AsyncIdempotent

    _install(monkeypatch, "bench_async", engine=AsyncIdempotent(MemoryStore()))

    assert main(["bench", "--engine", "bench_async:engine"], out=io.StringIO()) == 2
    assert "synchronous" in capsys.readouterr().err


def test_bench_rejects_a_bad_target(capsys):
    assert main(["bench", "--engine", "bench_no_such_module:engine"], out=io.StringIO()) == 2
    assert "justonce bench:" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--iterations", "--rounds"])
def test_bench_rejects_a_non_positive_count(flag, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["bench", "--engine", "x:y", flag, "0"], out=io.StringIO())
    assert excinfo.value.code == 2


# ─── against the real stores, where CI has them ──────────────────────────────


POSTGRES_DSN = os.environ.get("JUSTONCE_POSTGRES_DSN")
MYSQL_URL = os.environ.get("JUSTONCE_TEST_MYSQL_URL")
REDIS_URL = os.environ.get("JUSTONCE_TEST_REDIS_URL")


@pytest.mark.skipif(not POSTGRES_DSN, reason="set JUSTONCE_POSTGRES_DSN to run")
def test_postgres_contended_rounds_run_the_effect_once():
    from justonce.stores.postgres import PostgresStore

    report = run_bench(Idempotent(PostgresStore(POSTGRES_DSN)), iterations=20, workers=8, rounds=10)
    assert report.duplicate_rounds == 0


@pytest.mark.skipif(not MYSQL_URL, reason="set JUSTONCE_TEST_MYSQL_URL to run")
def test_mysql_contended_rounds_run_the_effect_once():
    import pymysql

    from justonce.stores.mysql_store import MySQLStore, _parse_dsn

    with pymysql.connect(**_parse_dsn(MYSQL_URL)) as conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS justonce_keys")
    report = run_bench(Idempotent(MySQLStore(MYSQL_URL)), iterations=20, workers=8, rounds=10)
    assert report.duplicate_rounds == 0


@pytest.mark.skipif(not REDIS_URL, reason="set JUSTONCE_TEST_REDIS_URL to run")
def test_redis_contended_rounds_run_the_effect_once():
    from justonce.stores.redis_store import RedisStore

    report = run_bench(Idempotent(RedisStore(REDIS_URL)), iterations=20, workers=8, rounds=10)
    assert report.duplicate_rounds == 0
