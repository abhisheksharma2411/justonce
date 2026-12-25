"""Keeping the lease alive while the effect is still running.

Nothing here waits for "N renewals in T seconds". A test that needs renewals
makes them frequent under a lease that is long, and waits for the event itself
with a deadline no working machine comes near. A slow one only takes longer.

    JUSTONCE_TEST_MYSQL_URL, JUSTONCE_POSTGRES_DSN, JUSTONCE_TEST_PG_URL
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import pytest
from django.db import connections, transaction
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from justonce import (
    AsyncIdempotent,
    Hooks,
    Idempotent,
    LoggingHooks,
    OnStoreUnavailable,
    OperationInFlightError,
    State,
    StoreError,
    ThreadedStore,
    UnsupportedByStore,
)
from justonce._renewal import Schedule
from justonce.stores import MemoryStore, SqliteStore
from justonce.stores.django_store import DjangoStore
from justonce.stores.sqlalchemy_store import SQLAlchemyStore
from test_django_store import _fresh, _mysql_table

MYSQL_URL = os.environ.get("JUSTONCE_TEST_MYSQL_URL")
POSTGRES_DSN = os.environ.get("JUSTONCE_POSTGRES_DSN")
PG_URL = os.environ.get("JUSTONCE_TEST_PG_URL") or (POSTGRES_DSN or "").replace(
    "postgresql://", "postgresql+psycopg://"
)
needs_mysql = pytest.mark.skipif(not MYSQL_URL, reason="set JUSTONCE_TEST_MYSQL_URL")
needs_postgres = pytest.mark.skipif(not POSTGRES_DSN, reason="set JUSTONCE_POSTGRES_DSN")

#: Only ever reached when something is broken.
DEADLINE = 60.0


def wait_until(condition: Callable[[], Any], what: str) -> None:
    deadline = time.monotonic() + DEADLINE
    while not condition():
        assert time.monotonic() < deadline, f"never happened: {what}"
        time.sleep(0.01)


def renewal_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "justonce-renewal"]


@pytest.fixture(autouse=True)
def no_renewal_outlives_its_effect() -> Iterator[None]:
    yield
    assert renewal_threads() == []


@pytest.fixture
def frequent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Renew every few milliseconds, whatever the lease."""
    monkeypatch.setattr(Schedule, "delay", lambda self, now: 0.005)


class Lost(Hooks):
    def __init__(self) -> None:
        self.keys: list[str] = []
        self.finished: list[bool] = []

    def lease_lost(self, key: str) -> None:
        self.keys.append(key)

    def effect_finished(self, key: str, duration_seconds: float, ok: bool) -> None:
        self.finished.append(ok)


class Watched(MemoryStore):
    """Counts renewals, and can be told to fail them."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[tuple[float, float]] = []
        self.broken = False
        self.outcomes_with_a_thread: list[str] = []

    @property
    def renewals(self) -> int:
        return len(self.asked)

    def renew(self, claimed: Any, ttl_seconds: float) -> bool:
        self.asked.append((time.monotonic(), ttl_seconds))
        if self.broken:
            raise StoreError("the store is down")
        return super().renew(claimed, ttl_seconds)

    def _saw(self, outcome: str) -> None:
        if renewal_threads():
            self.outcomes_with_a_thread.append(outcome)

    def complete(self, *args: Any, **kwargs: Any) -> None:
        self._saw("complete")
        super().complete(*args, **kwargs)

    def fail(self, *args: Any, **kwargs: Any) -> None:
        self._saw("fail")
        super().fail(*args, **kwargs)


def take_over(store: MemoryStore, key: str) -> Any:
    """What a second caller does once the lease has run out."""
    store._rows[key]["expires_at"] = time.time() - 1
    claim = store.claim(key, store._rows[key]["request_hash"], 3600)
    assert claim.won
    return claim.record


# -- when to renew, and when to stop -------------------------------------------


def test_renewals_come_every_third_of_the_lease_and_end_at_the_limit() -> None:
    schedule, now, asked = Schedule(ttl=30, renew_for=60, claimed_at=100), 100.0, []
    for _ in range(20):
        now += schedule.delay(now)
        seconds = schedule.request(now)
        if seconds is None:
            break
        asked.append((now, seconds))
        schedule.renewed(now, seconds)
    # The last one is cut short, so that the lease ends at 160 and not at 170.
    assert asked == [(110, 30), (120, 30), (130, 30), (140, 20)]
    assert now == schedule.valid_until == 160


def test_a_failed_renewal_is_retried_until_the_lease_has_run_out() -> None:
    schedule, now, asked = Schedule(ttl=30, renew_for=600, claimed_at=0), 0.0, []
    for _ in range(20):
        now += schedule.delay(now)
        if schedule.request(now) is None:
            break
        asked.append(round(now, 6))
        schedule.failed(now)
    assert asked == [10, 13, 16, 19, 22, 25, 28, 30]


def test_one_answer_after_failures_is_enough() -> None:
    schedule = Schedule(ttl=30, renew_for=600, claimed_at=0)
    schedule.failed(10)
    schedule.renewed(13, 30)
    assert (schedule.valid_until, schedule.delay(13)) == (43, 10)


def test_a_long_lease_is_not_retried_slowly() -> None:
    schedule = Schedule(ttl=3600, renew_for=7200, claimed_at=0)
    schedule.failed(1200)
    assert schedule.delay(1200) == 5


def test_a_machine_that_slept_past_the_lease_asks_once_more() -> None:
    """Nobody may have come for the key. Only the store knows."""
    schedule = Schedule(ttl=30, renew_for=600, claimed_at=0)
    assert schedule.request(50) == 30
    schedule.failed(50)
    assert schedule.request(50) is None


def test_nothing_is_asked_for_past_the_limit() -> None:
    assert Schedule(ttl=30, renew_for=60, claimed_at=0).request(60) is None


def test_the_wait_is_one_a_thread_accepts() -> None:
    assert Schedule(ttl=1e300, renew_for=1e301, claimed_at=0).delay(0) == threading.TIMEOUT_MAX


# -- asking for it -------------------------------------------------------------


class NoRenew:
    """A store written before `renew` existed. Everything else works."""

    def __init__(self) -> None:
        self._inner = MemoryStore()

    def __getattr__(self, name: str) -> Any:
        if name in ("renew", "check_renewable"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class AsyncMemoryStore:
    """A native `AsyncStore`, as one over asyncpg would be."""

    def __init__(self) -> None:
        self.inner_store = Watched()
        self.outcomes_with_a_renewal: list[str] = []

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.inner_store, name)

        async def call(*args: Any, **kwargs: Any) -> Any:
            if name in ("complete", "fail") and len(asyncio.all_tasks()) > 1:
                self.outcomes_with_a_renewal.append(name)
            await asyncio.sleep(0)
            return method(*args, **kwargs)

        return call

    async def claim(self, *args: Any) -> Any:
        return self.inner_store.claim(*args)


class AsyncNoRenew:
    async def claim(self, *args: Any) -> Any: ...


@pytest.mark.parametrize(
    "build",
    [
        lambda **kw: Idempotent(NoRenew(), **kw),
        lambda **kw: AsyncIdempotent(NoRenew(), **kw),
        lambda **kw: AsyncIdempotent(ThreadedStore(NoRenew()), **kw),
        lambda **kw: AsyncIdempotent(AsyncNoRenew(), **kw),
    ],
    ids=["sync", "async", "threaded", "native"],
)
def test_a_store_that_cannot_renew_is_refused_when_the_engine_is_built(build: Any) -> None:
    build()
    with pytest.raises(UnsupportedByStore, match=r"NoRenew does not support lease renewal"):
        build(renew_for_seconds=3600)


def test_a_store_that_cannot_renew_works_as_before() -> None:
    engine = Idempotent(NoRenew())
    assert engine.run("k", lambda: 1).executed
    assert not engine.run("k", lambda: 2).executed


@pytest.mark.parametrize("engine", [Idempotent, AsyncIdempotent])
@pytest.mark.parametrize("bad", [0, -1, 60, float("inf"), float("nan")])
def test_there_has_to_be_a_limit_beyond_the_lease(engine: Any, bad: float) -> None:
    with pytest.raises(ValueError, match="renew_for_seconds"):
        engine(MemoryStore(), ttl_seconds=60, renew_for_seconds=bad)


def test_it_is_off_unless_asked_for(frequent: None) -> None:
    store, seen = Watched(), []
    Idempotent(store).run("k", lambda: seen.extend(renewal_threads()))
    assert seen == [] and store.renewals == 0


def test_a_lease_longer_than_the_limit_needs_no_renewal(frequent: None) -> None:
    """A `ttl_seconds` for one call can already outlast `renew_for_seconds`."""
    store, seen = Watched(), []
    engine = Idempotent(store, ttl_seconds=60, renew_for_seconds=600)
    engine.run("k", lambda: seen.extend(renewal_threads()), ttl_seconds=3600)
    assert seen == [] and store.renewals == 0


# -- the point of it, on real databases ----------------------------------------


def sqlite_file(tmp_path: Any) -> Any:
    return SqliteStore(tmp_path / "ledger.db")


def sqlalchemy_sqlite(tmp_path: Any) -> Any:
    return SQLAlchemyStore(create_engine(f"sqlite:///{tmp_path / 'ledger.db'}"))


def django_sqlite(tmp_path: Any) -> Any:
    settings = {**connections.databases["default"], "NAME": str(tmp_path / "ledger.db")}
    connections.databases["renewal"] = settings
    return _fresh("renewal")


def postgres(_: Any) -> Any:
    import psycopg

    from justonce.stores.postgres import PostgresStore

    store = PostgresStore(POSTGRES_DSN or "")
    with psycopg.connect(POSTGRES_DSN or "", autocommit=True) as connection:
        connection.execute("DELETE FROM justonce_keys")
    return store


def sqlalchemy_postgres(tmp_path: Any) -> Any:
    postgres(tmp_path)
    return SQLAlchemyStore(create_engine(PG_URL))


def django_postgres(_: Any) -> Any:
    from test_django_store import TestDjangoStorePostgres

    return TestDjangoStorePostgres().make_store()


def mysql(_: Any) -> Any:
    from justonce.stores.mysql_store import MySQLStore

    _mysql_table()
    return MySQLStore((MYSQL_URL or "").replace("mysql+pymysql://", "mysql://"))


def sqlalchemy_mysql(_: Any) -> Any:
    _mysql_table()
    return SQLAlchemyStore(create_engine(MYSQL_URL or ""))


def django_mysql(_: Any) -> Any:
    return DjangoStore(using=_mysql_table(), create_table=True)


def redis(_: Any) -> Any:
    from test_redis_store import _store

    return _store()


def mongo(_: Any) -> Any:
    from test_mongo_store import _store

    return _store()


def dynamodb(_: Any) -> Any:
    from test_dynamodb_store import _store

    return _store()


def needs(variable: str) -> Any:
    return pytest.mark.skipif(not os.environ.get(variable), reason=f"set {variable}")


STORES = [
    pytest.param(lambda _: MemoryStore(), id="memory"),
    pytest.param(lambda _: SqliteStore(), id="sqlite-memory"),
    pytest.param(sqlite_file, id="sqlite"),
    pytest.param(sqlalchemy_sqlite, id="sqlalchemy-sqlite"),
    pytest.param(django_sqlite, id="django-sqlite"),
    pytest.param(postgres, id="postgres", marks=needs_postgres),
    pytest.param(sqlalchemy_postgres, id="sqlalchemy-postgres", marks=needs_postgres),
    pytest.param(django_postgres, id="django-postgres", marks=needs_postgres),
    pytest.param(mysql, id="mysql", marks=needs_mysql),
    pytest.param(sqlalchemy_mysql, id="sqlalchemy-mysql", marks=needs_mysql),
    pytest.param(django_mysql, id="django-mysql", marks=needs_mysql),
    pytest.param(redis, id="redis", marks=needs("JUSTONCE_TEST_REDIS_URL")),
    pytest.param(mongo, id="mongo", marks=needs("JUSTONCE_TEST_MONGO_URL")),
    pytest.param(dynamodb, id="dynamodb", marks=needs("JUSTONCE_TEST_DYNAMODB_URL")),
]


@pytest.fixture(params=STORES)
def any_store(request: Any, tmp_path: Any) -> Iterator[Any]:
    yield request.param(tmp_path)
    if "renewal" in connections.databases:
        connections["renewal"].close()
        with contextlib.suppress(AttributeError):
            del connections["renewal"]
        del connections.databases["renewal"]


@pytest.mark.parametrize("kind", ["sync", "async"])
def test_a_second_caller_cannot_take_the_key_from_a_live_worker(
    any_store: Any, kind: str, frequent: None
) -> None:
    """The effect outlasts the lease it was claimed with, and then is asked for again."""
    runs: list[int] = []
    lost = Lost()
    options = {"ttl_seconds": 2, "renew_for_seconds": 600, "hooks": lost}

    def outlast_the_lease() -> None:
        # The store's clock and record, read from here as a second caller would.
        deadline = any_store.lookup("k").expires_at
        wait_until(lambda: any_store.now() > deadline + 0.5, "the first lease running out")

    def effect() -> str:
        runs.append(1)
        outlast_the_lease()
        with pytest.raises(OperationInFlightError):
            Idempotent(any_store, ttl_seconds=2).run("k", lambda: runs.append(2))
        return "ok"

    if kind == "sync":
        result = Idempotent(any_store, **options).run("k", effect)
    else:

        async def main() -> Any:
            async def in_a_thread() -> str:
                return await asyncio.to_thread(effect)

            return await AsyncIdempotent(any_store, **options).run("k", in_a_thread)

        result = asyncio.run(main())

    assert result.value == "ok" and runs == [1]
    assert lost.keys == []
    record = any_store.lookup("k")
    assert (record.state, record.attempts) == (State.SUCCEEDED, 1)


# -- stopping --------------------------------------------------------------------


def raising(exc: BaseException) -> Callable[[], None]:
    def effect() -> None:
        raise exc

    return effect


@pytest.mark.parametrize("engine", ["sync", "async"])
@pytest.mark.parametrize(
    "ending", [None, ValueError("declined"), KeyboardInterrupt(), SystemExit(1)], ids=repr
)
def test_the_renewer_is_gone_before_the_outcome_is_written(
    engine: str, ending: BaseException | None, frequent: None
) -> None:
    store = Watched()
    options = {"ttl_seconds": 60, "renew_for_seconds": 600}

    def body() -> None:
        assert len(renewal_threads()) == 1
        seen = store.renewals
        wait_until(lambda: store.renewals > seen + 2, "three renewals")
        if ending is not None:
            raise ending

    async def coroutine() -> None:
        await asyncio.to_thread(lambda: None)
        body()

    def run(key: str) -> None:
        if engine == "sync":
            Idempotent(store, **options).run(key, body)
            return
        loop = asyncio.new_event_loop()
        try:
            # Not asyncio.run, which treats KeyboardInterrupt in its own way.
            loop.run_until_complete(AsyncIdempotent(store, **options).run(key, coroutine))
        finally:
            loop.close()

    for i in range(5):
        with contextlib.suppress(ValueError, KeyboardInterrupt, SystemExit):
            run(f"k{i}")
        assert renewal_threads() == []
    assert store.outcomes_with_a_thread == []
    after = store.renewals
    time.sleep(0.05)
    assert store.renewals == after


def test_a_native_async_store_renews_on_the_loop_and_leaves_no_task(frequent: None) -> None:
    store = AsyncMemoryStore()

    async def main() -> None:
        engine = AsyncIdempotent(store, ttl_seconds=60, renew_for_seconds=600)
        before = asyncio.all_tasks()

        async def effect() -> str:
            assert renewal_threads() == []
            assert len(asyncio.all_tasks() - before) == 1
            deadline = time.monotonic() + DEADLINE
            while store.inner_store.renewals < 3:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.005)
            return "ok"

        assert (await engine.run("k", effect)).value == "ok"
        assert asyncio.all_tasks() == before

        async def declined() -> None:
            raise ValueError("declined")

        with pytest.raises(ValueError):
            await engine.run("other", declined)
        assert asyncio.all_tasks() == before
        assert store.outcomes_with_a_renewal == []

    asyncio.run(main())


def test_a_cancelled_effect_stops_its_renewals_and_frees_the_key(frequent: None) -> None:
    for store in (Watched(), AsyncMemoryStore()):
        rows = getattr(store, "inner_store", store)

        async def main(store: Any = store, rows: Any = rows) -> None:
            engine = AsyncIdempotent(store, ttl_seconds=60, renew_for_seconds=600)
            before = asyncio.all_tasks()
            task = asyncio.ensure_future(engine.run("k", lambda: asyncio.sleep(DEADLINE)))
            deadline = time.monotonic() + DEADLINE
            while rows.renewals < 2:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert asyncio.all_tasks() == before

        asyncio.run(main())
        assert rows.lookup("k") is None


def test_an_interruption_while_the_renewer_stops_does_not_release_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The effect has run. Taken for a failed one, a retry would run it again."""
    store = MemoryStore()
    real = threading.Thread.join

    def interrupted(thread: threading.Thread, timeout: float | None = None) -> None:
        real(thread, timeout)
        if thread.name == "justonce-renewal":
            raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "join", interrupted)
    with pytest.raises(KeyboardInterrupt):
        Idempotent(store, ttl_seconds=60, renew_for_seconds=600).run("k", lambda: "charged")
    record = store.lookup("k")
    assert record is not None and record.state is State.UNKNOWN


@pytest.mark.parametrize("engine", ["sync", "async"])
def test_without_a_thread_to_renew_on_nothing_runs(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, ran = MemoryStore(), []
    real = threading.Thread.start

    def start(thread: threading.Thread) -> None:
        if thread.name == "justonce-renewal":
            raise RuntimeError("can't start new thread")
        real(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    options = {"ttl_seconds": 60, "renew_for_seconds": 600}

    async def effect() -> None:
        ran.append(1)

    with pytest.raises(RuntimeError, match="new thread"):
        if engine == "sync":
            Idempotent(store, **options).run("k", lambda: ran.append(1))
        else:
            asyncio.run(AsyncIdempotent(store, **options).run("k", effect))
    assert ran == [] and store.lookup("k") is None


def test_an_interruption_while_the_thread_starts_does_not_leave_it_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ran, real = Watched(), [], threading.Thread.start

    def start(thread: threading.Thread) -> None:
        real(thread)
        if thread.name == "justonce-renewal":
            raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "start", start)
    # Long enough that the thread cannot find out by itself.
    engine = Idempotent(store, ttl_seconds=3600, renew_for_seconds=7200)
    with pytest.raises(KeyboardInterrupt):
        engine.run("k", lambda: ran.append(1))
    wait_until(lambda: not renewal_threads(), "the thread ending")
    assert ran == [] and store.lookup("k") is None


def python(source: str, *args: str, **kwargs: Any) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(source), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kwargs,
    )


def test_a_dead_process_still_loses_its_key(tmp_path: Any) -> None:
    ledger = str(tmp_path / "ledger.db")
    worker = python(
        """
        import os, sys, time
        from justonce import Idempotent
        from justonce.stores import SqliteStore

        store = SqliteStore(sys.argv[1])

        def effect():
            first = store.lookup("k").expires_at
            while store.lookup("k").expires_at == first:
                time.sleep(0.01)
            os._exit(9)

        Idempotent(store, ttl_seconds=2, renew_for_seconds=3600).run("k", effect)
        """,
        ledger,
    )
    assert worker.wait(DEADLINE) == 9, worker.communicate()
    store = SqliteStore(ledger)
    record = store.lookup("k")
    assert record is not None and record.expires_at is not None
    assert record.expires_at <= store.now() + 2, "it holds the key for longer than one lease"
    wait_until(lambda: store.now() > record.expires_at, "the lease running out")
    assert Idempotent(store).run("k", lambda: "again").executed


def test_a_running_renewal_does_not_keep_the_interpreter_alive() -> None:
    """A loop that is abandoned with an effect in it, as an interrupted one is."""
    worker = python(
        """
        import asyncio, threading
        from justonce import AsyncIdempotent
        from justonce.stores import MemoryStore

        engine = AsyncIdempotent(MemoryStore(), ttl_seconds=3600, renew_for_seconds=7200)

        async def effect():
            started.set()
            await asyncio.sleep(3600)

        async def main():
            global running, started
            started = asyncio.Event()
            running = asyncio.ensure_future(engine.run("k", effect))
            await started.wait()

        loop = asyncio.new_event_loop()
        loop.run_until_complete(main())
        assert [t for t in threading.enumerate() if t.name == "justonce-renewal"]
        print("leaving", flush=True)
        """
    )
    try:
        stdout, stderr = worker.communicate(timeout=DEADLINE)
    except subprocess.TimeoutExpired:
        worker.kill()
        pytest.fail("the interpreter never exited")
    assert (worker.returncode, stdout) == (0, "leaving\n"), stderr


# -- losing the lease anyway -----------------------------------------------------


def test_an_effect_that_hangs_loses_its_key_at_the_limit() -> None:
    store, lost = Watched(), Lost()
    started = time.monotonic()
    engine = Idempotent(store, ttl_seconds=0.6, renew_for_seconds=1.5, hooks=lost)

    def effect() -> str:
        wait_until(lambda: lost.keys, "the lease being lost")
        asked = store.renewals

        def second() -> bool:
            with contextlib.suppress(OperationInFlightError):
                return Idempotent(store).run("k", lambda: "second").executed
            return False

        wait_until(second, "somebody else getting the key")
        assert store.renewals == asked, "it went on renewing"
        return "first"

    assert engine.run("k", effect).value == "first"
    assert lost.keys == ["k"]
    # Judged by what was asked for, not by how long this machine took.
    ends = [at + seconds - started for at, seconds in store.asked]
    assert ends and max(ends) <= 1.5 + 0.5, ends


@pytest.mark.parametrize("engine", ["sync", "async", "native"])
def test_a_key_taken_over_is_reported_and_not_given_away(engine: str, frequent: None) -> None:
    """The effect fails after losing its key. Its release would delete the new claim."""
    lost = Lost()
    options = {"ttl_seconds": 60, "renew_for_seconds": 600, "hooks": lost}
    native = AsyncMemoryStore()
    store = native.inner_store if engine == "native" else Watched()
    taken: list[Any] = []

    def lose_it() -> None:
        taken.append(take_over(store, "k"))

    if engine == "sync":

        def effect() -> None:
            lose_it()
            wait_until(lambda: lost.keys, "the lease being lost")
            raise ValueError("declined")

        with pytest.raises(ValueError):
            Idempotent(store, **options).run("k", effect)
    else:

        async def coroutine() -> None:
            lose_it()
            deadline = time.monotonic() + DEADLINE
            while not lost.keys:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.005)
            raise ValueError("declined")

        with pytest.raises(ValueError):
            chosen = native if engine == "native" else store
            asyncio.run(AsyncIdempotent(chosen, **options).run("k", coroutine))

    assert lost.keys == ["k"], "reported once"
    assert lost.finished == [False]
    assert store.lookup("k") == taken[0], "the new holder's claim was touched"


def test_an_effect_that_may_not_be_retried_still_burns_a_lost_key(frequent: None) -> None:
    store, lost = Watched(), Lost()

    def effect() -> None:
        take_over(store, "k")
        wait_until(lambda: lost.keys, "the lease being lost")
        raise ValueError("declined")

    engine = Idempotent(store, ttl_seconds=60, renew_for_seconds=600, hooks=lost)
    with pytest.raises(ValueError):
        engine.run("k", effect, retry_on_failure=False)
    record = store.lookup("k")
    assert record is not None and record.state is State.FAILED


def test_an_effect_that_succeeds_after_losing_its_key_is_recorded(frequent: None) -> None:
    store, lost = Watched(), Lost()

    def effect() -> str:
        take_over(store, "k")
        wait_until(lambda: lost.keys, "the lease being lost")
        return "charged"

    engine = Idempotent(store, ttl_seconds=60, renew_for_seconds=600, hooks=lost)
    assert engine.run("k", effect).value == "charged"
    record = store.lookup("k")
    assert record is not None
    assert (record.state, record.response) == (State.SUCCEEDED, "charged")


def test_a_store_that_is_down_for_a_moment_costs_nothing(frequent: None) -> None:
    store, lost = Watched(), Lost()

    def effect() -> str:
        store.broken = True
        seen = store.renewals
        wait_until(lambda: store.renewals > seen + 3, "failing renewals")
        store.broken = False
        before = store.lookup("k").expires_at  # type: ignore[union-attr]
        wait_until(
            lambda: store.lookup("k").expires_at > before,  # type: ignore[union-attr]
            "a renewal after the store came back",
        )
        return "ok"

    engine = Idempotent(store, ttl_seconds=60, renew_for_seconds=600, hooks=lost)
    assert engine.run("k", effect).value == "ok"
    assert lost.keys == []


def test_a_store_that_stays_down_loses_the_lease_and_not_the_result() -> None:
    store, lost = Watched(), Lost()
    store.broken = True
    engine = Idempotent(store, ttl_seconds=0.5, renew_for_seconds=3600, hooks=lost)

    def effect() -> str:
        wait_until(lambda: lost.keys, "the lease being lost")
        return "charged"

    assert engine.run("k", effect).value == "charged"
    assert store.renewals >= 2, "it did not try again"
    assert lost.keys == ["k"]


class Hanging(MemoryStore):
    """A renewal that gets no answer for a while, and then an error."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = threading.Event()
        self.give_up = threading.Event()

    def renew(self, claimed: Any, ttl_seconds: float) -> bool:
        self.asked.set()
        assert self.give_up.wait(DEADLINE)
        raise StoreError("connection reset")


@pytest.mark.parametrize("engine", ["sync", "async"])
def test_a_renewal_that_hangs_past_the_lease_does_not_give_the_key_away(engine: str) -> None:
    """The effect fails while the last renewal is still waiting for an answer."""
    store, lost = Hanging(), Lost()
    options = {"ttl_seconds": 0.5, "renew_for_seconds": 3600, "hooks": lost}
    taken: list[Any] = []

    def effect() -> None:
        assert store.asked.wait(DEADLINE)
        time.sleep(0.6)
        taken.append(take_over(store, "k"))
        # Answered only once the engine is already waiting for the thread.
        threading.Timer(0.2, store.give_up.set).start()
        raise ValueError("declined")

    async def coroutine() -> None:
        effect()

    with pytest.raises(ValueError):
        if engine == "sync":
            Idempotent(store, **options).run("k", effect)
        else:
            asyncio.run(AsyncIdempotent(store, **options).run("k", coroutine))
    assert store.lookup("k") == taken[0], "the new holder's claim was touched"
    assert lost.keys == ["k"]


def test_a_blocked_loop_that_outlasts_the_lease_does_not_give_the_key_away() -> None:
    """The renewing task never got a turn, so it could not notice."""
    native, lost = AsyncMemoryStore(), Lost()
    taken: list[Any] = []

    async def effect() -> None:
        time.sleep(0.6)
        taken.append(take_over(native.inner_store, "k"))
        raise ValueError("declined")

    engine = AsyncIdempotent(native, ttl_seconds=0.5, renew_for_seconds=3600, hooks=lost)
    with pytest.raises(ValueError):
        asyncio.run(engine.run("k", effect))
    assert native.inner_store.lookup("k") == taken[0]
    assert lost.keys == ["k"]


@pytest.mark.parametrize("engine", ["sync", "async", "native"])
def test_a_claim_read_back_after_its_lease_is_not_taken_for_ours(engine: str) -> None:
    """MySQL reads the record back after winning it. By then it can be another's."""

    class ReadLate(Watched):
        next_holder: Any = None
        late = True

        def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Any:
            claim = super().claim(key, request_hash, ttl_seconds)
            if self.late:
                self.late = False
                time.sleep(0.6)
                self.next_holder = take_over(self, key)
                return type(claim)(won=True, record=self.next_holder)
            return claim

    store, lost = ReadLate(), Lost()
    options = {"ttl_seconds": 0.5, "renew_for_seconds": 3600, "hooks": lost}

    def effect() -> None:
        raise ValueError("declined")

    async def coroutine() -> None:
        effect()

    with pytest.raises(ValueError):
        if engine == "sync":
            Idempotent(store, **options).run("k", effect)
        else:
            chosen: Any = store
            if engine == "native":
                chosen = AsyncMemoryStore()
                chosen.inner_store = store
            asyncio.run(AsyncIdempotent(chosen, **options).run("k", coroutine))
    assert store.renewals == 0
    assert store.lookup("k") == store.next_holder, "the new holder's claim was touched"
    assert lost.keys == ["k"]


def test_a_claim_deleted_before_it_could_be_read_back_is_lost_from_the_start() -> None:
    class Gone(MemoryStore):
        def claim(self, *args: Any) -> Any:
            claim = super().claim(*args)
            self._rows.clear()
            return type(claim)(won=claim.won, record=None)

    lost = Lost()
    engine = Idempotent(Gone(), ttl_seconds=3600, renew_for_seconds=7200, hooks=lost)
    engine.run("k", lambda: wait_until(lambda: lost.keys, "the lease being lost"))
    assert lost.keys == ["k"]


def test_a_claim_that_failed_open_has_nothing_to_renew(frequent: None) -> None:
    class Down(Watched):
        def claim(self, *args: Any) -> Any:
            raise StoreError("the store is down")

    store, seen = Down(), []
    engine = Idempotent(
        store,
        ttl_seconds=60,
        renew_for_seconds=600,
        on_store_unavailable=OnStoreUnavailable.FAIL_OPEN,
    )
    assert not engine.run("k", lambda: seen.extend(renewal_threads())).guarded
    assert seen == [] and store.renewals == 0


# -- the async engine must not starve its own renewals -----------------------------


def test_an_effect_that_blocks_the_event_loop_keeps_its_key(frequent: None) -> None:
    store = Watched()

    async def effect() -> None:
        seen = store.renewals
        wait_until(lambda: store.renewals > seen + 2, "renewals beside a blocked loop")

    engine = AsyncIdempotent(store, ttl_seconds=60, renew_for_seconds=600)
    asyncio.run(engine.run("k", effect))


def test_effects_that_fill_the_default_executor_keep_their_keys(frequent: None) -> None:
    store = Watched()

    async def main() -> None:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        engine = AsyncIdempotent(store, ttl_seconds=60, renew_for_seconds=600)

        def blocking() -> None:
            seen = store.renewals
            wait_until(lambda: store.renewals > seen + 2, "renewals beside a full executor")

        await engine.run("k", lambda: asyncio.to_thread(blocking))

    asyncio.run(main())


# -- telling the operator ----------------------------------------------------------


def lose_the_lease(hooks: Hooks) -> None:
    store = MemoryStore()
    seen = threading.Event()

    class Both(Hooks):
        def lease_lost(self, key: str) -> None:
            hooks.lease_lost(key)
            seen.set()

    def effect() -> None:
        take_over(store, "k")
        assert seen.wait(DEADLINE)

    Idempotent(store, ttl_seconds=60, renew_for_seconds=600, hooks=Both()).run("k", effect)


def test_a_lost_lease_is_logged_as_an_error(
    frequent: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="justonce"):
        lose_the_lease(LoggingHooks())
    assert [(r.levelname, r.event, r.key) for r in caplog.records] == [  # type: ignore[attr-defined]
        ("ERROR", "lease_lost", "k")
    ]


def test_a_lost_lease_is_counted(frequent: None) -> None:
    prometheus_client = pytest.importorskip("prometheus_client")
    from justonce.prometheus import PrometheusHooks

    registry = prometheus_client.CollectorRegistry()
    hooks = PrometheusHooks(registry)
    assert registry.get_sample_value("justonce_lease_lost_total") == 0
    lose_the_lease(hooks)
    assert registry.get_sample_value("justonce_lease_lost_total") == 1


def test_a_lost_lease_marks_the_callers_span(frequent: None) -> None:
    """The renewal runs on another thread, where there is no current span."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider

    from justonce.tracing import TracingHooks

    tracer = TracerProvider().get_tracer("test")
    with tracer.start_as_current_span("request") as span:
        lose_the_lease(TracingHooks(tracer))
        assert [event.name for event in span.events] == ["justonce.lease_lost"]
        assert not span.status.is_ok


# -- modes that cannot renew ---------------------------------------------------------


def test_an_in_memory_sqlite_engine_is_refused() -> None:
    """Each thread would get an empty database of its own."""
    with pytest.raises(UnsupportedByStore, match="SingletonThreadPool"):
        Idempotent(SQLAlchemyStore(create_engine("sqlite://")), renew_for_seconds=3600)


def test_an_engine_sharing_one_connection_between_threads_is_refused() -> None:
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    with pytest.raises(UnsupportedByStore, match="StaticPool"):
        AsyncIdempotent(SQLAlchemyStore(engine), renew_for_seconds=3600)


def test_django_on_in_memory_sqlite_is_refused() -> None:
    connections.databases["heap"] = {**connections.databases["default"], "NAME": ":memory:"}
    try:
        with pytest.raises(UnsupportedByStore, match="in-memory SQLite"):
            Idempotent(DjangoStore(using="heap"), renew_for_seconds=3600)
    finally:
        del connections["heap"]
        del connections.databases["heap"]


def test_building_an_engine_on_django_does_not_open_a_connection(tmp_path: Any) -> None:
    connections.databases["idle"] = {
        **connections.databases["default"],
        "NAME": str(tmp_path / "idle.db"),
    }
    try:
        Idempotent(DjangoStore(using="idle"), renew_for_seconds=3600)
        assert connections["idle"].connection is None
        connections.databases["idle"]["AUTOCOMMIT"] = False
        with pytest.raises(UnsupportedByStore, match="inside a transaction"):
            Idempotent(DjangoStore(using="idle"), renew_for_seconds=3600)
    finally:
        del connections["idle"]
        del connections.databases["idle"]


def test_django_inside_atomic_is_refused_before_anything_is_claimed(tmp_path: Any) -> None:
    """The renewal's own connection cannot see a claim that is not committed."""
    store, ran = django_sqlite(tmp_path), []
    try:
        engine = Idempotent(store, renew_for_seconds=3600)
        with transaction.atomic(using="renewal"):
            with pytest.raises(UnsupportedByStore, match="inside a transaction on 'renewal'"):
                engine.run("k", lambda: ran.append(1))
            assert ran == [] and store.lookup("k") is None
            # Without renewal the block is as good a place as it ever was.
            assert Idempotent(store).run("k", lambda: "ok").executed
    finally:
        connections["renewal"].close()
        del connections["renewal"]
        del connections.databases["renewal"]


@needs_postgres
def test_django_renewals_leave_no_connection_behind(frequent: None) -> None:
    import psycopg

    store = django_postgres(None)
    with psycopg.connect(POSTGRES_DSN or "", autocommit=True) as watcher:

        def others() -> int:
            row = watcher.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                "AND pid <> pg_backend_pid() AND backend_type = 'client backend'"
            ).fetchone()
            return int(row[0])  # type: ignore[index]

        store.now()  # opens this thread's own connection
        before = others()

        def effect() -> None:
            first = store.lookup("k").expires_at
            wait_until(lambda: store.lookup("k").expires_at > first, "a renewal")

        for _ in range(3):
            Idempotent(store, ttl_seconds=60, renew_for_seconds=600).run("k", effect)
            store.fail("k", terminal=False)
        wait_until(lambda: others() <= before, "the renewals' connections closing")
