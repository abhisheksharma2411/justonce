"""A busy database is not a missing one.

`FAIL_OPEN` runs the effect when the store cannot be reached. A deadlock or a
lock timeout is the opposite case: the store is up and somebody else is claiming
the key. These tests force each kind of contention on a real database and check
that the effect does not run beside whoever holds the key.

    JUSTONCE_TEST_MYSQL_URL, JUSTONCE_POSTGRES_DSN, JUSTONCE_TEST_PG_URL
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from typing import Any, Callable

import pytest
from django.db import connections, transaction
from sqlalchemy import create_engine

from justonce import (
    Idempotent,
    OnStoreUnavailable,
    OperationInFlightError,
    StoreBusyError,
    StoreError,
)
from justonce.asyncio import AsyncIdempotent
from justonce.keys import fingerprint
from justonce.stores import MemoryStore, SqliteStore, _contention
from justonce.stores._contention import ATTEMPTS, Contention, contention, run_statement
from justonce.stores.django_store import DjangoStore
from justonce.stores.sqlalchemy_store import SQLAlchemyStore
from test_django_store import TestDjangoStorePostgres as _DjangoPostgres
from test_django_store import _fresh, _mysql_table

MYSQL_URL = os.environ.get("JUSTONCE_TEST_MYSQL_URL")
POSTGRES_DSN = os.environ.get("JUSTONCE_POSTGRES_DSN")
PG_URL = os.environ.get("JUSTONCE_TEST_PG_URL") or (POSTGRES_DSN or "").replace(
    "postgresql://", "postgresql+psycopg://"
)
needs_mysql = pytest.mark.skipif(not MYSQL_URL, reason="set JUSTONCE_TEST_MYSQL_URL")
needs_postgres = pytest.mark.skipif(not POSTGRES_DSN, reason="set JUSTONCE_POSTGRES_DSN")

HASH = fingerprint(None)
#: A live claim by somebody else, in whatever transaction it is executed in.
HELD = (
    "INSERT INTO justonce_keys "
    "({key}, state, request_hash, attempts, created_at, updated_at, expires_at) "
    f"VALUES ('k', 'in_progress', '{HASH}', 1, 1, 1, 9000000000)"
)
LAPSED = HELD.replace("9000000000", "2")
#: Lets an insert see that the key is taken, and makes an update wait.
SHARE = "SELECT 1 FROM justonce_keys WHERE {key} = 'k' FOR SHARE"


def fail_open(store: Any) -> Idempotent:
    return Idempotent(store, on_store_unavailable=OnStoreUnavailable.FAIL_OPEN)


def lock_before_the_read(
    store: Any, monkeypatch: pytest.MonkeyPatch, lock: Callable[[], Any]
) -> None:
    """Take `lock` in another session just before `claim` reads the record back."""
    name = "lookup" if isinstance(store, SQLAlchemyStore) else "_get"
    original = getattr(store, name)

    def locked_first(*args: Any) -> Any:
        lock()
        return original(*args)

    monkeypatch.setattr(store, name, locked_first)


def in_threads(*jobs: Callable[[], Any]) -> list[Any]:
    """Run the jobs at once; each result is its value or the exception."""
    results: list[Any] = [None] * len(jobs)

    def call(i: int, job: Callable[[], Any]) -> None:
        try:
            results[i] = job()
        except BaseException as exc:  # `pytest.fail` is not an `Exception`
            results[i] = exc
        finally:
            connections.close_all()

    threads = [threading.Thread(target=call, args=(i, job)) for i, job in enumerate(jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


# -- telling contention from everything else ----------------------------------


class DriverError(Exception):
    def __init__(self, *args: Any, **attributes: Any) -> None:
        super().__init__(*args)
        self.__dict__.update(attributes)


@pytest.mark.parametrize(
    "exc, expected",
    [
        (DriverError(1213, "Deadlock found"), Contention.ROLLED_BACK),
        (DriverError(1205, "Lock wait timeout"), Contention.TIMED_OUT),
        # PyMySQL 1.2 adds these, and HY000 says nothing.
        (DriverError(1205, "Lock wait timeout", sqlstate="HY000"), Contention.TIMED_OUT),
        (DriverError("deadlock detected", sqlstate="40P01"), Contention.ROLLED_BACK),
        (DriverError("could not serialize", sqlstate="40001"), Contention.ROLLED_BACK),
        (DriverError("lock timeout", sqlstate="55P03"), Contention.TIMED_OUT),
        (DriverError("deadlock detected", pgcode="40P01"), Contention.ROLLED_BACK),  # psycopg2
        (sqlite3.OperationalError("database is locked"), Contention.TIMED_OUT),
        (sqlite3.OperationalError("database table is locked"), Contention.TIMED_OUT),
        # Down, or broken: not contention.
        (DriverError(2003, "Can't connect to MySQL server"), None),
        (DriverError(2013, "Lost connection during query"), None),
        (DriverError(1040, "Too many connections"), None),
        (DriverError(1146, "Table doesn't exist", sqlstate="42S02"), None),
        (DriverError("the database system is shutting down", sqlstate="57P01"), None),
        (DriverError("connection refused", sqlstate=None), None),
        (sqlite3.OperationalError("disk I/O error"), None),
        (sqlite3.OperationalError("no such table: justonce_keys"), None),
        (DriverError(), None),
        (None, None),
    ],
)
def test_classification(exc: BaseException | None, expected: Contention | None) -> None:
    assert contention(exc) is expected


class Statement:
    def __init__(self, *errors: Exception) -> None:
        self.errors, self.runs = list(errors), 0

    def __call__(self) -> str:
        self.runs += 1
        if self.errors:
            raise self.errors.pop(0)
        return "done"


DEADLOCK = DriverError(1213, "Deadlock found")
TIMEOUT = DriverError(1205, "Lock wait timeout")


@pytest.fixture
def naps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    taken: list[float] = []
    monkeypatch.setattr(_contention.time, "sleep", taken.append)
    monkeypatch.setattr(_contention.random, "uniform", lambda low, high: high)
    return taken


def test_a_deadlock_is_retried_and_the_answer_returned(naps: list[float]) -> None:
    statement = Statement(DEADLOCK, DEADLOCK)
    assert run_statement(statement, "claim") == "done"
    assert statement.runs == 3
    assert naps == [0.005, 0.01], "each wait can be twice the last"


def test_retries_run_out(naps: list[float]) -> None:
    statement = Statement(*[DEADLOCK] * 50)
    with pytest.raises(StoreBusyError, match=r"claim: .*Deadlock") as caught:
        run_statement(statement, "claim")
    assert statement.runs == ATTEMPTS == 5
    assert sum(naps) < 0.1
    assert caught.value.__cause__ is DEADLOCK


def test_the_last_attempt_counts(naps: list[float]) -> None:
    statement = Statement(*[DEADLOCK] * (ATTEMPTS - 1))
    assert run_statement(statement, "claim") == "done"


def test_a_lock_timeout_is_not_retried(naps: list[float]) -> None:
    """MySQL does not promise the transaction is gone, and the wait was long."""
    statement = Statement(TIMEOUT)
    with pytest.raises(StoreBusyError):
        run_statement(statement, "claim")
    assert statement.runs == 1


def test_a_deadlock_in_the_callers_transaction_is_not_retried(naps: list[float]) -> None:
    statement = Statement(DEADLOCK)
    with pytest.raises(StoreBusyError, match="everything written in it is gone"):
        run_statement(statement, "claim", own_transaction=False)
    assert statement.runs == 1


def test_any_other_error_is_left_alone(naps: list[float]) -> None:
    down = DriverError(2003, "Can't connect")
    statement = Statement(down)
    with pytest.raises(DriverError) as caught:
        run_statement(statement, "claim")
    assert caught.value is down and statement.runs == 1


# -- what the engine does with it ---------------------------------------------


class Raises(MemoryStore):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Any:
        raise self.error


@pytest.mark.parametrize("policy", list(OnStoreUnavailable))
def test_a_busy_store_never_runs_the_effect(policy: OnStoreUnavailable) -> None:
    ran: list[str] = []
    store = Raises(StoreBusyError("deadlock"))

    async def effect() -> None:
        ran.append("async")

    with pytest.raises(StoreBusyError):
        Idempotent(store, on_store_unavailable=policy).run("k", lambda: ran.append("sync"))
    with pytest.raises(StoreBusyError):
        asyncio.run(AsyncIdempotent(store, on_store_unavailable=policy).run("k", effect))
    assert ran == []


def test_code_that_catches_store_error_still_catches_it() -> None:
    with pytest.raises(StoreError):
        Idempotent(Raises(StoreBusyError("deadlock"))).run("k", lambda: None)


@needs_mysql
@pytest.mark.parametrize("name", ["mysql", "sqlalchemy", "django"])
def test_an_outage_still_fails_open(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The server is gone after the store was built. That is what the policy is for."""
    store = mysql_store(name)
    if name == "mysql":
        store._params["port"] = 1
    elif name == "sqlalchemy":
        store._engine = create_engine("mysql+pymysql://root:root@127.0.0.1:1/x")
    else:
        connections["mysql"].close()
        monkeypatch.setitem(connections["mysql"].settings_dict, "PORT", "1")

    with pytest.raises(StoreError) as caught:
        Idempotent(store).run("k", lambda: pytest.fail("ran while failing closed"))
    assert not isinstance(caught.value, StoreBusyError)

    result = fail_open(store).run("k", lambda: "ran")
    assert result.value == "ran" and not result.guarded


@needs_postgres
def test_a_postgres_outage_still_fails_open() -> None:
    from justonce.stores.postgres import PostgresStore

    store = PostgresStore("postgresql://nobody@127.0.0.1:1/x", create_schema=False)
    assert not fail_open(store).run("k", lambda: "ran").guarded


# -- MySQL ---------------------------------------------------------------------


def mysql_store(name: str) -> Any:
    alias = _mysql_table()
    if name == "django":
        return DjangoStore(using=alias, create_table=True)
    assert MYSQL_URL is not None
    if name == "sqlalchemy":
        return SQLAlchemyStore(create_engine(MYSQL_URL, pool_size=16))
    from justonce.stores.mysql_store import MySQLStore

    return MySQLStore(MYSQL_URL.replace("mysql+pymysql://", "mysql://"))


@pytest.fixture
def mysql() -> Iterator[Any]:
    """A second session, not in autocommit, playing somebody else."""
    from justonce.stores.mysql_store import MySQLStore

    store = MySQLStore((MYSQL_URL or "").replace("mysql+pymysql://", "mysql://"))
    connection = store._connect()
    connection.autocommit(False)
    yield connection
    connection.rollback()
    connection.close()


def execute(connection: Any, sql: str) -> Any:
    with connection.cursor() as cur:
        cur.execute(sql)
        return cur.fetchone()


def deadlocks(connection: Any) -> int:
    row = execute(
        connection,
        "SELECT COUNT FROM information_schema.INNODB_METRICS WHERE NAME = 'lock_deadlocks'",
    )
    return int(row[0])


def force_deadlock(store: Any, holder: Any, call: Callable[[], Any]) -> list[Any]:
    """The case in MySQL's manual: two inserts wait on a row that is deleted.

    Each is granted a shared lock when the delete commits, and each then needs
    an exclusive one. InnoDB rolls one of them back.
    """
    store.claim("k", HASH, 60)
    before = deadlocks(holder)
    holder.commit()
    execute(holder, "DELETE FROM justonce_keys WHERE `key` = 'k'")

    def release_once_both_wait() -> None:
        # Not INNODB_TRX, which MySQL caches while it is being polled.
        waits = (
            "SELECT COUNT(DISTINCT REQUESTING_THREAD_ID) FROM performance_schema.data_lock_waits"
        )
        deadline = time.monotonic() + 20
        try:
            while execute(holder, waits)[0] < 2:
                assert time.monotonic() < deadline, "the inserts never waited"
                time.sleep(0.02)
        finally:
            holder.commit()

    *results, released = in_threads(call, call, release_once_both_wait)
    assert released is None, released
    assert deadlocks(holder) == before + 1, "the deadlock this test is about did not happen"
    return results


@needs_mysql
@pytest.mark.parametrize("name", ["mysql", "sqlalchemy", "django"])
class TestMySQL:
    def test_a_deadlocked_claim_gets_its_answer(self, name: str, mysql: Any) -> None:
        store = mysql_store(name)
        claims = force_deadlock(store, mysql, lambda: store.claim("k", HASH, 60).won)
        assert sorted(claims) == [False, True], claims

    @pytest.mark.parametrize("policy", list(OnStoreUnavailable))
    def test_out_of_retries_the_effect_runs_once(
        self, name: str, policy: OnStoreUnavailable, mysql: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the winner runs. The deadlock's victim is told the store is busy."""
        monkeypatch.setattr(_contention, "ATTEMPTS", 1)
        store = mysql_store(name)
        engine = Idempotent(store, on_store_unavailable=policy)
        runs: list[int] = []
        results = force_deadlock(store, mysql, lambda: engine.run("k", lambda: runs.append(1)))
        assert len(runs) == 1, results
        assert [type(r) for r in results].count(StoreBusyError) == 1, results

    def test_a_lock_wait_timeout_does_not_run_the_effect(self, name: str, mysql: Any) -> None:
        """Somebody's claim is uncommitted, as `DjangoStore`'s is in `atomic()`."""
        (timeout,) = execute(mysql, "SELECT @@GLOBAL.innodb_lock_wait_timeout")
        execute(mysql, "SET GLOBAL innodb_lock_wait_timeout = 1")
        try:
            store = mysql_store(name)
            if name == "django":
                connections["mysql"].close()
            execute(mysql, HELD.format(key="`key`"))
            with pytest.raises(StoreBusyError, match="1205"):
                fail_open(store).run("k", lambda: pytest.fail("ran beside the holder"))
        finally:
            mysql.rollback()
            execute(mysql, f"SET GLOBAL innodb_lock_wait_timeout = {int(timeout)}")

    @pytest.mark.parametrize("held", [True, False], ids=["lost", "won"])
    def test_a_locked_table_on_the_read_that_ends_a_claim(
        self, name: str, held: bool, mysql: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An `ALTER TABLE` elsewhere makes even a plain read wait, and that is 1205 too."""
        (timeout,) = execute(mysql, "SELECT @@GLOBAL.lock_wait_timeout")
        execute(mysql, "SET GLOBAL lock_wait_timeout = 1")
        try:
            store = mysql_store(name)
            if name == "django":
                connections["mysql"].close()
            if held:
                assert store.claim("k", HASH, 60).won
            lock_before_the_read(
                store, monkeypatch, lambda: execute(mysql, "LOCK TABLES justonce_keys WRITE")
            )
            with pytest.raises(StoreBusyError, match="1205"):
                fail_open(store).run("k", lambda: pytest.fail("ran on a claim it could not read"))
        finally:
            execute(mysql, "UNLOCK TABLES")
            execute(mysql, f"SET GLOBAL lock_wait_timeout = {int(timeout)}")

    def test_a_lapsed_lease_somebody_has_locked(self, name: str, mysql: Any) -> None:
        """The insert is answered at once. It is the takeover that has to wait."""
        (timeout,) = execute(mysql, "SELECT @@GLOBAL.innodb_lock_wait_timeout")
        execute(mysql, "SET GLOBAL innodb_lock_wait_timeout = 1")
        try:
            store = mysql_store(name)
            if name == "django":
                connections["mysql"].close()
            execute(mysql, LAPSED.format(key="`key`"))
            mysql.commit()
            execute(mysql, SHARE.format(key="`key`"))
            with pytest.raises(StoreBusyError, match="1205"):
                fail_open(store).run("k", lambda: pytest.fail("ran without the lease"))
            mysql.rollback()
            assert fail_open(store).run("k", lambda: "ran").guarded
        finally:
            mysql.rollback()
            execute(mysql, f"SET GLOBAL innodb_lock_wait_timeout = {int(timeout)}")

    def test_under_load_no_two_runs_overlap(self, name: str) -> None:
        """Counted in effects, not seconds: a slow machine only takes longer."""
        store = mysql_store(name)
        engine = fail_open(store)
        live: set[int] = set()
        overlaps: list[int] = []
        runs: list[int] = []
        lock = threading.Lock()
        enough = 30
        deadline = time.monotonic() + 120

        def effect() -> None:
            me = threading.get_ident()
            with lock:
                runs.append(1)
                overlaps.extend([1] if live else [])
                live.add(me)
            time.sleep(0.002)
            with lock:
                live.discard(me)
            raise ValueError("declined")  # releases the key

        def caller() -> None:
            while len(runs) < enough and time.monotonic() < deadline:
                with contextlib.suppress(ValueError, OperationInFlightError, StoreBusyError):
                    engine.run("k", effect)

        in_threads(*[caller] * 12)
        assert len(runs) >= enough, f"only {len(runs)} effects ran in two minutes"
        assert not overlaps, f"{len(overlaps)} of {len(runs)} runs began beside another"


# -- Postgres ------------------------------------------------------------------


@needs_postgres
class TestPostgres:
    @pytest.fixture
    def holder(self) -> Iterator[Any]:
        import psycopg

        from justonce.stores.postgres import PostgresStore

        PostgresStore(POSTGRES_DSN or "")
        with psycopg.connect(POSTGRES_DSN or "") as connection:
            connection.execute("DELETE FROM justonce_keys")
            connection.commit()
            yield connection
            connection.rollback()

    @staticmethod
    def store(name: str, option: str) -> Any:
        from urllib.parse import quote

        from justonce.stores.postgres import PostgresStore

        if name == "sqlalchemy":
            return SQLAlchemyStore(create_engine(PG_URL, connect_args={"options": option}))
        dsn = POSTGRES_DSN or ""
        return PostgresStore(f"{dsn}{'&' if '?' in dsn else '?'}options={quote(option)}")

    @pytest.mark.parametrize("name", ["postgres", "sqlalchemy"])
    def test_a_lock_timeout_does_not_run_the_effect(self, name: str, holder: Any) -> None:
        store = self.store(name, "-c lock_timeout=300")
        holder.execute(HELD.format(key="key"))
        with pytest.raises(StoreBusyError):
            fail_open(store).run("k", lambda: pytest.fail("ran beside the holder"))

    @pytest.mark.parametrize("name", ["postgres", "sqlalchemy"])
    def test_a_lapsed_lease_somebody_has_locked(self, name: str, holder: Any) -> None:
        store = self.store(name, "-c lock_timeout=300")
        holder.execute(LAPSED.format(key="key"))
        holder.commit()
        holder.execute(SHARE.format(key="key"))
        with pytest.raises(StoreBusyError):
            fail_open(store).run("k", lambda: pytest.fail("ran without the lease"))
        holder.rollback()
        assert fail_open(store).run("k", lambda: "ran").guarded

    @pytest.mark.parametrize("held", [True, False], ids=["lost", "won"])
    @pytest.mark.parametrize("name", ["postgres", "sqlalchemy"])
    def test_a_locked_table_on_the_read_that_ends_a_claim(
        self, name: str, held: bool, holder: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = self.store(name, "-c lock_timeout=300")
        if held:
            assert store.claim("k", HASH, 60).won
        lock_before_the_read(
            store,
            monkeypatch,
            lambda: holder.execute("LOCK TABLE justonce_keys IN ACCESS EXCLUSIVE MODE"),
        )
        with pytest.raises(StoreBusyError):
            fail_open(store).run("k", lambda: pytest.fail("ran on a claim it could not read"))

    @pytest.mark.parametrize("name", ["postgres", "sqlalchemy"])
    def test_a_serialization_failure_is_retried(
        self, name: str, holder: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """At REPEATABLE READ, losing to a claim that commits meanwhile is 40001."""
        store = self.store(name, "-c default_transaction_isolation=repeatable\\ read")
        seen: list[Contention | None] = []

        def spy(exc: BaseException | None) -> Contention | None:
            seen.append(contention(exc))
            return seen[-1]

        monkeypatch.setattr(_contention, "contention", spy)
        holder.execute(HELD.format(key="key"))

        def run() -> None:
            with pytest.raises(OperationInFlightError):
                fail_open(store).run("k", lambda: pytest.fail("ran beside the holder"))

        results = in_threads(run, lambda: self.commit_once_blocking_someone(holder))
        assert results == [None, None], results
        assert Contention.ROLLED_BACK in seen, "the claim never met a serialization failure"

    @staticmethod
    def commit_once_blocking_someone(holder: Any) -> None:
        # Not pg_stat_activity, which is read once per transaction, and this is one.
        waiting = "SELECT count(*) FROM pg_locks WHERE NOT granted"
        deadline = time.monotonic() + 60
        try:
            while holder.execute(waiting).fetchone()[0] == 0:
                assert time.monotonic() < deadline, "the claim never waited"
                time.sleep(0.02)
        finally:
            holder.commit()


# -- SQLite --------------------------------------------------------------------


@pytest.fixture
def file_store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], Any]]:
    """A store on a file, which another connection can lock."""
    path = str(tmp_path / "ledger.db")

    def make(name: str) -> Any:
        if name == "sqlite":
            return SqliteStore(path, timeout=0.2)
        if name == "sqlalchemy":
            url = f"sqlite:///{path}"
            return SQLAlchemyStore(create_engine(url, connect_args={"timeout": 0.2}))
        settings = {**connections.databases["default"], "NAME": path, "OPTIONS": {"timeout": 0.2}}
        monkeypatch.setitem(connections.databases, "locked", settings)
        return _fresh("locked")

    yield make
    if "locked" in connections.databases:
        connections["locked"].close()
        # Django keeps the wrapper, and with it this test's path.
        del connections["locked"]


@pytest.mark.parametrize("name", ["sqlite", "sqlalchemy", "django"])
def test_a_locked_sqlite_file_does_not_run_the_effect(
    name: str, file_store: Callable[[str], Any], tmp_path: Any
) -> None:
    store = file_store(name)
    writer = sqlite3.connect(tmp_path / "ledger.db", isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute(HELD.format(key="key"))
    try:
        with pytest.raises(StoreBusyError):
            fail_open(store).run("k", lambda: pytest.fail("ran beside the holder"))
    finally:
        writer.rollback()
        writer.close()
    assert fail_open(store).run("k", lambda: "ran").guarded


@pytest.mark.parametrize("name", ["sqlite", "sqlalchemy", "django"])
def test_busy_while_recording_the_outcome_is_not_store_busy(
    name: str, file_store: Callable[[str], Any], tmp_path: Any
) -> None:
    """The effect ran. `StoreBusyError` would tell the caller that it had not."""
    store = file_store(name)
    writer = sqlite3.connect(tmp_path / "ledger.db", isolation_level=None)
    ran: list[int] = []

    def effect() -> None:
        ran.append(1)
        writer.execute("BEGIN IMMEDIATE")

    try:
        with pytest.raises(Exception, match="locked") as caught:
            Idempotent(store).run("k", effect)
        assert ran == [1]
        assert not isinstance(caught.value, StoreBusyError)
    finally:
        writer.rollback()
        writer.close()


@pytest.mark.parametrize("held", [True, False], ids=["lost", "won"])
@pytest.mark.parametrize("name", ["sqlite", "sqlalchemy", "django"])
def test_busy_on_the_read_that_ends_a_claim(
    name: str,
    held: bool,
    file_store: Callable[[str], Any],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether the claim was won or lost, nobody could read the record back."""
    store = file_store(name)
    if held:
        assert store.claim("k", HASH, 60).won
    writer = sqlite3.connect(tmp_path / "ledger.db", isolation_level=None)
    if name == "sqlite":
        # In WAL mode a reader only waits for a writer that has locked it out.
        writer.execute("PRAGMA locking_mode = EXCLUSIVE")
    lock_before_the_read(store, monkeypatch, lambda: writer.execute("BEGIN EXCLUSIVE"))
    try:
        with pytest.raises(StoreBusyError):
            fail_open(store).run("k", lambda: pytest.fail("ran on a claim it could not read"))
    finally:
        writer.rollback()
        writer.close()


# -- inside the caller's own transaction ---------------------------------------


@pytest.mark.parametrize(
    "alias",
    [pytest.param("mysql", marks=needs_mysql), pytest.param("pg", marks=needs_postgres)],
)
def test_a_deadlock_inside_atomic_undoes_the_block_and_is_not_retried(alias: str) -> None:
    """Two blocks claim two keys in opposite orders.

    The victim's earlier writes are gone. MySQL would let it carry on in a new
    transaction and commit only what came after, so it must not be able to.
    """
    store = mysql_store("django") if alias == "mysql" else _DjangoPostgres().make_store()
    with connections[alias].cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS app_orders")
        cur.execute("CREATE TABLE app_orders (id INT PRIMARY KEY)")
    both_hold_one = threading.Barrier(2, timeout=60)
    ran: list[int] = []

    def block(order: int, first: str, second: str) -> str:
        engine = fail_open(store)
        with transaction.atomic(using=alias), connections[alias].cursor() as cur:
            cur.execute("INSERT INTO app_orders VALUES (%s)", [order])
            store.claim(first, HASH, 60)
            both_hold_one.wait()
            try:
                engine.run(second, lambda: ran.append(order))
            except StoreBusyError as exc:
                assert "everything written in it is gone" in str(exc)
                caught = "victim"
            else:
                return "committed"
            # A caller that swallows it. Nothing after this may be committed.
            try:
                cur.execute("INSERT INTO app_orders VALUES (%s)", [order + 100])
            except Exception:
                caught += ", then refused"
        return caught

    results = in_threads(lambda: block(1, "a", "b"), lambda: block(2, "b", "a"))

    try:
        assert sorted(results) == ["committed", "victim, then refused"], results
        survivor = results.index("committed") + 1
        assert ran == [survivor]
        with connections[alias].cursor() as cur:
            cur.execute("SELECT id FROM app_orders")
            assert [row[0] for row in cur.fetchall()] == [survivor]
    finally:
        with connections[alias].cursor() as cur:
            cur.execute("DROP TABLE app_orders")
