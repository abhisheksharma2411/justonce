"""Idle connections in `PostgresStore` and `MySQLStore`.

The first half drives the rules with a driver that is not one. The second half
breaks real connections from the server's side, at every step of an operation,
and forks real processes.

    JUSTONCE_POSTGRES_DSN, JUSTONCE_TEST_MYSQL_URL
"""

from __future__ import annotations

import contextlib
import copy
import gc
import os
import pickle
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import pytest

from justonce import Idempotent, OnStoreUnavailable, State, StoreBusyError, StoreError
from justonce._renewal import Schedule
from justonce.stores import _connections
from justonce.stores._connections import Connections, readable

POSTGRES_DSN = os.environ.get("JUSTONCE_POSTGRES_DSN")
MYSQL_URL = os.environ.get("JUSTONCE_TEST_MYSQL_URL", "").replace("mysql+pymysql://", "mysql://")

#: Only ever reached when something is broken.
DEADLINE = 60.0


def wait_until(condition: Callable[[], Any], what: str) -> None:
    deadline = time.monotonic() + DEADLINE
    while not condition():
        assert time.monotonic() < deadline, f"never happened: {what}"
        time.sleep(0.01)


# -- the rules -------------------------------------------------------------------


class FakeConnection:
    def __init__(self, number: int) -> None:
        self.number = number
        self.closed = False
        self.gone = False
        self.dirty = False
        self.pings = 0

    def close(self) -> None:
        self.closed = True


class FakeDriver:
    def __init__(self) -> None:
        self.opened: list[FakeConnection] = []
        self.answers: Callable[[], bool] = lambda: True

    def connect(self) -> FakeConnection:
        self.opened.append(FakeConnection(len(self.opened)))
        return self.opened[-1]

    def hung_up(self, connection: FakeConnection) -> bool:
        return connection.gone

    def ping(self, connection: FakeConnection, timeout: float) -> bool:
        connection.pings += 1
        return self.answers()

    def clean(self, connection: FakeConnection) -> bool:
        return not connection.dirty

    @property
    def closed(self) -> list[int]:
        return [c.number for c in self.opened if c.closed]


@pytest.fixture
def driver() -> FakeDriver:
    return FakeDriver()


def use(connections: Connections) -> int:
    with connections.use() as connection:
        assert not connection.closed
        return int(connection.number)


def fill(connections: Connections, count: int) -> None:
    """Leave `count` idle connections, by using that many at once."""
    with contextlib.ExitStack() as stack:
        for _ in range(count):
            stack.enter_context(connections.use())


def test_the_next_operation_gets_the_same_connection(driver: FakeDriver) -> None:
    connections = Connections(driver, 1)
    assert [use(connections) for _ in range(5)] == [0] * 5
    assert driver.closed == []


def test_two_operations_at_once_never_share_one(driver: FakeDriver) -> None:
    connections = Connections(driver, 5)
    with connections.use() as first, connections.use() as second:
        assert first is not second


def test_only_the_number_kept_is_limited(driver: FakeDriver) -> None:
    """Six at once, although two are kept. Nobody waited for a turn."""
    connections = Connections(driver, 2)
    fill(connections, 6)
    assert len(driver.opened) == 6 and len(driver.closed) == 4
    fill(connections, 2)
    assert len(driver.opened) == 6


def test_zero_connects_every_time(driver: FakeDriver) -> None:
    connections = Connections(driver, 0)
    assert [use(connections) for _ in range(3)] == [0, 1, 2]
    assert driver.closed == [0, 1, 2]


def test_a_negative_number_is_refused(driver: FakeDriver) -> None:
    with pytest.raises(ValueError, match="max_idle_connections"):
        Connections(driver, -1)


@pytest.mark.parametrize("error", [ValueError(), StoreError(), KeyboardInterrupt(), SystemExit()])
def test_after_an_error_nothing_is_reused(driver: FakeDriver, error: BaseException) -> None:
    """The others too: after a failover the old server may answer them all, wrongly."""
    connections = Connections(driver, 3)
    fill(connections, 3)
    with pytest.raises(type(error)), connections.use():
        raise error
    assert driver.closed == [0, 1, 2]
    assert use(connections) == 3


def test_a_busy_key_costs_only_its_own_connection(driver: FakeDriver) -> None:
    connections = Connections(driver, 3)
    fill(connections, 3)
    with pytest.raises(StoreBusyError), connections.use():
        raise StoreBusyError
    assert len(driver.closed) == 1


def test_a_connection_left_in_a_transaction_is_not_kept(driver: FakeDriver) -> None:
    connections = Connections(driver, 1)
    with connections.use() as connection:
        connection.dirty = True
    assert driver.closed == [0] and use(connections) == 1


def test_a_dead_connection_is_swapped_before_anything_is_sent(driver: FakeDriver) -> None:
    connections = Connections(driver, 3)
    fill(connections, 3)
    for connection in driver.opened:
        connection.gone = True
    assert use(connections) == 3
    assert driver.closed == [0, 1, 2]


def later(monkeypatch: pytest.MonkeyPatch, *, monotonic: float = 0, wall: float = 0) -> None:
    """Move the clocks this module reads."""

    class Clock:
        now, today = time.monotonic, time.time
        monotonic = staticmethod(lambda: Clock.now() + monotonic)
        time = staticmethod(lambda: Clock.today() + wall)

    monkeypatch.setattr(_connections, "time", Clock)


def test_a_connection_used_a_moment_ago_is_not_pinged(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", DEADLINE)
    connections = Connections(driver, 1)
    use(connections)
    use(connections)
    assert driver.opened[0].pings == 0
    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", -1)
    use(connections)
    assert driver.opened[0].pings == 1


@pytest.mark.parametrize("answer", [False, OSError("reset")])
def test_one_that_does_not_answer_is_replaced(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    def answers() -> bool:
        if isinstance(answer, Exception):
            raise answer
        return False

    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", -1)
    driver.answers = answers
    connections = Connections(driver, 2)
    fill(connections, 2)
    assert use(connections) == 2
    # One ping, not one for each: the others went with it.
    assert driver.closed == [0, 1] and sum(c.pings for c in driver.opened) == 1


def test_an_interruption_during_the_ping_closes_the_connection(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted() -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", -1)
    driver.answers = interrupted
    connections = Connections(driver, 1)
    use(connections)
    with pytest.raises(KeyboardInterrupt):
        use(connections)
    assert driver.closed == [0]


@pytest.mark.parametrize("clock", ["monotonic", "wall"])
def test_a_connection_idle_for_long_is_not_trusted(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch, clock: str
) -> None:
    """On either clock: the monotonic one stands still while a machine sleeps."""
    connections = Connections(driver, 1)
    use(connections)
    later(monkeypatch, **{clock: _connections.MAX_IDLE_SECONDS + 1})
    assert use(connections) == 1
    assert driver.closed == [0]


def test_idle_time_counts_from_the_last_use(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    connections = Connections(driver, 1)
    for i in range(4):
        later(monkeypatch, monotonic=i * 40, wall=i * 40)
        assert use(connections) == 0


def test_no_connection_is_kept_for_ever(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_connections, "MAX_IDLE_SECONDS", float("inf"))
    connections = Connections(driver, 1)
    use(connections)
    later(monkeypatch, monotonic=_connections.MAX_AGE_SECONDS + 1)
    assert use(connections) == 1


def test_idle_ones_nobody_needs_any_more_are_closed(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a burst, one busy thread is enough to clean up behind the others."""
    connections = Connections(driver, 3)
    fill(connections, 3)
    busy = use(connections)
    for kept in connections._idle:
        if kept.connection.number != busy:
            kept.returned -= _connections.MAX_IDLE_SECONDS + 1
    assert use(connections) == busy
    assert len(driver.closed) == 2


def test_a_parents_connection_is_neither_used_nor_closed(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    connections = Connections(driver, 2)
    fill(connections, 2)
    with connections.use() as in_use:
        monkeypatch.setattr(_connections.os, "getpid", lambda: -1)
    assert use(connections) == 2
    connections.close()
    assert driver.closed == [2] and not in_use.closed


def test_a_child_that_closes_the_store_leaves_the_parents_connections_open(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    connections = Connections(driver, 2)
    fill(connections, 2)
    monkeypatch.setattr(_connections.os, "getpid", lambda: -1)
    connections.close()
    assert driver.closed == []


def test_close_keeps_nothing_and_the_store_goes_on(driver: FakeDriver) -> None:
    connections = Connections(driver, 2)
    fill(connections, 2)
    with connections.use():
        connections.close()
        assert len(driver.closed) == 1, "closed under somebody's hands"
    assert len(driver.closed) == 2
    assert use(connections) == 2
    assert len(driver.closed) == 3


def test_a_forgotten_store_closes_its_connections(driver: FakeDriver) -> None:
    connections = Connections(driver, 1)
    use(connections)
    del connections
    gc.collect()
    assert driver.closed == [0]


# -- a socket that is open and silent ----------------------------------------------


def test_readable_tells_silence_from_a_hang_up() -> None:
    ours, theirs = socket.socketpair()
    with ours, theirs:
        assert not readable(ours.fileno(), 0)
        theirs.close()
        assert readable(ours.fileno(), 0)


# -- real servers --------------------------------------------------------------------


class Server:
    """What the tests need from a database, from the outside."""

    name: str
    port: int

    def store(self, dsn: str | None = None, **kwargs: Any) -> Any:
        raise NotImplementedError

    def outside(self, sql: str) -> list[Any]:
        """Run `sql` on a connection of its own."""
        raise NotImplementedError

    def identify(self, connection: Any) -> int:
        raise NotImplementedError

    def kill(self, *ids: int) -> None:
        raise NotImplementedError

    def alive(self, *ids: int) -> bool:
        raise NotImplementedError

    def holding(self, key: str) -> Any:
        """A context in which somebody else has inserted `key` and not committed."""
        raise NotImplementedError

    waiting: str
    """A query that counts the sessions waiting for a lock."""


class Postgres(Server):
    name = "postgres"
    waiting = "SELECT count(*) FROM pg_locks WHERE NOT granted"

    def __init__(self) -> None:
        self.dsn = POSTGRES_DSN or ""

    def store(self, dsn: str | None = None, **kwargs: Any) -> Any:
        from justonce.stores.postgres import PostgresStore

        return PostgresStore(dsn or self.dsn, **kwargs)

    def connect(self) -> Any:
        import psycopg

        return psycopg.connect(self.dsn, autocommit=True)

    def outside(self, sql: str) -> list[Any]:
        with self.connect() as connection:
            cursor = connection.execute(sql)
            return list(cursor.fetchall()) if cursor.description else []

    def identify(self, connection: Any) -> int:
        return int(connection.info.backend_pid)

    def kill(self, *ids: int) -> None:
        for i in ids:
            self.outside(f"SELECT pg_terminate_backend({i})")
        wait_until(lambda: not self.alive(*ids), "the server ending the session")

    def alive(self, *ids: int) -> bool:
        wanted = ", ".join(map(str, ids))
        sql = f"SELECT count(*) FROM pg_stat_activity WHERE pid IN ({wanted})"
        return bool(self.outside(sql)[0][0])

    @contextlib.contextmanager
    def holding(self, key: str) -> Iterator[None]:
        with self.connect() as connection, connection.transaction(force_rollback=True):
            connection.execute(
                "INSERT INTO justonce_keys VALUES (%s, 'in_progress', 'x', NULL, 1, 1, 1, 9e9)",
                (key,),
            )
            yield


class MySQL(Server):
    name = "mysql"
    waiting = "SELECT COUNT(*) FROM performance_schema.data_lock_waits"

    def __init__(self) -> None:
        self.dsn = MYSQL_URL

    def store(self, dsn: str | None = None, **kwargs: Any) -> Any:
        from justonce.stores.mysql_store import MySQLStore

        # Plain text, so that the proxy below can tell the statements apart.
        return MySQLStore(dsn or self.dsn, connect_args={"ssl_disabled": True}, **kwargs)

    def connect(self) -> Any:
        import pymysql

        from justonce.stores.mysql_store import _parse_dsn

        return pymysql.connect(**_parse_dsn(self.dsn), autocommit=True)

    def outside(self, sql: str) -> list[Any]:
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(sql)
            return list(cursor.fetchall())

    def identify(self, connection: Any) -> int:
        return int(connection.thread_id())

    def kill(self, *ids: int) -> None:
        for i in ids:
            self.outside(f"KILL {i}")
        wait_until(lambda: not self.alive(*ids), "the server ending the session")

    def alive(self, *ids: int) -> bool:
        wanted = ", ".join(map(str, ids))
        sql = f"SELECT COUNT(*) FROM information_schema.PROCESSLIST WHERE ID IN ({wanted})"
        return bool(self.outside(sql)[0][0])

    @contextlib.contextmanager
    def holding(self, key: str) -> Iterator[None]:
        with self.connect() as connection:
            connection.begin()
            with connection.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO justonce_keys VALUES (%s, 'in_progress', 'x', NULL, 1, 1, 1, 9e9)",
                    (key,),
                )
            yield
            connection.rollback()


@pytest.fixture(
    params=[
        pytest.param(
            Postgres, id="postgres",
            marks=pytest.mark.skipif(not POSTGRES_DSN, reason="set JUSTONCE_POSTGRES_DSN"),
        ),
        pytest.param(
            MySQL, id="mysql",
            marks=pytest.mark.skipif(not MYSQL_URL, reason="set JUSTONCE_TEST_MYSQL_URL"),
        ),
    ]
)
def server(request: Any) -> Any:
    server = request.param()
    server.store(max_idle_connections=0)
    server.outside("DELETE FROM justonce_keys")
    return server


class Watch:
    """The server-side id of every connection a store opened, in order."""

    def __init__(self, server: Server, store: Any) -> None:
        self.ids: list[int] = []
        real = store._driver.connect

        def connect() -> Any:
            connection = real()
            self.ids.append(server.identify(connection))
            return connection

        store._driver.connect = connect


@pytest.fixture
def watched(server: Any) -> Iterator[tuple[Any, Watch]]:
    store = server.store(max_idle_connections=1)
    yield store, Watch(server, store)
    store.close()


def test_a_whole_run_uses_one_connection(watched: Any) -> None:
    store, watch = watched
    engine = Idempotent(store)
    for i in range(5):
        assert engine.run(f"k{i}", lambda: "ok").executed
        assert not engine.run(f"k{i}", lambda: "ok").executed
    assert len(watch.ids) == 1


def test_zero_is_a_connection_per_operation(server: Any) -> None:
    store = server.store(max_idle_connections=0)
    watch = Watch(server, store)
    for _ in range(3):
        store.now()
    assert len(set(watch.ids)) == 3


def test_building_a_store_keeps_no_connection(server: Any) -> None:
    assert not server.store(max_idle_connections=5)._connections._idle


def test_a_connection_killed_while_idle_is_replaced(server: Any, watched: Any) -> None:
    store, watch = watched
    store.now()
    server.kill(*watch.ids)
    claim = store.claim("k", "h", 60)
    assert claim.won and claim.record.attempts == 1
    assert len(watch.ids) == 2


@pytest.mark.parametrize("write", ["claim", "complete", "fail", "renew"])
def test_a_connection_killed_just_before_the_statement(
    server: Any, watched: Any, write: str
) -> None:
    """After the check, so the statement goes to a server that is gone.

    From here that looks the same as a server that ran it and could not say so.
    It is reported and not repeated.
    """
    store, watch = watched
    record = store.claim("held", "h", 60).record
    real = store._driver.hung_up

    def hung_up(connection: Any) -> bool:
        gone = real(connection)
        store._driver.hung_up = real
        server.kill(server.identify(connection))
        return gone

    store._driver.hung_up = hung_up
    calls = {
        "claim": lambda: store.claim("k", "h", 60),
        "complete": lambda: store.complete("held", "done"),
        "fail": lambda: store.fail("held", terminal=False),
        "renew": lambda: store.renew(record, 600),
    }
    with pytest.raises(Exception) as caught:
        calls[write]()
    if write in ("claim", "renew"):
        assert isinstance(caught.value, StoreError)
    assert len(watch.ids) == 1, "it connected again and may have sent it twice"
    # Nothing was applied, and the store is fine again.
    assert store.lookup("held") == record and store.lookup("k") is None
    assert store.claim("k", "h", 60).won


def test_a_connection_killed_during_a_claim(server: Any, watched: Any) -> None:
    store, watch = watched
    store.now()
    raised: list[BaseException] = []

    def claim() -> None:
        try:
            store.claim("k", "h", 60)
        except BaseException as exc:
            raised.append(exc)

    with server.holding("k"):
        thread = threading.Thread(target=claim)
        thread.start()
        wait_until(lambda: server.outside(server.waiting)[0][0], "the claim waiting")
        server.kill(*watch.ids)
        thread.join(DEADLINE)
        assert [type(e) for e in raised] == [StoreError]
        assert len(watch.ids) == 1
    assert store.claim("k", "h", 60).won


class Proxy:
    """Between a store and its server. It can lose an answer, or go silent."""

    def __init__(self, dsn: str) -> None:
        parts = urlsplit(dsn)
        self._server = (parts.hostname, parts.port)
        self._listener = socket.create_server(("127.0.0.1", 0))
        login = parts.netloc.rpartition("@")[0]
        netloc = f"{login}@127.0.0.1:{self._listener.getsockname()[1]}"
        self.dsn = urlunsplit(parts._replace(netloc=netloc))
        self.lose_answer_to: bytes | None = None
        self.silent: set[socket.socket] = set()
        self.clients: list[socket.socket] = []
        self.sent: list[bytes] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            upstream = socket.create_connection(self._server)
            self.clients.append(client)
            lose = threading.Event()
            for args in ((client, upstream, True), (upstream, client, False)):
                threading.Thread(target=self._pump, args=(*args, client, lose), daemon=True).start()

    def _pump(
        self, source: socket.socket, sink: socket.socket, to_server: bool,
        client: socket.socket, lose: threading.Event,
    ) -> None:
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                if client in self.silent:
                    continue
                if to_server:
                    self.sent.append(data)
                    if self.lose_answer_to and self.lose_answer_to in data:
                        self.lose_answer_to = None
                        lose.set()
                elif lose.is_set():
                    break  # the server has done it, and nobody will hear
                sink.sendall(data)
        for end in (source, sink):
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)

    def times_sent(self, statement: bytes) -> int:
        return b"".join(self.sent).count(statement)

    def close(self) -> None:
        # Not only `close()`, which waits for the thread that is using the socket.
        for end in (self._listener, *self.clients):
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)
        self._listener.close()


@pytest.fixture
def proxy(server: Any) -> Iterator[Proxy]:
    proxy = Proxy(server.dsn)
    yield proxy
    proxy.close()


INSERT, UPDATE, DELETE = (
    b"INSERT INTO justonce_keys", b"UPDATE justonce_keys", b"DELETE FROM justonce_keys"
)


def test_a_claim_whose_answer_is_lost_is_not_sent_again(server: Any, proxy: Proxy) -> None:
    """The server took the key for us. A second try would find our own claim,
    call it somebody else's, and report the effect as running."""
    store = server.store(proxy.dsn, max_idle_connections=1)
    store.now()
    before = proxy.times_sent(INSERT)
    proxy.lose_answer_to = INSERT
    ran: list[int] = []
    with pytest.raises(StoreError):
        Idempotent(store, ttl_seconds=60).run("k", lambda: ran.append(1))
    assert proxy.times_sent(INSERT) - before == 1
    assert ran == []
    record = store.lookup("k")
    assert (record.state, record.attempts) == (State.IN_PROGRESS, 1)


def test_an_outcome_whose_answer_is_lost_stays_as_it_was_written(
    server: Any, proxy: Proxy
) -> None:
    """The call raises, because it cannot know. The record is right, and is kept."""
    store = server.store(proxy.dsn, max_idle_connections=1)
    ran: list[int] = []

    def effect() -> str:
        ran.append(1)
        proxy.lose_answer_to = UPDATE
        return "charged"

    with pytest.raises(Exception):  # noqa: B017 - the driver's own error
        Idempotent(store).run("k", effect)
    assert ran == [1]
    record = store.lookup("k")
    assert (record.state, record.response) == (State.SUCCEEDED, "charged")


def test_a_release_whose_answer_is_lost_is_not_sent_again(server: Any, proxy: Proxy) -> None:
    """By the second try the key could be somebody else's."""
    store = server.store(proxy.dsn, max_idle_connections=1)
    store.claim("k", "h", 60)
    proxy.lose_answer_to = DELETE
    with pytest.raises(Exception):  # noqa: B017 - the driver's own error
        store.fail("k", terminal=False)
    assert proxy.times_sent(DELETE) == 1
    assert store.lookup("k") is None


def test_a_connection_that_went_silent_is_given_up_on(
    server: Any, proxy: Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a firewall that forgot the connection looks like. No error, ever."""
    store = server.store(proxy.dsn, max_idle_connections=1)
    store.now()
    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", -1)
    monkeypatch.setattr(_connections, "PING_TIMEOUT_SECONDS", 0.2)
    proxy.silent = set(proxy.clients)
    opened = len(proxy.clients)
    before = proxy.times_sent(INSERT)
    assert store.claim("k", "h", 60).won
    assert len(proxy.clients) == opened + 1
    assert proxy.times_sent(INSERT) - before == 1


def test_the_answer_to_the_ping_does_not_linger(
    server: Any, watched: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answered ping leaves nothing behind for the statement to trip over."""
    store, watch = watched
    monkeypatch.setattr(_connections, "PING_TIMEOUT_SECONDS", DEADLINE)
    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", -1)
    for i in range(5):
        assert store.claim(f"k{i}", "h", 60).won
        assert store.lookup(f"k{i}").key == f"k{i}"
    assert len(watch.ids) == 1


def test_the_limit_on_the_ping_is_not_a_limit_on_the_claim(
    server: Any, watched: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, watch = watched
    store.now()
    monkeypatch.setattr(_connections, "PING_AFTER_SECONDS", -1)
    monkeypatch.setattr(_connections, "PING_TIMEOUT_SECONDS", 0.5)
    won: list[Any] = []
    thread = threading.Thread(target=lambda: won.append(store.claim("k", "h", 60).won))
    with server.holding("k"):
        thread.start()
        wait_until(lambda: server.outside(server.waiting)[0][0], "the claim waiting")
        thread.join(1)
    thread.join(DEADLINE)
    assert won == [True]
    assert len(watch.ids) <= 2, "one, or two if the server took over half a second to answer"


def test_a_transaction_left_open_is_not_passed_on(server: Any, watched: Any) -> None:
    store, watch = watched
    with store._connections.use() as connection:
        connection.cursor().execute("BEGIN")
        connection.cursor().execute("DELETE FROM justonce_keys")
    store.now()
    assert len(watch.ids) == 2


def test_blocked_claims_hold_nobody_else_up(server: Any, watched: Any) -> None:
    store, _ = watched
    with server.holding("stuck"):
        threads = [
            threading.Thread(target=store.claim, args=("stuck", "h", 60)) for _ in range(5)
        ]
        for thread in threads:
            thread.start()
        wait_until(lambda: server.outside(server.waiting)[0][0] >= 5, "five claims waiting")
        assert store.claim("free", "h", 60).won
        assert all(thread.is_alive() for thread in threads)
    for thread in threads:
        thread.join(DEADLINE)


def test_a_claim_that_timed_out_on_a_lock_leaves_no_connection_behind(server: Any) -> None:
    if server.name == "postgres":
        dsn = f"{server.dsn}?options=-c%20lock_timeout%3D200"
        store = server.store(dsn, max_idle_connections=1)
    else:
        (before,) = server.outside("SELECT @@GLOBAL.innodb_lock_wait_timeout")[0]
        server.outside("SET GLOBAL innodb_lock_wait_timeout = 1")
        store = server.store(max_idle_connections=1)
    watch = Watch(server, store)
    try:
        with server.holding("k"), pytest.raises(StoreBusyError):
            store.claim("k", "h", 60)
        assert not store._connections._idle
        wait_until(lambda: not server.alive(*watch.ids), "the session ending")
    finally:
        if server.name == "mysql":
            server.outside(f"SET GLOBAL innodb_lock_wait_timeout = {before}")


def test_an_idle_connection_holds_no_lock_and_no_transaction(server: Any, watched: Any) -> None:
    """Not after a claim that lost either, which on MySQL is an error."""
    store, watch = watched
    store.claim("k", "h", 60)
    assert store.claim("k", "h", 60).lost
    if server.name == "postgres":
        sql = f"SELECT state FROM pg_stat_activity WHERE pid = {watch.ids[0]}"
        assert server.outside(sql) == [("idle",)]
        sql = f"SELECT count(*) FROM pg_locks WHERE pid = {watch.ids[0]}"
    else:
        sql = (
            "SELECT COUNT(*) FROM information_schema.INNODB_TRX "
            f"WHERE trx_mysql_thread_id = {watch.ids[0]}"
        )
    assert server.outside(sql)[0][0] == 0
    assert len(watch.ids) == 1


def test_postgres_prepares_nothing_on_the_server(server: Any, watched: Any) -> None:
    """Behind PgBouncer the next statement can reach a server without them."""
    if server.name != "postgres":
        pytest.skip("PyMySQL never prepares statements")
    store, _ = watched
    for _ in range(20):
        store.lookup("k")
    with store._connections.use() as connection:
        row = connection.execute("SELECT count(*) AS n FROM pg_prepared_statements").fetchone()
    assert row["n"] == 0


def test_threads_share_and_leave_nothing_behind(server: Any) -> None:
    store = server.store(max_idle_connections=3)
    watch, in_use, clashes = Watch(server, store), set(), []
    take, give_back = store._connections._take, store._connections._give_back
    lock = threading.Lock()

    def taking() -> Any:
        kept = take()
        with lock:
            clashes.extend([kept] if id(kept) in in_use else [])
            in_use.add(id(kept))
        return kept

    def giving_back(kept: Any) -> None:
        with lock:
            in_use.discard(id(kept))
        give_back(kept)

    store._connections._take, store._connections._give_back = taking, giving_back

    def work(n: int) -> None:
        for i in range(20):
            assert store.claim(f"{n}:{i}", "h", 60).won
            store.complete(f"{n}:{i}", n)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert clashes == []
    assert store.count_by_state()[State.SUCCEEDED] == 240
    assert len(store._connections._idle) <= 3
    left = {server.identify(kept.connection) for kept in store._connections._idle}
    wait_until(
        lambda: not any(server.alive(i) for i in set(watch.ids) - left), "the others closing"
    )
    store.close()
    wait_until(lambda: not server.alive(*watch.ids), "the kept ones closing")


def test_renewal_threads_do_not_connect(
    server: Any, watched: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One per effect, and short-lived: kept per thread, each would open its own."""
    store, watch = watched
    monkeypatch.setattr(Schedule, "delay", lambda self, now: 0.005)
    engine = Idempotent(store, ttl_seconds=60, renew_for_seconds=600)

    def effect() -> None:
        first = store.lookup("k").expires_at
        wait_until(lambda: store.lookup("k").expires_at > first, "a renewal")
        raise ValueError

    for _ in range(5):
        with pytest.raises(ValueError):
            engine.run("k", effect)
    # Two at once now and then: the effect reads while a renewal writes.
    assert len(watch.ids) <= 5 * 2


@pytest.mark.parametrize("policy", list(OnStoreUnavailable))
def test_a_server_that_is_gone_is_still_an_outage(
    server: Any, proxy: Proxy, policy: OnStoreUnavailable
) -> None:
    store = server.store(proxy.dsn, max_idle_connections=1)
    store.now()
    proxy.close()
    (kept,) = store._connections._idle
    wait_until(lambda: store._driver.hung_up(kept.connection), "the hang-up arriving")
    engine = Idempotent(store, on_store_unavailable=policy)
    if policy is OnStoreUnavailable.FAIL_OPEN:
        assert not engine.run("k", lambda: "ran").guarded
    else:
        with pytest.raises(StoreError, match="could not connect"):
            engine.run("k", lambda: "ran")


@pytest.mark.parametrize("clone", [copy.deepcopy, lambda s: pickle.loads(pickle.dumps(s))])
def test_a_copied_store_has_its_own_connections(server: Any, clone: Any) -> None:
    store = server.store(max_idle_connections=2)
    store.now()
    other = clone(store)
    assert not other._connections._idle and other._connections._max_idle == 2
    assert other.claim("k", "h", 60).won


def test_a_store_is_a_context_manager(server: Any) -> None:
    with server.store(max_idle_connections=1) as store:
        watch = Watch(server, store)
        store.now()
        assert server.alive(*watch.ids)
    wait_until(lambda: not server.alive(*watch.ids), "the session ending")
    assert store.claim("k", "h", 60).won, "an effect still running could not finish"


# -- processes -------------------------------------------------------------------------


def script(server: Any, source: str) -> subprocess.CompletedProcess[str]:
    build = {
        "postgres": "from justonce.stores.postgres import PostgresStore as Store\n"
        "ident = lambda c: c.info.backend_pid\n",
        "mysql": "from justonce.stores.mysql_store import MySQLStore as Store\n"
        "ident = lambda c: c.thread_id()\n",
    }[server.name]
    head = (
        f"import gc, os, sys, threading, time\n{build}"
        # `CREATE INDEX IF NOT EXISTS` would wait for whoever is `holding` a key.
        "store = Store(sys.argv[1], max_idle_connections=2, create_schema=False)\n"
        "def session():\n    with store._connections.use() as c: return ident(c)\n"
    )
    dsn = server.dsn
    if server.name == "postgres":
        # On macOS libpq asks Kerberos first, which can crash in a forked child,
        # with psycopg alone too.
        dsn += ("&" if "?" in dsn else "?") + "gssencmode=disable"
    return subprocess.run(
        [sys.executable, "-W", "error", "-W", "ignore::DeprecationWarning", "-c",
         head + textwrap.dedent(source), dsn],
        capture_output=True, text=True, timeout=DEADLINE,
    )


def test_a_script_that_never_closes_the_store_exits_cleanly(server: Any) -> None:
    done = script(server, "store.now(); print(session())")
    assert (done.returncode, done.stderr) == (0, "")
    wait_until(lambda: not server.alive(int(done.stdout)), "the session ending")


needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


@needs_fork
@pytest.mark.parametrize("first", ["store.close()", "store.now()"])
@pytest.mark.parametrize("ending", ["os._exit(0)", "sys.exit(0)"])
def test_a_forked_child_leaves_the_parents_connection_alone(
    server: Any, first: str, ending: str
) -> None:
    done = script(
        server,
        f"""
        mine = session()
        child = os.fork()
        if child == 0:
            {first}
            assert store.claim("child", "h", 60).won
            theirs = session()
            assert theirs != mine, "the child used the parent's connection"
            store.close()
            gc.collect()
            {ending}
        assert os.waitpid(child, 0)[1] == 0
        time.sleep(0.2)
        assert session() == mine, "the parent's connection was closed"
        assert store.claim("parent", "h", 60).won and store.claim("child", "h", 60).lost
        print("ok")
        """,
    )
    assert (done.returncode, done.stdout) == (0, "ok\n"), done.stderr


@needs_fork
def test_a_fork_in_the_middle_of_another_threads_claim(server: Any) -> None:
    """The child has that thread's connection too, and no thread to use it."""
    with server.holding("k"):
        results: list[Any] = []

        def run() -> None:
            results.append(
                script(
                    server,
                    """
                    won = []
                    def claim(): won.append(store.claim("k", "h", 60).won)
                    t = threading.Thread(target=claim, daemon=True)
                    t.start()
                    while store._connections._idle or not t.is_alive(): time.sleep(0.01)
                    time.sleep(1)
                    child = os.fork()
                    if child == 0:
                        gc.collect()
                        assert store.claim("child", "h", 60).won
                        gc.collect()
                        os._exit(0)
                    assert os.waitpid(child, 0)[1] == 0
                    print("forked", flush=True)
                    t.join()
                    assert won == [True], won
                    print("ok")
                    """,
                )
            )

        thread = threading.Thread(target=run)
        thread.start()
        others = "SELECT COUNT(*) FROM justonce_keys WHERE created_at > 1"
        wait_until(lambda: results or server.outside(others)[0][0], "the child's claim")
    thread.join(DEADLINE)
    assert (results[0].returncode, results[0].stdout) == (0, "forked\nok\n"), results[0].stderr
