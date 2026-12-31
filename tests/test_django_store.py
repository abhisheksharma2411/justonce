"""Django store — full conformance plus the transaction question.

Configured against SQLite so the suite runs anywhere. The claim statement is
vendor-specific, so Postgres and MySQL need their own runs; those are gated on
env vars in the same way the Postgres store's are.
"""

from __future__ import annotations

import os

import pytest

django = pytest.importorskip("django", reason="pip install justonce[django]")

import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from django.conf import settings  # noqa: E402

# File-backed rather than ":memory:": an in-memory SQLite database is scoped to
# a single connection, so the conformance concurrency test — which claims from a
# thread pool, and therefore from several connections — would not even see the
# table. The threads must share one database for that test to mean anything.
_TMP = Path(tempfile.mkdtemp(prefix="justonce-django-"))

if not settings.configured:
    settings.configure(
        DATABASES={
            "default": {
                "ENGINE": "django.db.backends.sqlite3",
                "NAME": str(_TMP / "default.sqlite3"),
                "OPTIONS": {"timeout": 20},
            },
            # A second alias, used to prove that a store pointed elsewhere does
            # not share the caller's transaction.
            "effects": {
                "ENGINE": "django.db.backends.sqlite3",
                "NAME": str(_TMP / "effects.sqlite3"),
                "OPTIONS": {"timeout": 20},
            },
        },
        INSTALLED_APPS=[],
        USE_TZ=True,
    )
    django.setup()

from django.db import connections, transaction  # noqa: E402

from justonce import Idempotent, KeyTooLongError, operation_key  # noqa: E402
from justonce.conformance import StoreConformanceTests  # noqa: E402
from justonce.errors import StoreError  # noqa: E402
from justonce.stores.base import State  # noqa: E402
from justonce.stores.django_store import TABLE, DjangoStore  # noqa: E402


def _fresh(using: str = "default", **kwargs: object) -> DjangoStore:
    store = DjangoStore(using=using, **kwargs)  # type: ignore[arg-type]
    store.create_table()
    with connections[using].cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE}")
    return store


class TestDjangoStoreConformance(StoreConformanceTests):
    """The same contract every other store has to satisfy."""

    def make_store(self) -> DjangoStore:
        return _fresh()


class TestDjangoSpecifics:
    def test_ddl_is_available_per_vendor(self) -> None:
        for vendor in ("postgresql", "mysql", "sqlite"):
            assert TABLE in DjangoStore.ddl(vendor)

    def test_unknown_vendor_is_refused_loudly(self) -> None:
        """Better to fail construction than to run without an atomic claim."""
        from justonce.errors import StoreError

        with pytest.raises(StoreError, match="no DDL"):
            DjangoStore.ddl("oracle")

    def test_reports_when_it_shares_the_callers_transaction(self) -> None:
        store = _fresh()
        assert store.in_ambient_transaction() is False
        with transaction.atomic():
            assert store.in_ambient_transaction() is True

    def test_claim_rolls_back_with_the_surrounding_block(self) -> None:
        """Documents the sharp edge, so nobody discovers it in production.

        A store on the default alias participates in the caller's transaction.
        That is correct when the effect is a local write — and dangerous when
        the effect is an external charge, because a rollback erases the claim
        while the charge stands.
        """
        store = _fresh()
        key = operation_key("charge", "order_1")

        class Rollback(Exception):
            pass

        with pytest.raises(Rollback), transaction.atomic():
            assert store.claim(key, "hash", 60).won is True
            raise Rollback

        # The claim is gone: a retry would run the effect again.
        assert store.lookup(key) is None
        assert store.claim(key, "hash", 60).won is True

    def test_external_effects_refuses_a_claim_inside_an_ambient_transaction(self) -> None:
        """#44: the opt-in guard. The caller states that the effect this store
        guards is not in this transaction; the library then checks it.

        Raising rather than warning is the whole point. If the assertion is
        wrong the claim rolls back while an external charge stands, and the
        retry charges again — a warning on stderr during an incident is not a
        control, refusing to claim is.
        """
        from justonce.errors import AmbientTransactionError

        store = _fresh(external_effects=True)
        key = operation_key("charge", "order_ext_1")

        with transaction.atomic():
            with pytest.raises(AmbientTransactionError) as caught:
                store.claim(key, "hash", 60)
            assert "external_effects" in str(caught.value)

    def test_the_refused_claim_leaves_nothing_behind(self) -> None:
        """The raise goes before any write, so a refusal is not a half-claim."""
        from justonce.errors import AmbientTransactionError

        store = _fresh(external_effects=True)
        key = operation_key("charge", "order_ext_2")

        with transaction.atomic(), pytest.raises(AmbientTransactionError):
            store.claim(key, "hash", 60)

        assert store.lookup(key) is None
        assert store.claim(key, "hash", 60).won is True

    def test_external_effects_is_silent_outside_a_transaction(self) -> None:
        store = _fresh(external_effects=True)
        key = operation_key("charge", "order_ext_3")
        assert store.claim(key, "hash", 60).won is True

    def test_the_default_is_untouched(self) -> None:
        """Every existing deployment keeps working. This is the first test for
        a guard like this, because an opt-in that is not opt-in is a breakage."""
        store = _fresh()
        key = operation_key("charge", "order_ext_4")
        with transaction.atomic():
            assert store.claim(key, "hash", 60).won is True

    def test_a_separate_alias_is_not_an_ambient_transaction(self) -> None:
        """The configuration the guard is meant to encourage must pass it: the
        store is on its own alias, so the caller's block cannot roll it back."""
        store = _fresh("effects", external_effects=True)
        key = operation_key("charge", "order_ext_5")
        with transaction.atomic(using="default"):
            assert store.claim(key, "hash", 60).won is True

    def test_a_separate_alias_survives_the_callers_rollback(self) -> None:
        """The configuration to use when the effect is an external call."""
        store = _fresh("effects")
        key = operation_key("charge", "order_2")

        class Rollback(Exception):
            pass

        with pytest.raises(Rollback), transaction.atomic(using="default"):
            assert store.claim(key, "hash", 60).won is True
            raise Rollback

        # The claim outlived the rollback, so the retry is correctly refused.
        assert store.lookup(key) is not None
        assert store.claim(key, "hash", 60).lost


class TestDjangoEngineIntegration:
    def test_effect_runs_once_through_the_engine(self) -> None:
        engine = Idempotent(_fresh())
        charges: list[str] = []
        key = operation_key("charge", "order_1")

        for _ in range(3):
            engine.run(key, lambda: charges.append("x"), payload={"amount": 100})

        assert len(charges) == 1


POSTGRES_DSN = os.environ.get("JUSTONCE_POSTGRES_DSN")


@pytest.mark.skipif(not POSTGRES_DSN, reason="set JUSTONCE_POSTGRES_DSN to run")
class TestDjangoStorePostgres(StoreConformanceTests):
    """Same store, Postgres dialect — a different atomic-claim statement."""

    def make_store(self) -> DjangoStore:
        from urllib.parse import unquote, urlparse

        u = urlparse(POSTGRES_DSN)
        connections.databases["pg"] = {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": u.path.lstrip("/"),
            "USER": unquote(u.username or ""),
            "PASSWORD": unquote(u.password or ""),
            "HOST": u.hostname or "",
            "PORT": str(u.port or 5432),
            "OPTIONS": {},
            "TIME_ZONE": None,
            "CONN_MAX_AGE": 0,
            "CONN_HEALTH_CHECKS": False,
            "AUTOCOMMIT": True,
            "ATOMIC_REQUESTS": False,
        }
        return _fresh("pg")


MYSQL_URL = os.environ.get("JUSTONCE_TEST_MYSQL_URL")
needs_mysql = pytest.mark.skipif(not MYSQL_URL, reason="set JUSTONCE_TEST_MYSQL_URL to run")


def _mysql_alias() -> str:
    """Register the MySQL test database as the `mysql` alias, once.

    Django's MySQL backend needs mysqlclient, which CI installs. It needs a C
    client library, so where it is missing PyMySQL stands in for it, which is
    how the class runs on a laptop with only the `dev` extra. Django checks the
    driver's version, so the stand-in reports the oldest mysqlclient it accepts.

    Every loaded `pymysql` module is aliased, not just the package as
    `install_as_MySQLdb` does. Otherwise Django's `import MySQLdb.converters`
    loads a second copy of `pymysql.err` and rebinds `pymysql.err` to it, and
    `MySQLStore`'s `except pymysql.err.IntegrityError` stops matching.
    """
    if "mysql" in connections.databases:
        return "mysql"
    try:
        import MySQLdb  # noqa: F401
    except ImportError:
        import sys

        import pymysql
        import pymysql.converters

        pymysql.version_info = (2, 2, 1, "final", 0)
        for name, module in list(sys.modules.items()):
            if name == "pymysql" or name.startswith("pymysql."):
                sys.modules["MySQLdb" + name[len("pymysql") :]] = module

    from urllib.parse import unquote, urlparse

    u = urlparse(MYSQL_URL)
    connections.databases["mysql"] = {
        "ENGINE": "django.db.backends.mysql",
        "NAME": u.path.lstrip("/"),
        "USER": unquote(u.username or ""),
        "PASSWORD": unquote(u.password or ""),
        "HOST": u.hostname or "",
        "PORT": str(u.port or 3306),
        "OPTIONS": {},
        "TIME_ZONE": None,
        "CONN_MAX_AGE": 0,
        "CONN_HEALTH_CHECKS": False,
        "AUTOCOMMIT": True,
        "ATOMIC_REQUESTS": False,
    }
    return "mysql"


def _mysql_table(definition: str | None = None) -> str:
    """Drop the table, and recreate it by hand with `definition` as its key."""
    alias = _mysql_alias()
    with connections[alias].cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {TABLE}")
        if definition is not None:
            cur.execute(
                f"CREATE TABLE {TABLE} (`key` {definition} PRIMARY KEY, "
                "state VARCHAR(32) NOT NULL, request_hash VARCHAR(255) NOT NULL, "
                "response LONGTEXT, attempts INT NOT NULL DEFAULT 1, "
                "created_at DOUBLE NOT NULL, updated_at DOUBLE NOT NULL, expires_at DOUBLE)"
            )
    return alias


@needs_mysql
class TestDjangoStoreMySQL(StoreConformanceTests):
    """The MySQL dialect (#41): `INSERT` instead of `ON CONFLICT`, a quoted
    `key` column, and a key that has to compare bytes, not a collation."""

    def make_store(self) -> DjangoStore:
        return DjangoStore(using=_mysql_table(), create_table=True)


@needs_mysql
class TestDjangoMySQLSpecifics:
    def test_the_table_is_shared_with_mysql_store(self) -> None:
        """Same table name, and whichever store creates it decides its shape."""
        pytest.importorskip("pymysql")
        from justonce.stores.mysql_store import MySQLStore

        django_store = DjangoStore(using=_mysql_table(), create_table=True)
        mysql_store = MySQLStore(MYSQL_URL or "", create_schema=False)

        assert django_store.claim("charge:v1:Order-1", "h", 60).won
        assert mysql_store.claim("charge:v1:Order-1", "h", 60).lost
        assert mysql_store.claim("charge:v1:order-1", "h", 60).won
        record = django_store.lookup("charge:v1:order-1")
        assert record is not None and record.key == "charge:v1:order-1"

    def test_the_old_varchar_table_is_refused_with_the_fix_in_the_message(self) -> None:
        """`CREATE TABLE IF NOT EXISTS` leaves the old table alone, so the
        store has to notice it rather than run on a key that ignores case."""
        store = DjangoStore(using=_mysql_table("VARCHAR(255)"))
        with pytest.raises(StoreError, match="ALTER TABLE justonce_keys MODIFY"):
            store.claim("charge:v1:Order-1", "h", 60)
        assert store.lookup("charge:v1:Order-1") is None

    def test_a_table_created_after_the_first_claim_is_still_checked(self) -> None:
        """No table is not a pass: the next claim must look again."""
        store = DjangoStore(using=_mysql_table())
        with pytest.raises(StoreError):
            store.claim("k", "h", 60)  # no table yet
        _mysql_table("VARCHAR(255)")
        with pytest.raises(StoreError, match="collation"):
            store.claim("charge:v1:Order-1", "h", 60)

    def test_a_binary_collation_that_pads_spaces_is_refused_too(self) -> None:
        alias = _mysql_table("VARCHAR(191) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin")
        with pytest.raises(StoreError, match="collation utf8mb4_bin"):
            DjangoStore(using=alias, create_table=True)

    def test_the_message_s_alter_makes_the_table_usable(self) -> None:
        store = DjangoStore(using=_mysql_table("VARCHAR(255)"))
        with pytest.raises(StoreError) as refused:
            store.claim("k", "h", 60)
        statement = str(refused.value).split("Convert it once: ", 1)[1]
        with connections["mysql"].cursor() as cur:
            cur.execute(statement)

        store = DjangoStore(using="mysql")
        assert store.claim("charge:v1:Order-1", "h", 60).won
        assert store.claim("charge:v1:order-1", "h", 60).won

    def test_an_overlong_key_with_the_guard_off_is_refused_not_truncated(self) -> None:
        """`max_key_length=None` leaves the width to MySQL.

        `INSERT IGNORE` turned MySQL's "data too long" into a warning and
        stored the first 764 bytes, so these two keys became one, and the
        second intent was read as a replay of the first.
        """
        store = DjangoStore(using=_mysql_table(), create_table=True, max_key_length=None)
        first, second = "k" * 764 + "1", "k" * 764 + "2"
        with pytest.raises(StoreError):
            store.claim(first, "h", 60)
        with pytest.raises(StoreError):
            store.claim(second, "h", 60)
        assert store.count_by_state() == {state: 0 for state in State}

    def test_an_error_other_than_a_duplicate_is_not_a_lost_claim(self) -> None:
        """Django raises `IntegrityError` for a NULL in a NOT NULL column too.

        Read as a duplicate, that would be a lost claim on a key nobody holds.
        """
        store = DjangoStore(using=_mysql_table(), create_table=True)
        with pytest.raises(StoreError, match="1048"):
            store.claim("charge:v1:1", None, 60)  # type: ignore[arg-type]
        assert store.lookup("charge:v1:1") is None

    def test_a_lost_claim_leaves_the_callers_transaction_usable(self) -> None:
        """The duplicate-key error is caught inside the caller's `atomic()`."""
        store = DjangoStore(using=_mysql_table(), create_table=True)
        assert store.claim("charge:v1:1", "h", 60).won
        with transaction.atomic(using="mysql"):
            assert store.claim("charge:v1:1", "h", 60).lost
            assert store.claim("charge:v1:2", "h", 60).won
        assert store.lookup("charge:v1:2") is not None


# 01:30 on 1 November 2026 in New York happens twice: 05:30 UTC in daylight
# time, then 06:30 UTC in standard time. These are the second one.
REPEATED_0130 = 1793514600.0
REPEATED_0159 = REPEATED_0130 + 29 * 60
AFTER_0201 = REPEATED_0130 + 31 * 60


@needs_mysql
class TestDjangoMySQLRepeatedHour:
    """Django does not set the MySQL session's time zone, so it is the
    server's, which can have daylight saving. `SET timestamp` pins the
    server's clock for the session, so the repeated hour can be tested on any
    day."""

    @pytest.fixture
    def store(self):  # type: ignore[no-untyped-def]
        alias = _mysql_table()
        with connections[alias].cursor() as cur:
            cur.execute("SET time_zone = 'America/New_York'")
        try:
            yield DjangoStore(using=alias, create_table=True)
        finally:
            with connections[alias].cursor() as cur:
                cur.execute("SET time_zone = DEFAULT, timestamp = DEFAULT")

    @staticmethod
    def set_clock(at: float) -> None:
        with connections["mysql"].cursor() as cur:
            cur.execute("SET timestamp = %s", [at])

    def test_now_is_exact_in_the_repeated_hour(self, store: DjangoStore) -> None:
        self.set_clock(REPEATED_0130 + 0.123456)
        assert store.now() == pytest.approx(REPEATED_0130 + 0.123456, abs=1e-6)

    def test_a_lease_taken_in_the_repeated_hour_lasts_its_ttl(self, store: DjangoStore) -> None:
        """Taken at 01:59 the second time, the lease must still hold at 02:01."""
        self.set_clock(REPEATED_0159)
        first = store.claim("charge:v1:1", "h", 15 * 60)
        assert first.won
        assert first.record is not None
        assert first.record.created_at == pytest.approx(REPEATED_0159, abs=1e-6)

        self.set_clock(AFTER_0201)
        assert store.claim("charge:v1:1", "h", 15 * 60).lost


class TestKeyWidth:
    """MySQL is the one bundled backend whose `key` column has a declared width.

    The parts that can be checked without a server are checked here: that the
    guard's number still matches the DDL that sets it, and that the vendor
    dispatch picks the right one. The rest runs against MySQL above.
    """

    def test_the_declared_width_matches_the_ddl(self) -> None:
        """If these drift, the guard waves through keys MySQL then truncates.

        `MYSQL_KEY_LENGTH` exists to be compared against `len(key)` before the
        insert. Widening the DDL without moving the constant re-opens the bug
        in the quietest possible way — the guard would still pass, and MySQL
        would still truncate.
        """
        from justonce.stores.django_store import MYSQL_KEY_LENGTH

        ddl = DjangoStore.ddl("mysql")
        assert f"`key`         VARBINARY({MYSQL_KEY_LENGTH * 4})" in ddl, (
            f"the MySQL DDL and MYSQL_KEY_LENGTH ({MYSQL_KEY_LENGTH}) disagree:\n{ddl}"
        )

    def test_the_mysql_ddl_is_mysql_store_s(self) -> None:
        """Both create `justonce_keys` with `CREATE TABLE IF NOT EXISTS`, so in
        a shared database the first one decides the shape for both."""
        mysql_store = pytest.importorskip("justonce.stores.mysql_store")
        assert " ".join(DjangoStore.ddl("mysql").split()) == " ".join(mysql_store.SCHEMA.split())

    def test_auto_follows_the_vendor(self) -> None:
        """SQLite here, so `auto` must report unbounded rather than MySQL's width."""
        store = _fresh()
        assert store.vendor == "sqlite"
        assert store.max_key_length is None

    def test_an_explicit_width_overrides_auto(self) -> None:
        """For anyone who widened the column themselves."""
        assert DjangoStore(max_key_length=768).max_key_length == 768
        assert DjangoStore(max_key_length=None).max_key_length is None

    def test_an_over_length_key_is_refused_before_the_store_is_touched(self) -> None:
        """And as `KeyTooLongError`, not wrapped into `StoreError`.

        The distinction matters to the caller: a store failure is worth
        retrying, a key that cannot be stored is not.
        """
        store = DjangoStore(max_key_length=64)
        with pytest.raises(KeyTooLongError):
            store.claim("k" * 65, "hash", 60)

        assert store.lookup("k" * 65) is None


def test_sqlite_debug_query_logging_formats_placeholders() -> None:
    """Django DEBUG=True / CaptureQueriesContext formats SQLite queries with `%s`."""
    from django.db import connection
    from django.test.utils import CaptureQueriesContext

    store = _fresh()
    with CaptureQueriesContext(connection) as ctx:
        assert store.claim("dbg-1", "h1", ttl_seconds=60.0).won
        store.mark_unknown("dbg-1")
        assert len(store.unresolved()) == 1
        assert store.claim("dbg-2", "h2", ttl_seconds=60.0).won
        store.complete("dbg-2", '{"ok":true}', retention_seconds=0.0)
        store.sweep()
    assert len(ctx) > 0
