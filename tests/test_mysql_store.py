"""MySQLStore specifics (#1, #42). The contract itself is in the conformance suite.

These cover what is MySQL's own: the claim must not hide errors other than the
duplicate key, every connection must run in UTC with autocommit whatever the
caller passes, a table whose key column has a collation is refused, and the
table stays shareable with `SQLAlchemyStore`.

    JUSTONCE_TEST_MYSQL_URL=mysql://root:root@127.0.0.1:3306/justonce_test pytest
"""

from __future__ import annotations

import os
import re

import pytest

pymysql = pytest.importorskip("pymysql", reason="pip install justonce[mysql]")

from justonce.errors import StoreError  # noqa: E402
from justonce.stores.mysql_store import SCHEMA, MySQLStore, _parse_dsn  # noqa: E402

MYSQL_URL = os.environ.get("JUSTONCE_TEST_MYSQL_URL")
needs_mysql = pytest.mark.skipif(not MYSQL_URL, reason="set JUSTONCE_TEST_MYSQL_URL to run")


def _columns(ddl: str) -> dict[str, str]:
    """Column name to declared type, from a CREATE TABLE string."""
    out = {}
    for line in ddl.splitlines():
        match = re.match(r"\s*`?(\w+)`?\s+([A-Z]+(?:\(\d+\))?)", line)
        if match and match.group(1) not in ("CREATE", "KEY"):
            out[match.group(1)] = match.group(2)
    return out


class TestWithoutADatabase:
    def test_the_ddl_matches_the_sqlalchemy_mysql_schema(self) -> None:
        # Both stores create `justonce_keys` with CREATE TABLE IF NOT EXISTS, so
        # in a shared database the first one decides the shape for both.
        sqlalchemy_store = pytest.importorskip("justonce.stores.sqlalchemy_store")
        theirs = _columns(sqlalchemy_store._MYSQL.schema()[0])
        ours = _columns(SCHEMA)
        assert ours["key"] == "VARBINARY(764)"
        assert ours == theirs

    def test_the_dsn_is_decoded(self) -> None:
        params = _parse_dsn("mysql://app%40svc:p%3Ass@db.internal:3307/payments")
        assert params == {
            "host": "db.internal",
            "port": 3307,
            "database": "payments",
            "user": "app@svc",
            "password": "p:ss",
        }
        assert _parse_dsn("mysql+pymysql://u@h/d")["port"] == 3306

    def test_a_dsn_without_a_database_is_refused(self) -> None:
        with pytest.raises(ValueError, match="name a database"):
            _parse_dsn("mysql://u:p@host:3306/")

    def test_a_dsn_for_another_database_is_refused(self) -> None:
        with pytest.raises(ValueError, match="mysql://"):
            _parse_dsn("postgresql://u:p@host/db")

    def test_an_unreachable_server_is_a_store_error(self) -> None:
        with pytest.raises(StoreError, match="could not connect"):
            MySQLStore("mysql://u:p@127.0.0.1:1/db", connect_args={"connect_timeout": 1})


@needs_mysql
class TestAgainstMySQL:
    @pytest.fixture(autouse=True)
    def _fresh_table(self) -> None:
        with pymysql.connect(**_parse_dsn(MYSQL_URL)) as conn, conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS justonce_keys")

    @staticmethod
    def raw(sql: str) -> None:
        dsn = _parse_dsn(MYSQL_URL)
        with pymysql.connect(**dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(sql)

    def test_every_connection_is_utc_and_autocommit_whatever_was_passed(self) -> None:
        store = MySQLStore(
            MYSQL_URL,
            connect_args={"autocommit": False, "init_command": "SET time_zone = '+05:00'"},
        )
        with store._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT @@session.time_zone, @@autocommit")
            assert cur.fetchone() == ("+00:00", 1)

    def test_an_error_other_than_a_duplicate_is_not_reported_as_a_lost_claim(self) -> None:
        # INSERT IGNORE would turn this NULL into '' and report a won claim on a
        # row that is not what was written. Only error 1062 means "lost".
        store = MySQLStore(MYSQL_URL)
        with pytest.raises(StoreError, match="claim failed"):
            store.claim("k", None, 60)  # type: ignore[arg-type]
        assert store.lookup("k") is None

    def test_a_lost_claim_reports_the_winner_s_record(self) -> None:
        store = MySQLStore(MYSQL_URL)
        assert store.claim("k", "h", 60).won
        lost = store.claim("k", "h", 60)
        assert not lost.won
        assert lost.record is not None and lost.record.key == "k"

    def test_the_old_varchar_table_is_refused_and_the_alter_fixes_it(self) -> None:
        self.raw(
            "CREATE TABLE justonce_keys (`key` VARCHAR(191) PRIMARY KEY, "
            "state VARCHAR(16) NOT NULL, request_hash VARCHAR(128) NOT NULL, response JSON, "
            "attempts INTEGER NOT NULL DEFAULT 1, created_at DOUBLE NOT NULL, "
            "updated_at DOUBLE NOT NULL, expires_at DOUBLE)"
        )
        with pytest.raises(StoreError, match="collation utf8mb4_0900_ai_ci") as refused:
            MySQLStore(MYSQL_URL)

        self.raw(str(refused.value).split("Convert it once: ", 1)[1])
        store = MySQLStore(MYSQL_URL)
        assert store.claim("charge:v1:Order-1", "h", 60).won
        assert store.claim("charge:v1:order-1", "h", 60).won

    def test_a_padding_binary_collation_is_refused_too(self) -> None:
        self.raw(
            "CREATE TABLE justonce_keys (`key` VARCHAR(191) CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin PRIMARY KEY, state VARCHAR(16) NOT NULL)"
        )
        with pytest.raises(StoreError, match="collation utf8mb4_bin"):
            MySQLStore(MYSQL_URL, create_schema=False)

    def test_no_table_and_no_schema_is_not_refused(self) -> None:
        MySQLStore(MYSQL_URL, create_schema=False)

    def test_the_table_is_shared_with_sqlalchemy_store(self) -> None:
        sqlalchemy = pytest.importorskip("sqlalchemy")
        from justonce.stores.sqlalchemy_store import SQLAlchemyStore

        url = MYSQL_URL
        if url.startswith("mysql://"):
            url = "mysql+pymysql://" + url[len("mysql://") :]
        theirs = SQLAlchemyStore(sqlalchemy.create_engine(url, future=True))
        ours = MySQLStore(MYSQL_URL)

        assert theirs.claim("shared", "h", 60).won
        assert not ours.claim("shared", "h", 60).won
        ours.complete("shared", {"id": 7})
        assert theirs.lookup("shared").response == {"id": 7}
