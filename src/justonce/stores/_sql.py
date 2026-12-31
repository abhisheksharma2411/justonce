"""Shared SQL dialect statements for SQLite, Postgres, and Django stores."""

from __future__ import annotations

TABLE = "justonce_keys"

#: Longest key, in characters, that the MySQL `key` column holds whole.
MYSQL_KEY_LENGTH = 191

DDL: dict[str, str] = {
    "postgresql": f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    key           TEXT        PRIMARY KEY,
    state         TEXT        NOT NULL,
    request_hash  TEXT        NOT NULL,
    response      JSONB,
    attempts      INTEGER     NOT NULL DEFAULT 1,
    created_at    DOUBLE PRECISION NOT NULL,
    updated_at    DOUBLE PRECISION NOT NULL,
    expires_at    DOUBLE PRECISION
)""",
    # VARBINARY(764) holds 191 4-byte UTF-8 chars under MySQL's 767-byte index limit;
    # widen both MYSQL_KEY_LENGTH and this column together if longer keys are needed.
    "mysql": f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    `key`         VARBINARY({MYSQL_KEY_LENGTH * 4}) PRIMARY KEY,
    state         VARCHAR(16) NOT NULL,
    request_hash  VARCHAR(128) NOT NULL,
    response      JSON,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    DOUBLE NOT NULL,
    updated_at    DOUBLE NOT NULL,
    expires_at    DOUBLE,
    KEY justonce_keys_state_updated (state, updated_at)
)
""",
    "sqlite": f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    key           TEXT    PRIMARY KEY,
    state         TEXT    NOT NULL,
    request_hash  TEXT    NOT NULL,
    response      TEXT,
    attempts      INTEGER NOT NULL DEFAULT 1,
    created_at    REAL    NOT NULL,
    updated_at    REAL    NOT NULL,
    expires_at    REAL
)""",
}

NOW: dict[str, str] = {
    # clock_timestamp() advances within a transaction; now() is frozen at txn start.
    "postgresql": "EXTRACT(EPOCH FROM clock_timestamp())",
    # UTC_TIMESTAMP(6) gives microsecond precision without timezone-session drift.
    "mysql": "TIMESTAMPDIFF(MICROSECOND, '1970-01-01', UTC_TIMESTAMP(6)) / 1e6",
    "sqlite": "((julianday('now') - 2440587.5) * 86400.0)",
}

PLACEHOLDER: dict[str, str] = {
    "postgresql": "%s",
    "mysql": "%s",
    "sqlite": "?",
}


def key_column(vendor: str) -> str:
    """Quoted key column name for `vendor` (`key` is reserved in MySQL)."""
    return "`key`" if vendor == "mysql" else "key"


def unchanged_clause(vendor: str, *, placeholder: str | None = None) -> str:
    """Fenced-write predicate holding while the record matches what was read."""
    p = placeholder or PLACEHOLDER[vendor]
    return f"AND state = {p} AND attempts = {p} AND updated_at = {p}"


def insert_sql(vendor: str, *, placeholder: str | None = None) -> str:
    """Atomic claim INSERT statement for `vendor`, with server-side timestamps."""
    now = NOW[vendor]
    p = placeholder or PLACEHOLDER[vendor]
    cols = "created_at, updated_at, expires_at"
    times = f"{now}, {now}, {now} + {p}"
    # No INSERT IGNORE: it silently swallows non-duplicate errors (e.g. data too long).
    if vendor == "mysql":
        return (
            f"INSERT INTO {TABLE} (`key`, state, request_hash, {cols}) "
            f"VALUES ({p}, {p}, {p}, {times})"
        )
    conflict = (
        "ON CONFLICT (key) DO NOTHING" if vendor == "postgresql" else "ON CONFLICT(key) DO NOTHING"
    )
    return (
        f"INSERT INTO {TABLE} (key, state, request_hash, {cols}) "
        f"VALUES ({p}, {p}, {p}, {times}) {conflict}"
    )


def reclaim_sql(vendor: str, *, placeholder: str | None = None) -> str:
    """Conditional expired-lease reclaim UPDATE statement for `vendor`."""
    now = NOW[vendor]
    p = placeholder or PLACEHOLDER[vendor]
    kcol = key_column(vendor)
    return (
        f"UPDATE {TABLE} SET state = {p}, request_hash = {p}, "
        f"updated_at = {now}, expires_at = {now} + {p}, "
        "attempts = attempts + 1, response = NULL "
        f"WHERE {kcol} = {p} AND state = {p} AND request_hash = {p} "
        f"AND expires_at IS NOT NULL AND expires_at < {now}"
    )


def mark_unknown_sql(vendor: str, *, placeholder: str | None = None) -> str:
    """Transition a key to `UNKNOWN` with no expiry."""
    now = NOW[vendor]
    p = placeholder or PLACEHOLDER[vendor]
    kcol = key_column(vendor)
    return (
        f"UPDATE {TABLE} SET state = {p}, updated_at = {now}, "
        f"expires_at = NULL WHERE {kcol} = {p}"
    )


def sweep_sql(vendor: str, *, has_before: bool, placeholder: str | None = None) -> str:
    """Delete expired terminal rows for `vendor`."""
    p = placeholder or PLACEHOLDER[vendor]
    cutoff = p if has_before else NOW[vendor]
    return (
        f"DELETE FROM {TABLE} WHERE state IN ({p}, {p}) "
        f"AND expires_at IS NOT NULL AND expires_at < {cutoff}"
    )


def unresolved_sql(
    vendor: str, *, cols: str, has_older_than: bool, placeholder: str | None = None
) -> str:
    """Select `UNKNOWN` rows older than `older_than` (or store clock), oldest first."""
    p = placeholder or PLACEHOLDER[vendor]
    cutoff = p if has_older_than else NOW[vendor]
    return (
        f"SELECT {cols} FROM {TABLE} WHERE state = {p} "
        f"AND updated_at <= {cutoff} ORDER BY updated_at ASC LIMIT {p}"
    )
