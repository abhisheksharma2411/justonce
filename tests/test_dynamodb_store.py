"""DynamoDB store — full conformance against a real endpoint, plus what only it has.

Runs against DynamoDB Local in CI, or any endpoint named by the environment::

    JUSTONCE_TEST_DYNAMODB_URL=http://localhost:8000 pytest

Without one these skip. A stub of the DynamoDB API would have to reimplement
the two things this store depends on, a conditional write that is atomic per
item and the item a failed condition hands back, and a store that passed
against a stand-in and failed against DynamoDB is the outcome to avoid.
"""

from __future__ import annotations

import email.utils
import math
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

boto3 = pytest.importorskip("boto3", reason="pip install justonce[dynamodb]")

from justonce.conformance import StoreConformanceTests  # noqa: E402
from justonce.errors import KeyTooLongError, StoreError  # noqa: E402
from justonce.stores.base import State  # noqa: E402
from justonce.stores.dynamodb_store import (  # noqa: E402
    SWEEP_AFTER,
    DynamoDBStore,
)

DYNAMODB_URL = os.environ.get("JUSTONCE_TEST_DYNAMODB_URL")

pytestmark = pytest.mark.skipif(
    not DYNAMODB_URL, reason="set JUSTONCE_TEST_DYNAMODB_URL to run the DynamoDB store tests"
)


def _client() -> Any:
    # DynamoDB Local accepts any credentials; these keep the tests from
    # picking up, or needing, a real AWS profile.
    return boto3.client(
        "dynamodb",
        endpoint_url=DYNAMODB_URL,
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def _store(client: Any | None = None) -> DynamoDBStore:
    """A store on its own table, so tests cannot see each other's keys."""
    return DynamoDBStore(
        f"jo_test_{uuid.uuid4().hex[:12]}",
        client=client or _client(),
        create_table=True,
    )


@contextmanager
def _calls(client: Any) -> Iterator[list[str]]:
    """Record the name of every DynamoDB operation `client` sends."""
    seen: list[str] = []

    def hook(model: Any, **_: Any) -> None:
        seen.append(model.name)

    client.meta.events.register("before-call.dynamodb", hook)
    try:
        yield seen
    finally:
        client.meta.events.unregister("before-call.dynamodb", hook)


def _raw(store: DynamoDBStore, key: str) -> dict[str, Any]:
    item = store._client.get_item(
        TableName=store.table_name, Key={"pk": {"S": key}}, ConsistentRead=True
    ).get("Item")
    assert item is not None, f"no item for {key!r}"
    return dict(item)


class TestDynamoDBStoreConformance(StoreConformanceTests):
    """The same contract every other store has to satisfy."""

    def make_store(self) -> DynamoDBStore:
        return _store()


class TestDynamoDBSpecifics:
    def test_a_lost_claim_costs_one_request(self) -> None:
        """The loser reads the record off its own failed write.

        `ReturnValuesOnConditionCheckFailure` hands back the item that made the
        condition fail, so there is no second read, and no window between the
        write and a read in which the record could change under the caller.
        """
        client = _client()
        store = _store(client)
        assert store.claim("k", "h", 900).won
        store.now()  # a fresh clock reading, so the claim below needs none

        with _calls(client) as seen:
            claim = store.claim("k", "h", 900)

        assert claim.lost
        assert claim.record is not None and claim.record.request_hash == "h"
        assert seen == ["UpdateItem"], f"a lost claim sent {seen}"

    def test_only_records_safe_to_delete_carry_the_ttl_attribute(self) -> None:
        """DynamoDB TTL deletes whatever carries the attribute, whatever its state.

        A lease or an UNKNOWN record carrying it would be deleted by DynamoDB
        on its own schedule, and the next delivery of that request would find
        no record and run the effect again. Only a terminal record with a
        retention may carry it, rounded up so TTL never deletes early.
        """
        store = _store()

        store.claim("lease", "h", 900)
        assert SWEEP_AFTER not in _raw(store, "lease"), "a live lease is TTL-deletable"

        store.claim("unknown", "h", 900)
        store.mark_unknown("unknown")
        assert SWEEP_AFTER not in _raw(store, "unknown"), "an UNKNOWN record is TTL-deletable"

        store.claim("forever", "h", 900)
        store.complete("forever", "done")
        assert SWEEP_AFTER not in _raw(store, "forever"), (
            "a record kept without retention is TTL-deletable"
        )

        for key, finish in (
            ("done", lambda k: store.complete(k, "ok", retention_seconds=60)),
            ("burned", lambda k: store.fail(k, terminal=True, retention_seconds=60)),
        ):
            store.claim(key, "h", 900)
            finish(key)
            item = _raw(store, key)
            expires_at = float(item["expires_at"]["N"])
            assert int(item[SWEEP_AFTER]["N"]) == math.ceil(expires_at), (
                f"{key}: TTL attribute does not match the retention deadline"
            )

    def test_create_table_turns_on_ttl_for_that_attribute(self) -> None:
        store = _store()
        spec = store._client.describe_time_to_live(TableName=store.table_name)
        description = spec["TimeToLiveDescription"]
        assert description["TimeToLiveStatus"] in ("ENABLED", "ENABLING")
        assert description["AttributeName"] == SWEEP_AFTER

    def test_creating_a_table_that_exists_is_a_no_op(self) -> None:
        client = _client()
        store = _store(client)
        store.claim("k", "h", 900)
        again = DynamoDBStore(store.table_name, client=client, create_table=True)
        assert again.lookup("k") is not None

    def test_the_clock_is_dynamodbs_not_this_hosts(self) -> None:
        """Compared against the `Date` header of a request this test sends itself."""
        store = _store()
        response = store._client.list_tables(Limit=1)
        header = response["ResponseMetadata"]["HTTPHeaders"]["date"]
        server = email.utils.parsedate_to_datetime(header).timestamp()
        # `Date` has whole-second resolution, so allow for the truncation.
        assert abs(store.now() - server) < 2.5

    def test_the_clock_never_runs_backwards(self) -> None:
        """A claim with `ttl_seconds=-1` must be expired to the very next call."""
        store = _store()
        readings = [store.now() for _ in range(50)]
        assert readings == sorted(readings)

    def test_a_jump_in_this_hosts_clock_forces_a_fresh_reading(self) -> None:
        """A wall clock that moved and a monotonic one that did not disagree.

        That is what a suspended and resumed host looks like, and the reading
        extrapolated across it would be stale by however long the host slept.
        """
        client = _client()
        store = _store(client)
        store.now()
        before = store.now()
        real = time.time
        try:
            time.time = lambda: real() + 1800
            with _calls(client) as seen:
                after = store.now()
        finally:
            time.time = real
        assert seen, "the clock was extrapolated across a jump instead of re-read"
        assert after - before < 60, "the store's clock followed this host's jump"

    def test_a_key_dynamodb_cannot_hold_is_refused_by_name(self) -> None:
        """DynamoDB holds 2048 bytes of key; 512 characters fit whatever they are."""
        store = _store()
        key = "charge:v1:" + "€" * 700  # 2110 bytes, 710 characters
        with pytest.raises(KeyTooLongError):
            store.claim(key, "h", 900)

    def test_the_ledger_query_is_refused_by_name(self) -> None:
        from justonce.core import Idempotent
        from justonce.errors import UnsupportedByStore

        engine = Idempotent(_store())
        with pytest.raises(UnsupportedByStore) as excinfo:
            engine.query()
        assert "DynamoDBStore" in str(excinfo.value)

    def test_an_unreachable_endpoint_is_a_store_error(self) -> None:
        from botocore.config import Config

        client = boto3.client(
            "dynamodb",
            endpoint_url="http://127.0.0.1:9",
            region_name="us-east-1",
            aws_access_key_id="test",
            aws_secret_access_key="test",
            config=Config(connect_timeout=1, read_timeout=1, retries={"max_attempts": 1}),
        )
        store = DynamoDBStore("unreachable", client=client)
        with pytest.raises(StoreError):
            store.claim("k", "h", 900)

    def test_a_swept_record_is_gone_and_a_kept_one_is_not(self) -> None:
        store = _store()
        for key, retention in (("old", -1), ("new", 3600)):
            store.claim(key, "h", 900)
            store.complete(key, key, retention_seconds=retention)
        store.claim("unknown", "h", -1)
        store.mark_unknown("unknown")

        assert store.sweep() == 1
        assert store.lookup("old") is None
        assert store.lookup("new") is not None
        assert _found_state(store, "unknown") is State.UNKNOWN


def _found_state(store: DynamoDBStore, key: str) -> State:
    record = store.lookup(key)
    assert record is not None
    return record.state
