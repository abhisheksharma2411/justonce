"""MongoDB store — full conformance against a real server, plus what only it has.

Runs against the MongoDB in CI, or any server named by the environment::

    JUSTONCE_TEST_MONGO_URL=mongodb://localhost:27017 pytest

No fake, for the reason the Redis tests give: the store is an update pipeline,
and what it depends on — that one `findOneAndUpdate` is atomic, how `$$NOW`
behaves, how a missing field compares to a number — is exactly what a stand-in
would get subtly wrong. Without a server these skip.
"""

from __future__ import annotations

import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

pymongo = pytest.importorskip("pymongo", reason="pip install justonce[mongo]")

from justonce import Idempotent, operation_key  # noqa: E402
from justonce.conformance import StoreConformanceTests  # noqa: E402
from justonce.errors import StoreError  # noqa: E402
from justonce.stores.base import QueryableStore, State  # noqa: E402
from justonce.stores.mongo_store import MongoStore  # noqa: E402

MONGO_URL = os.environ.get("JUSTONCE_TEST_MONGO_URL")

pytestmark = pytest.mark.skipif(
    not MONGO_URL, reason="set JUSTONCE_TEST_MONGO_URL to run the MongoDB store tests"
)


def _store() -> MongoStore:
    """A store on its own collection, so tests cannot see each other's keys.

    A fresh collection rather than dropping one: the URL may point at a server
    someone else is using.
    """
    return MongoStore(
        MONGO_URL, database="justonce_test", collection=f"keys_{uuid.uuid4().hex[:12]}"
    )


class TestMongoStoreConformance(StoreConformanceTests):
    """The same contract every other store has to satisfy."""

    def make_store(self) -> MongoStore:
        return _store()


class TestMongoSpecifics:
    def test_it_answers_the_ledger_query(self) -> None:
        assert isinstance(_store(), QueryableStore)

    def test_sweep_on_the_store_clock_keeps_a_record_with_no_retention(self) -> None:
        """A missing `expires_at` compares below every number in MongoDB.

        So `expires_at < $$NOW` alone is true for a record kept forever, and
        the sweep the CLI runs nightly, which uses the store's clock, would
        delete it. The conformance suite only sweeps with an explicit cutoff.
        """
        store = _store()
        store.claim("kept", "h", 60)
        store.complete("kept", "done")
        store.claim("failed", "h", 60)
        store.fail("failed", terminal=True)
        store.claim("expired", "h", 60)
        store.complete("expired", "done", retention_seconds=-1)

        assert store.sweep() == 1
        assert store.lookup("kept") is not None
        assert store.lookup("failed") is not None
        assert store.lookup("expired") is None

    def test_an_unknown_record_is_not_reclaimed_as_an_expired_lease(self) -> None:
        """Its `expires_at` is gone, which is also "less than now"."""
        store = _store()
        store.claim("k", "h", ttl_seconds=-1)
        store.mark_unknown("k")
        claim = store.claim("k", "h", 60)
        assert claim.lost
        assert claim.record is not None and claim.record.state is State.UNKNOWN

    def test_unresolved_on_the_store_clock(self) -> None:
        store = _store()
        store.claim("k", "h", 60)
        store.mark_unknown("k")
        time.sleep(0.01)
        assert [r.key for r in store.unresolved()] == ["k"]
        assert store.unresolved(older_than=0) == []

    def test_a_dollar_string_is_a_value_not_a_field_path(self) -> None:
        """Inside a pipeline, `"$state"` would otherwise read the state field."""
        store = _store()
        assert store.claim("k", "$state", ttl_seconds=-1).won
        record = store.lookup("k")
        assert record is not None and record.request_hash == "$state"
        # The reclaim compares against the literal too.
        assert store.claim("k", "$state", 60).won
        assert store.claim("other", "$request_hash", 60).won
        assert store.claim("other", "in_progress", ttl_seconds=60).lost

    def test_a_response_round_trips_whatever_it_looks_like(self) -> None:
        store = _store()
        for i, value in enumerate(["$total", {"$set": 1}, [1, "$x"], None, 0, "", False]):
            key = f"r{i}"
            store.claim(key, "h", 60)
            store.complete(key, value)
            record = store.lookup(key)
            assert record is not None and record.response == value

    def test_a_regex_character_in_the_prefix_is_literal(self) -> None:
        store = _store()
        for key in ("charge.v1:a", "chargeXv1:b", "a+b:1", "aab:2", "x(y:3", "x\\d:4", "x5:5"):
            store.claim(key, "h", 60)
        assert {r.key for r in store.query(prefix="charge.v1")} == {"charge.v1:a"}
        assert {r.key for r in store.query(prefix="a+b")} == {"a+b:1"}
        assert {r.key for r in store.query(prefix="x(y")} == {"x(y:3"}
        assert {r.key for r in store.query(prefix="x\\d")} == {"x\\d:4"}
        assert store.count_by_state(prefix="charge.v1")[State.IN_PROGRESS] == 1

    def test_writes_wait_for_a_majority_whatever_the_client_says(self) -> None:
        """A claim the primary alone acknowledged can vanish in a failover.

        The new primary never saw it, the retry wins a second claim, and the
        effect runs twice. So the store's collection overrides the client.
        """
        client = pymongo.MongoClient(MONGO_URL, w=1, readConcernLevel="local")
        store = MongoStore(client=client, database="justonce_test",
                           collection=f"keys_{uuid.uuid4().hex[:12]}")
        assert store.collection.write_concern.document == {"w": "majority"}
        assert store.collection.read_concern.level == "majority"

    def test_the_create_race_through_the_engine_runs_the_effect_once(self) -> None:
        """24 threads, one new key, through `Idempotent.run`."""
        engine = Idempotent(_store())
        ran: list[int] = []
        key = operation_key("charge", "order_1")

        def attempt(_: int) -> bool:
            try:
                engine.run(key, lambda: ran.append(1) or "ok")
            except Exception:
                return False
            return True

        with ThreadPoolExecutor(max_workers=24) as pool:
            list(pool.map(attempt, range(24)))
        assert ran == [1]

    def test_a_reclaim_counts_the_attempt_and_keeps_created_at(self) -> None:
        store = _store()
        first = store.claim("k", "h", ttl_seconds=-1).record
        assert first is not None and first.attempts == 1
        time.sleep(0.01)
        again = store.claim("k", "h", 60).record
        assert again is not None
        assert again.attempts == 2
        assert again.created_at == first.created_at
        assert again.updated_at is not None and first.updated_at is not None
        assert again.updated_at > first.updated_at

    def test_a_lost_claim_changes_nothing(self) -> None:
        store = _store()
        store.claim("k", "h", 3600)
        before = store.lookup("k")
        assert store.claim("k", "h", 3600).lost
        assert store.lookup("k") == before

    def test_an_unreachable_server_is_a_store_error(self) -> None:
        client = pymongo.MongoClient(
            "mongodb://127.0.0.1:1", serverSelectionTimeoutMS=100, connect=False
        )
        store = MongoStore(client=client, create_indexes=False)
        for call in (
            lambda: store.claim("k", "h", 60),
            lambda: store.complete("k", 1),
            lambda: store.fail("k", terminal=False),
            lambda: store.mark_unknown("k"),
            lambda: store.lookup("k"),
            lambda: store.sweep(),
            lambda: store.unresolved(),
            lambda: store.query(),
            lambda: store.count_by_state(),
            store.now,
            store.create_indexes,
        ):
            with pytest.raises(StoreError):
                call()

    def test_losing_the_create_race_retries_the_same_statement(self) -> None:
        """Two upserts creating one `_id` collide on the index; the loser re-runs.

        MongoDB usually retries this itself, so it is forced here: the first
        attempt raises as the server would, and the retry must find the winner's
        document and lose to it rather than fail the caller.
        """
        store = _store()
        real = store.collection
        assert store.claim("k", "winner", 3600).won

        class Collides:
            calls = 0

            def find_one_and_update(self, *args: object, **kwargs: object) -> object:
                Collides.calls += 1
                if Collides.calls == 1:
                    raise pymongo.errors.DuplicateKeyError("E11000 duplicate key")
                return real.find_one_and_update(*args, **kwargs)

        store._collection = Collides()
        claim = store.claim("k", "winner", 3600)
        assert Collides.calls == 2
        assert claim.lost
        assert claim.record is not None and claim.record.request_hash == "winner"

    def test_a_create_race_that_never_settles_is_a_store_error(self) -> None:
        store = _store()

        class AlwaysCollides:
            def find_one_and_update(self, *args: object, **kwargs: object) -> object:
                raise pymongo.errors.DuplicateKeyError("E11000 duplicate key")

        store._collection = AlwaysCollides()
        with pytest.raises(StoreError, match="create race"):
            store.claim("k", "h", 60)

    def test_a_url_or_a_client_is_required(self) -> None:
        with pytest.raises(ValueError, match="url or a client"):
            MongoStore()

    def test_the_clock_is_the_servers(self) -> None:
        assert abs(_store().now() - time.time()) < 5
