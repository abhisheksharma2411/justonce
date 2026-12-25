"""MongoDB store (#4).

Requires the ``mongo`` extra and MongoDB 4.2 or newer::

    pip install justonce[mongo]

    from justonce.stores import MongoStore
    justonce.configure(MongoStore("mongodb://localhost:27017/?replicaSet=rs0"))

One document per key, with the key as ``_id``. The unique index on ``_id`` is
what decides the winner, as the primary key does in the SQL stores.

**The claim is one `findOneAndUpdate` with upsert and an update pipeline.** It
creates the document when there is none, reclaims it when the lease has expired
and the request hash matches, and leaves it alone otherwise, all in one
single-document write, which MongoDB applies atomically. Each caller writes a
random token only on the branch where it wins, and reads back the document the
write produced; the caller whose token is on it won. There is no read before
the write, and no second statement for the reclaim, so there is no window in
which two callers can both see the key free. Two upserts racing to *create* the
document can still collide on the ``_id`` index; the loser of that race retries
the same statement, which now finds the document and loses the claim normally.

**Every timestamp is MongoDB's ``$$NOW``**, which an update pipeline can read,
so a lease means the same thing to every host that reaches the cluster. `now()`
is the server's ``localTime`` from ``hello``. Both have millisecond precision.

**Writes and reads use majority concern, whatever the client was built with.**
A claim acknowledged by the primary alone can be rolled back if that primary
fails over before a secondary has it. The new primary has never seen the key,
the client's retry wins a second claim, and the effect runs twice. A claim is
only reported as won once a majority of the replica set holds it, and reads
only return what a failover cannot undo. This costs a replication round trip per
claim, and that is the price of the guarantee rather than an option on it.

**A missing timestamp compares as less than any number.** MongoDB orders null
and missing below numbers in expressions, so a naive ``expires_at < now`` in an
expression is true for a record with no expiry, and `sweep` would delete every
terminal record kept without retention. Every comparison here first requires
the field to be a number; in the reclaim, where the state check already rules
out records with no expiry, that is a second guard rather than the only one.

The request hash is wrapped in ``$literal`` inside pipelines, because a hash of
``"$state"`` would otherwise be read as a field path. A response needs no
wrapping: it is stored as JSON text, which never starts with ``$``.

A TTL index would be the obvious way to expire records, and is not used: it
deletes on its own schedule, about once a minute, and would delete in-progress
and unknown records whose deadline has passed. Deletion is `sweep`'s job alone,
as in every other store.
"""

from __future__ import annotations

import datetime
import json
import uuid
from collections.abc import Sequence
from typing import Any

from ..errors import StoreError
from .base import Claim, Record, State, check_key_length, decode_response

try:  # pragma: no cover - import guard
    import pymongo
    from pymongo.errors import DuplicateKeyError, PyMongoError
    from pymongo.read_concern import ReadConcern
    from pymongo.write_concern import WriteConcern
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "MongoStore requires pymongo. Install with: pip install justonce[mongo]"
    ) from exc

__all__ = ["MongoStore"]

#: The store's clock in seconds, as a double, inside an aggregation expression.
_NOW: dict[str, Any] = {"$divide": [{"$toLong": "$$NOW"}, 1000]}

_TERMINAL = (State.SUCCEEDED.value, State.FAILED.value)

#: How many times a claim retries after losing the race to create the document.
#: One is enough in principle, since the document then exists; the rest absorb
#: a release deleting it again in between.
_CREATE_RACE_RETRIES = 5


def _is_number(field: str) -> dict[str, Any]:
    return {"$in": [{"$type": field}, ["double", "int", "long", "decimal"]]}


def _escape_regex(prefix: str) -> str:
    """A regex matching `prefix` literally, for a ``^``-anchored prefix match.

    Every ASCII character that is not a letter or digit is backslashed. In PCRE
    a backslash before a non-alphanumeric character always means that character
    itself, so this never builds an escape sequence by accident. A prefix of
    ``charge.v1`` must not match ``chargeXv1``.
    """
    return "".join(
        "\\" + ch if ch.isascii() and not ch.isalnum() else ch for ch in prefix
    )


class MongoStore:
    """MongoDB-backed store.

    Args:
        url: a MongoDB connection string. Ignored when `client` is given.
        client: an existing `pymongo.MongoClient`, to share the application's
            connection pool.
        database: the database holding the collection.
        collection: the collection name.
        create_indexes: create the indexes `unresolved`, `sweep` and `query`
            use. Creating an index that exists is a no-op.
    """

    #: Times come from the MongoDB server.
    clock = "store"

    #: MongoDB stores ``_id`` whole and, from 4.2, no longer limits index key
    #: size, so there is no width to truncate against.
    max_key_length: int | None = None

    def __init__(
        self,
        url: str | None = None,
        *,
        client: Any | None = None,
        database: str = "justonce",
        collection: str = "justonce_keys",
        create_indexes: bool = True,
    ) -> None:
        if client is not None:
            self._client = client
        elif url is not None:
            self._client = pymongo.MongoClient(url, tz_aware=True)
        else:
            raise ValueError("MongoStore needs either a url or a client")
        self._collection = self._client[database].get_collection(
            collection,
            write_concern=WriteConcern(w="majority"),
            read_concern=ReadConcern("majority"),
        )
        if create_indexes:
            self.create_indexes()

    @property
    def collection(self) -> Any:
        """The collection, with the concerns this store requires applied."""
        return self._collection

    def create_indexes(self) -> None:
        try:
            self._collection.create_index([("state", 1), ("updated_at", 1)])
            self._collection.create_index([("state", 1), ("expires_at", 1)])
            self._collection.create_index([("created_at", 1), ("_id", 1)])
        except PyMongoError as exc:
            raise StoreError(f"could not create mongo indexes: {exc}") from exc

    # -- contract -----------------------------------------------------------

    def now(self) -> float:
        """The MongoDB server's clock. See `justonce.stores.base.Store.now`."""
        try:
            local = self._client.admin.command("hello")["localTime"]
        except PyMongoError as exc:
            raise StoreError(f"could not read the mongo clock: {exc}") from exc
        if local.tzinfo is None:
            local = local.replace(tzinfo=datetime.timezone.utc)
        return float(local.timestamp())

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        check_key_length(key, self.max_key_length, "mongo")
        token = uuid.uuid4().hex
        absent = {"$eq": [{"$type": "$state"}, "missing"]}
        # `request_hash` equality is the divergence guard: an expired lease
        # means the holder died, not that the key is free for another request.
        reclaimable = {
            "$and": [
                {"$eq": ["$state", State.IN_PROGRESS.value]},
                {"$eq": ["$request_hash", {"$literal": request_hash}]},
                _is_number("$expires_at"),
                {"$lt": ["$expires_at", _NOW]},
            ]
        }

        def won(value: Any, otherwise: Any) -> dict[str, Any]:
            return {"$cond": ["$_jo_won", value, otherwise]}

        pipeline = [
            {"$set": {"_jo_new": absent, "_jo_won": {"$or": [absent, reclaimable]}}},
            {
                "$set": {
                    "state": won(State.IN_PROGRESS.value, "$state"),
                    "request_hash": won({"$literal": request_hash}, "$request_hash"),
                    "attempts": {
                        "$cond": ["$_jo_new", 1, won({"$add": ["$attempts", 1]}, "$attempts")]
                    },
                    "created_at": {"$cond": ["$_jo_new", _NOW, "$created_at"]},
                    "updated_at": won(_NOW, "$updated_at"),
                    "expires_at": won({"$add": [_NOW, ttl_seconds]}, "$expires_at"),
                    "response": won("$$REMOVE", "$response"),
                    "claim_token": won(token, "$claim_token"),
                }
            },
            {"$unset": ["_jo_new", "_jo_won"]},
        ]
        for _ in range(_CREATE_RACE_RETRIES):
            try:
                doc = self._collection.find_one_and_update(
                    {"_id": key},
                    pipeline,
                    upsert=True,
                    return_document=pymongo.ReturnDocument.AFTER,
                )
            except DuplicateKeyError:
                # Another caller created the document between our match and our
                # insert. Run the same statement again; it will now find it.
                continue
            except PyMongoError as exc:
                raise StoreError(f"mongo claim failed for {key!r}: {exc}") from exc
            return Claim(won=doc.get("claim_token") == token, record=self._record(doc))
        raise StoreError(f"mongo claim for {key!r} lost the create race repeatedly")

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        mine = {
            "_id": claimed.key,
            "state": State.IN_PROGRESS.value,
            "attempts": claimed.attempts,
            "updated_at": claimed.updated_at,
        }
        pipeline = [{"$set": {"expires_at": {"$add": [_NOW, ttl_seconds]}}}]
        result = self._write(
            "renewal", claimed.key, lambda: self._collection.update_one(mine, pipeline)
        )
        return bool(result.matched_count == 1)

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        self._terminal(key, State.SUCCEEDED, response, retention_seconds)

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        if terminal:
            self._terminal(key, State.FAILED, None, retention_seconds)
            return
        self._write("release", key, lambda: self._collection.delete_one({"_id": key}))

    def write_outcome(
        self,
        seen: Record,
        state: State | None,
        response: Any = None,
        *,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.FencedStore`."""
        unchanged = {
            "_id": seen.key,
            "state": seen.state.value,
            "attempts": seen.attempts,
            "updated_at": seen.updated_at,
        }
        if state is None:
            deleted = self._write(
                "release", seen.key, lambda: self._collection.delete_one(unchanged)
            )
            return bool(deleted.deleted_count == 1)
        written = self._terminal(seen.key, state, response, retention_seconds, unchanged)
        return bool(written.matched_count == 1)

    def complete_unknown(
        self,
        key: str,
        response: Any,
        *,
        updated_at: float,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        written = self._terminal(
            key, State.SUCCEEDED, response, retention_seconds, self._unknown_since(key, updated_at)
        )
        return bool(written.matched_count == 1)

    def release_unknown(self, key: str, *, updated_at: float) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        result = self._write(
            "release",
            key,
            lambda: self._collection.delete_one(self._unknown_since(key, updated_at)),
        )
        return bool(result.deleted_count == 1)

    @staticmethod
    def _unknown_since(key: str, updated_at: float) -> dict[str, Any]:
        return {"_id": key, "state": State.UNKNOWN.value, "updated_at": updated_at}

    def mark_unknown(self, key: str) -> None:
        pipeline = [
            {
                "$set": {
                    "state": State.UNKNOWN.value,
                    "updated_at": _NOW,
                    "expires_at": "$$REMOVE",
                }
            }
        ]
        self._write(
            "mark_unknown", key, lambda: self._collection.update_one({"_id": key}, pipeline)
        )

    def lookup(self, key: str) -> Record | None:
        try:
            doc = self._collection.find_one({"_id": key})
        except PyMongoError as exc:
            raise StoreError(f"mongo lookup failed for {key!r}: {exc}") from exc
        return self._record(doc) if doc is not None else None

    def sweep(self, *, before: float | None = None) -> int:
        cutoff: Any = _NOW if before is None else {"$literal": before}
        filter_ = {
            "state": {"$in": list(_TERMINAL)},
            # Without the type check a record kept with no retention, whose
            # expires_at is absent, compares below the cutoff and is deleted.
            "$expr": {"$and": [_is_number("$expires_at"), {"$lt": ["$expires_at", cutoff]}]},
        }
        try:
            return int(self._collection.delete_many(filter_).deleted_count)
        except PyMongoError as exc:
            raise StoreError(f"mongo sweep failed: {exc}") from exc

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        cutoff: Any = _NOW if older_than is None else {"$literal": older_than}
        filter_ = {
            "state": State.UNKNOWN.value,
            "$expr": {"$and": [_is_number("$updated_at"), {"$lte": ["$updated_at", cutoff]}]},
        }
        try:
            docs = list(
                self._collection.find(filter_).sort([("updated_at", 1), ("_id", 1)]).limit(limit)
            )
        except PyMongoError as exc:
            raise StoreError(f"mongo unresolved failed: {exc}") from exc
        return [self._record(doc) for doc in docs]

    # -- ledger query (#27) --------------------------------------------------

    def _filters(
        self,
        prefix: str | None,
        states: Sequence[State] | None,
        since: float | None,
        until: float | None,
    ) -> dict[str, Any] | None:
        """Shared filter for `query` and `count_by_state`; None matches nothing."""
        filter_: dict[str, Any] = {}
        if prefix is not None:
            filter_["_id"] = {"$regex": "^" + _escape_regex(prefix)}
        if states is not None:
            if not states:
                return None
            filter_["state"] = {"$in": [State(s).value for s in states]}
        window: dict[str, float] = {}
        if since is not None:
            window["$gte"] = since
        if until is not None:
            window["$lt"] = until
        if window:
            filter_["created_at"] = window
        return filter_

    def query(
        self,
        *,
        prefix: str | None = None,
        states: Sequence[State] | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> list[Record]:
        """See `justonce.stores.base.LedgerQueryStore.query`."""
        filter_ = self._filters(prefix, states, since, until)
        if filter_ is None:
            return []
        try:
            docs = list(
                self._collection.find(filter_).sort([("created_at", 1), ("_id", 1)]).limit(limit)
            )
        except PyMongoError as exc:
            raise StoreError(f"mongo query failed: {exc}") from exc
        return [self._record(doc) for doc in docs]

    def count_by_state(
        self,
        *,
        prefix: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> dict[State, int]:
        """See `justonce.stores.base.LedgerQueryStore.count_by_state`."""
        filter_ = self._filters(prefix, None, since, until) or {}
        counts = {state: 0 for state in State}
        try:
            rows = self._collection.aggregate(
                [{"$match": filter_}, {"$group": {"_id": "$state", "n": {"$sum": 1}}}]
            )
            for row in rows:
                counts[State(row["_id"])] = int(row["n"])
        except PyMongoError as exc:
            raise StoreError(f"mongo count failed: {exc}") from exc
        return counts

    # -- internals ----------------------------------------------------------

    def _terminal(
        self,
        key: str,
        state: State,
        response: Any,
        retention_seconds: float | None,
        filter_: dict[str, Any] | None = None,
    ) -> Any:
        # `expires_at` is replaced, never left alone: a terminal record still
        # holding its claim lease would be swept one claim-TTL after it was
        # written, whatever retention says.
        encoded: Any = (
            json.dumps(response) if response is not None else "$$REMOVE"
        )
        expiry: Any = (
            "$$REMOVE" if retention_seconds is None else {"$add": [_NOW, retention_seconds]}
        )
        pipeline = [
            {
                "$set": {
                    "state": state.value,
                    "response": encoded,
                    "updated_at": _NOW,
                    "expires_at": expiry,
                }
            }
        ]
        return self._write(
            state.value,
            key,
            lambda: self._collection.update_one(filter_ or {"_id": key}, pipeline),
        )

    @staticmethod
    def _write(what: str, key: str, call: Any) -> Any:
        try:
            return call()
        except PyMongoError as exc:
            raise StoreError(f"mongo {what} failed for {key!r}: {exc}") from exc

    @staticmethod
    def _record(doc: dict[str, Any]) -> Record:
        def number(name: str) -> float | None:
            value = doc.get(name)
            return float(value) if value is not None else None

        return Record(
            key=doc["_id"],
            state=State(doc["state"]),
            request_hash=doc["request_hash"],
            response=decode_response(doc.get("response")),
            attempts=int(doc.get("attempts", 1)),
            created_at=number("created_at"),
            updated_at=number("updated_at"),
            expires_at=number("expires_at"),
        )
