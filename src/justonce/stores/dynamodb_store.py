"""DynamoDB store (#2).

Requires the ``dynamodb`` extra::

    pip install justonce[dynamodb]

    from justonce.stores import DynamoDBStore
    justonce.configure(DynamoDBStore("justonce_keys"))

One item per key, with the key as the partition key ``pk``. The table is
`create_table=True`'s to make, or yours: see `DynamoDBStore.create_table` for
the exact definition to put in CloudFormation or Terraform.

**The claim is one conditional `UpdateItem`.** It writes the claim when no item
exists, reclaims it when the lease has expired and the request hash matches,
and fails its condition otherwise. DynamoDB applies a conditional write to one
item atomically, so exactly one concurrent caller passes the condition. A
caller that fails it gets the item that stopped it back in the same response
(`ReturnValuesOnConditionCheckFailure`), so losing costs no second read, and
there is no gap between the write and a read for the record to change in.

**DynamoDB has no clock a condition can read**, so this store cannot do what
the SQL stores do and compute the time inside the write. Every timestamp is
still DynamoDB's: each response carries a ``Date`` header, and the store
extrapolates from the latest one with this process's *monotonic* clock, which
a wall-clock jump does not move. It takes a fresh reading, at the cost of one
`GetItem`, when the last one is older than `clock_refresh_seconds`, or when
the wall clock and the monotonic clock disagree about how long it has been,
which is what a suspended and resumed host looks like. A host whose clock is
half an hour fast therefore still measures leases on DynamoDB's clock.

This is weaker than a clock read inside the write, in two ways worth knowing.
``Date`` has whole-second resolution, and the store keeps the reading that is
a lower bound on DynamoDB's time, so its clock runs up to a second plus one
network trip behind DynamoDB's. Behind is the safe direction for deciding that
someone else's lease has expired, and the unsafe one for writing your own: a
lease written by this store can end up to about a second early. And a process
that stalls between reading the clock and sending the write (a long GC pause)
writes a lease that much shorter. Keep leases well above a few seconds, as the
default of fifteen minutes is.

**Retention uses DynamoDB TTL, and only where deletion is safe.** A terminal
record with a retention also carries `SWEEP_AFTER`, its retention deadline
rounded up to a whole second, and `create_table` turns TTL on for that
attribute. In-progress and ``UNKNOWN`` records never carry it, so TTL cannot
delete a lease or an effect nobody has resolved. TTL deletes on its own
schedule, typically within a few days of the deadline, never before it, so a
record lives at least its retention. `sweep` deletes the same records on
demand, with a `Scan`: that reads the whole table, so on a large one let TTL
do the work and keep `sweep` for tests and small tables.

**``UNKNOWN`` records are listed through a sparse index.** While a record is
``UNKNOWN`` it carries `UNRESOLVED`, the partition key of the
`UNKNOWN_INDEX` global secondary index, sorted by ``updated_at``. No other
record is in that index, so it stays as small as the reconciliation queue.
Global secondary indexes are eventually consistent: a record marked
``UNKNOWN`` a moment ago may not be listed yet, which matters little for a
queue worked on records that have been unresolved for minutes.

Not implemented: `LedgerQueryStore`. ``query`` filters on a key prefix, a state
and a ``created_at`` window at once, and DynamoDB can answer that only by
scanning the table. A caller that asks gets `UnsupportedByStore` rather than a
slow partial answer, as with `RedisStore`.
"""

from __future__ import annotations

import email.utils
import json
import math
import threading
import time
from typing import Any, cast

from ..errors import StoreError
from .base import Claim, Record, State, check_key_length, decode_response

try:  # pragma: no cover - import guard
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "DynamoDBStore requires boto3. Install with: pip install justonce[dynamodb]"
    ) from exc

__all__ = [
    "DYNAMODB_KEY_LENGTH",
    "SWEEP_AFTER",
    "UNKNOWN_INDEX",
    "UNRESOLVED",
    "DynamoDBStore",
]

#: The TTL attribute: a terminal record's retention deadline, in whole seconds.
SWEEP_AFTER = "sweep_after"

#: Partition key of `UNKNOWN_INDEX`, present only while a record is ``UNKNOWN``.
UNRESOLVED = "unresolved"

#: The sparse index `unresolved` reads.
UNKNOWN_INDEX = "justonce_unknown"

#: DynamoDB holds a partition key of up to 2048 bytes of UTF-8. 512 characters
#: fit whatever the characters are, at four bytes each. A key of ASCII alone
#: fits up to 2048: pass ``max_key_length=2048`` if yours are. DynamoDB refuses
#: a key over its limit rather than truncating it, so a wrong setting is an
#: error, never a collision.
DYNAMODB_KEY_LENGTH = 512

_UNRESOLVED_VALUE = "unknown"

#: The item `now()` reads when it needs a fresh ``Date`` header. Reading it is
#: harmless whatever it holds: only the response's header is used.
_CLOCK_PROBE = "\x00justonce:clock"

#: How far the wall clock and the monotonic clock may disagree about the time
#: since the last reading before it is treated as a jump.
_JUMP_TOLERANCE = 0.25

_TERMINAL = (State.SUCCEEDED.value, State.FAILED.value)


def _n(value: float) -> dict[str, str]:
    """A DynamoDB number. Fixed-point, so no exponent ever reaches the API."""
    return {"N": f"{value:.6f}"}


def _s(value: str) -> dict[str, str]:
    return {"S": value}


#: Holds only for the ``UNKNOWN`` record last written at ``:seen``.
_UNKNOWN_SINCE = "#state = :unknown AND updated_at = :seen"


#: Holds while a record is the one that was read. See `FencedStore`.
_UNCHANGED = "#state = :seen_state AND attempts = :seen_attempts AND updated_at = :seen_at"


def _unchanged_values(seen: Record) -> dict[str, dict[str, str]]:
    return {
        ":seen_state": _s(seen.state.value),
        ":seen_attempts": {"N": str(seen.attempts)},
        ":seen_at": _n(cast("float", seen.updated_at)),
    }


class _DynamoClock:
    """DynamoDB's clock, from ``Date`` headers, extrapolated monotonically.

    Each response's ``Date`` was stamped before the response was sent, so
    ``date - monotonic_at_receipt`` is a lower bound on the offset between
    DynamoDB's clock and this process's monotonic one. While readings stay
    fresh the store keeps the largest such bound, which tightens towards the
    true offset as responses arrive.
    """

    def __init__(self, max_age: float) -> None:
        self._max_age = max_age
        self._lock = threading.Lock()
        self._offset: float | None = None
        self._seen_monotonic = 0.0
        self._seen_wall = 0.0
        self._last = -math.inf

    def observe(self, response: Any) -> bool:
        """Take a reading from a response or an error response, if it has one."""
        try:
            header = response["ResponseMetadata"]["HTTPHeaders"]["date"]
            server = email.utils.parsedate_to_datetime(header).timestamp()
        except (KeyError, TypeError, ValueError):
            return False
        received_monotonic, received_wall = time.monotonic(), time.time()
        candidate = server - received_monotonic
        with self._lock:
            if self._offset is None or self._stale(received_monotonic, received_wall):
                self._offset = candidate
            else:
                self._offset = max(self._offset, candidate)
            self._seen_monotonic, self._seen_wall = received_monotonic, received_wall
        return True

    def _stale(self, monotonic: float, wall: float) -> bool:
        if self._offset is None:
            return True
        by_monotonic = monotonic - self._seen_monotonic
        by_wall = wall - self._seen_wall
        return (
            by_monotonic > self._max_age
            or by_wall > self._max_age
            or abs(by_wall - by_monotonic) > _JUMP_TOLERANCE
        )

    def stale(self) -> bool:
        with self._lock:
            return self._stale(time.monotonic(), time.time())

    def read(self) -> float:
        """DynamoDB's time now. Never less than a value already returned."""
        with self._lock:
            if self._offset is None:  # pragma: no cover - callers refresh first
                raise StoreError("no reading of the DynamoDB clock has been taken")
            self._last = max(self._last, time.monotonic() + self._offset)
            return self._last


class DynamoDBStore:
    """DynamoDB-backed store.

    Args:
        table_name: the table holding the records.
        client: an existing ``boto3`` DynamoDB client. Pass this to set the
            region, credentials, endpoint or retry configuration yourself.
        region_name: used only when `client` is not given.
        endpoint_url: used only when `client` is not given, e.g. DynamoDB Local.
        create_table: create the table, its `UNKNOWN_INDEX` and its TTL setting
            if the table does not exist, and wait for it. Off by default: in
            production the table belongs to your infrastructure code, and the
            store should not need permission to create tables.
        max_key_length: the longest key, in characters, to accept. See
            `DYNAMODB_KEY_LENGTH`.
        clock_refresh_seconds: the age at which a clock reading is replaced by
            a fresh one before the next write. See the module docstring.
    """

    #: Times come from DynamoDB's ``Date`` header, the one clock every host
    #: reaching the table shares.
    clock = "store"

    max_key_length: int | None = DYNAMODB_KEY_LENGTH

    def __init__(
        self,
        table_name: str = "justonce_keys",
        *,
        client: Any | None = None,
        region_name: str | None = None,
        endpoint_url: str | None = None,
        create_table: bool = False,
        max_key_length: int | None = DYNAMODB_KEY_LENGTH,
        clock_refresh_seconds: float = 5.0,
    ) -> None:
        if clock_refresh_seconds <= 0:
            raise ValueError("clock_refresh_seconds must be positive")
        self.table_name = table_name
        self.max_key_length = max_key_length
        self._client = client or boto3.client(
            "dynamodb", region_name=region_name, endpoint_url=endpoint_url
        )
        self._clock = _DynamoClock(clock_refresh_seconds)
        if create_table:
            self.create_table()

    # -- table --------------------------------------------------------------

    def create_table(self) -> None:
        """Create the table if it does not exist, and wait until it is active.

        The definition, for infrastructure code that owns the table instead:

        - partition key ``pk`` (string); no sort key;
        - a global secondary index named `UNKNOWN_INDEX`, partition key
          `UNRESOLVED` (string), sort key ``updated_at`` (number), projecting
          all attributes;
        - TTL on `SWEEP_AFTER`.

        A table that already exists is left exactly as it is.
        """
        try:
            self._call(
                "create_table",
                TableName=self.table_name,
                BillingMode="PAY_PER_REQUEST",
                AttributeDefinitions=[
                    {"AttributeName": "pk", "AttributeType": "S"},
                    {"AttributeName": UNRESOLVED, "AttributeType": "S"},
                    {"AttributeName": "updated_at", "AttributeType": "N"},
                ],
                KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
                GlobalSecondaryIndexes=[
                    {
                        "IndexName": UNKNOWN_INDEX,
                        "KeySchema": [
                            {"AttributeName": UNRESOLVED, "KeyType": "HASH"},
                            {"AttributeName": "updated_at", "KeyType": "RANGE"},
                        ],
                        "Projection": {"ProjectionType": "ALL"},
                    }
                ],
            )
        except ClientError as exc:
            if _code(exc) == "ResourceInUseException":
                return
            raise StoreError(f"could not create table {self.table_name!r}: {exc}") from exc
        try:
            self._client.get_waiter("table_exists").wait(
                TableName=self.table_name, WaiterConfig={"Delay": 1, "MaxAttempts": 120}
            )
            self._call(
                "update_time_to_live",
                TableName=self.table_name,
                TimeToLiveSpecification={"Enabled": True, "AttributeName": SWEEP_AFTER},
            )
        except (BotoCoreError, ClientError) as exc:
            raise StoreError(f"could not set up table {self.table_name!r}: {exc}") from exc

    # -- plumbing -----------------------------------------------------------

    def _call(self, operation: str, **kwargs: Any) -> Any:
        """Send one request, and take a clock reading from whatever comes back.

        `ClientError` is re-raised for the caller to classify; it carries a
        response, and so a reading, like a success does. Anything else is a
        failure to reach DynamoDB at all.
        """
        try:
            response = getattr(self._client, operation)(**kwargs)
        except ClientError as exc:
            self._clock.observe(exc.response)
            raise
        except BotoCoreError as exc:
            raise StoreError(f"dynamodb {operation} failed: {exc}") from exc
        self._clock.observe(response)
        return response

    def _now(self) -> float:
        if self._clock.stale():
            try:
                self._call(
                    "get_item",
                    TableName=self.table_name,
                    Key={"pk": _s(_CLOCK_PROBE)},
                    ProjectionExpression="pk",
                )
            except ClientError as exc:
                # Any response carries a Date header; a missing table or a
                # refused read still tells us the time.
                if self._clock.stale():
                    raise StoreError(f"could not read the dynamodb clock: {exc}") from exc
        return self._clock.read()

    def _key(self, key: str) -> dict[str, dict[str, str]]:
        return {"pk": _s(key)}

    def _update(self, key: str, condition: str = "attribute_exists(pk)", **kwargs: Any) -> Any:
        """An `UpdateItem` on an existing record. A missing record is a no-op.

        `UPDATE ... WHERE key = %s` matches nothing for a key that is not there,
        and these updates must not create one either.
        """
        try:
            return self._call(
                "update_item",
                TableName=self.table_name,
                Key=self._key(key),
                ConditionExpression=condition,
                **kwargs,
            )
        except ClientError as exc:
            if _code(exc) == "ConditionalCheckFailedException":
                return None
            raise StoreError(f"dynamodb update failed for {key!r}: {exc}") from exc

    @staticmethod
    def _record(item: dict[str, Any]) -> Record:
        def number(name: str) -> float | None:
            return float(item[name]["N"]) if name in item else None

        response = item.get("response")
        return Record(
            key=item["pk"]["S"],
            state=State(item["state"]["S"]),
            request_hash=item["request_hash"]["S"],
            response=decode_response(response["S"]) if response else None,
            attempts=int(item["attempts"]["N"]),
            created_at=number("created_at"),
            updated_at=number("updated_at"),
            expires_at=number("expires_at"),
        )

    # -- contract -----------------------------------------------------------

    def now(self) -> float:
        """DynamoDB's clock. See the module docstring and `Store.now`."""
        return self._now()

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        check_key_length(key, self.max_key_length, "dynamodb")
        now = self._now()
        try:
            response = self._call(
                "update_item",
                TableName=self.table_name,
                Key=self._key(key),
                UpdateExpression=(
                    "SET #state = :in_progress, request_hash = :hash, "
                    "created_at = if_not_exists(created_at, :now), updated_at = :now, "
                    "expires_at = :expires, attempts = if_not_exists(attempts, :zero) + :one "
                    "REMOVE #response, #unresolved, #sweep_after"
                ),
                # `request_hash = :hash` is the divergence guard. An expired
                # lease says the holder died, not that the key is free for a
                # different request; without it a second payload would inherit
                # the key and execute under it.
                ConditionExpression=(
                    "attribute_not_exists(pk) OR "
                    "(#state = :in_progress AND request_hash = :hash AND expires_at < :now)"
                ),
                ExpressionAttributeNames={
                    "#state": "state",
                    "#response": "response",
                    "#unresolved": UNRESOLVED,
                    "#sweep_after": SWEEP_AFTER,
                },
                ExpressionAttributeValues={
                    ":in_progress": _s(State.IN_PROGRESS.value),
                    ":hash": _s(request_hash),
                    ":now": _n(now),
                    ":expires": _n(now + ttl_seconds),
                    ":zero": {"N": "0"},
                    ":one": {"N": "1"},
                },
                ReturnValues="ALL_NEW",
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
        except ClientError as exc:
            if _code(exc) != "ConditionalCheckFailedException":
                raise StoreError(f"dynamodb claim failed for {key!r}: {exc}") from exc
            item = exc.response.get("Item")
            # The item is absent only when it was deleted between the failed
            # condition and the response, which a released claim can do.
            return Claim(won=False, record=self._record(item) if item else self.lookup(key))
        return Claim(won=True, record=self._record(response["Attributes"]))

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """See `justonce.stores.base.RenewableStore`."""
        expires = self._now() + ttl_seconds
        updated = self._update(
            claimed.key,
            "#state = :in_progress AND attempts = :attempts AND updated_at = :claimed_at",
            UpdateExpression="SET expires_at = :expires",
            ExpressionAttributeNames={"#state": "state"},
            ExpressionAttributeValues={
                ":in_progress": _s(State.IN_PROGRESS.value),
                ":attempts": {"N": str(claimed.attempts)},
                ":claimed_at": _n(cast("float", claimed.updated_at)),
                ":expires": _n(expires),
            },
        )
        return updated is not None

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        self._terminal(key, State.SUCCEEDED, response, retention_seconds)

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        if terminal:
            self._terminal(key, State.FAILED, None, retention_seconds)
            return
        try:
            self._call("delete_item", TableName=self.table_name, Key=self._key(key))
        except ClientError as exc:
            raise StoreError(f"dynamodb release failed for {key!r}: {exc}") from exc

    def _terminal(
        self,
        key: str,
        state: State,
        response: Any,
        retention_seconds: float | None,
        unknown_since: float | None = None,
        seen: Record | None = None,
    ) -> bool:
        # `expires_at` is rewritten, never left alone: a terminal record still
        # holding its claim lease would be swept one claim-TTL after it was
        # written, whatever retention says.
        now = self._now()
        names = {"#state": "state", "#unresolved": UNRESOLVED}
        values: dict[str, Any] = {":state": _s(state.value), ":now": _n(now)}
        sets = ["#state = :state", "updated_at = :now"]
        removes = []
        if state is State.UNKNOWN:
            sets.append("#unresolved = :unresolved")
            values[":unresolved"] = _s(_UNRESOLVED_VALUE)
        else:
            removes.append("#unresolved")
        names["#response"] = "response"
        if response is None:
            removes.append("#response")
        else:
            sets.append("#response = :response")
            values[":response"] = _s(json.dumps(response))
        names["#sweep_after"] = SWEEP_AFTER
        if retention_seconds is None:
            removes += ["expires_at", "#sweep_after"]
        else:
            expires = now + retention_seconds
            sets += ["expires_at = :expires", "#sweep_after = :sweep_after"]
            values[":expires"] = _n(expires)
            # Rounded up: TTL must never delete a record before its retention.
            values[":sweep_after"] = {"N": str(math.ceil(expires))}
        condition = "attribute_exists(pk)"
        if unknown_since is not None:
            condition = _UNKNOWN_SINCE
            values.update({":unknown": _s(State.UNKNOWN.value), ":seen": _n(unknown_since)})
        elif seen is not None:
            condition = _UNCHANGED
            values.update(_unchanged_values(seen))
        updated = self._update(
            key,
            condition,
            UpdateExpression=f"SET {', '.join(sets)} REMOVE {', '.join(removes)}",
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
        )
        return updated is not None

    def write_outcome(
        self,
        seen: Record,
        state: State | None,
        response: Any = None,
        *,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.FencedStore`."""
        if state is not None:
            return self._terminal(seen.key, state, response, retention_seconds, seen=seen)
        return self._delete_if(seen.key, _UNCHANGED, _unchanged_values(seen))

    def complete_unknown(
        self,
        key: str,
        response: Any,
        *,
        updated_at: float,
        retention_seconds: float | None = None,
    ) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        return self._terminal(
            key, State.SUCCEEDED, response, retention_seconds, unknown_since=updated_at
        )

    def release_unknown(self, key: str, *, updated_at: float) -> bool:
        """See `justonce.stores.base.ResolvableStore`."""
        return self._delete_if(
            key,
            _UNKNOWN_SINCE,
            {":unknown": _s(State.UNKNOWN.value), ":seen": _n(updated_at)},
        )

    def _delete_if(self, key: str, condition: str, values: dict[str, Any]) -> bool:
        """Delete the record if `condition` holds. Whether it did."""
        try:
            self._call(
                "delete_item",
                TableName=self.table_name,
                Key=self._key(key),
                ConditionExpression=condition,
                ExpressionAttributeNames={"#state": "state"},
                ExpressionAttributeValues=values,
            )
        except ClientError as exc:
            if _code(exc) == "ConditionalCheckFailedException":
                return False
            raise StoreError(f"dynamodb release failed for {key!r}: {exc}") from exc
        return True

    def mark_unknown(self, key: str) -> None:
        self._update(
            key,
            UpdateExpression=(
                "SET #state = :unknown, updated_at = :now, #unresolved = :unresolved "
                "REMOVE expires_at, #sweep_after"
            ),
            ExpressionAttributeNames={
                "#state": "state",
                "#unresolved": UNRESOLVED,
                "#sweep_after": SWEEP_AFTER,
            },
            ExpressionAttributeValues={
                ":unknown": _s(State.UNKNOWN.value),
                ":now": _n(self._now()),
                ":unresolved": _s(_UNRESOLVED_VALUE),
            },
        )

    def lookup(self, key: str) -> Record | None:
        try:
            item = self._call(
                "get_item", TableName=self.table_name, Key=self._key(key), ConsistentRead=True
            ).get("Item")
        except ClientError as exc:
            raise StoreError(f"dynamodb lookup failed for {key!r}: {exc}") from exc
        return self._record(item) if item else None

    def sweep(self, *, before: float | None = None) -> int:
        """Delete terminal records past their retention. Reads the whole table.

        Each delete repeats the scan's filter as its condition, so a record
        that changed between the scan and the delete is left alone.
        """
        cutoff = self._now() if before is None else before
        condition = "#state IN (:succeeded, :failed) AND expires_at < :cutoff"
        names = {"#state": "state"}
        values = {
            ":succeeded": _s(_TERMINAL[0]),
            ":failed": _s(_TERMINAL[1]),
            ":cutoff": _n(cutoff),
        }
        deleted = 0
        start: dict[str, Any] | None = None
        while True:
            page_args: dict[str, Any] = {"ExclusiveStartKey": start} if start else {}
            try:
                page = self._call(
                    "scan",
                    TableName=self.table_name,
                    FilterExpression=condition,
                    ProjectionExpression="pk",
                    ExpressionAttributeNames=names,
                    ExpressionAttributeValues=values,
                    ConsistentRead=True,
                    **page_args,
                )
            except ClientError as exc:
                raise StoreError(f"dynamodb sweep failed: {exc}") from exc
            for item in page.get("Items", []):
                try:
                    self._call(
                        "delete_item",
                        TableName=self.table_name,
                        Key={"pk": item["pk"]},
                        ConditionExpression=condition,
                        ExpressionAttributeNames=names,
                        ExpressionAttributeValues=values,
                    )
                except ClientError as exc:
                    if _code(exc) == "ConditionalCheckFailedException":
                        continue
                    raise StoreError(f"dynamodb sweep failed: {exc}") from exc
                deleted += 1
            start = page.get("LastEvaluatedKey")
            if not start:
                return deleted

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        if limit <= 0:
            return []
        cutoff = self._now() if older_than is None else older_than
        records: list[Record] = []
        start: dict[str, Any] | None = None
        while len(records) < limit:
            page_args: dict[str, Any] = {"ExclusiveStartKey": start} if start else {}
            try:
                page = self._call(
                    "query",
                    TableName=self.table_name,
                    IndexName=UNKNOWN_INDEX,
                    KeyConditionExpression="#unresolved = :unresolved AND updated_at <= :cutoff",
                    ExpressionAttributeNames={"#unresolved": UNRESOLVED},
                    ExpressionAttributeValues={
                        ":unresolved": _s(_UNRESOLVED_VALUE),
                        ":cutoff": _n(cutoff),
                    },
                    ScanIndexForward=True,
                    Limit=limit - len(records),
                    **page_args,
                )
            except ClientError as exc:
                raise StoreError(f"dynamodb unresolved query failed: {exc}") from exc
            records.extend(self._record(item) for item in page.get("Items", []))
            start = page.get("LastEvaluatedKey")
            if not start:
                break
        return records


def _code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))
