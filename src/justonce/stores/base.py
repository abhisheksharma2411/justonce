"""The store contract.

A store is the only thing that makes justonce correct, and it has exactly one
job: **decide a winner atomically**. Everything else here is bookkeeping.

If your backend cannot enforce uniqueness on the key in a single operation, it
is not a store — a `SELECT` followed by an `INSERT` is a race, and two callers
will both believe they won.

Implementing a store? See `justonce.conformance`: it is an executable version of
this contract, and a store that passes it is correct by our definition.
"""

from __future__ import annotations

import enum
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..errors import KeyTooLongError


def decode_response(value: Any) -> Any:
    """Parse a stored response back into the object that was recorded.

    Callers must hand this JSON *text* — never a value a driver has already
    decoded. That distinction cannot be recovered by inspection: a recorded
    payload of `"done"` arrives as the string `'done'` once decoded and as the
    string `'"done"'` while still encoded, and only the second is parseable. So
    the stores select the column as text explicitly rather than letting each
    driver decide, and this function does one unconditional decode.

    Bytes are accepted because some drivers hand back a buffer for text
    columns.
    """
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value).decode("utf-8")
    return json.loads(value)


def check_key_length(key: str, limit: int | None, backend: str) -> None:
    """Refuse a key the backend cannot store whole. `None` means unbounded.

    Every store calls this before claiming. The point is to convert a silent
    data-corruption into a loud error at the boundary: a truncated key is a
    *collided* key, and a collision here means the second intent is treated as
    a replay of the first and its effect is never applied.

    Which way a backend fails without this is a configuration detail rather
    than a design one — MySQL truncates or errors depending on `sql_mode` — and
    a correctness guarantee cannot rest on a session variable.
    """
    if limit is not None and len(key) > limit:
        raise KeyTooLongError(key, limit, backend)


#: The character the stores pass to SQL `ESCAPE`. Backslash is the conventional
#: choice and is not special to any of the backends' LIKE parsers by default.
LIKE_ESCAPE = "\\"


def like_prefix(prefix: str) -> str:
    """Turn a literal key prefix into a LIKE pattern that matches only it.

    `LIKE` reads `%` and `_` as wildcards, and justonce keys are *built* from
    user data — `charge:v1:order_123` is the documented key shape, and the
    underscore in it is a single-character wildcard. Matching on the raw string
    silently widens the query: a prefix of `order_1` also returns `order-1`,
    `orderX1` and any other key differing in that one position.

    During an incident that is the worst possible failure. The query exists to
    answer "which customers were affected", and an over-wide prefix answers it
    with strangers' keys — so the operator either acts on a key that was never
    affected, or reads an inflated blast radius and escalates on it.

    Escapes `%`, `_` and the escape character itself, then appends `%` as the
    only wildcard in the pattern. Pair with `ESCAPE '\\'` in the statement.
    """
    escaped = (
        prefix.replace(LIKE_ESCAPE, LIKE_ESCAPE + LIKE_ESCAPE)
        .replace("%", LIKE_ESCAPE + "%")
        .replace("_", LIKE_ESCAPE + "_")
    )
    return escaped + "%"


class State(str, enum.Enum):
    """Lifecycle of a claimed effect.

    `UNKNOWN` is the state that matters. It means the effect was started and we
    never learned the outcome — a crash between the call and the outcome write.
    It is not a failure to be swept away; it is the specific state
    reconciliation exists to resolve, and the only honest answer to "did this
    happen?" is "go and look".
    """

    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Record:
    """What the store knows about one key."""

    key: str
    state: State
    request_hash: str
    response: Any | None = None
    attempts: int = 1
    created_at: float | None = None
    updated_at: float | None = None
    expires_at: float | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in (State.SUCCEEDED, State.FAILED)


@dataclass(frozen=True)
class Claim:
    """Outcome of trying to claim a key.

    `won` is the only field that decides whether the caller runs the effect.
    Exactly one concurrent caller may ever see `won=True` for a given key.
    """

    won: bool
    record: Record | None = None

    @property
    def lost(self) -> bool:
        return not self.won


@runtime_checkable
class BatchClaimStore(Protocol):
    """A store that can claim many keys in fewer round trips than one each.

    Deliberately **not** part of `Store`. `Store` is a structural protocol that
    nothing inherits from, so a new required method would break every existing
    implementation, including third-party ones — which is the opposite of what
    an optional optimisation should cost. A store opts in by defining
    `claim_many`; everything else keeps working untouched and the caller loops.
    """

    def claim_many(
        self, items: Sequence[tuple[str, str]], ttl_seconds: float
    ) -> dict[str, Claim]:
        """Claim each `(key, request_hash)`; return the outcome per key.

        **Not atomic across keys, on purpose.** Each key is claimed
        independently, exactly as `claim` would. Wrapping the batch in one
        transaction would mean a single already-held key rolls back claims the
        caller had legitimately won — turning a normal, expected outcome
        (losing one key) into the loss of the whole batch.

        Must return one entry per distinct key, and each entry must be the same
        `Claim` that `claim(key, request_hash, ttl_seconds)` would have
        produced. An implementation that is faster but disagrees with `claim`
        is a correctness bug, not an optimisation; the conformance suite checks
        the two against each other.

        Duplicate keys must be rejected, not silently collapsed — see
        `ValueError` in the caller-side helper.
        """
        ...


@runtime_checkable
class LedgerQueryStore(Protocol):
    """A store that can read its ledger back by prefix, state and time window.

    Deliberately **not** part of `Store`, for the reason `BatchClaimStore`
    gives: `Store` is a structural protocol nothing inherits from, so a new
    required method breaks every implementation that exists, including
    third-party ones. A store opts in by defining these two methods.

    There is no loop-in-the-caller fallback the way there is for `claim_many`,
    because `Store` exposes no way to enumerate records — only `lookup` of a
    key you already know and `unresolved`. A caller that needs the ledger and
    holds a store without these gets a clear `UnsupportedByStore` rather than a
    silent partial answer, which during an incident is the difference between
    "this store cannot tell you" and "nothing matched".
    """

    def query(
        self,
        *,
        prefix: str | None = None,
        states: Sequence[State] | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> list[Record]:
        """Records matching every supplied filter, oldest first.

        `prefix` is a **literal** key prefix, not a pattern — implementations
        must route it through `like_prefix` so `%` and `_` in real keys cannot
        widen the match.

        `since`/`until` bound `created_at`, which is when the key was first
        claimed. That is the column that answers "what happened in this
        window"; `updated_at` moves when an outcome lands and would re-date an
        incident to the moment someone reconciled it.

        Bounds are half-open — `since <= created_at < until` — so adjacent
        windows tile without double-counting a record on the boundary.

        Oldest first, matching `unresolved`, so paging through a window is
        stable while new keys are still being claimed.
        """
        ...

    def count_by_state(
        self,
        *,
        prefix: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> dict[State, int]:
        """How many records each state holds, under the same filters as `query`.

        Counts in the store rather than paging everything back, because the
        question "is it still happening" is asked of windows far larger than
        any sane `limit`.

        Every `State` appears, including the ones with no rows — a caller
        reading `counts[State.UNKNOWN]` during an incident should get `0`, not
        a `KeyError` from the one store that happened to have none.
        """
        ...


@runtime_checkable
class ResolvableStore(Protocol):
    """A store that can settle an ``UNKNOWN`` record only if it has not changed.

    `complete` and `fail` write whatever state the record is in, which is right
    for the process holding the claim and wrong for anyone answering later from
    outside. Between an operator or an adapter reading ``UNKNOWN`` and writing
    the answer, someone else can release the key and a retry can claim it. An
    unconditional release then deletes that retry's live claim, and the next
    one runs the effect beside it.

    Each method is one atomic statement that matches the key, the ``UNKNOWN``
    state and `updated_at`. The state alone is not enough: a key released,
    retried and left ``UNKNOWN`` again is a different attempt, and an answer
    about the first says nothing about the second.

    Deliberately **not** part of `Store`, for the reason `BatchClaimStore`
    gives. Every bundled store has it. For one that does not,
    `Idempotent.apply_reconciliation` reads again just before it writes, which
    narrows the window and does not close it.
    """

    def complete_unknown(
        self,
        key: str,
        response: Any,
        *,
        updated_at: float,
        retention_seconds: float | None = None,
    ) -> bool:
        """`complete`, if the record is still that ``UNKNOWN`` one. Whether it was."""
        ...

    def release_unknown(self, key: str, *, updated_at: float) -> bool:
        """Release the key, if the record is still that ``UNKNOWN`` one. Whether it was."""
        ...


@runtime_checkable
class RenewableStore(Protocol):
    """A store that can extend a live claim's lease while its effect runs.

    What an engine built with `renew_for_seconds` needs. Deliberately **not**
    part of `Store`, for the reason `BatchClaimStore` gives; every bundled store
    has it, and an engine refuses at construction to renew on one that does not.
    A native `AsyncStore` opts in with ``async def renew``.

    A store that can renew in some modes and not in others may also define
    ``check_renewable()``, which raises `UnsupportedByStore` in the wrong one.
    It is called when the engine is built, and by `Idempotent` before each claim
    as well, on the caller's thread.
    """

    def renew(self, claimed: Record, ttl_seconds: float) -> bool:
        """Move the lease of `claimed` to `ttl_seconds` from now. Whether it did.

        `claimed` is the record the winning `claim` returned. One atomic
        statement, on the store's clock, that matches the key, ``IN_PROGRESS``,
        and the `attempts` and `updated_at` of that claim. Those two change
        whenever somebody else takes the key, so a renewal cannot extend a lease
        that is no longer the caller's, or touch a finished record. It must not
        change either of them itself.

        False when nothing matched: the claim is gone and will not come back.
        Raise `StoreError` when the store could not answer, which is retried.

        Called from another thread than `claim`, while the effect is running.
        """
        ...


@runtime_checkable
class FencedStore(Protocol):
    """A store that can write an outcome only over the record the writer means.

    `complete`, `fail` and `mark_unknown` find the record by its key alone. A job
    whose lease ran out can still be running when somebody else has the key, and
    its `fail` then deletes their live claim.

    With this method the engines never do that. Deliberately **not** part of
    `Store`, for the reason `BatchClaimStore` gives. Every bundled store has it.
    For one without it the engines go on calling `complete`, `fail` and
    `mark_unknown`, and so they do for a subclass that overrides any of those
    three and not this. A native `AsyncStore` opts in with
    ``async def write_outcome``. `claim` must then return the winner's record,
    with its `attempts` and `updated_at`.
    """

    def write_outcome(
        self,
        seen: Record,
        state: State | None,
        response: Any = None,
        *,
        retention_seconds: float | None = None,
    ) -> bool:
        """Replace `seen` by an outcome, if it is still the record. Whether it was.

        One atomic statement that matches the key and the `state`, `attempts` and
        `updated_at` of `seen`. It does **not** look at the lease: a claim that ran
        out and that nobody took is still its holder's.

        `state` is what to record, as `complete`, a terminal `fail` and
        `mark_unknown` would, or None to delete the record and release the key.
        It is never ``IN_PROGRESS`` and never the state `seen` is in already.
        `retention_seconds` means what it means in `complete`.

        False when nothing matched, and then nothing was written.
        """
        ...


@runtime_checkable
class Store(Protocol):
    """Persistence contract for claims and their outcomes.

    **Every time a store records or compares belongs to the store's own clock,
    never to the calling process's.** A lease written by one host and judged
    expired by another is only meaningful if one clock governs both, and the
    only clock both hosts share is the database's. See `now()`.

    Stores may also expose ``clock: str`` — ``"store"`` when `now()` comes from
    a shared authority such as a database server (the default assumption), or
    ``"process"`` when it is this process's own clock and cross-host skew is
    therefore not a thing that can happen.

    Stores may also expose ``max_key_length: int | None`` — the longest key the
    backing column holds whole, or `None` for unbounded. It is read with
    `getattr`, so it is optional and existing stores keep working; declaring it
    is how a store with a fixed-width key column earns the guard in
    `check_key_length`. A store that leaves it unset is asserting its key
    column cannot truncate.
    """

    def now(self) -> float:
        """The clock this store measures leases against, as a Unix timestamp.

        For a store backed by a shared database this is the *database server's*
        clock, not the caller's. That is the whole point: `claim` writes
        `expires_at` from it and the reclaim path compares against it, so a
        lease means the same thing to every host that can reach the store, even
        when their own clocks disagree.

        NTP skew of a second or two is normal; minutes happen after a VM
        resume or with a broken time daemon. Measured against the caller's
        clock, a host running fast considers a live claim expired and reclaims
        it while the original holder is still running the effect — and the
        claim being atomic does not help, because both callers then believe
        they hold it and the effect runs twice.

        A single-process store has no clock but the caller's; it says so with
        `clock = "process"` and is unaffected, because no second process can
        reach it to disagree.
        """
        ...

    def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Claim:
        """Atomically claim `key`, or report that someone else holds it.

        Must be a single atomic operation — typically an insert guarded by a
        unique constraint. Implementations must not read-then-write.

        Returns a `Claim` with `won=True` for the single winner. Every other
        caller gets `won=False` and the existing `record`, so the caller layer
        can decide whether to return the recorded response, wait, or reject.

        A claim whose `expires_at` has passed is reclaimable: the previous
        holder is presumed dead, and reclaiming must also be atomic.

        **Reclaiming must require a matching `request_hash`.** An expired lease
        says the previous holder died, not that the key is free for a different
        request. A reclaim that overwrites the stored hash silently defeats the
        divergence guard: the same key would go on to execute a different
        payload. A caller whose hash differs must lose the claim and find the
        original hash still on the record, so the layer above can raise.

        Must NOT raise on losing a claim — losing is an expected outcome, not an
        error. Raise `StoreError` only when the store itself failed, and
        `StoreBusyError` when it answered but other callers' locks kept this
        claim from being decided. `OnStoreUnavailable.FAIL_OPEN` runs the effect
        for the first and must not for the second.
        """
        ...

    def complete(self, key: str, response: Any, *, retention_seconds: float | None = None) -> None:
        """Record a successful outcome and its response.

        `retention_seconds` sets how long the record stays sweepable-from —
        `sweep` may delete it once that window passes. Passing `None` means
        keep it indefinitely.

        This is the parameter that makes a completed record outlive the claim
        lease. A terminal record left holding its lease expiry gets swept as
        soon as the (short) claim TTL passes, and the next delivery of the same
        request finds nothing and runs the effect again.
        """
        ...

    def fail(self, key: str, *, terminal: bool, retention_seconds: float | None = None) -> None:
        """Record a failed outcome.

        `terminal=True` means do not retry this key — the effect definitively
        did not happen. `terminal=False` releases the claim so a later attempt
        can retry, which is correct for transient failures.

        `retention_seconds` applies to terminal failures only, and means what it
        means in `complete`. It is ignored when the claim is released.
        """
        ...

    def mark_unknown(self, key: str) -> None:
        """Record that the effect was attempted with an unresolved outcome.

        Called when the effect may have been applied but the result was never
        observed. These records are reconciliation's input queue.
        """
        ...

    def lookup(self, key: str) -> Record | None:
        """Return the record for `key`, or None."""
        ...

    def sweep(self, *, before: float | None = None) -> int:
        """Delete terminal records that expired before `before`; return the count.

        `before=None` means the store's own clock — see `now()`. Passing a value
        is for tests and for deliberately sweeping to a past or future cutoff.

        Must never delete `IN_PROGRESS` or `UNKNOWN` records — an unresolved
        outcome that gets swept is a duplicate charge nobody can trace.
        """
        ...

    def unresolved(self, *, older_than: float | None = None, limit: int = 100) -> list[Record]:
        """Records in `UNKNOWN`, oldest first — the reconciliation work list.

        `older_than` is a point in time on the store's clock, not a window:
        only records with `updated_at <= older_than`. `None` means the store's
        own `now()`. `Idempotent.unresolved` takes a window in seconds and
        passes `now() - window` here.
        """
        ...


@runtime_checkable
class QueryableStore(Store, LedgerQueryStore, Protocol):
    """A `Store` that also implements `LedgerQueryStore`.

    Exists so operator-facing code — a reconciliation worker, an incident
    dashboard — can say in one annotation that it needs both halves, rather
    than taking a `Store` and discovering at run time that the ledger cannot be
    read. All four bundled stores satisfy it.
    """
