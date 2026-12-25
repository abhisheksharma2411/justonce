"""Executable definition of the store contract.

Adding a store? Subclass `StoreConformanceTests`, implement `make_store`, and
run it. If it passes, your store is correct by this project's definition — and
that is all a reviewer needs to check.

    from justonce.conformance import StoreConformanceTests

    class TestMyStore(StoreConformanceTests):
        def make_store(self):
            return MyStore(dsn=os.environ["MY_DSN"])

The concurrency test is the one that matters. A store that passes everything
else and fails that one is not a store — it is a cache with extra steps.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast

from .core import Idempotent
from .errors import KeyTooLongError
from .stores.base import (
    FencedStore,
    QueryableStore,
    Record,
    RenewableStore,
    ResolvableStore,
    State,
    Store,
)

TTL = 60.0


def _found(record: Record | None) -> Record:
    """Narrow an Optional lookup, failing the test if the record is missing."""
    assert record is not None, "expected a record for this key, store returned None"
    return record


@contextmanager
def _process_clock_ahead_by(seconds: float) -> Iterator[None]:
    """Run the block with this process's `time.time()` moved forward.

    Patches the module attribute the stores would read, so a store that takes
    its timestamps from the caller follows the skew and one that asks its
    database does not. Deliberately global and deliberately narrow: the point is
    that a store cannot opt out of it, which a clock injected through the
    constructor would let it do.
    """
    real = time.time
    try:
        time.time = lambda: real() + seconds
        yield
    finally:
        time.time = real


def _long_key(store: Store) -> str:
    """The longest key `store` claims to hold, or 300 characters if unbounded.

    300 is past MySQL's `VARCHAR(255)` and comfortably inside the Postgres
    btree index limit, so it exercises the interesting case without tripping a
    different one.
    """
    limit = getattr(store, "max_key_length", None)
    width = 300 if limit is None else int(limit)
    stem = "charge:v1:"
    return stem + "a" * (width - len(stem))


class StoreConformanceTests:
    """Contract tests every store must pass. Framework-agnostic; use with pytest."""

    def make_store(self) -> Store:  # pragma: no cover - overridden
        raise NotImplementedError("conformance subclasses must implement make_store()")

    # -- the property everything else rests on ------------------------------

    def test_only_one_concurrent_claimer_wins(self) -> None:
        """N threads claim one key; exactly one may win.

        This is the whole contract. If a store fails here, every guarantee the
        library makes above it is void.
        """
        store = self.make_store()
        workers = 24

        def attempt(_: int) -> bool:
            return store.claim("race", "hash", TTL).won

        with ThreadPoolExecutor(max_workers=workers) as pool:
            wins = list(pool.map(attempt, range(workers)))

        assert sum(wins) == 1, f"expected exactly 1 winner, got {sum(wins)}"

    def test_claim_is_not_check_then_act(self) -> None:
        """Repeated sequential claims never hand out a second win."""
        store = self.make_store()
        assert store.claim("k", "h", TTL).won is True
        for _ in range(5):
            assert store.claim("k", "h", TTL).won is False

    # -- lifecycle ----------------------------------------------------------

    def test_winner_sees_in_progress(self) -> None:
        store = self.make_store()
        claim = store.claim("k", "h", TTL)
        assert claim.won
        assert _found(store.lookup("k")).state is State.IN_PROGRESS

    def test_complete_records_response(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.complete("k", {"charge_id": "ch_1"})
        record = _found(store.lookup("k"))
        assert record.state is State.SUCCEEDED
        assert record.response == {"charge_id": "ch_1"}

    def test_loser_can_read_the_recorded_response(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.complete("k", {"charge_id": "ch_1"})
        claim = store.claim("k", "h", TTL)
        assert claim.lost
        assert _found(claim.record).response == {"charge_id": "ch_1"}

    def test_terminal_failure_burns_the_key(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.fail("k", terminal=True)
        assert _found(store.lookup("k")).state is State.FAILED
        assert store.claim("k", "h", TTL).lost

    def test_transient_failure_releases_the_key(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.fail("k", terminal=False)
        assert store.claim("k", "h", TTL).won is True

    # -- the state that reconciliation exists for ---------------------------

    def test_unknown_is_preserved(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.mark_unknown("k")
        assert _found(store.lookup("k")).state is State.UNKNOWN

    def test_unknown_is_never_swept(self) -> None:
        """An unresolved outcome that gets swept is an untraceable duplicate."""
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.mark_unknown("k")
        store.sweep(before=time.time() + 10_000)
        assert store.lookup("k") is not None, "sweep deleted an UNKNOWN record"

    def test_in_progress_is_never_swept(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.sweep(before=time.time() + 10_000)
        assert store.lookup("k") is not None, "sweep deleted an IN_PROGRESS record"

    def test_unresolved_lists_unknown_records(self) -> None:
        store = self.make_store()
        for i in range(3):
            store.claim(f"k{i}", "h", TTL)
            store.mark_unknown(f"k{i}")
        store.claim("done", "h", TTL)
        store.complete("done", None)
        keys = {r.key for r in store.unresolved(older_than=time.time() + 1)}
        assert keys == {"k0", "k1", "k2"}

    def test_unresolved_is_oldest_first_and_honours_the_limit(self) -> None:
        """The reconciliation work list is worked from the oldest record.

        With a limit, the order decides which records are returned at all, so
        a store that returns the newest first starves the oldest unknown
        effect, which is the one most likely to have been forgotten.
        """
        store = self.make_store()
        for i in range(3):
            store.claim(f"k{i}", "h", TTL)
            store.mark_unknown(f"k{i}")
            # Past every bundled store's timestamp resolution, so the order is
            # decided by the clock rather than by a tie.
            time.sleep(0.02)
        keys = [r.key for r in store.unresolved(older_than=time.time() + 1, limit=2)]
        assert keys == ["k0", "k1"], f"expected the two oldest, oldest first; got {keys}"

    def test_unresolved_older_than_is_a_cutoff_on_the_stores_clock(self) -> None:
        """The store reads `older_than` as a point in time, not a window.

        `updated_at <= older_than`, both on the store's clock. The engine turns
        an operator's "older than 15 minutes" into that point; a store that
        read it as a window would make the engine's conversion wrong instead.
        """
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.mark_unknown("k")
        time.sleep(0.05)
        now = store.now()
        assert [r.key for r in store.unresolved(older_than=now)] == ["k"], (
            "a record written before the cutoff was not listed"
        )
        assert store.unresolved(older_than=now - 3600) == [], (
            "a record written after the cutoff was listed"
        )

    def test_engine_older_than_is_a_window_measured_on_the_stores_clock(self) -> None:
        """`Idempotent.unresolved(older_than=900)` means "UNKNOWN for 15 minutes".

        It is what `justonce unresolved --older-than 15m` and
        `justonce reconcile --older-than 15m` pass. Handed to the store as-is,
        900 reads as a timestamp in January 1970, so nothing was ever listed
        and every reconciliation run reported an empty queue.
        """
        store = self.make_store()
        engine = Idempotent(store)
        store.claim("k", "h", TTL)
        store.mark_unknown("k")
        time.sleep(0.05)
        assert [r.key for r in engine.unresolved(older_than=0.01)] == ["k"], (
            "a record UNKNOWN for longer than the window was not listed: the "
            "window was read as a timestamp"
        )
        assert engine.unresolved(older_than=3600) == [], (
            "a record UNKNOWN for well under the window was listed"
        )

    # -- reclaim ------------------------------------------------------------

    def test_expired_claim_is_reclaimable(self) -> None:
        """A holder that died must not hold the key forever."""
        store = self.make_store()
        assert store.claim("k", "h", ttl_seconds=-1).won is True
        assert store.claim("k", "h", TTL).won is True, "expired claim was not reclaimable"

    def test_live_claim_is_not_reclaimable(self) -> None:
        store = self.make_store()
        store.claim("k", "h", 3600)
        assert store.claim("k", "h", 3600).lost, "stole a claim that had not expired"

    def test_expired_claim_is_not_reclaimable_by_a_different_request(self) -> None:
        """An expired lease means the holder died, not that the key is free.

        Reclaiming with a different fingerprint would let one idempotency key
        execute two different requests — the failure the key exists to prevent.
        """
        store = self.make_store()
        store.claim("k", "original", ttl_seconds=-1)

        claim = store.claim("k", "different", TTL)

        assert claim.lost, "a different request reclaimed an expired lease"
        record = _found(claim.record)
        assert record.request_hash == "original", (
            "reclaim overwrote the stored fingerprint, so the caller above "
            "cannot tell that the request diverged"
        )

    def test_expired_claim_is_reclaimable_by_the_same_request(self) -> None:
        """The guard above must not block an honest retry of the same request."""
        store = self.make_store()
        store.claim("k", "same", ttl_seconds=-1)
        assert store.claim("k", "same", TTL).won is True

    # -- retention ----------------------------------------------------------
    #
    # Retention is not the claim lease. `expires_at` carries the lease deadline
    # while a record is IN_PROGRESS and the retention deadline once it is
    # terminal, so a store that leaves it alone on completion sweeps successful
    # records one claim-TTL after they are written. That deletes the evidence a
    # later delivery needs, and the effect runs a second time.

    def test_sweep_removes_terminal_records_past_their_retention(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.complete("k", "done", retention_seconds=-1)
        assert store.sweep(before=time.time()) == 1
        assert store.lookup("k") is None

    def test_sweep_keeps_terminal_records_inside_their_retention(self) -> None:
        store = self.make_store()
        store.claim("k", "h", TTL)
        store.complete("k", "done", retention_seconds=3600)
        assert store.sweep(before=time.time()) == 0
        assert store.lookup("k") is not None

    def test_retention_outlives_a_short_claim_lease(self) -> None:
        """The regression: a long retention must survive a short claim TTL."""
        store = self.make_store()
        store.claim("k", "h", ttl_seconds=-1)  # lease already expired
        store.complete("k", "done", retention_seconds=3600)

        assert store.sweep(before=time.time()) == 0, (
            "swept a completed record on its claim lease instead of its retention"
        )
        assert _found(store.lookup("k")).response == "done"

    def test_a_terminal_record_past_retention_is_still_a_replay_until_swept(self) -> None:
        """Retention says when `sweep` may delete it, not that the key is free.

        Until the sweep runs, a completed or burned record whose window has
        passed must still answer a repeat with its outcome. A store whose
        reclaim looks only at the hash and an expired deadline would take it
        back as a dead lease and run the effect again.
        """
        store = self.make_store()
        store.claim("done", "h", TTL)
        store.complete("done", "ch_1", retention_seconds=-1)
        store.claim("burned", "h", TTL)
        store.fail("burned", terminal=True, retention_seconds=-1)

        done = store.claim("done", "h", TTL)
        burned = store.claim("burned", "h", TTL)

        assert done.lost, "reclaimed a completed record as if it were an expired lease"
        assert _found(done.record).response == "ch_1"
        assert burned.lost, "reclaimed a terminal failure as if it were an expired lease"

    def test_terminal_record_without_retention_is_never_swept(self) -> None:
        """No retention means keep it. Losing a record costs more than storage."""
        store = self.make_store()
        store.claim("k", "h", ttl_seconds=-1)
        store.complete("k", "done")
        assert store.sweep(before=time.time() + 10_000) == 0
        assert store.lookup("k") is not None

    def test_terminal_failure_honours_retention_too(self) -> None:
        store = self.make_store()
        store.claim("k", "h", ttl_seconds=-1)
        store.fail("k", terminal=True, retention_seconds=3600)
        assert store.sweep(before=time.time()) == 0
        assert _found(store.lookup("k")).state is State.FAILED

    # -- misc ---------------------------------------------------------------

    # -- clock ---------------------------------------------------------------
    #
    # A lease is written by one host and judged expired by another. If each
    # measures it against its own wall clock, the lease means different things
    # to each of them, and the atomic claim does not save you: host B decides
    # A's claim expired while A is still running the effect, B reclaims, and
    # the effect runs twice. NTP skew of seconds is normal; minutes happen
    # after a VM resume or with a broken time daemon.

    def test_a_lease_is_measured_against_a_clock_the_caller_does_not_control(self) -> None:
        """A caller whose clock runs fast must not be able to steal a live claim.

        Simulates the second host by moving this process's clock forward half an
        hour, which is skew far beyond anything NTP would leave but well inside
        what a resumed VM produces. The claim below has a fifteen-minute lease,
        so a store trusting the caller's clock sees it as long expired.
        """
        store = self.make_store()
        store.claim("skew", "hash", 900)

        with _process_clock_ahead_by(1800):
            stolen = store.claim("skew", "hash", 900).won

        if getattr(store, "clock", "store") == "process":
            # A single-process store has no clock but this one, so it does follow
            # the skew — and that is harmless, because no second process can
            # reach this store to disagree with it. Asserted rather than skipped,
            # so the exemption stays honest if the store ever becomes shared.
            assert stolen is True
            return

        assert stolen is False, (
            "a caller with a fast clock reclaimed a live lease — the store is "
            "measuring the lease against the caller's clock rather than its own, "
            "so two hosts will run the same effect"
        )

    def test_the_stores_clock_does_not_follow_the_callers(self) -> None:
        """The mechanism behind the test above, asserted directly."""
        store = self.make_store()
        if getattr(store, "clock", "store") == "process":
            # It *does* follow the caller, by construction. Asserted rather than
            # skipped so the claim stays a measurement instead of a comment.
            with _process_clock_ahead_by(1800):
                assert abs(store.now() - time.time()) < 5
            return

        with _process_clock_ahead_by(1800):
            drift = store.now() - time.time()
        # The store's clock stayed put while the caller's jumped 1800s forward.
        assert drift < -1500, f"the store's clock moved with the caller's (drift {drift:.0f}s)"

    # -- key width ---------------------------------------------------------
    #
    # A truncated key is a *collided* key. Two intents sharing a long prefix
    # collapse onto one, and the second is treated as a replay of the first —
    # so its effect never runs. That is the worst failure this library has: a
    # skipped payout, which no alert fires on, unlike a duplicate one.

    def test_a_long_key_survives_intact(self) -> None:
        """Whatever the store accepts must come back byte-identical.

        Namespaced, versioned keys are long by design — `operation_key` with a
        couple of UUIDs is already past 140 characters before anyone tries.
        """
        store = self.make_store()
        key = _long_key(store)

        assert store.claim(key, "hash", TTL).won
        assert _found(store.lookup(key)).key == key, "the store altered the key"

    def test_distinct_long_keys_do_not_collide(self) -> None:
        """Two keys differing only in their last character are two intents."""
        store = self.make_store()
        stem = _long_key(store)[:-1]
        first, second = stem + "1", stem + "2"

        assert store.claim(first, "hash", TTL).won
        assert store.claim(second, "hash", TTL).won, (
            "a distinct key was refused the claim — the store is treating two "
            "intents as one, and the second effect will never run"
        )

        # Resolving one must not resolve the other. If the keys collided, the
        # second lookup reads the first record and reports it terminal.
        store.complete(first, {"charge": 1})
        assert _found(store.lookup(second)).state is State.IN_PROGRESS

    def test_an_unstorable_key_is_refused_not_truncated(self) -> None:
        """A store that cannot hold a key whole must say so, loudly.

        Which way a fixed-width backend fails otherwise is a configuration
        detail — MySQL truncates or errors depending on `sql_mode` — and a
        correctness guarantee cannot rest on a session variable.
        """
        store = self.make_store()
        limit = getattr(store, "max_key_length", None)
        if limit is None:
            # Unbounded store: the same promise, made the other way. Nothing to
            # refuse, so prove instead that a key well past any fixed width
            # round-trips whole.
            key = "unbounded:" + "k" * 1000
            assert store.claim(key, "hash", TTL).won
            assert _found(store.lookup(key)).key == key
            return

        try:
            store.claim("x" * (limit + 1), "hash", TTL)
        except KeyTooLongError:
            return
        raise AssertionError(
            f"store accepted a {limit + 1}-character key with a declared limit "
            f"of {limit}; it will truncate and collide"
        )

    # -- settling an UNKNOWN record from outside, for stores that opt in ------

    def _resolvable(self, store: Store) -> ResolvableStore:
        """Skip on a store without `ResolvableStore`, which is optional."""
        if not isinstance(store, ResolvableStore):
            try:
                import pytest
            except ImportError:  # pragma: no cover - only without pytest
                return cast(ResolvableStore, store)
            pytest.skip(f"{type(store).__name__} does not implement ResolvableStore")
        return store

    @staticmethod
    def _unknown_since(store: Store, key: str = "k") -> float:
        store.claim(key, "h", TTL)
        store.mark_unknown(key)
        written = _found(store.lookup(key)).updated_at
        assert written is not None
        return written

    def test_complete_unknown_settles_the_record_that_was_read(self) -> None:
        store = self.make_store()
        settle = self._resolvable(store)
        seen = self._unknown_since(store)
        assert settle.complete_unknown("k", {"id": 1}, updated_at=seen, retention_seconds=TTL)
        record = _found(store.lookup("k"))
        assert (record.state, record.response) == (State.SUCCEEDED, {"id": 1})
        assert record.expires_at is not None and record.expires_at > store.now()
        assert store.unresolved(older_than=store.now() + 10) == []

    def test_release_unknown_frees_the_key(self) -> None:
        store = self.make_store()
        settle = self._resolvable(store)
        assert settle.release_unknown("k", updated_at=self._unknown_since(store))
        assert store.lookup("k") is None
        assert store.unresolved(older_than=store.now() + 10) == []
        assert store.claim("k", "h", TTL).won

    def test_a_retrys_live_claim_is_never_settled_from_outside(self) -> None:
        """Released here, the retry's effect runs beside the next one."""
        store = self.make_store()
        settle = self._resolvable(store)
        seen = self._unknown_since(store)
        store.fail("k", terminal=False)
        store.claim("k", "h", TTL)
        claimed = _found(store.lookup("k"))
        for written in (seen, claimed.updated_at):
            assert written is not None
            assert not settle.release_unknown("k", updated_at=written)
            assert not settle.complete_unknown("k", None, updated_at=written)
        assert store.lookup("k") == claimed

    def test_an_answer_about_one_attempt_does_not_settle_the_next(self) -> None:
        store = self.make_store()
        settle = self._resolvable(store)
        first = self._unknown_since(store)
        store.fail("k", terminal=False)
        time.sleep(0.01)
        second = self._unknown_since(store)
        assert not settle.release_unknown("k", updated_at=first)
        assert not settle.complete_unknown("k", None, updated_at=first)
        record = _found(store.lookup("k"))
        assert (record.state, record.updated_at) == (State.UNKNOWN, second)

    def test_a_finished_or_missing_record_is_not_settled(self) -> None:
        store = self.make_store()
        settle = self._resolvable(store)
        store.claim("k", "h", TTL)
        store.complete("k", "real")
        written = _found(store.lookup("k")).updated_at
        assert written is not None
        assert not settle.release_unknown("k", updated_at=written)
        assert not settle.complete_unknown("k", "guess", updated_at=written)
        assert _found(store.lookup("k")).response == "real"
        assert not settle.release_unknown("missing", updated_at=written)
        assert not settle.complete_unknown("missing", None, updated_at=written)
        assert store.lookup("missing") is None

    def test_one_of_many_concurrent_answers_wins(self) -> None:
        """Half say it happened and half say it did not. One is written."""
        store = self.make_store()
        settle = self._resolvable(store)
        seen = self._unknown_since(store)

        def answer(i: int) -> str | None:
            if i % 2:
                return "released" if settle.release_unknown("k", updated_at=seen) else None
            return "completed" if settle.complete_unknown("k", i, updated_at=seen) else None

        with ThreadPoolExecutor(max_workers=16) as pool:
            won = [a for a in pool.map(answer, range(16)) if a]
        assert len(won) == 1, f"{len(won)} answers were written for one record"
        record = store.lookup("k")
        assert (record is None) == (won == ["released"])

    # -- renewing a live lease, for stores that opt in ------------------------
    #
    # A lease of -1 has already run out, so nothing here has to wait for one.

    def _renewable(self, store: Store) -> RenewableStore:
        """Skip on a store without `RenewableStore`, which is optional."""
        if not isinstance(store, RenewableStore):
            try:
                import pytest
            except ImportError:  # pragma: no cover - only without pytest
                return cast(RenewableStore, store)
            pytest.skip(f"{type(store).__name__} does not implement RenewableStore")
        return store

    def test_renew_moves_the_lease_and_nothing_else(self) -> None:
        store = self.make_store()
        renewable = self._renewable(store)
        claimed = _found(store.claim("k", "h", TTL).record)
        assert renewable.renew(claimed, 3600) is True
        record = _found(store.lookup("k"))
        assert record.expires_at is not None
        assert 3000 < record.expires_at - store.now() < 3700
        assert replace(record, expires_at=claimed.expires_at) == claimed

    def test_a_renewed_lease_keeps_other_callers_out(self) -> None:
        store = self.make_store()
        renewable = self._renewable(store)
        claimed = _found(store.claim("k", "h", ttl_seconds=-1).record)
        # Lapsed, and nobody has come for it, so it is still this caller's.
        assert renewable.renew(claimed, 3600) is True
        assert store.claim("k", "h", TTL).lost, "a renewed claim was taken over"

    def test_renew_never_extends_a_lease_somebody_else_took_over(self) -> None:
        store = self.make_store()
        renewable = self._renewable(store)
        first = _found(store.claim("k", "h", ttl_seconds=-1).record)
        assert store.claim("k", "h", TTL).won
        second = _found(store.lookup("k"))
        assert renewable.renew(first, 3600) is False
        assert store.lookup("k") == second
        assert renewable.renew(second, 3600) is True

    def test_renew_never_extends_a_later_claim_of_a_released_key(self) -> None:
        """Released and claimed again, `attempts` is back at 1."""
        store = self.make_store()
        renewable = self._renewable(store)
        first = _found(store.claim("k", "h", TTL).record)
        store.fail("k", terminal=False)
        assert renewable.renew(first, 3600) is False
        assert store.lookup("k") is None, "a renewal created a record"
        time.sleep(0.01)
        store.claim("k", "h", TTL)
        second = _found(store.lookup("k"))
        assert renewable.renew(first, 3600) is False
        assert store.lookup("k") == second

    def test_renew_checks_both_halves_of_the_claim(self) -> None:
        store = self.make_store()
        renewable = self._renewable(store)
        claimed = _found(store.claim("k", "h", TTL).record)
        assert claimed.updated_at is not None
        assert not renewable.renew(replace(claimed, attempts=2), 3600)
        assert not renewable.renew(replace(claimed, updated_at=claimed.updated_at - 5), 3600)
        assert store.lookup("k") == claimed

    def test_renew_leaves_a_finished_record_alone(self) -> None:
        store = self.make_store()
        renewable = self._renewable(store)

        def finish(key: str) -> None:
            if key == "succeeded":
                store.complete(key, "real", retention_seconds=TTL)
            elif key == "failed":
                store.fail(key, terminal=True)
            else:
                store.mark_unknown(key)

        for key in ("succeeded", "failed", "unknown"):
            claimed = _found(store.claim(key, "h", TTL).record)
            finish(key)
            finished = _found(store.lookup(key))
            assert not renewable.renew(claimed, 3600)
            # Even for the very attempt the finished record belongs to.
            assert not renewable.renew(finished, 3600)
            assert store.lookup(key) == finished

    def test_a_renewal_and_a_takeover_cannot_both_win(self) -> None:
        """The lease has run out. Either it is renewed or somebody else has it."""
        store = self.make_store()
        renewable = self._renewable(store)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(20):
                key = f"k{i}"
                claimed = _found(store.claim(key, "h", ttl_seconds=-1).record)
                renewed = pool.submit(renewable.renew, claimed, 3600)
                taken = pool.submit(store.claim, key, "h", 3600)
                assert renewed.result() is not taken.result().won

    # -- writing an outcome over one record only, for stores that opt in ------

    _OUTCOMES = (State.SUCCEEDED, State.FAILED, State.UNKNOWN, None)

    def _fenced(self, store: Store) -> FencedStore:
        """Skip on a store without `FencedStore`, which is optional."""
        if not isinstance(store, FencedStore):
            try:
                import pytest
            except ImportError:  # pragma: no cover - only without pytest
                return cast(FencedStore, store)
            pytest.skip(f"{type(store).__name__} does not implement FencedStore")
        return store

    def test_a_fenced_outcome_is_the_one_the_older_methods_write(self) -> None:
        store = self.make_store()
        fenced = self._fenced(store)

        def shape(key: str) -> Any:
            record = store.lookup(key)
            if record is None:
                return None
            unresolved = key in [r.key for r in store.unresolved()]
            expiry = record.expires_at
            left = None if expiry is None else round((expiry - store.now()) / 600)
            return record.state, record.response, record.attempts, left, unresolved

        for i, (state, response, retention) in enumerate(
            [
                (State.SUCCEEDED, {"id": "ch_1"}, 6000),
                (State.SUCCEEDED, "text", None),
                (State.SUCCEEDED, None, 6000),
                (State.FAILED, None, 6000),
                (State.FAILED, None, None),
                (State.UNKNOWN, None, None),
                (None, None, None),
            ]
        ):
            old, new = f"old{i}", f"new{i}"
            store.claim(old, "h", TTL)
            claimed = _found(store.claim(new, "h", TTL).record)
            if state is State.SUCCEEDED:
                store.complete(old, response, retention_seconds=retention)
            elif state is State.UNKNOWN:
                store.mark_unknown(old)
            else:
                store.fail(old, terminal=state is not None, retention_seconds=retention)
            assert fenced.write_outcome(claimed, state, response, retention_seconds=retention)
            assert shape(new) == shape(old), f"{state} differs"

    def test_a_fenced_outcome_respects_retention_in_sweep(self) -> None:
        store = self.make_store()
        fenced = self._fenced(store)
        for key, state, retention in (
            ("over", State.SUCCEEDED, -1),
            ("burned", State.FAILED, -1),
            ("kept", State.SUCCEEDED, 3600),
            ("for ever", State.SUCCEEDED, None),
            ("unknown", State.UNKNOWN, None),
        ):
            claimed = _found(store.claim(key, "h", ttl_seconds=-1).record)
            assert fenced.write_outcome(claimed, state, retention_seconds=retention)
        assert store.sweep() == 2
        assert store.lookup("over") is None and store.lookup("burned") is None

    def test_a_lease_that_ran_out_untaken_is_still_its_holders(self) -> None:
        store = self.make_store()
        fenced = self._fenced(store)
        for i, state in enumerate(self._OUTCOMES):
            claimed = _found(store.claim(f"k{i}", "h", ttl_seconds=-1).record)
            assert fenced.write_outcome(claimed, state), f"{state} was refused"

    def test_a_fenced_outcome_never_touches_a_claim_somebody_else_took(self) -> None:
        store = self.make_store()
        fenced = self._fenced(store)
        first = _found(store.claim("k", "h", ttl_seconds=-1).record)
        second = _found(store.claim("k", "h", TTL).record)
        for state in self._OUTCOMES:
            assert not fenced.write_outcome(first, state, "late")
            assert store.lookup("k") == second, f"{state} changed the next holder's claim"
        assert fenced.write_outcome(second, State.SUCCEEDED, "real")

    def test_a_fenced_outcome_never_touches_a_later_claim_of_a_released_key(self) -> None:
        """Released and claimed again, `attempts` is back at 1."""
        store = self.make_store()
        fenced = self._fenced(store)
        first = _found(store.claim("k", "h", TTL).record)
        store.fail("k", terminal=False)
        for state in self._OUTCOMES:
            assert not fenced.write_outcome(first, state)
            assert store.lookup("k") is None, f"{state} created a record"
        time.sleep(0.01)
        second = _found(store.claim("k", "h", TTL).record)
        for state in self._OUTCOMES:
            assert not fenced.write_outcome(first, state)
            assert store.lookup("k") == second

    def test_a_fenced_outcome_checks_every_part_of_what_was_seen(self) -> None:
        store = self.make_store()
        fenced = self._fenced(store)
        claimed = _found(store.claim("k", "h", TTL).record)
        assert claimed.updated_at is not None
        for other in (
            replace(claimed, state=State.UNKNOWN),
            replace(claimed, attempts=2),
            replace(claimed, updated_at=claimed.updated_at - 5),
        ):
            for state in (State.SUCCEEDED, State.FAILED, None):
                assert not fenced.write_outcome(other, state)
        assert store.lookup("k") == claimed

    def test_a_fenced_outcome_can_replace_a_finished_record_that_was_seen(self) -> None:
        """How "it succeeded after all" is recorded over a failure."""
        store = self.make_store()
        fenced = self._fenced(store)
        claimed = _found(store.claim("k", "h", TTL).record)
        assert fenced.write_outcome(claimed, State.FAILED)
        failed = _found(store.lookup("k"))
        assert not fenced.write_outcome(claimed, State.SUCCEEDED), "the claim is over"
        assert fenced.write_outcome(failed, State.UNKNOWN)
        unknown = _found(store.lookup("k"))
        assert fenced.write_outcome(unknown, State.SUCCEEDED, "yes", retention_seconds=TTL)
        assert _found(store.lookup("k")).response == "yes"
        assert store.unresolved() == []

    def test_only_one_of_many_fenced_outcomes_is_written(self) -> None:
        store = self.make_store()
        fenced = self._fenced(store)
        claimed = _found(store.claim("k", "h", TTL).record)
        states = [State.SUCCEEDED, State.FAILED, State.UNKNOWN, None] * 4
        with ThreadPoolExecutor(max_workers=16) as pool:
            written = list(pool.map(lambda state: fenced.write_outcome(claimed, state), states))
        assert written.count(True) == 1, f"{written.count(True)} outcomes for one claim"

    def test_a_late_release_and_a_takeover_cannot_both_win(self) -> None:
        """Whatever the order, the claim that was won is there afterwards."""
        store = self.make_store()
        fenced = self._fenced(store)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(20):
                key = f"k{i}"
                claimed = _found(store.claim(key, "h", ttl_seconds=-1).record)
                released = pool.submit(fenced.write_outcome, claimed, None)
                taken = pool.submit(store.claim, key, "h", 3600)
                released.result()
                if taken.result().won:
                    assert store.lookup(key) is not None, "a live claim was deleted"

    # -- ledger query, for stores that opt in (#27) --------------------------

    def _ledger(self, store: Store) -> QueryableStore:
        """Skip the ledger tests on a store that does not implement them.

        `LedgerQueryStore` is optional by design, so a store without it is
        conformant. It is skipped rather than passed silently, because a store
        that *means* to support queries and has a typo'd method name would
        otherwise show a green suite.
        """
        if not callable(getattr(store, "query", None)):
            try:
                import pytest
            except ImportError:  # pragma: no cover - only without pytest
                return cast(QueryableStore, store)
            pytest.skip(f"{type(store).__name__} does not implement LedgerQueryStore")
        return cast(QueryableStore, store)

    def test_query_prefix_is_literal_not_a_like_pattern(self) -> None:
        """The one that matters. `_` is a LIKE wildcard and a real key character.

        `operation_key` produces `charge:v1:order_123`, so every deployment has
        underscores in its keys. A prefix matched as a raw pattern returns keys
        that merely differ in that position — during an incident, that is
        somebody else's customer in your blast radius.
        """
        store = self._ledger(self.make_store())
        store.claim("charge:v1:order_1", "h", TTL)
        store.claim("charge:v1:orderX1", "h", TTL)
        store.claim("charge:v1:order-1", "h", TTL)

        keys = {r.key for r in store.query(prefix="charge:v1:order_")}
        assert keys == {"charge:v1:order_1"}, (
            f"prefix matched as a pattern: {sorted(keys)} — `_` must be escaped"
        )

    def test_query_prefix_escapes_percent_too(self) -> None:
        store = self._ledger(self.make_store())
        store.claim("report:100%:a", "h", TTL)
        store.claim("report:100pc:a", "h", TTL)

        keys = {r.key for r in store.query(prefix="report:100%")}
        assert keys == {"report:100%:a"}, f"`%` must be escaped, got {sorted(keys)}"

    def test_query_filters_by_state(self) -> None:
        store = self._ledger(self.make_store())
        store.claim("a", "h", TTL)
        store.claim("b", "h", TTL)
        store.complete("b", {"ok": True})

        in_progress = {r.key for r in store.query(states=[State.IN_PROGRESS])}
        succeeded = {r.key for r in store.query(states=[State.SUCCEEDED])}
        assert in_progress == {"a"}
        assert succeeded == {"b"}

    def test_query_with_no_states_matches_nothing(self) -> None:
        """An empty sequence means "none", never "all".

        The caller that hits this is building the state filter from user input
        — a dashboard with every checkbox cleared. Reading it as "no filter"
        shows the operator the whole ledger and labels it as the selection.
        """
        store = self._ledger(self.make_store())
        store.claim("a", "h", TTL)
        assert store.query(states=[]) == []

    def test_query_window_is_half_open(self) -> None:
        """`since <= created_at < until`, so adjacent windows tile."""
        store = self._ledger(self.make_store())
        store.claim("a", "h", TTL)
        created = _found(store.lookup("a")).created_at
        assert created is not None

        assert [r.key for r in store.query(since=created)] == ["a"]
        assert store.query(until=created) == []
        assert [r.key for r in store.query(since=created, until=created + 1)] == ["a"]

    def test_count_by_state_reports_every_state(self) -> None:
        """Including the empty ones — a mid-incident read must not KeyError."""
        store = self._ledger(self.make_store())
        store.claim("a", "h", TTL)
        counts = store.count_by_state()
        assert set(counts) == set(State), f"missing states: {set(State) - set(counts)}"
        assert counts[State.IN_PROGRESS] == 1
        assert counts[State.UNKNOWN] == 0

    def test_count_agrees_with_query(self) -> None:
        """The list and the number above it must answer the same question."""
        store = self._ledger(self.make_store())
        for key in ("charge:v1:order_1", "charge:v1:orderX1", "refund:v1:r1"):
            store.claim(key, "h", TTL)
        store.mark_unknown("charge:v1:order_1")

        prefix = "charge:v1:order_"
        counts = store.count_by_state(prefix=prefix)
        listed = store.query(prefix=prefix, limit=1000)
        assert sum(counts.values()) == len(listed)
        for state in State:
            assert counts[state] == sum(1 for r in listed if r.state is state)

    def test_query_is_oldest_first(self) -> None:
        store = self._ledger(self.make_store())
        for key in ("a", "b", "c"):
            store.claim(key, "h", TTL)
            time.sleep(0.01)  # past the coarsest store clock's resolution
        created = [r.created_at for r in store.query(limit=1000)]
        assert created == sorted(c for c in created if c is not None)

    def test_query_limit_is_honoured(self) -> None:
        store = self._ledger(self.make_store())
        for key in ("a", "b", "c"):
            store.claim(key, "h", TTL)
        assert len(store.query(limit=2)) == 2

    def test_query_carries_the_lease_deadline(self) -> None:
        """`Idempotent.abandoned` finds dead holders by `expires_at` on query rows.

        A store that leaves it off its query rows makes every claim whose
        holder died look live, so the list of effects that may have run with
        nobody left to record them comes back empty.
        """
        store = self._ledger(self.make_store())
        store.claim("dead", "h", ttl_seconds=-60)
        store.claim("live", "h", ttl_seconds=3600)
        now = store.now()

        rows = {r.key: r for r in store.query(states=[State.IN_PROGRESS])}
        dead, live = rows["dead"].expires_at, rows["live"].expires_at
        assert dead is not None and dead < now, f"expired lease read back as {dead}"
        assert live is not None and live > now, f"live lease read back as {live}"

    def test_lookup_missing_key_returns_none(self) -> None:
        assert self.make_store().lookup("nope") is None

    def test_request_hash_is_preserved(self) -> None:
        """The divergence guard depends on this surviving a round trip."""
        store = self.make_store()
        store.claim("k", "fingerprint-abc", TTL)
        assert _found(store.lookup("k")).request_hash == "fingerprint-abc"

    def test_keys_are_isolated(self) -> None:
        store = self.make_store()
        assert store.claim("a", "h", TTL).won
        assert store.claim("b", "h", TTL).won, "claiming one key blocked another"

    def test_keys_are_compared_exactly(self) -> None:
        """Two keys are the same key only if they are the same string.

        A store whose key column compares case-insensitively, ignores accents
        or pads with spaces turns two distinct intents into one: the second is
        read as a replay of the first, and its effect never runs. MySQL's
        default collation (`utf8mb4_0900_ai_ci`) does the first two, and older
        `PAD SPACE` collations do the third. Each pair here must be two claims,
        and each lookup must return the key exactly as it was written.
        """
        store = self.make_store()
        for first, second in (
            ("charge:v1:Order-1", "charge:v1:order-1"),
            ("charge:v1:caf\u00e9", "charge:v1:cafe"),
            ("charge:v1:k", "charge:v1:k "),
        ):
            assert store.claim(first, "h", TTL).won
            assert store.claim(second, "h", TTL).won, (
                f"{second!r} was treated as {first!r}; the key column does not compare exactly"
            )
            assert _found(store.lookup(second)).key == second
            assert _found(store.lookup(first)).key == first


def response_roundtrips(store: Store, value: Any) -> bool:
    """Helper for stores with unusual serialisation."""
    store.claim("rt", "h", TTL)
    store.complete("rt", value)
    return bool(_found(store.lookup("rt")).response == value)
