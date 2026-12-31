"""Stateful property-based tests for the store protocol using Hypothesis."""

from __future__ import annotations

import time
from typing import Callable

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    rule,
)

from justonce.stores import MemoryStore, SqliteStore, State, Store

KEYS = st.sampled_from(["k1", "k2", "k3", "k4"])
HASHES = st.sampled_from(["h1", "h2"])


class StoreProtocolStateMachine(RuleBasedStateMachine):
    """Verify store invariants across arbitrary interleavings of operations."""

    def make_store(self) -> Store:
        raise NotImplementedError

    @initialize()
    def init_store(self) -> None:
        self.store = self.make_store()
        self.active_keys: set[str] = set()
        self.expired_keys: set[str] = set()
        self.terminal_keys: set[str] = set()
        self.expirable_terminal_keys: set[str] = set()
        self.unknown_keys: set[str] = set()
        self.executions: dict[str, int] = {}
        self.reclaims: dict[str, int] = {}

    @rule(key=KEYS, req_hash=HASHES)
    def claim_key(self, key: str, req_hash: str) -> None:
        claim = self.store.claim(key, req_hash, ttl_seconds=60.0)
        if claim.won:
            # A terminal or live IN_PROGRESS key must never be re-claimed.
            assert key not in self.terminal_keys
            assert key not in self.active_keys
            if key in self.expired_keys:
                self.expired_keys.discard(key)
                self.reclaims[key] = self.reclaims.get(key, 0) + 1
            else:
                self.executions[key] = self.executions.get(key, 0) + 1
                assert self.executions[key] <= 1
            self.active_keys.add(key)
            self.unknown_keys.discard(key)
        else:
            assert claim.record is not None

    @rule(key=KEYS, req_hash=HASHES, new_hash=HASHES)
    def claim_expired_and_reclaim(self, key: str, req_hash: str, new_hash: str) -> None:
        if key in (
            self.active_keys | self.expired_keys | self.terminal_keys | self.unknown_keys
        ):
            return
        first = self.store.claim(key, req_hash, ttl_seconds=-1.0)
        assert first.won
        self.executions[key] = self.executions.get(key, 0) + 1
        assert self.executions[key] <= 1

        second = self.store.claim(key, new_hash, ttl_seconds=60.0)
        if new_hash == req_hash:
            assert second.won
            self.reclaims[key] = self.reclaims.get(key, 0) + 1
            self.active_keys.add(key)
        else:
            assert not second.won
            self.expired_keys.add(key)

    @rule(key=KEYS, retention=st.sampled_from([None, 1.0]))
    def complete_key(self, key: str, retention: float | None) -> None:
        if key not in self.active_keys:
            return
        self.store.complete(key, '{"ok":true}', retention_seconds=retention)
        self.active_keys.discard(key)
        self.terminal_keys.add(key)
        if retention is not None:
            self.expirable_terminal_keys.add(key)

    @rule(key=KEYS, retention=st.sampled_from([None, 1.0]))
    def fail_key(self, key: str, retention: float | None) -> None:
        if key not in self.active_keys:
            return
        self.store.fail(key, terminal=True, retention_seconds=retention)
        self.active_keys.discard(key)
        self.terminal_keys.add(key)
        if retention is not None:
            self.expirable_terminal_keys.add(key)

    @rule(key=KEYS)
    def crash_key(self, key: str) -> None:
        if key not in self.active_keys:
            return
        self.store.mark_unknown(key)
        self.active_keys.discard(key)
        self.unknown_keys.add(key)

    @rule(far_future=st.booleans())
    def sweep_old(self, far_future: bool) -> None:
        if far_future:
            self.store.sweep(before=time.time() + 86400.0)
        else:
            self.store.sweep()
        # Sweep may remove terminal records, never IN_PROGRESS or UNKNOWN.
        for key in list(self.active_keys):
            rec = self.store.lookup(key)
            assert rec is not None and rec.state == State.IN_PROGRESS
        for key in list(self.unknown_keys):
            rec = self.store.lookup(key)
            assert rec is not None and rec.state == State.UNKNOWN
        if far_future:
            for key in list(self.expirable_terminal_keys):
                assert self.store.lookup(key) is None
        # Swept terminal keys are no longer in the store and may be claimed again.
        for key in list(self.terminal_keys):
            if self.store.lookup(key) is None:
                self.terminal_keys.discard(key)
                self.expirable_terminal_keys.discard(key)
                self.executions.pop(key, None)

    @invariant()
    def never_both_terminal_and_claimable(self) -> None:
        for key in self.terminal_keys:
            rec = self.store.lookup(key)
            assert rec is not None
            assert rec.is_terminal
            assert not self.store.claim(key, rec.request_hash, ttl_seconds=60.0).won


def _make_machine(factory: Callable[[], Store]) -> type[StoreProtocolStateMachine]:
    class _Machine(StoreProtocolStateMachine):
        def make_store(self) -> Store:
            return factory()

    return _Machine


TestMemoryStoreProperties = _make_machine(MemoryStore).TestCase
TestMemoryStoreProperties.settings = settings(max_examples=25, stateful_step_count=25)

TestSqliteStoreProperties = _make_machine(lambda: SqliteStore(":memory:")).TestCase
TestSqliteStoreProperties.settings = settings(max_examples=25, stateful_step_count=25)
