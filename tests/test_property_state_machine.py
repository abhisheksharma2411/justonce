"""Stateful property-based tests for the store protocol using Hypothesis."""

from __future__ import annotations

from typing import Callable

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from hypothesis.stateful import (  # noqa: E402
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
        self.terminal_keys: set[str] = set()
        self.unknown_keys: set[str] = set()
        self.executions: dict[str, int] = {}

    @rule(key=KEYS, req_hash=HASHES)
    def claim_key(self, key: str, req_hash: str) -> None:
        claim = self.store.claim(key, req_hash, ttl_seconds=60.0)
        if claim.won:
            # A terminal (SUCCEEDED/FAILED) key or an active IN_PROGRESS key must never be re-claimed.
            assert key not in self.terminal_keys
            assert key not in self.active_keys
            self.active_keys.add(key)
            self.unknown_keys.discard(key)
            self.executions[key] = self.executions.get(key, 0) + 1
            assert self.executions[key] <= 1
        else:
            assert claim.record is not None

    @rule(key=KEYS)
    def complete_key(self, key: str) -> None:
        if key not in self.active_keys:
            return
        self.store.complete(key, '{"ok":true}')
        self.active_keys.discard(key)
        self.terminal_keys.add(key)

    @rule(key=KEYS)
    def fail_key(self, key: str) -> None:
        if key not in self.active_keys:
            return
        self.store.fail(key)
        self.active_keys.discard(key)
        self.terminal_keys.add(key)

    @rule(key=KEYS)
    def crash_key(self, key: str) -> None:
        if key not in self.active_keys:
            return
        self.store.mark_unknown(key)
        self.active_keys.discard(key)
        self.unknown_keys.add(key)

    @rule()
    def sweep_old(self) -> None:
        self.store.sweep(0.0)
        # Sweep may remove terminal records, never IN_PROGRESS or UNKNOWN.
        for key in list(self.active_keys):
            rec = self.store.lookup(key)
            assert rec is not None and rec.state == State.IN_PROGRESS
        for key in list(self.unknown_keys):
            rec = self.store.lookup(key)
            assert rec is not None and rec.state == State.UNKNOWN
        # Note: swept terminal keys are no longer in the store, so if swept,
        # they are no longer tracked as terminal.
        for key in list(self.terminal_keys):
            if self.store.lookup(key) is None:
                self.terminal_keys.discard(key)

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
