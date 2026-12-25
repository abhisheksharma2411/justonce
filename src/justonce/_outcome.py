"""Writing an outcome when the key may no longer be this job's.

A lease can run out under a job that is still running, and somebody else can
take the key. When the first job ends, the record is not its own any more.

**It never releases such a key.** Releasing deletes the record, which would be
somebody's live claim, and the next caller would run the effect beside them.

**Its outcome still counts**, because it is about the same request. Dropped, it
would be missed: an effect that always outlasts its lease would never get an
outcome recorded, and every retry would run it again. So it may end the next
holder's claim, and replace a record that says less than it does. It never undoes
one that says more. See `_SAYS_MORE`.

Every one of these writes says which record it replaces. See `FencedStore`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .stores.base import Record, State

if TYPE_CHECKING:
    from typing_extensions import TypeGuard

#: What is known about a request, from least to most. ``UNKNOWN`` is written when
#: the effect returned and that could not be recorded, so it was applied, and a
#: failure must not hide it.
_SAYS_MORE = (State.IN_PROGRESS, State.FAILED, State.UNKNOWN, State.SUCCEEDED)

_OLD_WRITES = ("complete", "fail", "mark_unknown")


@dataclass
class Held:
    """The claim a job won, and what it needs to find out whether it still has it."""

    key: str
    stored: str
    request_hash: str
    #: The record the claim returned, or None when it may be somebody else's.
    record: Record | None
    #: On this process's monotonic clock. Never later than the lease itself.
    lease_ends: float
    #: Whether `Hooks.lease_lost` was called for it.
    reported: bool = False
    #: Whether writing an outcome raised. The store may have done it all the same.
    unanswered: bool = False

    def lease_over(self) -> bool:
        return time.monotonic() >= self.lease_ends

    def is_mine(self, record: Record | None) -> TypeGuard[Record]:
        """Whether `record` is this claim's, whatever its state is by now."""
        return (
            record is not None
            and self.record is not None
            and record.attempts == self.record.attempts
            and record.created_at == self.record.created_at
        )


def fenced_write(store: Any) -> Any:
    """The store's `write_outcome`, or None to use the three older methods.

    None as well when something more specific than `write_outcome` overrides one
    of those. A subclass that overrides `complete` wants it called.
    """
    write = getattr(store, "write_outcome", None)
    if not callable(write):
        return None
    for names in (getattr(store, "__dict__", {}), *(vars(cls) for cls in type(store).__mro__)):
        if "write_outcome" in names:
            break
        if any(name in names for name in _OLD_WRITES):
            return None
    return write


def may_replace(current: Record | None, state: State | None, held: Held) -> bool:
    """Whether a job that lost its key may still record `state` over `current`.

    Only what says more than the record does. And the job ran the effect for
    `held.request_hash`, so it knows nothing about a record for another request.
    """
    return (
        state is not None
        and current is not None
        and current.request_hash == held.request_hash
        and _SAYS_MORE.index(state) > _SAYS_MORE.index(current.state)
    )
