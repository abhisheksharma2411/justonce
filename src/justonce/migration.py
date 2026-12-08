"""Moving off a hand-rolled dedup table without a window where neither protects (#55).

Most teams that need this library already have something: a `processed_ids`
table, checked with a `SELECT` before the effect and written with an `INSERT`
after it. The decorator is the easy part of replacing it. The hard part is the
day of the switch. The ledger starts empty, so the first retry of anything the
old code already did finds no record, wins the claim, and runs the effect
again — a duplicate caused by the migration itself.

`legacy=` closes that window. The engine asks the old system once, **after
winning the claim and before running the effect**:

    def already_charged(key: str) -> bool:
        order_id = key.rsplit(":", 1)[-1]
        return db.exists("SELECT 1 FROM processed_payments WHERE order_id = %s", order_id)

    justonce.configure(store, legacy=already_charged)

Answer `True` and the key is recorded as succeeded without running the effect.
Answer `False` or `None` and the effect runs as usual. Return a `Prior` instead
of `True` to hand back what the old system kept, which a replay will then
return like any other recorded response.

Why after the claim. Asked before it, every concurrent duplicate would read
"not seen" at once and the claim would be the only guard anyway; asked by the
callers that lost, the old table would take the whole retry storm. After the
claim it is asked once per key, by the one caller that would otherwise run the
effect. Once the ledger holds a key the old system is never asked about it
again, so the lookup's load falls to zero on its own as the ledger fills.

Every way the lookup can go wrong **fails closed**. It raises: nothing runs,
the claim is released, the exception propagates, and the retry asks again. It
answers with anything but `True`, `False`, `None` or a `Prior`: `TypeError`,
same handling. A row object is truthy and a count of zero is falsy, and reading
either as a yes or a no is a guess in one direction or the other.

**What this does not cover: the deploy itself.** While old and new code both
serve traffic, an old instance checks its table and a new one checks its table
and then the ledger, and the same intent can reach both at once. That is the
race the old code already had between two of its own instances, confined to
the rollout; it is not a new one. After the rollout every request goes through
the claim.

**When to remove it.** Every hit fires `Hooks.legacy_duplicate_suppressed`.
Each one is a duplicate the ledger alone would have let through. When that
count has been zero for longer than the longest replay window — the oldest
dead letter that could still be retried — the old table has nothing left to
say, and the lookup can go.
"""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Callable, Union

__all__ = ["LegacyAnswer", "LegacyLookup", "Prior", "as_prior"]


class _NoResponse:
    """Marks a `Prior` whose old system kept no body. Not `None`: see `Prior`."""

    def __repr__(self) -> str:
        return "NO_RESPONSE"


NO_RESPONSE: Any = _NoResponse()


@dataclass(frozen=True)
class Prior:
    """The old system already applied this intent.

    `Prior()` says it kept nothing about the outcome, so the caller is told
    `response_available=False`, exactly as under `store_response=False`.
    `Prior(value)` hands back what it did keep — a charge id from the old
    table, say — and that becomes the recorded response. `Prior(None)` is a
    response of `None`, not an absence: an effect may genuinely return `None`,
    and the two must not read the same.

    One limit, stated rather than hidden: the ledger has no column for "no
    body", so a *later* replay of a `Prior()` key is answered from the ledger
    with `value=None` and `response_available=True`. If callers need to tell
    those apart, return the body in the `Prior`.
    """

    response: Any = NO_RESPONSE

    @property
    def has_response(self) -> bool:
        return self.response is not NO_RESPONSE


LegacyAnswer = Union[bool, Prior, None]
LegacyLookup = Callable[[str], Union[LegacyAnswer, Awaitable[LegacyAnswer]]]


def as_prior(answer: object) -> Prior | None:
    """Read the lookup's answer as a `Prior`, `None` for "not seen", or refuse it.

    Both engines call this, so the two cannot disagree about what an answer
    means. `bool` is checked by identity rather than truthiness on purpose:
    `1`, a row tuple or a non-empty dict is not a yes, and `0` or an empty
    result set is not a no.
    """
    if answer is None or answer is False:
        return None
    if answer is True:
        return Prior()
    if isinstance(answer, Prior):
        return answer
    raise TypeError(
        f"the legacy lookup returned {type(answer).__name__} {answer!r}; it must "
        "return True, False, None or a justonce.Prior — anything else is a guess "
        "about whether the effect already ran"
    )
