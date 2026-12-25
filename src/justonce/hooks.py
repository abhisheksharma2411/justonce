"""Observability hooks (#24).

The library knows things operators need and currently keeps them to itself:
how often a duplicate was actually suppressed, how many outcomes were left
unresolved, how long effects take. Reading it back out means querying the store
directly, which every caller then reimplements slightly differently.

This is a hook interface rather than a metrics dependency. justonce does not
know whether you use Prometheus, OpenTelemetry, StatsD or a log line, and a
correctness library that drags in a metrics client is a library people vendor
around. Subclass `Hooks`, override what you care about, pass it to the engine.

**Nothing here may change an outcome.** These callbacks run on the path that
charges money, so the engine invokes every one of them defensively: a hook that
raises is swallowed, and the effect, the record and the return value are exactly
what they would have been with no hooks at all. That is not politeness, it is
the only way a metrics backend being down is allowed to matter less than a
payment.

The consequence worth stating: an exception inside a hook is *lost*. If you need
to know your metrics are broken, the hook body has to be the thing that reports
it. justonce will not surface it for you, because the alternative is a failed
charge caused by a full disk on a metrics host.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .stores.base import Record


class Hooks:
    """No-op base. Override the events you want; the rest stay free.

    Every method returns `None` and the engine ignores return values, so a hook
    can never redirect control flow — only observe.
    """

    def duplicate_suppressed(self, key: str, record: Record) -> None:
        """A caller was handed a recorded outcome instead of running the effect.

        This is the number that says what the library is worth: it is how often
        a duplicate actually arrived and was made harmless.
        """

    def claim_conflict(self, key: str) -> None:
        """A caller lost the claim — someone else holds or held this key.

        Fires for every lost claim, including the ones that go on to replay a
        terminal record. A sustained rate with few `duplicate_suppressed` means
        callers are contending on in-flight work rather than replaying.
        """

    def key_reuse(self, key: str) -> None:
        """The same key arrived with a different payload.

        Never routine. It means two distinct intents derived one key, so one of
        them is about to be treated as a replay of the other and never applied.
        """

    def unknown_recorded(self, key: str) -> None:
        """An effect ran and its outcome could not be recorded.

        The reconciliation queue just grew. Pair with `oldest_unresolved_age`.
        """

    def effect_finished(self, key: str, duration_seconds: float, ok: bool) -> None:
        """The effect ran and its outcome is durable. `ok=False` means it raised.

        Fires *after* the outcome write, never before — a duration reported
        before the record lands would say "recorded" about a key a crash one
        line later leaves UNKNOWN, and a metric that errs toward reassurance is
        worse than no metric.
        """

    def legacy_duplicate_suppressed(self, key: str) -> None:
        """The system being replaced had already applied an intent the ledger had no record of.

        Fired only under `legacy=` (see `justonce.migration`). Each one is a
        duplicate the ledger alone would have let through, so it is counted
        apart from `duplicate_suppressed`: when this has stayed at zero for
        longer than the longest replay window, the old table can be retired.
        """

    def lease_lost(self, key: str) -> None:
        """An effect no longer holds its key, and its outcome is not recorded yet.

        Somebody else took the key over, or the lease ran out. The effect is not
        stopped, and **another caller may be running it too**, so this is the one
        to alert on. What the effect returned still reaches its caller.

        With `renew_for_seconds` it is called as soon as it is known, because an
        effect that hangs never returns. That means from another thread than the
        effect's. Without renewal nobody looks before the effect ends, and it is
        called then. A `Store` that is not a `FencedStore` cannot tell, and there
        it is called only for a release that was left out.
        """

    def ran_unguarded(self, key: str) -> None:
        """An effect ran with no claim behind it — `OnStoreUnavailable.FAIL_OPEN`.

        Idempotency was off for this call. `Result.guarded` tells the caller;
        this tells the operator, which is the one who can see it happening
        across every caller at once rather than one request at a time.
        """


def emit(hooks: Hooks | None, event: str, *args: object) -> None:
    """Call one hook, swallowing anything it raises.

    Both engines funnel every callback through here, so "a hook cannot break
    the effect" is one line rather than a convention each call site has to
    remember. `BaseException` rather than `Exception` on purpose: a
    `KeyboardInterrupt` raised inside a metrics client is still not a reason to
    abandon a charge whose outcome has already been recorded.
    """
    if hooks is None:
        return
    with contextlib.suppress(BaseException):
        getattr(hooks, event)(*args)
