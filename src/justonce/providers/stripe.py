"""Stripe adapter (#17): forward our key, and ask Stripe what happened to it.

    from justonce.providers.stripe import StripeReconciler, idempotency_key, metadata

    @justonce.idempotent(key=lambda order: operation_key("charge", order.id))
    def charge(order):
        intent = client.v1.payment_intents.create(
            params={"amount": order.total, "currency": "usd", "confirm": True,
                    "metadata": metadata()},
            options={"idempotency_key": idempotency_key()},
        )
        return {"id": intent.id, "status": intent.status}

    engine.plan_reconciliation(StripeReconciler(client.v1.payment_intents))

**Why forward the key.** The ledger stops a duplicate before it is sent. It
cannot stop one that was already sent: the charge reaches Stripe, our side
times out, the claim is released, and the retry charges again. stripe-python
does send an ``Idempotency-Key`` on every POST, but it mints a fresh one per
call, so it covers the SDK's own network retries and not ours. Forwarding the
justonce key makes the retry carry the same key, and Stripe returns the first
charge instead of making a second.

**Stripe keeps idempotency keys for 24 hours; justonce keeps records for
30 days by default.** That gap is real and this adapter does not hide it. Inside
24 hours a duplicate is caught on both sides. After that, a key the ledger
still holds as ``UNKNOWN`` is one Stripe has forgotten, and releasing it lets a
retry charge again with nothing at Stripe to stop it. Resolve ``UNKNOWN``
records within the day, and do it from what Stripe says, which is what
`StripeReconciler` is for. That is also why the key goes into ``metadata``:
Stripe keeps metadata for as long as it keeps the payment.

**Absence is not an answer.** `StripeReconciler` finds the payment by that
metadata through Stripe's search, and search lags writes — under a minute
normally, up to an hour during an outage, by Stripe's own account. A charge
not found may simply not be indexed yet. So "not found" is ``UNRESOLVED``,
never ``NOT_APPLIED``; this adapter never releases a key.

The module does not import ``stripe``. It reads keys from the engine and calls
whatever service object it is given. The tests drive stripe-python 17's
``StripeClient``; anything whose ``search(params=...)`` returns an object with
``.data`` works the same way.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from typing import Any, Callable, Protocol

from ..context import current_key
from ..namespacing import scoped
from ..reconcile import Outcome
from ..stores.base import Record

__all__ = [
    "IDEMPOTENCY_KEY_LIMIT",
    "METADATA_FIELD",
    "DuplicateChargeError",
    "StripeReconciler",
    "idempotency_key",
    "metadata",
]

#: Stripe rejects an ``Idempotency-Key`` longer than this.
IDEMPOTENCY_KEY_LIMIT = 255

#: The metadata field the key is written to and searched by. Changing it
#: orphans every payment already tagged.
METADATA_FIELD = "justonce_key"

_HASHED_PREFIX = "justonce-sha256-"


class DuplicateChargeError(Exception):
    """More than one Stripe payment carries one justonce key.

    The duplicate has already happened, probably through a retry after Stripe's
    24-hour key window. Completing the record would bury it, so reconciliation
    marks the step as an error and leaves the record alone for a human.
    """


class _SearchService(Protocol):
    def search(self, params: Any, options: Any = ...) -> Any: ...


def _stripe_identity(key: str) -> str:
    # Sent as-is when it fits, so the key in Stripe's dashboard is the one in
    # the ledger. Hashed when it does not, because truncating would make two
    # keys sharing a 255-character prefix one key at Stripe, and the second
    # charge would come back as the first.
    if len(key) <= IDEMPOTENCY_KEY_LIMIT:
        return key
    return _HASHED_PREFIX + hashlib.sha256(key.encode("utf-8")).hexdigest()


def _resolve(key: str | None) -> str:
    if key is not None:
        return key
    active = current_key()
    if active is None:
        raise RuntimeError(
            "there is no justonce key to forward: this is not running inside an "
            "effect. Call it from the function @idempotent or engine.run is "
            "running, or pass the key. A key made up here would be new on every "
            "retry, which is the duplicate this adapter exists to stop."
        )
    return active


def idempotency_key(key: str | None = None) -> str:
    """The ``Idempotency-Key`` to send Stripe for this effect.

    With no argument, the key of the effect running now (see
    `justonce.current_key`), namespace included, so two tenants on one Stripe
    account never share one. A key longer than Stripe's 255-character limit is
    replaced by a SHA-256 digest of it — the same digest on every retry.

    Raises:
        RuntimeError: no `key` given and no effect running.
    """
    return _stripe_identity(_resolve(key))


def metadata(key: str | None = None) -> dict[str, str]:
    """``{"justonce_key": ...}``, to merge into the object's metadata.

    The same value as `idempotency_key`, kept by Stripe for as long as it keeps
    the payment, which is what lets `StripeReconciler` find it after the 24-hour
    key window has closed.

    Raises:
        RuntimeError: no `key` given and no effect running.
    """
    return {METADATA_FIELD: idempotency_key(key)}


def _quote(value: str) -> str:
    # Stripe's search language escapes a quote inside a quoted string with a
    # backslash, so the backslash itself has to be escaped first.
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _plain(obj: Any) -> Any:
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict(recursive=True, for_json=True)
    return dict(obj)


class StripeReconciler:
    """Answer reconciliation for PaymentIntents, from Stripe.

    Searches for the payment tagged with the record's key by `metadata`.

    - one found, in an applied status: ``APPLIED``, with its response;
    - one found in any other status (``processing``, ``requires_action``, ...):
      ``UNRESOLVED``, since it has not settled;
    - none found: ``UNRESOLVED``. Search is eventually consistent; absence
      proves nothing;
    - more than one: raises `DuplicateChargeError`, which reconciliation turns
      into an ``ERROR`` step with the ids in the message.

    Args:
        payment_intents: the service to search, e.g.
            ``client.v1.payment_intents``.
        namespace: the engine's namespace. `Idempotent.unresolved` hands out
            keys with it stripped, and Stripe was sent them with it, so a
            namespaced engine must pass ``namespace=engine.namespace`` or
            nothing will be found. (Nothing found is ``UNRESOLVED``, so the
            mistake leaves records alone rather than resolving them wrongly.)
        applied_statuses: the statuses that mean the effect happened. By
            default ``succeeded`` and ``requires_capture``: an authorisation is
            a hold on the customer's money, and running the effect again would
            place a second one.
        response: what a replay of the completed key should return. Defaults
            to the whole PaymentIntent as plain JSON; pass a function to match
            what the effect itself returns.
    """

    def __init__(
        self,
        payment_intents: _SearchService,
        *,
        namespace: str | None = None,
        applied_statuses: Collection[str] = ("succeeded", "requires_capture"),
        response: Callable[[Any], Any] | None = None,
    ) -> None:
        self.payment_intents = payment_intents
        self.namespace = namespace
        self.applied_statuses = frozenset(applied_statuses)
        self.response = response if response is not None else _plain

    def query_for(self, record: Record) -> str:
        """The search query this reconciler sends for `record`."""
        identity = _stripe_identity(scoped(self.namespace, record.key))
        return f"metadata['{METADATA_FIELD}']:{_quote(identity)}"

    def outcome_for(self, record: Record) -> tuple[Outcome, Any]:
        # limit=2: one is the answer, two is the duplicate, and nothing past
        # the second changes what is done about it.
        found = list(
            self.payment_intents.search(params={"query": self.query_for(record), "limit": 2}).data
        )
        if not found:
            return Outcome.UNRESOLVED, None
        if len(found) > 1:
            ids = ", ".join(sorted(str(intent.id) for intent in found))
            raise DuplicateChargeError(
                f"{record.key} has more than one PaymentIntent at Stripe ({ids}); "
                "the duplicate has already happened. Left for a human."
            )
        (intent,) = found
        if intent.status not in self.applied_statuses:
            return Outcome.UNRESOLVED, None
        return Outcome.APPLIED, self.response(intent)
