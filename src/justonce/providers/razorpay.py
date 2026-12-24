"""Razorpay adapter (#19): the right header per operation, or an error.

    from justonce.providers.razorpay import RazorpayPayoutReconciler, headers, reference

    @justonce.idempotent(key=lambda order: operation_key("payout", order.id))
    def pay_out(order):
        payout = client.post(
            "/v1/payouts",
            {"account_number": ACCOUNT, "fund_account_id": order.fund_account,
             "amount": order.total, "currency": "INR", "mode": "IMPS",
             "purpose": "payout", "reference_id": reference()},
            headers=headers("payout"),
        )
        return {"id": payout["id"], "status": payout["status"]}

    # later, for the ones whose outcome was never seen
    provider = RazorpayPayoutReconciler(client, account_number=ACCOUNT,
                                        namespace=engine.namespace)
    engine.apply_reconciliation(engine.plan_reconciliation(provider))

**Razorpay has no one idempotency header.** Three operations have their own,
and the rest have none:

- ``payout``: ``X-Payout-Idempotency``, on Create Payout and the Composite
  APIs, where it is mandatory;
- ``refund``: ``X-Refund-Idempotency``, normal and instant;
- ``transfer``: ``X-Transfer-Idempotency``, Direct Transfers only, not
  transfers made from a payment or an order.

A header sent to the wrong endpoint protects nothing and nothing says so. So
`headers` takes the operation and raises `UnsupportedOperationError` for any
other: creating an order, capturing a payment, a payment link. There the local
claim is the only protection.

**The key is always sent as a digest.** The three headers share one safe
alphabet, letters, digits, ``-`` and ``_``, and payouts and transfers stop at
36 characters. Every key from `operation_key` contains a ``:``, so none could be
sent as it is. `reference` returns the same value for a payout's
``reference_id`` or a refund's ``receipt``, which is what reconciliation
matches on. Razorpay also refuses a second refund with the same ``receipt`` on
one payment.

**Razorpay's documentation does not say how long it remembers a key.** Do not
assume it is as long as justonce keeps a record (30 days by default): resolve
``UNKNOWN`` records promptly. A retry must send the same body as the first
attempt, or Razorpay refuses it.

Two reconcilers, one set of rules. `RazorpayPayoutReconciler` asks the payouts
API, which filters by ``reference_id``. `RazorpayWebhookReconciler` reads the
webhooks your endpoint stored, for payouts or refunds.

- ``processed``: ``APPLIED``;
- ``failed``, ``reversed``, ``rejected`` or ``cancelled``: ``NOT_APPLIED``. No
  payout in one of these ever becomes ``processed``, though a ``processed`` one
  can become ``reversed``. A ``processed`` refund is final;
- any other status, or nothing found: ``UNRESOLVED``;
- two that are paid or still might be: `DuplicatePaymentError`, which
  reconciliation records as an ``ERROR`` step.

After ``NOT_APPLIED`` the key can run again, but the retry sends Razorpay the
same idempotency key and may be handed the same failed payout. Check the status
you get back; a deliberate second try at a failed payout is a new intent and
needs a new key.

The module imports nothing from ``razorpay``. The tests drive Razorpay's Python
SDK against a fake that follows its documentation, not the live service.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Callable, Protocol

from ..context import current_key
from ..namespacing import scoped
from ..reconcile import Outcome
from ..stores.base import Record

__all__ = [
    "DuplicatePaymentError",
    "RazorpayPayoutReconciler",
    "RazorpayWebhookReconciler",
    "UnsupportedOperationError",
    "headers",
    "reference",
    "verify_webhook",
]

_HEADER_FOR = {
    "payout": "X-Payout-Idempotency",
    "refund": "X-Refund-Idempotency",
    "transfer": "X-Transfer-Idempotency",
}

#: Where each reconcilable operation carries `reference` back to us. A direct
#: transfer has no such field.
_REFERENCE_FIELD = {"payout": "reference_id", "refund": "receipt"}

#: The shortest limit of the three, payouts and transfers.
_KEY_LENGTH = 36
_PREFIX = "jo-"

_PAID = "processed"
#: Ended without paying. Razorpay's payout life cycle has no way from any of
#: these back to ``processed``.
_NOT_PAID = frozenset({"failed", "reversed", "rejected", "cancelled"})

#: The most the payouts API returns at once.
_PAGE = 100


class UnsupportedOperationError(ValueError):
    """Razorpay offers no way to do this for that operation."""


class DuplicatePaymentError(Exception):
    """More than one live Razorpay payout or refund carries one justonce key.

    The duplicate has already happened. Completing the record would bury it, so
    reconciliation marks the step as an error and leaves it for a human.
    """


class _Client(Protocol):
    def get(self, path: str, params: Any, **options: Any) -> Any: ...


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


def reference(key: str | None = None) -> str:
    """What Razorpay is sent for this effect's key: a 36-character digest.

    With no argument, the key of the effect running now (see
    `justonce.current_key`), namespace included. Send it as a payout's
    ``reference_id`` or a refund's ``receipt`` so the outcome can be found.
    ``reference(key)`` also turns a key from the ledger into what to search for
    in Razorpay's dashboard.

    Raises:
        RuntimeError: no `key` given and no effect running.
    """
    digest = hashlib.sha256(_resolve(key).encode("utf-8")).hexdigest()
    return _PREFIX + digest[: _KEY_LENGTH - len(_PREFIX)]


def headers(operation: str, key: str | None = None) -> dict[str, str]:
    """The idempotency header for `operation`, to pass as ``headers=``.

    Args:
        operation: ``"payout"``, ``"refund"`` or ``"transfer"`` (a direct
            transfer).
        key: defaults to the key of the effect running now.

    Raises:
        UnsupportedOperationError: Razorpay documents no idempotency header for
            `operation`, so nothing sent with it would be deduplicated.
        RuntimeError: no `key` given and no effect running.
    """
    header = _HEADER_FOR.get(operation)
    if header is None:
        raise UnsupportedOperationError(
            f"Razorpay has no idempotency header for {operation!r}, only for "
            f"{', '.join(_HEADER_FOR)}. A header sent anyway would be ignored, "
            "and a retry would do it twice."
        )
    return {header: reference(key)}


def _secrets(secret: str | Sequence[str]) -> list[bytes]:
    found = [secret] if isinstance(secret, str) else list(secret)
    if not found or not all(found):
        raise ValueError("an empty webhook secret would let anyone sign a webhook")
    return [s.encode("utf-8") for s in found]


def verify_webhook(body: str | bytes, signature: str, secret: str | Sequence[str]) -> bool:
    """Whether `signature` is Razorpay's for this webhook body.

    Args:
        body: the request body exactly as received. Parsing and re-serialising
            it changes the bytes that were signed.
        signature: the ``X-Razorpay-Signature`` header.
        secret: the webhook secret, or several while one is being rotated:
            Razorpay signs retries of an older event with the older secret.

    Raises:
        ValueError: a secret is empty, or none was given.
    """
    raw = body.encode("utf-8") if isinstance(body, str) else body
    # Compared as bytes: compare_digest raises on a non-ASCII str, and the
    # header is whatever the sender put in it.
    given = signature.encode("utf-8", "surrogateescape")
    return any(
        hmac.compare_digest(hmac.new(s, raw, hashlib.sha256).hexdigest().encode(), given)
        for s in _secrets(secret)
    )


def _decide(
    record: Record,
    found: Iterable[Mapping[str, Any]],
    response: Callable[[Any], Any],
    *,
    paid_is_final: bool = False,
) -> tuple[Outcome, Any]:
    """The outcome, from every sighting of every entity carrying the key.

    A processed payout can still be reversed, so for a payout an unpaid ending
    wins. A processed refund is final, so there ``processed`` wins.
    """
    sightings: dict[str, list[Mapping[str, Any]]] = {}
    for entity in found:
        sightings.setdefault(str(entity.get("id")), []).append(entity)
    if not sightings:
        return Outcome.UNRESOLVED, None

    # By set membership, not by which came last: webhooks arrive in any order.
    live = {}
    for id_, seen in sightings.items():
        statuses = {e.get("status") for e in seen}
        if statuses.isdisjoint(_NOT_PAID) or (paid_is_final and _PAID in statuses):
            live[id_] = seen
    if not live:
        return Outcome.NOT_APPLIED, None
    if len(live) > 1:
        raise DuplicatePaymentError(
            f"{record.key} has more than one live entry at Razorpay "
            f"({', '.join(sorted(live))}). Left for a human."
        )
    (seen,) = live.values()
    for entity in seen:
        if entity.get("status") == _PAID:
            return Outcome.APPLIED, response(entity)
    return Outcome.UNRESOLVED, None


class RazorpayPayoutReconciler:
    """Answer reconciliation for payouts from ``GET /v1/payouts``.

    The payouts must have been made with ``reference_id=reference()``.

    Args:
        client: a ``razorpay.Client``, or anything with its
            ``get(path, params)``.
        account_number: the account the payouts were made from. Razorpay
            requires it, and only looks there.
        namespace: the engine's namespace. `Idempotent.unresolved` hands out
            keys with it stripped, so a namespaced engine must pass
            ``namespace=engine.namespace`` or nothing will match and every
            record stays unresolved.
        response: what a replay of the completed key should return. Defaults to
            the payout as Razorpay returned it.
    """

    def __init__(
        self,
        client: _Client,
        *,
        account_number: str,
        namespace: str | None = None,
        response: Callable[[Any], Any] | None = None,
    ) -> None:
        self.client = client
        self.account_number = account_number
        self.namespace = namespace
        self.response = response if response is not None else dict

    def outcome_for(self, record: Record) -> tuple[Outcome, Any]:
        wanted = reference(scoped(self.namespace, record.key))
        items = self.client.get(
            "/v1/payouts",
            {"account_number": self.account_number, "reference_id": wanted, "count": _PAGE},
        )["items"]
        # Checked again here. A filter the API did not apply would return other
        # people's payouts, and the first one's status is not this key's.
        found = [item for item in items if item.get("reference_id") == wanted]
        outcome, response = _decide(record, found, self.response)
        if outcome is Outcome.NOT_APPLIED and len(items) >= _PAGE:
            # A live payout could be on the next page.
            return Outcome.UNRESOLVED, None
        return outcome, response


class RazorpayWebhookReconciler:
    """Answer reconciliation from Razorpay webhooks your endpoint has stored.

    Args:
        deliveries: ``(body, signature)`` pairs: the raw request body and its
            ``X-Razorpay-Signature`` header.
        secret: the webhook secret, or several. See `verify_webhook`.
        operation: ``"payout"``, matched by ``reference_id``, or ``"refund"``,
            matched by ``receipt``.
        namespace: the engine's namespace, as for `RazorpayPayoutReconciler`.
        response: what a replay of the completed key should return. Defaults to
            the payout or refund entity in the webhook.

    Attributes:
        rejected: the deliveries whose signature did not verify. They are
            ignored: a forged ``payout.failed`` would release the key.

    Raises:
        ValueError: a secret is empty, or none was given.
        UnsupportedOperationError: Razorpay carries no reference back for
            `operation`.
    """

    def __init__(
        self,
        deliveries: Iterable[tuple[str | bytes, str]],
        *,
        secret: str | Sequence[str],
        operation: str,
        namespace: str | None = None,
        response: Callable[[Any], Any] | None = None,
    ) -> None:
        _secrets(secret)
        field = _REFERENCE_FIELD.get(operation)
        if field is None:
            raise UnsupportedOperationError(
                f"cannot reconcile {operation!r} from webhooks, only "
                f"{', '.join(_REFERENCE_FIELD)}: nothing in the webhook carries the key"
            )
        self.operation = operation
        self.namespace = namespace
        self.response = response if response is not None else dict
        self.rejected: list[tuple[str | bytes, str]] = []
        self._by_reference: dict[str, list[Mapping[str, Any]]] = {}
        for body, signature in deliveries:
            if not verify_webhook(body, signature, secret):
                self.rejected.append((body, signature))
                continue
            wrapper = json.loads(body).get("payload", {}).get(operation)
            if wrapper is None:
                continue
            entity = wrapper["entity"]
            carried = entity.get(field)
            if carried:
                self._by_reference.setdefault(carried, []).append(entity)

    def outcome_for(self, record: Record) -> tuple[Outcome, Any]:
        wanted = reference(scoped(self.namespace, record.key))
        return _decide(
            record,
            self._by_reference.get(wanted, []),
            self.response,
            paid_is_final=self.operation == "refund",
        )
