"""Adyen adapter (#18): forward our key, and resolve from Adyen's signed webhooks.

    from justonce.providers.adyen import AdyenWebhookReconciler, idempotency_key, reference

    @justonce.idempotent(key=lambda order: operation_key("charge", order.id))
    def charge(order):
        result = adyen.checkout.payments_api.payments(
            {"amount": {"value": order.total, "currency": "EUR"},
             "reference": reference(), "merchantAccount": MERCHANT, ...},
            idempotency_key=idempotency_key(),
        )
        return {"pspReference": result.message["pspReference"],
                "resultCode": result.message["resultCode"]}

    # later, with the webhook bodies your endpoint stored
    provider = AdyenWebhookReconciler(stored_bodies, hmac_key=HMAC_KEY,
                                      namespace=engine.namespace)
    engine.apply_reconciliation(engine.plan_reconciliation(provider))

**Why forward the key.** The ledger stops a duplicate before it is sent. It
cannot stop one that was already sent: the payment reaches Adyen, our side
times out, the claim is released, and the retry pays again. Adyen honours an
``Idempotency-Key`` header on POST requests and returns the first response for
a key it has seen, so forwarding the justonce key makes the retry the same
request to Adyen as well as to us.

**Adyen keeps idempotency keys for 7 to 14 days; justonce keeps records for
30 days by default.** After Adyen's window a key the ledger still holds as
``UNKNOWN`` is one Adyen has forgotten, and releasing it lets a retry pay again
with nothing at Adyen to stop it. Resolve ``UNKNOWN`` records within the week.
Adyen limits the key to 64 characters; a longer justonce key is sent as a
SHA-256 digest of itself, the same on every retry, never truncated.

**Adyen has no API to look a payment up by its reference**, so there is nothing
to ask the way `StripeReconciler` asks Stripe. What Adyen does send is a
webhook for every authorisation, carrying the ``merchantReference`` the payment
was made with and whether it succeeded. That is why `reference` gives the same
value as `idempotency_key`: sent as the payment's ``reference``, it comes back
in the webhook, inside the fields Adyen signs.

`AdyenWebhookReconciler` reads those webhooks:

- a verified ``AUTHORISATION`` with ``success`` true: ``APPLIED``;
- only refusals: ``NOT_APPLIED``. A refused authorisation moved no money, and
  the retry this releases is answered by Adyen with the same refusal while the
  key is in its window;
- nothing: ``UNRESOLVED``. A webhook that has not arrived proves nothing;
- two successful authorisations with different ``pspReference``: raises
  `DuplicatePaymentError`, which reconciliation records as an ``ERROR`` step.

**Every item is verified with the webhook HMAC key before it is read**, and an
item that does not verify is set aside in `rejected` and ignored. Acting on an
unverified webhook would let anyone who can reach the endpoint mark a payment
made, or worse, refused: that releases the key and the retry pays twice. Adyen's
own SDK, `Adyen.util.is_valid_hmac_notification`, checks only the first item of
a request body; this checks every one.

The module imports nothing from ``Adyen``. The tests drive Adyen's Python SDK,
and sign their webhooks with its `generate_notification_sig`.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import Any, Callable

from ..context import current_key
from ..namespacing import scoped
from ..reconcile import Outcome
from ..stores.base import Record

__all__ = [
    "IDEMPOTENCY_KEY_LIMIT",
    "AdyenWebhookReconciler",
    "DuplicatePaymentError",
    "idempotency_key",
    "reference",
    "verify_notification",
]

#: Adyen accepts an idempotency key of at most this many characters. The
#: payment ``reference`` holds 80, so the same value fits both.
IDEMPOTENCY_KEY_LIMIT = 64

_HASHED_PREFIX = "justonce-"

#: The fields Adyen signs, in the order it signs them, joined with ``:``.
_SIGNED_FIELDS = (
    "pspReference",
    "originalReference",
    "merchantAccountCode",
    "merchantReference",
    "value",
    "currency",
    "eventCode",
    "success",
)


class DuplicatePaymentError(Exception):
    """More than one authorised Adyen payment carries one justonce key.

    The duplicate has already happened, probably through a retry after Adyen's
    key window. Completing the record would bury it, so reconciliation marks the
    step as an error and leaves the record alone for a human.
    """


def _adyen_identity(key: str) -> str:
    # Sent as-is when it fits, so the reference in Adyen's Customer Area is the
    # key in the ledger. Hashed when it does not: truncating would make two
    # keys sharing 64 characters one key at Adyen, and the second payment would
    # come back as the first.
    if len(key) <= IDEMPOTENCY_KEY_LIMIT:
        return key
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return _HASHED_PREFIX + digest[: IDEMPOTENCY_KEY_LIMIT - len(_HASHED_PREFIX)]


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
    """The ``Idempotency-Key`` to send Adyen for this effect.

    With no argument, the key of the effect running now (see
    `justonce.current_key`), namespace included, so two tenants on one Adyen
    company account never share one. A key longer than 64 characters is
    replaced by a digest of it, the same on every retry.

    Raises:
        RuntimeError: no `key` given and no effect running.
    """
    return _adyen_identity(_resolve(key))


def reference(key: str | None = None) -> str:
    """The payment ``reference`` to send, so the webhook can be matched back.

    The same value as `idempotency_key`. Adyen returns it as
    ``merchantReference`` in the webhook, among the fields it signs, which is
    what `AdyenWebhookReconciler` matches on.

    Raises:
        RuntimeError: no `key` given and no effect running.
    """
    return idempotency_key(key)


def _signature(item: Mapping[str, Any], key: bytes) -> str:
    amount = item.get("amount") or {}
    values = dict(item, value=amount.get("value", ""), currency=amount.get("currency", ""))
    signing = ":".join(str(values.get(name, "")) for name in _SIGNED_FIELDS)
    digest = hmac.new(key, signing.encode("utf-8"), hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def _decode_key(hmac_key: str) -> bytes:
    try:
        key = binascii.a2b_hex(hmac_key)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("the Adyen HMAC key must be the hex string Adyen issues") from exc
    if not key:
        raise ValueError("an empty HMAC key would let anyone sign a webhook")
    return key


def verify_notification(item: Mapping[str, Any], hmac_key: str) -> bool:
    """Whether one ``NotificationRequestItem`` carries a valid Adyen signature.

    `hmac_key` is the hex key from the webhook's settings in the Customer Area.
    An item with no signature does not verify.

    Raises:
        ValueError: `hmac_key` is empty or not hex.
    """
    key = _decode_key(hmac_key)
    additional = item.get("additionalData")
    expected = additional.get("hmacSignature") if isinstance(additional, Mapping) else None
    if not isinstance(expected, str) or not expected:
        return False
    return hmac.compare_digest(_signature(item, key), expected)


def _items(notifications: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    """Each ``NotificationRequestItem``, from bodies, wrapped items or bare items."""
    for entry in notifications:
        if "notificationItems" in entry:
            yield from _items(entry["notificationItems"])
        elif "NotificationRequestItem" in entry:
            yield entry["NotificationRequestItem"]
        else:
            yield entry


def _without_additional_data(item: Mapping[str, Any]) -> dict[str, Any]:
    # additionalData holds the signature and can hold card details, neither of
    # which belongs in a ledger that replays it to callers.
    return {k: v for k, v in item.items() if k != "additionalData"}


class AdyenWebhookReconciler:
    """Answer reconciliation from Adyen webhooks your endpoint has stored.

    Args:
        notifications: webhook request bodies as Adyen posts them, or their
            ``NotificationRequestItem`` entries, wrapped or bare.
        hmac_key: the webhook's HMAC key, hex, from the Customer Area.
        namespace: the engine's namespace. `Idempotent.unresolved` hands out
            keys with it stripped, and Adyen was sent them with it, so a
            namespaced engine must pass ``namespace=engine.namespace`` or
            nothing will match. (Nothing matched is ``UNRESOLVED``, so the
            mistake leaves records alone rather than resolving them wrongly.)
        event_codes: the events that say whether the effect happened. By
            default ``AUTHORISATION``. Pass ``("REFUND",)`` for an effect that
            is a refund, and so on.
        response: what a replay of the completed key should return. Defaults to
            the notification item without its ``additionalData``.

    Attributes:
        rejected: the items that did not verify and were ignored.

    Raises:
        ValueError: `hmac_key` is empty or not hex.
    """

    def __init__(
        self,
        notifications: Iterable[Mapping[str, Any]],
        *,
        hmac_key: str,
        namespace: str | None = None,
        event_codes: Collection[str] = ("AUTHORISATION",),
        response: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        _decode_key(hmac_key)
        self.namespace = namespace
        self.event_codes = frozenset(event_codes)
        self.response = response if response is not None else _without_additional_data
        self.rejected: list[Mapping[str, Any]] = []
        self._by_reference: dict[str, list[Mapping[str, Any]]] = {}
        for item in _items(notifications):
            if not verify_notification(item, hmac_key):
                self.rejected.append(item)
                continue
            if item.get("eventCode") not in self.event_codes:
                continue
            self._by_reference.setdefault(str(item.get("merchantReference")), []).append(item)

    def reference_for(self, record: Record) -> str:
        """The ``merchantReference`` this reconciler looks for, for `record`."""
        return _adyen_identity(scoped(self.namespace, record.key))

    def outcome_for(self, record: Record) -> tuple[Outcome, Any]:
        found = self._by_reference.get(self.reference_for(record), [])
        if not found:
            return Outcome.UNRESOLVED, None
        authorised: dict[str, Mapping[str, Any]] = {}
        for item in found:
            if item.get("success") == "true":
                # Keyed by pspReference: Adyen redelivers a webhook until it is
                # acknowledged, and one payment delivered twice is one payment.
                authorised.setdefault(str(item.get("pspReference")), item)
        if len(authorised) > 1:
            raise DuplicatePaymentError(
                f"{record.key} has more than one authorised payment at Adyen "
                f"({', '.join(sorted(authorised))}); the duplicate has already "
                "happened. Left for a human."
            )
        if authorised:
            (item,) = authorised.values()
            return Outcome.APPLIED, self.response(item)
        return Outcome.NOT_APPLIED, None
