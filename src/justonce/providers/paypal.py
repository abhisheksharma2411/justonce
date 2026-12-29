"""PayPal adapter (#20): forward our key, and settle an order by reading it.

    from justonce.providers.paypal import PayPalOrderReconciler, request_id

    @justonce.idempotent(key=lambda paypal_order_id: operation_key("capture", paypal_order_id))
    def capture(paypal_order_id):
        result = client.orders.capture_order(
            {"id": paypal_order_id, "paypal_request_id": request_id("capture")}
        )
        return {"id": result.body.id, "status": result.body.status}

    # later, for a capture whose outcome was never recorded
    provider = PayPalOrderReconciler(
        lambda order_id: json.loads(client.orders.get_order({"id": order_id}).text),
        order_id=lambda record: record.key.rsplit(":", 1)[-1],
    )
    engine.apply_reconciliation(engine.plan_reconciliation(provider))

**Why forward the key.** The ledger stops a duplicate before it is sent. It
cannot stop one that was already sent: the request reaches PayPal, our side
times out, the claim is released, and the retry sends it again. PayPal answers a
POST whose ``PayPal-Request-Id`` it has seen with the status of the first one.

**PayPal can forget that id long before justonce forgets the key**, which it keeps for
30 days by default. PayPal's reference gives a time only for Payouts, 30 days. For
Orders its Python SDK and its published API specification of April 2026 say **6
hours**, or up to 72 if you ask PayPal for it, and for Payments the SDK says 45 days.
The current reference no longer names a time for these two. So don't count on the id
for a retry on the next day. What still stops a duplicate then depends on the call:

* **Capturing or authorising an order**: an order is captured once. PayPal refuses
  a second capture with ``ORDER_ALREADY_CAPTURED``, whatever the id. This is also
  why reading the order is a safe way to settle the record. A retry that gets this
  answer has not failed: the first capture went through. Read the order and return
  what it says, or the effect will be tried and refused for ever.
* **Creating and paying an order in one call**, with a card or a saved payment
  method: a retry makes a second order and a second payment. Set ``invoice_id`` on
  the purchase unit to your own invoice number. PayPal refuses a second payment
  with the same one, for as long as the account keeps its default setting.
* **Payouts**: PayPal refuses a ``sender_batch_id`` used in the last 30 days.
* **Refunds, and captures of an authorization**: an amount can be refunded or
  captured in parts, so a repeat can go through. Look before you retry.

Sources, read on 2026-12-28. PayPal's reference: https://developer.paypal.com/ with
``api/orders/v2/schema.json`` (version 2.36), ``api/payments.payouts-batch/v1/schema.json``,
``api/rest/reference/orders/v2/errors/`` and ``reference/guidelines/idempotency/``. The 6
hours: ``openapi/checkout_orders_v2.json`` (version 2.32) in
https://github.com/paypal/paypal-rest-api-specifications. The 6 hours and the 45 days:
``doc/controllers`` in https://github.com/paypal/PayPal-Python-Server-SDK, tag 2.4.0.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator, Mapping
from typing import Any, Callable

from ..context import current_key
from ..reconcile import Outcome
from ..stores.base import Record

__all__ = ["CUSTOM_ID_LIMIT", "PayPalOrderReconciler", "custom_id", "request_id"]

#: What a refund request takes. A purchase unit takes 255.
CUSTOM_ID_LIMIT = 127

#: Without payments, these mean nothing was captured or authorised.
_OPEN = frozenset({"CREATED", "APPROVED", "PAYER_ACTION_REQUIRED", "VOIDED"})

#: Per operation: where its payments are in a purchase unit, the statuses that
#: mean it happened, and those that mean it did not. A refunded capture and a
#: voided authorization did happen. ``PENDING``, and whatever PayPal adds next, is
#: in neither, so it settles nothing.
_PAYMENTS = {
    "CAPTURE": (
        "captures",
        frozenset({"COMPLETED", "PARTIALLY_REFUNDED", "REFUNDED"}),
        frozenset({"DECLINED", "FAILED"}),
    ),
    "AUTHORIZE": (
        "authorizations",
        frozenset({"CREATED", "CAPTURED", "PARTIALLY_CAPTURED", "VOIDED"}),
        frozenset({"DENIED"}),
    ),
}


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


def request_id(call: str, key: str | None = None) -> str:
    """The ``PayPal-Request-Id`` to send with one kind of call in this effect.

    `call` names the PayPal call, for example ``"create"`` or ``"capture"``. An
    effect that makes both needs two ids: PayPal wants one for each type of call,
    and with the same one the capture could be answered with the order's creation.
    Any name will do, as long as a retry uses the same.

    With no `key`, the key of the effect running now (see `justonce.current_key`),
    namespace included, so two tenants on one PayPal account never share an id.
    The value is a UUID made from both, the same on every retry. PayPal recommends
    a UUID because some of its APIs take no more than 38 characters.

    Raises:
        ValueError: `call` is empty.
        RuntimeError: no `key` given and no effect running.
    """
    if not call:
        raise ValueError("call must name the PayPal call, for example 'capture'")
    digest = hashlib.sha256(f"{call}\0{_resolve(key)}".encode()).digest()
    return str(uuid.UUID(bytes=digest[:16], version=5))


def custom_id(key: str | None = None) -> str:
    """The purchase unit's ``custom_id``, to find the payment by its justonce key.

    PayPal shows it in transaction and settlement reports, and not to the payer. It
    is only a label: PayPal does not refuse a second payment that carries the same
    one. That is what ``invoice_id`` does.

    The key itself when it fits, otherwise a digest of it.

    Raises:
        RuntimeError: no `key` given and no effect running.
    """
    resolved = _resolve(key)
    if len(resolved) <= CUSTOM_ID_LIMIT:
        return resolved
    return "justonce-" + hashlib.sha256(resolved.encode("utf-8")).hexdigest()


def _payments(order: Mapping[str, Any], name: str) -> Iterator[list[Mapping[str, Any]]]:
    """Each purchase unit's captures or authorizations."""
    for unit in order.get("purchase_units") or ():
        yield list((unit.get("payments") or {}).get(name) or ())


def _summary(order: Mapping[str, Any]) -> dict[str, Any]:
    # Not the order itself: it holds the payer's name, email and address, and the
    # ledger replays this to callers for as long as it keeps the record.
    summary: dict[str, Any] = {"id": order.get("id"), "status": order.get("status")}
    for name, *_ in _PAYMENTS.values():
        found = [
            {field: payment.get(field) for field in ("id", "status", "amount")}
            for unit in _payments(order, name)
            for payment in unit
        ]
        if found:
            summary[name] = found
    return summary


class PayPalOrderReconciler:
    """Settle the capture, or the authorisation, of a PayPal order by reading it.

    For effects that capture or authorise **an order that already exists**. The
    order says what happened for as long as PayPal keeps it, also when PayPal has
    forgotten the request id.

    Args:
        get_order: returns the order as a dict, for a PayPal order id. The JSON of
            ``GET /v2/checkout/orders/{id}``.
        order_id: the PayPal order id a record is about, or `None` if you can't
            tell, which leaves the record alone. Often it is part of the key. **A
            retry must capture this same order.** If your effect creates a new
            order when it runs again, releasing the key can take the money twice.
        response: what a replay of the completed key should return. Give what
            your effect returns. Defaults to the order's id and status and its
            payments' ids, statuses and amounts, without anything about the payer.

    What the order says, and what becomes of the record:

    * Every purchase unit was captured: completed. A later refund does not change
      that the capture happened.
    * Nothing was captured, or every capture was declined: released. The retry is
      safe even if the first request is still on its way, because PayPal captures
      an order once.
    * Anything else stays `UNKNOWN`: a capture that is still pending, one unit
      captured and another declined, a status this module does not know, an answer
      with a part missing. So does every ``SAVED`` order, which can be captured in
      parts, because it does not say which part was this effect's.

    An order PayPal no longer returns makes `get_order` raise. The record stays
    `UNKNOWN` with the error on its step.
    """

    def __init__(
        self,
        get_order: Callable[[str], Mapping[str, Any]],
        *,
        order_id: Callable[[Record], str | None],
        response: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        self.get_order = get_order
        self.order_id = order_id
        self.response = response if response is not None else _summary

    def outcome_for(self, record: Record) -> tuple[Outcome, Any]:
        wanted = self.order_id(record)
        if not wanted:
            return Outcome.UNRESOLVED, None
        order = self.get_order(wanted)
        if order.get("id") != wanted:
            raise ValueError(f"asked PayPal for order {wanted} and got {order.get('id')!r}")
        if order.get("intent") not in _PAYMENTS or order.get("status") == "SAVED":
            return Outcome.UNRESOLVED, None
        name, happened, refused = _PAYMENTS[order["intent"]]
        units = list(_payments(order, name))
        statuses = {payment.get("status") for unit in units for payment in unit}

        if not statuses:
            # A completed order without payments is an answer with a part missing.
            released = bool(units) and order.get("status") in _OPEN
            return (Outcome.NOT_APPLIED if released else Outcome.UNRESOLVED), None
        if statuses <= refused:
            return Outcome.NOT_APPLIED, None
        if all(any(p.get("status") in happened for p in unit) for unit in units):
            return Outcome.APPLIED, self.response(order)
        return Outcome.UNRESOLVED, None
