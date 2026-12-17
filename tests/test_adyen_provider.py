"""Adyen adapter (#18) — forward the key, and resolve from signed webhooks.

Driven through the real `Adyen` SDK with an HTTP client that records what would
go on the wire and answers the way Adyen does for a repeated
``Idempotency-Key``: it returns the first payment instead of making another. So
"how many payments exist" below is the number Adyen would have made.

Webhooks are signed with the SDK's own `generate_notification_sig`, so the
verification here is checked against Adyen's implementation, not against
itself.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

Adyen = pytest.importorskip("Adyen", reason="pip install Adyen")
from Adyen.util import generate_notification_sig, is_valid_hmac_notification  # noqa: E402

import justonce  # noqa: E402
from justonce import Idempotent  # noqa: E402
from justonce.keys import operation_key  # noqa: E402
from justonce.providers.adyen import (  # noqa: E402
    IDEMPOTENCY_KEY_LIMIT,
    AdyenWebhookReconciler,
    DuplicatePaymentError,
    idempotency_key,
    reference,
    verify_notification,
)
from justonce.reconcile import Action, Outcome  # noqa: E402
from justonce.stores import MemoryStore  # noqa: E402
from justonce.stores.base import Record, State  # noqa: E402

HMAC_KEY = "44782DEF547AAA06C910C43932B1EB0C71FC68D9D0C057550C48EC2ACF6BA056"
OTHER_KEY = "0" * 63 + "1"


class FakeAdyen:
    """Records requests and answers like Adyen, idempotency included."""

    user_agent = "fake"

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.payments: list[dict[str, Any]] = []
        self._by_key: dict[str, dict[str, Any]] = {}

    def request(
        self, method: str, url: str, json: Any = None, headers: Any = None, **_: Any
    ) -> tuple[str, str, int, dict[str, str]]:
        import json as json_module

        self.requests.append({"method": method, "url": url, "headers": dict(headers or {}),
                              "json": json})
        key = (headers or {}).get("Idempotency-Key")
        if key is None or key not in self._by_key:
            payment = {
                "pspReference": f"PSP{len(self.payments) + 1:013d}",
                "resultCode": "Authorised",
                "merchantReference": json["reference"],
            }
            self.payments.append(payment)
            if key is not None:
                self._by_key[key] = payment
            body = payment
        else:
            body = self._by_key[key]
        return json_module.dumps(body), json_module.dumps(json), 200, {}


@pytest.fixture
def fake() -> FakeAdyen:
    return FakeAdyen()


@pytest.fixture
def checkout(fake: FakeAdyen) -> Any:
    client = Adyen.Adyen(xapikey="test", platform="test")
    client.client.http_client = fake
    client.client.http_init = True
    return client.checkout.payments_api


@pytest.fixture
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


def _pay(checkout: Any, order: str, key: str | None) -> Any:
    request = {
        "amount": {"value": 1500, "currency": "EUR"},
        "reference": reference() if key else order,
        "merchantAccount": "TestMerchant",
        "paymentMethod": {"type": "scheme"},
    }
    return checkout.payments(request, idempotency_key=key).message


def notification(
    merchant_reference: str,
    *,
    success: bool = True,
    psp: str = "PSP0000000000001",
    event: str = "AUTHORISATION",
    hmac_key: str = HMAC_KEY,
) -> dict[str, Any]:
    """One NotificationRequestItem, signed the way Adyen signs it."""
    item: dict[str, Any] = {
        "amount": {"value": 1500, "currency": "EUR"},
        "eventCode": event,
        "eventDate": "2026-12-16T10:00:00+01:00",
        "merchantAccountCode": "TestMerchant",
        "merchantReference": merchant_reference,
        "pspReference": psp,
        "success": "true" if success else "false",
    }
    signature = generate_notification_sig(item, hmac_key).decode("ascii")
    item["additionalData"] = {"hmacSignature": signature, "cardSummary": "1111"}
    return item


def body(*items: dict[str, Any]) -> dict[str, Any]:
    """A webhook request body, as Adyen posts it."""
    return {
        "live": "false",
        "notificationItems": [{"NotificationRequestItem": item} for item in items],
    }


def unknown(key: str) -> Record:
    return Record(key=key, state=State.UNKNOWN, request_hash="h")


# -- forwarding the key -------------------------------------------------------


def test_without_the_adapter_a_retry_is_a_second_payment(
    fake: FakeAdyen, checkout: Any, engine: Idempotent
) -> None:
    """The failure this adapter exists for, reproduced through the SDK.

    The payment reaches Adyen, the response is lost, the effect fails, the
    claim is released, and the retry sends a new request Adyen has no reason
    to recognise.
    """
    key = operation_key("charge", "order-1")
    attempts = iter([True, False])

    def charge() -> Any:
        result = _pay(checkout, "order-1", None)
        if next(attempts):
            raise TimeoutError("response lost")
        return result

    with pytest.raises(TimeoutError):
        engine.run(key, charge)
    engine.run(key, charge)
    assert len(fake.payments) == 2


def test_with_the_adapter_the_retry_reuses_the_key_and_adyen_pays_once(
    fake: FakeAdyen, checkout: Any, engine: Idempotent
) -> None:
    key = operation_key("charge", "order-1")
    attempts = iter([True, False])

    def charge() -> Any:
        result = _pay(checkout, "order-1", idempotency_key())
        if next(attempts):
            raise TimeoutError("response lost")
        return result

    with pytest.raises(TimeoutError):
        engine.run(key, charge)
    engine.run(key, charge)

    assert len(fake.payments) == 1
    sent = {r["headers"]["Idempotency-Key"] for r in fake.requests}
    assert sent == {key}


def test_the_reference_carries_the_same_value(
    fake: FakeAdyen, checkout: Any, engine: Idempotent
) -> None:
    """The reference is what the webhook brings back, signed."""
    key = operation_key("charge", "order-1")
    engine.run(key, lambda: _pay(checkout, "order-1", idempotency_key()))
    assert fake.requests[0]["json"]["reference"] == key == reference(key)


def test_the_decorator_needs_no_key_plumbing(fake: FakeAdyen, checkout: Any) -> None:
    justonce.configure(MemoryStore())

    @justonce.idempotent(key=lambda order: operation_key("charge", order))
    def charge(order: str) -> Any:
        return _pay(checkout, order, idempotency_key())

    charge("o1")
    charge("o1")
    assert len(fake.payments) == 1
    assert fake.requests[0]["headers"]["Idempotency-Key"] == operation_key("charge", "o1")


def test_a_namespaced_engine_forwards_the_namespaced_key(
    fake: FakeAdyen, checkout: Any
) -> None:
    engine = Idempotent(MemoryStore(), namespace="tenant-a")
    engine.run("charge:v1:o1", lambda: _pay(checkout, "o1", idempotency_key()))
    assert fake.requests[0]["headers"]["Idempotency-Key"] == "tenant-a:charge:v1:o1"


def test_a_key_at_the_limit_is_sent_unchanged() -> None:
    key = "k" * IDEMPOTENCY_KEY_LIMIT
    assert idempotency_key(key) == key


def test_a_longer_key_is_hashed_to_fit_the_same_way_every_time() -> None:
    """Truncating would make two keys sharing 64 characters one key at Adyen."""
    stem = "charge:v1:" + "x" * 60
    first, second = idempotency_key(stem + "1"), idempotency_key(stem + "2")
    assert len(first) <= IDEMPOTENCY_KEY_LIMIT
    assert first == idempotency_key(stem + "1")
    assert first != second


def test_outside_an_effect_there_is_no_key_to_forward() -> None:
    with pytest.raises(RuntimeError, match="no justonce key"):
        idempotency_key()
    with pytest.raises(RuntimeError, match="no justonce key"):
        reference()


# -- verifying webhooks -------------------------------------------------------


def test_a_signed_notification_verifies_as_the_sdk_says() -> None:
    item = notification("charge:v1:o1")
    assert verify_notification(item, HMAC_KEY)
    assert is_valid_hmac_notification(copy.deepcopy(item), HMAC_KEY)


@pytest.mark.parametrize(
    "field, value",
    [
        ("success", "true"),
        ("merchantReference", "charge:v1:someone-else"),
        ("pspReference", "PSP9999999999999"),
        ("eventCode", "AUTHORISATION_ADJUSTMENT"),
    ],
)
def test_a_tampered_notification_does_not_verify(field: str, value: str) -> None:
    item = notification("charge:v1:o1", success=False)
    item[field] = value
    assert not verify_notification(item, HMAC_KEY)
    assert not is_valid_hmac_notification(copy.deepcopy(item), HMAC_KEY)


def test_a_notification_signed_with_another_key_does_not_verify() -> None:
    assert not verify_notification(notification("charge:v1:o1", hmac_key=OTHER_KEY), HMAC_KEY)


def test_an_unsigned_notification_does_not_verify() -> None:
    item = notification("charge:v1:o1")
    del item["additionalData"]
    assert not verify_notification(item, HMAC_KEY)
    item["additionalData"] = {"hmacSignature": ""}
    assert not verify_notification(item, HMAC_KEY)


def test_an_empty_hmac_key_is_refused() -> None:
    """An empty key signs nothing: anyone could compute the signature."""
    with pytest.raises(ValueError):
        AdyenWebhookReconciler([], hmac_key="")


# -- reconciling --------------------------------------------------------------


def test_an_unknown_payment_adyen_authorised_is_completed(engine: Idempotent) -> None:
    key = operation_key("charge", "o1")
    engine.store.claim(key, "h", 60)
    engine.store.mark_unknown(key)

    provider = AdyenWebhookReconciler([body(notification(key))], hmac_key=HMAC_KEY)
    plan = engine.plan_reconciliation(provider)
    assert [s.action for s in plan.steps] == [Action.COMPLETE]

    engine.apply_reconciliation(plan)
    record = engine.store.lookup(key)
    assert record is not None and record.state is State.SUCCEEDED
    assert record.response["pspReference"] == "PSP0000000000001"


def test_the_recorded_response_leaves_out_additional_data() -> None:
    """It holds the signature and card details, which do not belong in a ledger."""
    key = "charge:v1:o1"
    provider = AdyenWebhookReconciler([notification(key)], hmac_key=HMAC_KEY)
    outcome, response = provider.outcome_for(unknown(key))
    assert outcome is Outcome.APPLIED
    assert "additionalData" not in response
    assert json.dumps(response)


def test_a_refused_authorisation_is_not_applied() -> None:
    key = "charge:v1:o1"
    provider = AdyenWebhookReconciler([notification(key, success=False)], hmac_key=HMAC_KEY)
    assert provider.outcome_for(unknown(key)) == (Outcome.NOT_APPLIED, None)


def test_a_success_outranks_a_refusal_for_the_same_reference() -> None:
    key = "charge:v1:o1"
    provider = AdyenWebhookReconciler(
        [notification(key, success=False, psp="PSP1"), notification(key, psp="PSP2")],
        hmac_key=HMAC_KEY,
    )
    outcome, response = provider.outcome_for(unknown(key))
    assert outcome is Outcome.APPLIED and response["pspReference"] == "PSP2"


def test_no_notification_is_unresolved_never_not_applied() -> None:
    """A webhook not yet delivered proves nothing."""
    provider = AdyenWebhookReconciler([notification("charge:v1:other")], hmac_key=HMAC_KEY)
    assert provider.outcome_for(unknown("charge:v1:o1")) == (Outcome.UNRESOLVED, None)


def test_a_forged_notification_resolves_nothing(engine: Idempotent) -> None:
    """The guard. A forged refusal would release the key, and the retry pays twice."""
    key = operation_key("charge", "o1")
    engine.store.claim(key, "h", 60)
    engine.store.mark_unknown(key)
    forged = notification(key, success=False, hmac_key=OTHER_KEY)

    provider = AdyenWebhookReconciler([forged], hmac_key=HMAC_KEY)

    assert provider.rejected == [forged]
    plan = engine.plan_reconciliation(provider)
    assert [s.action for s in plan.steps] == [Action.LEAVE]
    assert engine.store.lookup(key).state is State.UNKNOWN  # type: ignore[union-attr]


def test_every_item_in_a_batch_is_verified_not_just_the_first() -> None:
    """The SDK's `is_valid_hmac_notification` reads only the first item."""
    good = notification("charge:v1:o1")
    forged = notification("charge:v1:o2", success=False, hmac_key=OTHER_KEY)
    assert is_valid_hmac_notification(body(good, forged), HMAC_KEY)

    provider = AdyenWebhookReconciler([body(good, forged)], hmac_key=HMAC_KEY)

    assert provider.outcome_for(unknown("charge:v1:o1"))[0] is Outcome.APPLIED
    assert provider.outcome_for(unknown("charge:v1:o2")) == (Outcome.UNRESOLVED, None)
    assert provider.rejected == [forged]


def test_two_authorised_payments_for_one_reference_is_an_error(engine: Idempotent) -> None:
    key = operation_key("charge", "o1")
    engine.store.claim(key, "h", 60)
    engine.store.mark_unknown(key)
    provider = AdyenWebhookReconciler(
        [notification(key, psp="PSP1"), notification(key, psp="PSP2")], hmac_key=HMAC_KEY
    )
    with pytest.raises(DuplicatePaymentError, match="PSP1, PSP2"):
        provider.outcome_for(unknown(key))
    plan = engine.plan_reconciliation(provider)
    assert [s.action for s in plan.steps] == [Action.ERROR]


def test_the_same_notification_delivered_twice_is_one_payment() -> None:
    """Adyen retries a webhook until it is acknowledged."""
    key = "charge:v1:o1"
    provider = AdyenWebhookReconciler(
        [notification(key), notification(key)], hmac_key=HMAC_KEY
    )
    assert provider.outcome_for(unknown(key))[0] is Outcome.APPLIED


def test_other_event_codes_are_ignored_by_default() -> None:
    """A successful REFUND is not evidence that a payment was made."""
    key = "charge:v1:o1"
    provider = AdyenWebhookReconciler([notification(key, event="REFUND")], hmac_key=HMAC_KEY)
    assert provider.outcome_for(unknown(key)) == (Outcome.UNRESOLVED, None)

    refunds = AdyenWebhookReconciler(
        [notification(key, event="REFUND")], hmac_key=HMAC_KEY, event_codes=("REFUND",)
    )
    assert refunds.outcome_for(unknown(key))[0] is Outcome.APPLIED


def test_a_namespaced_engine_reconciles_with_its_namespace() -> None:
    """`unresolved` hands out keys without the namespace; Adyen saw them with it."""
    provider = AdyenWebhookReconciler(
        [notification("tenant-a:charge:v1:o1")], hmac_key=HMAC_KEY, namespace="tenant-a"
    )
    assert provider.outcome_for(unknown("charge:v1:o1"))[0] is Outcome.APPLIED


def test_a_long_key_is_matched_by_its_hashed_reference() -> None:
    key = "charge:v1:" + "x" * 100
    provider = AdyenWebhookReconciler([notification(reference(key))], hmac_key=HMAC_KEY)
    assert provider.outcome_for(unknown(key))[0] is Outcome.APPLIED


def test_the_response_can_be_shaped() -> None:
    key = "charge:v1:o1"
    provider = AdyenWebhookReconciler(
        [notification(key)], hmac_key=HMAC_KEY, response=lambda item: item["pspReference"]
    )
    assert provider.outcome_for(unknown(key)) == (Outcome.APPLIED, "PSP0000000000001")
