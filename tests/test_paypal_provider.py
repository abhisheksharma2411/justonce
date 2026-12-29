"""PayPal adapter (#20) — forward the key, and settle an order by reading it.

Driven through PayPal's own SDK with an HTTP adapter that answers by the rules in
PayPal's reference, so no request leaves the machine: an id it remembers gets the
first answer again, and an order is captured once. "How many captures exist" below
is the number PayPal would have made. It is a model of the documentation. None of
this has run against PayPal itself.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

pytest.importorskip("paypalserversdk", reason="pip install paypal-server-sdk")
import requests
from paypalserversdk.exceptions.error_exception import ErrorException
from paypalserversdk.http.auth.o_auth_2 import ClientCredentialsAuthCredentials
from paypalserversdk.paypal_serversdk_client import PaypalServersdkClient
from requests.adapters import BaseAdapter

from justonce import Idempotent
from justonce.keys import operation_key
from justonce.providers.paypal import (
    CUSTOM_ID_LIMIT,
    PayPalOrderReconciler,
    custom_id,
    request_id,
)
from justonce.reconcile import Action, Outcome
from justonce.stores import MemoryStore
from justonce.stores.base import Record, State


class FakePayPal(BaseAdapter):
    """Answers like PayPal's reference says, idempotency included."""

    def __init__(self) -> None:
        super().__init__()
        self.orders: dict[str, dict[str, Any]] = {}
        self.captures = 0
        self.remembered: dict[str, tuple[int, dict[str, Any]]] = {}
        self.lose_next_answer = False

    def send(self, request: Any, **_: Any) -> requests.Response:
        if request.url.endswith("/v1/oauth2/token"):
            token = {"access_token": "t", "expires_in": 3600, "token_type": "Bearer"}
            return self._answer(request, 200, token)
        if request.method == "GET":
            return self._answer(request, 200, self.orders[request.url.rsplit("/", 1)[-1]])
        seen = request.headers.get("PayPal-Request-Id")
        if seen in self.remembered:
            return self._answer(request, *self.remembered[seen])
        if request.url.endswith("/capture"):
            status, body = self._capture(request.url.rsplit("/", 2)[-2])
        else:
            status, body = self._create(json.loads(request.body))
        if seen:
            self.remembered[seen] = (status, json.loads(json.dumps(body)))
        if self.lose_next_answer:
            self.lose_next_answer = False
            raise requests.ConnectionError("read timed out")
        return self._answer(request, status, body)

    def _create(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        order = {
            "id": f"ORDER{len(self.orders) + 1}",
            "intent": body["intent"],
            "status": "APPROVED",
            "payer": {"email_address": "buyer@example.com"},
            "purchase_units": body["purchase_units"],
        }
        self.orders[order["id"]] = order
        return 201, order

    def _capture(self, order_id: str) -> tuple[int, dict[str, Any]]:
        order = self.orders[order_id]
        if order["status"] == "COMPLETED":
            return 422, {
                "name": "UNPROCESSABLE_ENTITY",
                "details": [{"issue": "ORDER_ALREADY_CAPTURED"}],
            }
        self.captures += 1
        order["status"] = "COMPLETED"
        for unit in order["purchase_units"]:
            capture = {"id": f"CAP{self.captures}", "status": "COMPLETED", "amount": unit["amount"]}
            unit["payments"] = {"captures": [capture]}
        return 201, order

    def _answer(self, request: Any, status: int, body: dict[str, Any]) -> requests.Response:
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(body).encode()
        response.headers["Content-Type"] = "application/json"
        response.request, response.url = request, request.url
        return response

    def close(self) -> None: ...


@pytest.fixture()
def paypal() -> FakePayPal:
    return FakePayPal()


@pytest.fixture()
def client(paypal: FakePayPal) -> PaypalServersdkClient:
    session = requests.Session()
    session.mount("https://", paypal)
    return PaypalServersdkClient(
        http_client_instance=session,
        client_credentials_auth_credentials=ClientCredentialsAuthCredentials("id", "secret"),
    )


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


AMOUNT = {"currency_code": "USD", "value": "10.00"}


def new_order(client: PaypalServersdkClient, **options: Any) -> str:
    body = {"intent": "CAPTURE", "purchase_units": [{"amount": AMOUNT}]}
    return str(client.orders.create_order({"body": body, **options}).body.id)


def capture_effect(client: PaypalServersdkClient, order_id: str) -> Any:
    def capture() -> dict[str, Any]:
        result = client.orders.capture_order(
            {"id": order_id, "paypal_request_id": request_id("capture")}
        )
        return {"id": result.body.id, "status": result.body.status}

    return capture


def reader(client: PaypalServersdkClient) -> Any:
    return lambda order_id: json.loads(client.orders.get_order({"id": order_id}).text)


def last_part(record: Record) -> str:
    return record.key.rsplit(":", 1)[-1]


# --- the ids we send ---------------------------------------------------------


def test_a_retry_after_a_lost_answer_gets_the_first_capture_back(
    paypal: FakePayPal, client: PaypalServersdkClient, engine: Idempotent
) -> None:
    """The claim was released, so the ledger alone would send the capture again."""
    order_id = new_order(client)
    key, capture = operation_key("capture", order_id), capture_effect(client, order_id)

    paypal.lose_next_answer = True
    with pytest.raises(requests.ConnectionError):
        engine.run(key, capture)

    assert engine.run(key, capture).value == {"id": order_id, "status": "COMPLETED"}
    assert paypal.captures == 1


def test_one_effect_can_create_and_capture(
    paypal: FakePayPal, client: PaypalServersdkClient, engine: Idempotent
) -> None:
    """With one id for both calls, the capture would be answered with the creation."""

    def pay() -> str:
        order_id = new_order(client, paypal_request_id=request_id("create"))
        options = {"id": order_id, "paypal_request_id": request_id("capture")}
        return str(client.orders.capture_order(options).body.status)

    assert engine.run("pay:1", pay).value == "COMPLETED"
    assert paypal.captures == 1


def test_the_request_id_is_the_same_on_every_retry_and_a_uuid() -> None:
    first = request_id("capture", "capture:v1:ORDER1")

    assert first == request_id("capture", "capture:v1:ORDER1")
    assert str(uuid.UUID(first)) == first
    assert len(first) <= 38  # the limit in PayPal's guide


def test_different_calls_and_keys_never_share_a_request_id() -> None:
    ids = {request_id(call, key) for call in ("create", "capture") for key in ("a", "b")}
    ids |= {request_id("ab", "c"), request_id("a", "bc")}

    assert len(ids) == 6


def test_tenants_on_one_paypal_account_do_not_share_a_request_id() -> None:
    def sent(tenant: str) -> Any:
        engine = Idempotent(MemoryStore(), namespace=tenant)
        return engine.run("pay:1", lambda: request_id("create")).value

    assert sent("a") != sent("b")


def test_outside_an_effect_there_is_no_key_to_make_up() -> None:
    with pytest.raises(RuntimeError, match="no justonce key"):
        request_id("capture")
    with pytest.raises(RuntimeError, match="no justonce key"):
        custom_id()


def test_the_call_must_be_named() -> None:
    with pytest.raises(ValueError, match="name the PayPal call"):
        request_id("", "k")


def test_a_custom_id_is_the_key_or_a_digest_and_never_a_part_of_it() -> None:
    fits = "k" * CUSTOM_ID_LIMIT

    assert custom_id(fits) == fits
    assert custom_id(fits + "a") != custom_id(fits + "b")
    assert len(custom_id(fits + "a")) <= CUSTOM_ID_LIMIT


# --- reading the order -------------------------------------------------------


def test_a_capture_that_happened_is_completed_long_after_paypal_forgot_the_id(
    paypal: FakePayPal, client: PaypalServersdkClient, engine: Idempotent
) -> None:
    order_id = new_order(client)
    key, capture = operation_key("capture", order_id), capture_effect(client, order_id)
    engine.run(key, capture)
    engine.store.mark_unknown(key)
    paypal.remembered.clear()  # hours or days later

    provider = PayPalOrderReconciler(reader(client), order_id=last_part)
    engine.apply_reconciliation(engine.plan_reconciliation(provider))
    replay = engine.run(key, capture)

    assert replay.deduplicated
    assert replay.value == {
        "id": order_id,
        "status": "COMPLETED",
        "captures": [{"id": "CAP1", "status": "COMPLETED", "amount": AMOUNT}],
    }  # and nothing about the payer
    assert paypal.captures == 1


def test_an_order_that_was_never_captured_is_released_and_the_retry_captures_it(
    paypal: FakePayPal, client: PaypalServersdkClient, engine: Idempotent
) -> None:
    order_id = new_order(client)
    key = operation_key("capture", order_id)
    engine.store.claim(key, "1:x", 60)
    engine.store.mark_unknown(key)

    provider = PayPalOrderReconciler(reader(client), order_id=last_part)
    engine.apply_reconciliation(engine.plan_reconciliation(provider))
    engine.run(key, capture_effect(client, order_id))

    assert paypal.captures == 1


def test_a_release_that_was_too_early_still_captures_once(
    paypal: FakePayPal, client: PaypalServersdkClient, engine: Idempotent
) -> None:
    """The first request was still on its way when the order was read.

    This is what makes "nothing captured yet" a safe reason to release.
    """
    order_id = new_order(client)
    client.orders.capture_order({"id": order_id})  # it arrives now, and its id is long forgotten

    with pytest.raises(ErrorException):
        engine.run(operation_key("capture", order_id), capture_effect(client, order_id))

    assert paypal.captures == 1


def order(status: str, *units: list[str], intent: str = "CAPTURE") -> dict[str, Any]:
    name = "authorizations" if intent == "AUTHORIZE" else "captures"
    return {
        "id": "ORDER1",
        "intent": intent,
        "status": status,
        "purchase_units": [
            {"payments": {name: [{"id": "P", "status": s} for s in unit]}} if unit else {}
            for unit in units
        ],
    }


APPLIED, NOT_APPLIED, UNRESOLVED = Outcome.APPLIED, Outcome.NOT_APPLIED, Outcome.UNRESOLVED


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (order("COMPLETED", ["COMPLETED"]), APPLIED),
        (order("COMPLETED", ["REFUNDED"]), APPLIED),  # captured, and refunded later
        (order("COMPLETED", ["PARTIALLY_REFUNDED"], ["COMPLETED"]), APPLIED),
        (order("COMPLETED", ["DECLINED", "COMPLETED"]), APPLIED),  # the second card worked
        (order("CREATED", []), NOT_APPLIED),
        (order("APPROVED", []), NOT_APPLIED),
        (order("PAYER_ACTION_REQUIRED", []), NOT_APPLIED),
        (order("VOIDED", []), NOT_APPLIED),
        (order("COMPLETED", ["DECLINED"]), NOT_APPLIED),
        (order("APPROVED", ["FAILED"], []), NOT_APPLIED),
        (order("COMPLETED", ["PENDING"]), UNRESOLVED),
        (order("COMPLETED", ["DECLINED", "PENDING"]), UNRESOLVED),
        (order("COMPLETED", ["COMPLETED"], ["DECLINED"]), UNRESOLVED),
        (order("COMPLETED", ["COMPLETED"], []), UNRESOLVED),
        (order("COMPLETED", ["SOMETHING_NEW"]), UNRESOLVED),
        (order("SOMETHING_NEW", []), UNRESOLVED),
        (order("COMPLETED", []), UNRESOLVED),  # completed, and it does not say how
        (order("APPROVED"), UNRESOLVED),  # an answer without its purchase units
        (order("COMPLETED", ["CREATED"], intent="AUTHORIZE"), APPLIED),
        (order("COMPLETED", ["CAPTURED"], intent="AUTHORIZE"), APPLIED),
        (order("COMPLETED", ["VOIDED"], intent="AUTHORIZE"), APPLIED),  # and voided later
        (order("COMPLETED", ["DENIED"], intent="AUTHORIZE"), NOT_APPLIED),
        (order("COMPLETED", ["PENDING"], intent="AUTHORIZE"), UNRESOLVED),
        (order("SAVED", ["CREATED"], intent="AUTHORIZE"), UNRESOLVED),  # whose part is it?
        (order("SAVED", [], intent="AUTHORIZE"), UNRESOLVED),
        (order("COMPLETED", ["COMPLETED"], intent="SOMETHING_NEW"), UNRESOLVED),
    ],
)
def test_what_an_order_says_about_the_effect(answer: dict[str, Any], expected: Outcome) -> None:
    provider = PayPalOrderReconciler(lambda _: answer, order_id=last_part)

    assert provider.outcome_for(record())[0] is expected


def record() -> Record:
    return Record(key="capture:v1:ORDER1", state=State.UNKNOWN, request_hash="1:x")


def test_an_order_paypal_no_longer_has_leaves_the_record_unknown(engine: Idempotent) -> None:
    def gone(_: str) -> dict[str, Any]:
        raise LookupError("RESOURCE_NOT_FOUND")

    engine.store.claim("capture:v1:ORDER1", "1:x", 60)
    engine.store.mark_unknown("capture:v1:ORDER1")
    plan = engine.plan_reconciliation(PayPalOrderReconciler(gone, order_id=last_part))
    engine.apply_reconciliation(plan)

    assert [step.action for step in plan.steps] == [Action.ERROR]
    found = engine.lookup("capture:v1:ORDER1")
    assert found is not None and found.state is State.UNKNOWN


def test_the_answer_must_be_about_the_order_that_was_asked_for() -> None:
    other = {**order("COMPLETED", ["COMPLETED"]), "id": "OTHER"}
    provider = PayPalOrderReconciler(lambda _: other, order_id=last_part)

    with pytest.raises(ValueError, match="asked PayPal for order ORDER1"):
        provider.outcome_for(record())


def test_a_record_without_an_order_is_left_alone() -> None:
    def never(_: str) -> dict[str, Any]:
        raise AssertionError("there is nothing to ask for")

    provider = PayPalOrderReconciler(never, order_id=lambda _: None)

    assert provider.outcome_for(record()) == (Outcome.UNRESOLVED, None)


def test_a_replay_can_return_what_the_effect_returns() -> None:
    provider = PayPalOrderReconciler(
        lambda _: order("COMPLETED", ["COMPLETED"]),
        order_id=last_part,
        response=lambda found: {"id": found["id"], "status": found["status"]},
    )

    assert provider.outcome_for(record())[1] == {"id": "ORDER1", "status": "COMPLETED"}
