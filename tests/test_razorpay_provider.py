"""Razorpay adapter (#19) — a header per operation, and an answer per status.

Driven through the real `razorpay` SDK with a session that records what would
go on the wire and applies the rules in Razorpay's documentation: each
operation reads only its own idempotency header, the key's characters and
length are checked, a repeated key returns the first result, and a repeated key
with a different body is refused. "How many payouts exist" below is the number
Razorpay would have made if it does what its documentation says.

Webhooks are checked against the SDK's own `verify_webhook_signature`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from typing import Any

import pytest

razorpay = pytest.importorskip("razorpay", reason="pip install razorpay")

import justonce  # noqa: E402
from justonce import Idempotent  # noqa: E402
from justonce.keys import operation_key  # noqa: E402
from justonce.providers.razorpay import (  # noqa: E402
    DuplicatePaymentError,
    RazorpayPayoutReconciler,
    RazorpayWebhookReconciler,
    UnsupportedOperationError,
    headers,
    reference,
    verify_webhook,
)
from justonce.reconcile import Action, Outcome  # noqa: E402
from justonce.stores import MemoryStore  # noqa: E402
from justonce.stores.base import Record, State  # noqa: E402

SECRET = "whsec_test"
ACCOUNT = "7878780080316316"

#: What each endpoint reads, and what it accepts, per Razorpay's docs.
RULES = {
    "/v1/payouts": ("X-Payout-Idempotency", re.compile(r"[A-Za-z0-9_ -]{4,36}")),
    "/v1/transfers": ("X-Transfer-Idempotency", re.compile(r"[A-Za-z0-9_ -]{4,36}")),
    "refund": ("X-Refund-Idempotency", re.compile(r"[A-Za-z0-9_-]{10,}")),
}


class Response:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        return self._body


def _refused(description: str) -> Response:
    return Response(
        400, {"error": {"code": "BAD_REQUEST_ERROR", "description": description}}
    )


class FakeRazorpay:
    """A `requests.Session` that answers as Razorpay's docs describe."""

    def __init__(self) -> None:
        self.made: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.queries: list[dict[str, Any]] = []
        self.ignore_filters = False
        self._by_key: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}

    def post(self, url: str, data: str, headers: dict[str, str], **_: Any) -> Response:
        path = url.replace("https://api.razorpay.com", "")
        self.requests.append({"path": path, "headers": dict(headers), "json": json.loads(data)})
        header, allowed = RULES["refund" if path.endswith("/refund") else path]
        key = headers.get(header)
        if key is None and path == "/v1/payouts":
            return _refused("idempotency key is mandatory")
        if key is not None:
            if not allowed.fullmatch(key):
                return _refused("invalid idempotency key")
            seen = self._by_key.get((path, key))
            if seen is not None:
                return Response(200, seen[1]) if seen[0] == data else _refused("different body")
        entity = {"id": f"id_{len(self.made) + 1}", "status": "processing", **json.loads(data)}
        self.made.append(entity)
        if key is not None:
            self._by_key[(path, key)] = (data, entity)
        return Response(200, entity)

    def get(self, url: str, params: dict[str, Any], **_: Any) -> Response:
        assert url.endswith("/v1/payouts")
        self.queries.append(params)
        items = [
            p for p in self.made
            if self.ignore_filters or p.get("reference_id") == params["reference_id"]
        ]
        return Response(200, {"entity": "collection", "items": items[: params["count"]]})


@pytest.fixture
def fake() -> FakeRazorpay:
    return FakeRazorpay()


@pytest.fixture
def client(fake: FakeRazorpay) -> Any:
    return razorpay.Client(session=fake, auth=("key", "secret"))


@pytest.fixture
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


def pay(client: Any, idempotency: dict[str, str], ref: str | None = None) -> Any:
    return client.post(
        "/v1/payouts",
        {"account_number": ACCOUNT, "amount": 100, "reference_id": ref or reference()},
        headers=idempotency,
    )


def unknown(key: str) -> Record:
    return Record(key=key, state=State.UNKNOWN, request_hash="h")


def payout(key: str, status: str, id: str = "pout_1") -> dict[str, Any]:
    return {"id": id, "entity": "payout", "status": status, "reference_id": reference(key)}


def signed(event: str, kind: str, entity: dict[str, Any], secret: str = SECRET) -> tuple[str, str]:
    """A webhook as Razorpay sends it: the raw body and X-Razorpay-Signature."""
    body = json.dumps(
        {"entity": "event", "event": event, "contains": [kind],
         "payload": {kind: {"entity": entity}}}
    )
    return body, hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()


def stuck(engine: Idempotent, key: str) -> None:
    engine.store.claim(key, "h", 60)
    engine.store.mark_unknown(key)


# -- forwarding the key -------------------------------------------------------


def _lost_then_retried(engine: Idempotent, key: str, send: Any) -> None:
    """The request arrives, the response is lost, and the caller retries."""
    attempts = iter([True, False])

    def effect() -> Any:
        result = send()
        if next(attempts):
            raise TimeoutError("response lost")
        return result

    with pytest.raises(TimeoutError):
        engine.run(key, effect)
    engine.run(key, effect)


def test_a_fresh_uuid_per_attempt_is_a_second_payout(
    fake: FakeRazorpay, client: Any, engine: Idempotent
) -> None:
    """Razorpay makes the header mandatory and suggests a UUID. Minted inside
    the effect, that satisfies the API and deduplicates nothing."""
    import uuid

    _lost_then_retried(
        engine,
        operation_key("payout", "o1"),
        lambda: pay(client, {"X-Payout-Idempotency": str(uuid.uuid4())}),
    )
    assert len(fake.made) == 2


def test_the_forwarded_key_pays_once(
    fake: FakeRazorpay, client: Any, engine: Idempotent
) -> None:
    _lost_then_retried(
        engine, operation_key("payout", "o1"), lambda: pay(client, headers("payout"))
    )
    assert len(fake.requests) == 2
    assert len(fake.made) == 1


def test_a_refund_uses_its_own_header(
    fake: FakeRazorpay, client: Any, engine: Idempotent
) -> None:
    def refund(idempotency: dict[str, str]) -> Any:
        return client.payment.refund(
            "pay_1", {"amount": 100, "receipt": reference()}, headers=idempotency
        )

    _lost_then_retried(
        engine, operation_key("refund", "o1"), lambda: refund(headers("refund"))
    )
    assert len(fake.made) == 1

    # The payout header on a refund is accepted, ignored, and refunds twice.
    _lost_then_retried(
        engine, operation_key("refund", "o2"), lambda: refund(headers("payout"))
    )
    assert len(fake.made) == 3


def test_a_direct_transfer_uses_its_own_header(
    fake: FakeRazorpay, client: Any, engine: Idempotent
) -> None:
    _lost_then_retried(
        engine,
        operation_key("transfer", "o1"),
        lambda: client.transfer.create({"amount": 100}, headers=headers("transfer")),
    )
    assert len(fake.made) == 1


@pytest.mark.parametrize("operation", ["order", "capture", "payment_link", "Payout", ""])
def test_an_operation_razorpay_cannot_deduplicate_is_refused(operation: str) -> None:
    """The point of #19: no header that quietly does nothing."""
    with pytest.raises(UnsupportedOperationError, match="payout, refund, transfer"):
        headers(operation, "order:v1:o1")


@pytest.mark.parametrize("key", ["charge:v1:o1", "k" * 200, "a", "clé:v1:é"])
def test_any_key_becomes_one_razorpay_accepts(key: str) -> None:
    """A justonce key holds a ':', which Razorpay refuses in every header."""
    for _, allowed in RULES.values():
        assert allowed.fullmatch(reference(key))
    assert reference(key) == reference(key)
    assert reference(key) != reference(key + "x")


def test_a_namespaced_engine_forwards_the_namespaced_key(
    fake: FakeRazorpay, client: Any
) -> None:
    engine = Idempotent(MemoryStore(), namespace="tenant-a")
    engine.run("payout:v1:o1", lambda: pay(client, headers("payout")))
    sent = fake.requests[0]["headers"]["X-Payout-Idempotency"]
    assert sent == reference("tenant-a:payout:v1:o1") != reference("payout:v1:o1")


def test_the_decorator_needs_no_key_plumbing(fake: FakeRazorpay, client: Any) -> None:
    @justonce.idempotent(
        key=lambda order: operation_key("payout", order), engine=Idempotent(MemoryStore())
    )
    def send(order: str) -> Any:
        return pay(client, headers("payout"))

    send("o1")
    send("o1")
    assert len(fake.requests) == 1


def test_outside_an_effect_there_is_no_key_to_forward() -> None:
    with pytest.raises(RuntimeError, match="no justonce key"):
        headers("payout")
    with pytest.raises(RuntimeError, match="no justonce key"):
        reference()


# -- reconciling payouts from the API -----------------------------------------


def outcome_from_api(client: Any, key: str, **kwargs: Any) -> tuple[Outcome, Any]:
    return RazorpayPayoutReconciler(client, account_number=ACCOUNT, **kwargs).outcome_for(
        unknown(key)
    )


def test_a_processed_payout_completes_the_record(
    fake: FakeRazorpay, client: Any, engine: Idempotent
) -> None:
    key = operation_key("payout", "o1")
    stuck(engine, key)
    fake.made.append(payout(key, "processed"))

    provider = RazorpayPayoutReconciler(client, account_number=ACCOUNT)
    engine.apply_reconciliation(engine.plan_reconciliation(provider))

    record = engine.lookup(key)
    assert record is not None and record.state is State.SUCCEEDED
    assert record.response["id"] == "pout_1"
    assert fake.queries[0]["account_number"] == ACCOUNT
    assert fake.queries[0]["reference_id"] == reference(key)


@pytest.mark.parametrize("status", ["failed", "reversed", "rejected", "cancelled"])
def test_a_payout_that_ended_without_paying_is_not_applied(
    fake: FakeRazorpay, client: Any, status: str
) -> None:
    fake.made.append(payout("k", status))
    assert outcome_from_api(client, "k") == (Outcome.NOT_APPLIED, None)


@pytest.mark.parametrize(
    "status", ["processing", "queued", "pending", "scheduled", "a_status_added_next_year"]
)
def test_a_payout_still_moving_is_unresolved(
    fake: FakeRazorpay, client: Any, status: str
) -> None:
    fake.made.append(payout("k", status))
    assert outcome_from_api(client, "k") == (Outcome.UNRESOLVED, None)


def test_no_payout_found_is_unresolved(client: Any) -> None:
    assert outcome_from_api(client, "k") == (Outcome.UNRESOLVED, None)


def test_another_payouts_status_never_settles_this_key(
    fake: FakeRazorpay, client: Any
) -> None:
    """If the filter is ever ignored, the reply is a list of strangers."""
    fake.ignore_filters = True
    fake.made.append(payout("someone-else", "processed"))
    assert outcome_from_api(client, "k") == (Outcome.UNRESOLVED, None)
    fake.made[0]["status"] = "failed"
    assert outcome_from_api(client, "k") == (Outcome.UNRESOLVED, None)


def test_a_failed_payout_beside_a_live_one_does_not_release_the_key(
    fake: FakeRazorpay, client: Any
) -> None:
    fake.made += [payout("k", "failed", "pout_1"), payout("k", "processing", "pout_2")]
    assert outcome_from_api(client, "k") == (Outcome.UNRESOLVED, None)
    fake.made[1]["status"] = "processed"
    outcome, response = outcome_from_api(client, "k")
    assert outcome is Outcome.APPLIED and response["id"] == "pout_2"


@pytest.mark.parametrize("second", ["processed", "processing"])
def test_two_live_payouts_for_one_key_is_an_error(
    fake: FakeRazorpay, client: Any, engine: Idempotent, second: str
) -> None:
    stuck(engine, "k")
    fake.made += [payout("k", "processed", "pout_1"), payout("k", second, "pout_2")]
    plan = engine.plan_reconciliation(RazorpayPayoutReconciler(client, account_number=ACCOUNT))
    assert [s.action for s in plan.steps] == [Action.ERROR]
    assert "pout_1, pout_2" in (plan.steps[0].error or "")


def test_a_full_page_of_failures_is_unresolved(fake: FakeRazorpay, client: Any) -> None:
    """A live payout could be on the page not fetched."""
    fake.made += [payout("k", "failed", f"pout_{i}") for i in range(100)]
    assert outcome_from_api(client, "k") == (Outcome.UNRESOLVED, None)


def test_a_namespaced_engine_is_looked_up_with_its_namespace(
    fake: FakeRazorpay, client: Any
) -> None:
    fake.made.append(payout("tenant-a:k", "processed"))
    assert outcome_from_api(client, "k", namespace="tenant-a")[0] is Outcome.APPLIED
    assert outcome_from_api(client, "k")[0] is Outcome.UNRESOLVED


def test_the_response_can_be_shaped(fake: FakeRazorpay, client: Any) -> None:
    fake.made.append(payout("k", "processed"))
    assert outcome_from_api(client, "k", response=lambda p: p["id"]) == (
        Outcome.APPLIED, "pout_1",
    )


# -- verifying and reconciling webhooks ---------------------------------------


def from_webhooks(deliveries: list[tuple[Any, str]], operation: str = "payout") -> Any:
    return RazorpayWebhookReconciler(deliveries, secret=SECRET, operation=operation)


def test_a_signed_webhook_verifies_as_the_sdk_says(client: Any) -> None:
    body, signature = signed("payout.processed", "payout", payout("k", "processed"))
    assert verify_webhook(body, signature, SECRET)
    assert verify_webhook(body.encode(), signature, SECRET)
    assert client.utility.verify_webhook_signature(body, signature, SECRET)


@pytest.mark.parametrize("signature", ["", "0" * 64, "é"])
def test_a_wrong_signature_does_not_verify(signature: str) -> None:
    body, _ = signed("payout.processed", "payout", payout("k", "processed"))
    assert not verify_webhook(body, signature, SECRET)


def test_a_changed_body_does_not_verify(client: Any) -> None:
    body, signature = signed("payout.failed", "payout", payout("k", "failed"))
    changed = body.replace("failed", "processed")
    assert not verify_webhook(changed, signature, SECRET)
    with pytest.raises(razorpay.errors.SignatureVerificationError):
        client.utility.verify_webhook_signature(changed, signature, SECRET)


@pytest.mark.parametrize("secret", ["", [], [SECRET, ""]])
def test_an_empty_secret_is_refused(secret: Any) -> None:
    """Anyone can sign with an empty key."""
    with pytest.raises(ValueError):
        RazorpayWebhookReconciler([], secret=secret, operation="payout")


def test_a_rotated_secret_still_verifies_older_deliveries() -> None:
    """Razorpay signs retries of older events with the secret they had."""
    old = signed("payout.processed", "payout", payout("k", "processed"), secret="old")
    provider = RazorpayWebhookReconciler([old], secret=[SECRET, "old"], operation="payout")
    assert provider.outcome_for(unknown("k"))[0] is Outcome.APPLIED


def test_a_forged_failure_does_not_release_the_key(engine: Idempotent) -> None:
    """The guard. Released, the retry is free to pay again."""
    stuck(engine, "k")
    forged = signed("payout.failed", "payout", payout("k", "failed"), secret="attacker")
    provider = from_webhooks([forged])
    assert provider.rejected == [forged]
    plan = engine.plan_reconciliation(provider)
    assert [s.action for s in plan.steps] == [Action.LEAVE]


@pytest.mark.parametrize("reverse", [False, True])
def test_processed_then_reversed_is_not_applied_in_either_order(reverse: bool) -> None:
    """Razorpay does not promise order, and no ended payout goes back to paid."""
    deliveries = [
        signed("payout.processed", "payout", payout("k", "processed")),
        signed("payout.reversed", "payout", payout("k", "reversed")),
    ]
    if reverse:
        deliveries.reverse()
    assert from_webhooks(deliveries).outcome_for(unknown("k")) == (Outcome.NOT_APPLIED, None)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_late_processing_event_does_not_hide_processed(reverse: bool) -> None:
    deliveries = [
        signed("payout.initiated", "payout", payout("k", "processing")),
        signed("payout.processed", "payout", payout("k", "processed")),
    ]
    if reverse:
        deliveries.reverse()
    outcome, response = from_webhooks(deliveries).outcome_for(unknown("k"))
    assert outcome is Outcome.APPLIED and response["status"] == "processed"


def test_the_same_event_delivered_twice_is_one_payout() -> None:
    event = signed("payout.processed", "payout", payout("k", "processed"))
    assert from_webhooks([event, event]).outcome_for(unknown("k"))[0] is Outcome.APPLIED


def test_a_refund_is_matched_by_its_receipt() -> None:
    entity = {"id": "rfnd_1", "status": "processed", "receipt": reference("k")}
    delivery = signed("refund.processed", "refund", entity)
    assert from_webhooks([delivery], "refund").outcome_for(unknown("k")) == (
        Outcome.APPLIED, entity,
    )
    # The same delivery says nothing about a payout.
    assert from_webhooks([delivery]).outcome_for(unknown("k")) == (Outcome.UNRESOLVED, None)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_processed_refund_stays_refunded(reverse: bool) -> None:
    """For a refund, unlike a payout, Razorpay calls ``processed`` final."""
    deliveries = [
        signed(f"refund.{s}", "refund", {"id": "rfnd_1", "status": s, "receipt": reference("k")})
        for s in ("failed", "processed")
    ]
    if reverse:
        deliveries.reverse()
    assert from_webhooks(deliveries, "refund").outcome_for(unknown("k"))[0] is Outcome.APPLIED
    assert from_webhooks(
        [d for d in deliveries if "refund.failed" in d[0]], "refund"
    ).outcome_for(unknown("k")) == (Outcome.NOT_APPLIED, None)


def test_a_webhook_with_no_reference_matches_nothing() -> None:
    entity = {"id": "pout_1", "status": "processed", "reference_id": None}
    provider = from_webhooks([signed("payout.processed", "payout", entity)])
    assert provider.outcome_for(unknown("None"))[0] is Outcome.UNRESOLVED


def test_two_payouts_in_the_webhooks_is_an_error() -> None:
    provider = from_webhooks([
        signed("payout.processed", "payout", payout("k", "processed", "pout_1")),
        signed("payout.processed", "payout", payout("k", "processed", "pout_2")),
    ])
    with pytest.raises(DuplicatePaymentError, match="pout_1, pout_2"):
        provider.outcome_for(unknown("k"))


def test_transfers_cannot_be_reconciled_and_say_so() -> None:
    with pytest.raises(UnsupportedOperationError, match="transfer"):
        from_webhooks([], "transfer")
