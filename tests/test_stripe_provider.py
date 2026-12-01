"""Stripe adapter (#17) — both sides agree on what one charge is.

Driven through the real `stripe` SDK with an HTTP client that records what
would go on the wire and answers the way Stripe does, including Stripe's own
idempotency: a POST whose ``Idempotency-Key`` it has seen returns the object it
created the first time instead of creating another. So "how many payment
intents exist" below is the number of charges Stripe would have made.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

stripe = pytest.importorskip("stripe", reason="pip install stripe")

import justonce  # noqa: E402
from justonce import AsyncIdempotent, Idempotent, OnStoreUnavailable  # noqa: E402
from justonce.errors import StoreError  # noqa: E402
from justonce.keys import operation_key  # noqa: E402
from justonce.providers.stripe import (  # noqa: E402
    METADATA_FIELD,
    DuplicateChargeError,
    StripeReconciler,
    idempotency_key,
    metadata,
)
from justonce.reconcile import Action, Outcome  # noqa: E402
from justonce.stores import MemoryStore  # noqa: E402
from justonce.stores.base import Record, State  # noqa: E402


class FakeStripe(stripe.HTTPClient):  # type: ignore[misc]
    """Records requests and answers like Stripe, idempotency included."""

    name = "fake"

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[dict[str, Any]] = []
        self.intents: list[dict[str, Any]] = []
        self._by_key: dict[str, dict[str, Any]] = {}

    def request(
        self, method: str, url: str, headers: Any, post_data: Any = None, **_: Any
    ) -> tuple[str, int, dict[str, str]]:
        parts = urlsplit(url)
        form = {k: v[0] for k, v in parse_qs(post_data or "").items()}
        query = {k: v[0] for k, v in parse_qs(parts.query).items()}
        self.requests.append(
            {
                "method": method,
                "path": parts.path,
                "headers": dict(headers or {}),
                "form": form,
                "query": query,
            }
        )
        if method == "post" and parts.path == "/v1/payment_intents":
            key = headers["Idempotency-Key"]
            if key not in self._by_key:
                intent = {
                    "id": f"pi_{len(self.intents) + 1}",
                    "object": "payment_intent",
                    "amount": int(form["amount"]),
                    "currency": form["currency"],
                    "status": "succeeded",
                    "metadata": {
                        k[len("metadata[") : -1]: v
                        for k, v in form.items()
                        if k.startswith("metadata[")
                    },
                }
                self.intents.append(intent)
                self._by_key[key] = intent
            return json.dumps(self._by_key[key]), 200, {}
        if method == "get" and parts.path == "/v1/payment_intents/search":
            wanted = query["query"]
            data = [i for i in self.intents if _matches(wanted, i)]
            body = {"object": "search_result", "data": data, "has_more": False, "url": parts.path}
            return json.dumps(body), 200, {}
        raise AssertionError(f"unexpected request {method} {url}")

    def close(self) -> None:
        pass

    def posts(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "post"]


def _matches(query: str, intent: dict[str, Any]) -> bool:
    prefix = f"metadata['{METADATA_FIELD}']:'"
    assert query.startswith(prefix) and query.endswith("'"), query
    value = query[len(prefix) : -1].replace("\\'", "'").replace("\\\\", "\\")
    return bool(intent["metadata"].get(METADATA_FIELD) == value)


@pytest.fixture()
def fake() -> FakeStripe:
    return FakeStripe()


@pytest.fixture()
def client(fake: FakeStripe) -> Any:
    return stripe.StripeClient("sk_test_123", http_client=fake, max_network_retries=0)


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


def charge_with_adapter(client: Any, order_id: str, amount: int = 500) -> dict[str, Any]:
    intent = client.v1.payment_intents.create(
        params={"amount": amount, "currency": "usd", "confirm": True, "metadata": metadata()},
        options={"idempotency_key": idempotency_key()},
    )
    return {"id": intent.id, "status": intent.status}


# -- forwarding the key -------------------------------------------------------


def test_without_the_adapter_a_retry_is_a_second_charge(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    """Why this exists. stripe-python mints a fresh Idempotency-Key per call.

    The effect reaches Stripe, then our side times out. justonce releases the
    claim, the retry runs the effect again, and Stripe sees a new key: two
    charges. The ledger cannot prevent a duplicate it already sent.
    """
    attempts = 0

    def charge() -> str:
        nonlocal attempts
        attempts += 1
        intent = client.v1.payment_intents.create(params={"amount": 500, "currency": "usd"})
        if attempts == 1:
            raise TimeoutError("our deadline passed after Stripe applied it")
        return str(intent.id)

    with pytest.raises(TimeoutError):
        engine.run("charge:v1:order-1", charge)
    engine.run("charge:v1:order-1", charge)

    keys = {p["headers"]["Idempotency-Key"] for p in fake.posts()}
    assert len(keys) == 2
    assert len(fake.intents) == 2


def test_with_the_adapter_the_retry_reuses_the_key_and_stripe_charges_once(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    attempts = 0

    def charge() -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        result = charge_with_adapter(client, "order-1")
        if attempts == 1:
            raise TimeoutError("our deadline passed after Stripe applied it")
        return result

    with pytest.raises(TimeoutError):
        engine.run("charge:v1:order-1", charge)
    result = engine.run("charge:v1:order-1", charge)

    assert [p["headers"]["Idempotency-Key"] for p in fake.posts()] == ["charge:v1:order-1"] * 2
    assert len(fake.intents) == 1
    assert result.value == {"id": "pi_1", "status": "succeeded"}


def test_the_key_is_also_written_to_metadata(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    """Stripe forgets idempotency keys after 24 hours. Metadata it keeps."""
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))

    (post,) = fake.posts()
    assert post["form"][f"metadata[{METADATA_FIELD}]"] == "charge:v1:order-1"


def test_the_decorator_needs_no_key_plumbing(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    """`@idempotent` builds the key in a lambda the body never sees; the adapter finds it."""

    @justonce.idempotent(key=lambda order_id: operation_key("charge", order_id), engine=engine)
    def charge(order_id: str) -> dict[str, Any]:
        return charge_with_adapter(client, order_id)

    charge("order-7")
    assert fake.posts()[0]["headers"]["Idempotency-Key"] == "charge:v1:order-7"


def test_a_namespaced_engine_forwards_the_namespaced_key(fake: FakeStripe, client: Any) -> None:
    """Two tenants with their own order numbering, one Stripe account: two charges, not one."""
    a = Idempotent(MemoryStore(), namespace="merchant-a")
    b = Idempotent(MemoryStore(), namespace="merchant-b")

    a.run("charge:v1:1001", lambda: charge_with_adapter(client, "1001"))
    b.run("charge:v1:1001", lambda: charge_with_adapter(client, "1001"))

    assert [p["headers"]["Idempotency-Key"] for p in fake.posts()] == [
        "merchant-a:charge:v1:1001",
        "merchant-b:charge:v1:1001",
    ]
    assert len(fake.intents) == 2


def test_a_key_longer_than_stripe_accepts_is_hashed_the_same_way_every_time(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    """Stripe caps Idempotency-Key at 255 characters. Truncating would collide keys."""
    long_key = "charge:v1:" + "x" * 300
    other = "charge:v1:" + "x" * 299 + "y"

    for key in (long_key, long_key, other):
        engine.run(key, lambda: charge_with_adapter(client, "o"))

    sent = [p["headers"]["Idempotency-Key"] for p in fake.posts()]
    assert len(sent) == 2  # the second run of long_key was a replay
    assert all(len(k) <= 255 for k in sent)
    assert sent[0] != sent[1]
    assert sent[0] == idempotency_key(long_key)
    assert fake.posts()[0]["form"][f"metadata[{METADATA_FIELD}]"] == sent[0]


def test_a_key_at_the_limit_is_sent_unchanged() -> None:
    key = "k" * 255
    assert idempotency_key(key) == key
    assert idempotency_key(key + "k") != key + "k"


def test_outside_an_effect_there_is_no_key_to_forward() -> None:
    """A random key here would be exactly the bug the adapter exists to fix."""
    with pytest.raises(RuntimeError, match="inside an effect"):
        idempotency_key()
    with pytest.raises(RuntimeError, match="inside an effect"):
        metadata()


def test_when_the_store_is_down_the_key_still_reaches_stripe(fake: FakeStripe, client: Any) -> None:
    """Fail-open runs the effect with no claim, so Stripe is the only dedup left."""

    class Down(MemoryStore):
        def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Any:
            raise StoreError("connection refused")

    engine = Idempotent(Down(), on_store_unavailable=OnStoreUnavailable.FAIL_OPEN)
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))

    assert len(fake.posts()) == 2
    assert len(fake.intents) == 1


# -- current_key --------------------------------------------------------------


def test_current_key_is_set_only_while_the_effect_runs(engine: Idempotent) -> None:
    seen: list[str | None] = []
    assert justonce.current_key() is None

    engine.run("outer", lambda: seen.append(justonce.current_key()))
    assert seen == ["outer"]
    assert justonce.current_key() is None


def test_current_key_is_reset_when_the_effect_raises(engine: Idempotent) -> None:
    def boom() -> None:
        raise ValueError("no")

    with pytest.raises(ValueError):
        engine.run("k", boom)
    assert justonce.current_key() is None


def test_a_nested_effect_restores_the_outer_key(engine: Idempotent) -> None:
    seen: list[str | None] = []

    def outer() -> None:
        engine.run("inner", lambda: seen.append(justonce.current_key()))
        seen.append(justonce.current_key())

    engine.run("outer", outer)
    assert seen == ["inner", "outer"]


def test_the_async_engine_sets_it_too() -> None:
    engine = AsyncIdempotent(MemoryStore(), namespace="t1")
    seen: list[str | None] = []

    async def effect() -> None:
        await asyncio.sleep(0)
        seen.append(justonce.current_key())

    asyncio.run(engine.run("charge:v1:o1", effect))
    assert seen == ["t1:charge:v1:o1"]
    assert justonce.current_key() is None


def test_the_async_engine_sets_it_when_the_store_is_down() -> None:
    class Down(MemoryStore):
        def claim(self, key: str, request_hash: str, ttl_seconds: float) -> Any:
            raise StoreError("connection refused")

    engine = AsyncIdempotent(Down(), on_store_unavailable=OnStoreUnavailable.FAIL_OPEN)
    seen: list[str | None] = []

    async def effect() -> None:
        seen.append(justonce.current_key())

    asyncio.run(engine.run("k", effect))
    assert seen == ["k"]


# -- reconciliation -----------------------------------------------------------


def make_unknown(engine: Idempotent, key: str, effect: Any) -> None:
    """UNKNOWN the way production gets it: the charge went out, the outcome write died."""
    store = engine.store
    real = store.complete

    def dies(*_: object, **__: object) -> None:
        raise RuntimeError("process died before the outcome was written")

    store.complete = dies  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError):
            engine.run(key, effect)
    finally:
        store.complete = real  # type: ignore[method-assign]
    assert engine.lookup(key).state is State.UNKNOWN


def record(key: str) -> Record:
    return Record(key=key, state=State.UNKNOWN, request_hash="h")


def test_an_unknown_charge_that_stripe_has_is_completed(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    make_unknown(engine, "charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))

    plan = engine.plan_reconciliation(StripeReconciler(client.v1.payment_intents))
    (step,) = plan.steps
    assert step.outcome is Outcome.APPLIED and step.action is Action.COMPLETE
    assert step.response["id"] == "pi_1"

    engine.apply_reconciliation(plan)
    assert engine.lookup("charge:v1:order-1").state is State.SUCCEEDED
    replay = engine.run("charge:v1:order-1", lambda: pytest.fail("must not charge again"))
    assert replay.value["id"] == "pi_1"
    assert len(fake.intents) == 1


def test_the_search_is_for_the_metadata_field(fake: FakeStripe, client: Any) -> None:
    StripeReconciler(client.v1.payment_intents).outcome_for(record("charge:v1:order-1"))

    (search,) = [r for r in fake.requests if r["method"] == "get"]
    assert search["query"]["query"] == f"metadata['{METADATA_FIELD}']:'charge:v1:order-1'"


def test_quotes_in_the_key_are_escaped_in_the_query(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    key = "charge:v1:o'brien\\1"
    engine.run(key, lambda: charge_with_adapter(client, "x"))

    outcome, _ = StripeReconciler(client.v1.payment_intents).outcome_for(record(key))

    (search,) = [r for r in fake.requests if r["method"] == "get"]
    assert search["query"]["query"].endswith("'charge:v1:o\\'brien\\\\1'")
    assert outcome is Outcome.APPLIED


def test_nothing_found_is_unresolved_never_not_applied(fake: FakeStripe, client: Any) -> None:
    """Stripe's search lags writes by up to an hour in an outage. Absence proves nothing."""
    outcome, response = StripeReconciler(client.v1.payment_intents).outcome_for(
        record("charge:v1:missing")
    )
    assert outcome is Outcome.UNRESOLVED
    assert response is None


@pytest.mark.parametrize("status", ["processing", "requires_action", "requires_payment_method"])
def test_an_intent_that_has_not_settled_is_unresolved(
    fake: FakeStripe, client: Any, engine: Idempotent, status: str
) -> None:
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    fake.intents[0]["status"] = status

    outcome, _ = StripeReconciler(client.v1.payment_intents).outcome_for(
        record("charge:v1:order-1")
    )
    assert outcome is Outcome.UNRESOLVED


def test_an_authorised_but_uncaptured_intent_counts_as_applied(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    fake.intents[0]["status"] = "requires_capture"

    outcome, _ = StripeReconciler(client.v1.payment_intents).outcome_for(
        record("charge:v1:order-1")
    )
    assert outcome is Outcome.APPLIED


def test_the_applied_statuses_can_be_chosen(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    fake.intents[0]["status"] = "requires_capture"

    strict = StripeReconciler(client.v1.payment_intents, applied_statuses={"succeeded"})
    outcome, _ = strict.outcome_for(record("charge:v1:order-1"))
    assert outcome is Outcome.UNRESOLVED


def test_two_intents_for_one_key_is_an_error_not_a_completion(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    """The duplicate already happened. Completing would bury it."""
    make_unknown(engine, "charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    twin = dict(fake.intents[0], id="pi_2")
    fake.intents.append(twin)

    with pytest.raises(DuplicateChargeError, match="pi_1, pi_2"):
        StripeReconciler(client.v1.payment_intents).outcome_for(record("charge:v1:order-1"))

    (step,) = engine.plan_reconciliation(StripeReconciler(client.v1.payment_intents)).steps
    assert step.action is Action.ERROR
    assert "DuplicateChargeError" in (step.error or "")


def test_a_namespaced_engine_reconciles_with_its_namespace(fake: FakeStripe, client: Any) -> None:
    """`unresolved()` strips the namespace; Stripe has the key with it."""
    engine = Idempotent(MemoryStore(), namespace="merchant-a")
    make_unknown(engine, "charge:v1:1001", lambda: charge_with_adapter(client, "1001"))

    unscoped = engine.plan_reconciliation(StripeReconciler(client.v1.payment_intents))
    assert unscoped.steps[0].outcome is Outcome.UNRESOLVED

    scoped = engine.plan_reconciliation(
        StripeReconciler(client.v1.payment_intents, namespace=engine.namespace)
    )
    assert scoped.steps[0].outcome is Outcome.APPLIED


def test_the_response_can_be_shaped(fake: FakeStripe, client: Any, engine: Idempotent) -> None:
    """What a replay returns should match what the effect returned, not the whole intent."""
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    reconciler = StripeReconciler(
        client.v1.payment_intents, response=lambda pi: {"id": pi.id, "status": pi.status}
    )
    _, response = reconciler.outcome_for(record("charge:v1:order-1"))
    assert response == {"id": "pi_1", "status": "succeeded"}


def test_the_default_response_is_plain_json(
    fake: FakeStripe, client: Any, engine: Idempotent
) -> None:
    engine.run("charge:v1:order-1", lambda: charge_with_adapter(client, "order-1"))
    _, response = StripeReconciler(client.v1.payment_intents).outcome_for(
        record("charge:v1:order-1")
    )
    assert json.loads(json.dumps(response)) == response
    assert response["metadata"][METADATA_FIELD] == "charge:v1:order-1"


def test_any_service_with_search_works() -> None:
    """No stripe import in the adapter: an older SDK, or a wrapper, only needs `search`."""

    class Intent(dict):  # type: ignore[type-arg]
        def __getattr__(self, name: str) -> Any:
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name) from None

    class Service:
        def __init__(self) -> None:
            self.params: list[Any] = []

        def search(self, params: Any, options: Any = None) -> Any:
            self.params.append(params)
            return Intent(data=[Intent(id="pi_9", status="succeeded")])

    service = Service()
    outcome, response = StripeReconciler(service).outcome_for(record("k"))
    assert outcome is Outcome.APPLIED
    assert response == {"id": "pi_9", "status": "succeeded"}
    assert service.params == [{"query": f"metadata['{METADATA_FIELD}']:'k'", "limit": 2}]


def test_the_async_engine_restores_the_key_within_the_same_task() -> None:
    """asyncio.run copies the context, so the leak to check for is inside one task."""
    engine = AsyncIdempotent(MemoryStore())
    seen: list[str | None] = []

    async def inner() -> None:
        seen.append(justonce.current_key())

    async def outer() -> None:
        await engine.run("inner", inner)
        seen.append(justonce.current_key())

    async def main() -> None:
        await engine.run("outer", outer)
        seen.append(justonce.current_key())

    asyncio.run(main())
    assert seen == ["inner", "outer", None]
