"""`Idempotency-Key` middleware for ASGI apps (#10).

The load-bearing tests here are the ones about what is *not* stored: a 5xx must
not be cached, and a header outside `store_headers` must not reach the ledger.
Both are places where a middleware that merely looks correct hands the next
caller something that belongs to the first one.
"""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.testclient import TestClient
from starlette.requests import Request

from justonce.integrations.asgi import IdempotencyMiddleware
from justonce.keys import operation_key
from justonce.stores import MemoryStore


def build(**options):
    """A FastAPI app counting how often each endpoint really ran."""
    calls = {"charge": 0, "flaky": 0, "read": 0, "cookie": 0}
    api = FastAPI()

    @api.post("/charge")
    def charge(body: dict):
        calls["charge"] += 1
        return {"charge_id": f"ch_{calls['charge']}", "amount": body.get("amount")}

    @api.post("/flaky")
    def flaky():
        calls["flaky"] += 1
        if calls["flaky"] == 1:
            raise HTTPException(status_code=500, detail="provider timeout")
        return {"ok": True, "attempt": calls["flaky"]}

    @api.post("/cookie")
    def cookie(response: Response):
        calls["cookie"] += 1
        response.set_cookie("session", "super-secret")
        return {"ok": True}

    @api.get("/read")
    def read():
        calls["read"] += 1
        return {"calls": calls["read"]}

    options.setdefault("store", MemoryStore())
    return TestClient(IdempotencyMiddleware(api, **options)), calls


def post(client, path="/charge", key="k1", json=None):
    headers = {"Idempotency-Key": key} if key else {}
    return client.post(path, json=json if json is not None else {"amount": 100}, headers=headers)


def test_a_repeated_key_replays_the_first_response_without_rerunning():
    client, calls = build()

    first = post(client)
    second = post(client)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() == {"charge_id": "ch_1", "amount": 100}
    assert calls["charge"] == 1
    assert second.headers.get("idempotent-replay") == "true"
    assert "idempotent-replay" not in first.headers


def test_different_keys_are_different_operations():
    client, calls = build()

    assert post(client, key="k1").json()["charge_id"] == "ch_1"
    assert post(client, key="k2").json()["charge_id"] == "ch_2"
    assert calls["charge"] == 2


def test_one_key_on_two_routes_is_two_operations():
    client, calls = build()

    post(client, path="/charge", key="shared")
    post(client, path="/flaky", key="shared")

    assert calls["charge"] == 1
    assert calls["flaky"] == 1


def test_a_server_error_is_not_cached_so_the_retry_runs():
    client, calls = build()

    first = post(client, path="/flaky")
    second = post(client, path="/flaky")

    assert first.status_code == 500
    assert second.status_code == 200
    assert second.json() == {"ok": True, "attempt": 2}
    assert calls["flaky"] == 2
    # The successful retry is what gets recorded, so a third call replays it.
    assert post(client, path="/flaky").json() == {"ok": True, "attempt": 2}
    assert calls["flaky"] == 2


def test_the_same_key_with_a_different_body_is_refused():
    client, calls = build()

    post(client, json={"amount": 100})
    clash = post(client, json={"amount": 999})

    assert clash.status_code == 422
    assert calls["charge"] == 1


def test_set_cookie_is_neither_stored_nor_replayed():
    store = MemoryStore()
    client, _ = build(store=store)

    first = client.post("/cookie", headers={"Idempotency-Key": "c1"})
    second = client.post("/cookie", headers={"Idempotency-Key": "c1"})

    assert first.status_code == second.status_code == 200
    assert "session" in first.headers.get("set-cookie", "")
    # The replay must not hand the second caller the first caller's session.
    assert "super-secret" not in str(second.headers)

    # And it is absent because it was never written, not because the replay
    # path happened to drop it: read the ledger itself.
    record = store.lookup(operation_key("http", "POST", "/cookie", "c1"))
    assert record is not None, "the request should have been recorded"
    assert "super-secret" not in json.dumps(record.response)
    assert [name for name, _ in record.response["headers"]] == ["content-type"]


def test_an_unkeyed_request_passes_straight_through_by_default():
    client, calls = build()

    assert post(client, key=None).json()["charge_id"] == "ch_1"
    assert post(client, key=None).json()["charge_id"] == "ch_2"
    assert calls["charge"] == 2


def test_require_rejects_an_unkeyed_request():
    client, calls = build(require=True)

    response = post(client, key=None)

    assert response.status_code == 400
    assert "Idempotency-Key" in response.json()["detail"]
    assert calls["charge"] == 0


def test_an_empty_key_is_not_a_key():
    client, calls = build(require=True)

    assert post(client, key="   ").status_code == 400
    assert calls["charge"] == 0


def test_safe_methods_are_untouched():
    client, calls = build()

    # With a key, so this fails if GET is merely passing through for want of a
    # header rather than because the method is excluded.
    headers = {"Idempotency-Key": "same"}
    assert client.get("/read", headers=headers).json() == {"calls": 1}
    assert client.get("/read", headers=headers).json() == {"calls": 2}
    assert calls["read"] == 2


def test_should_handle_scopes_the_middleware_by_path():
    client, calls = build(should_handle=lambda scope: scope["path"].startswith("/charge"))

    # /cookie, not /flaky: a route that always succeeds, so "it ran twice" can
    # only mean the middleware left it alone. /flaky's 500 is not cached, which
    # would let it run twice either way and prove nothing.
    client.post("/cookie", headers={"Idempotency-Key": "s"})
    client.post("/cookie", headers={"Idempotency-Key": "s"})
    post(client, path="/charge", key="s")
    post(client, path="/charge", key="s")

    assert calls["cookie"] == 2
    assert calls["charge"] == 1


def test_content_type_survives_a_replay():
    client, _ = build()

    post(client)
    replay = post(client)

    assert replay.headers["content-type"] == "application/json"


def test_store_and_engine_are_mutually_exclusive():
    with pytest.raises(ValueError, match="exactly one"):
        IdempotencyMiddleware(FastAPI())


# -- the key is scoped to the caller ------------------------------------------
#
# Every test asserts on who the handler ran for. The failure guarded against is
# the second user receiving the first user's response without the handler
# running for them at all.


def build_with_auth(**options):
    """Starlette's AuthenticationMiddleware outside, so it runs first.

    `X-User: alice` authenticates as alice. No header is an unauthenticated
    user, which Starlette still puts in `scope["user"]`.
    """
    from starlette.authentication import (
        AuthCredentials,
        AuthenticationBackend,
        SimpleUser,
    )
    from starlette.middleware.authentication import AuthenticationMiddleware

    class HeaderBackend(AuthenticationBackend):
        async def authenticate(self, conn):
            name = conn.headers.get("x-user")
            if not name:
                return None
            return AuthCredentials(["authenticated"]), SimpleUser(name)

    ran = []
    api = FastAPI()

    @api.post("/orders")
    def order(request: Request):
        who = request.user.display_name if request.user.is_authenticated else "anon"
        ran.append(who)
        return {"order": f"ord_{who}"}

    options.setdefault("store", MemoryStore())
    inner = IdempotencyMiddleware(api, **options)
    return TestClient(AuthenticationMiddleware(inner, backend=HeaderBackend())), ran


def order(client, user=None, key="1", **extra):
    headers = {"Idempotency-Key": key, **extra}
    if user is not None:
        headers["X-User"] = user
    return client.post("/orders", json={"sku": "A"}, headers=headers)


def test_two_users_with_the_same_key_and_body_each_get_their_own():
    client, ran = build_with_auth()

    alice = order(client, "alice")
    bob = order(client, "bob")

    assert alice.json() == {"order": "ord_alice"}
    # Unscoped, this was alice's order handed to bob, and bob's handler never ran.
    assert bob.json() == {"order": "ord_bob"}
    assert "idempotent-replay" not in bob.headers
    assert ran == ["alice", "bob"]


def test_the_same_user_repeating_a_key_still_gets_a_replay():
    client, ran = build_with_auth()

    order(client, "alice")
    again = order(client, "alice")

    assert again.headers["idempotent-replay"] == "true"
    assert ran == ["alice"]


def test_an_unauthenticated_user_is_scoped_as_anon():
    store = MemoryStore()
    client, ran = build_with_auth(store=store)

    order(client)
    again = order(client)

    assert again.headers["idempotent-replay"] == "true"
    assert ran == ["anon"]
    assert store.lookup(operation_key("http-scoped", "anon", "POST", "/orders", "1")) is not None


def test_without_a_user_in_scope_the_key_is_spelled_as_before():
    # A retry that straddles the upgrade must find the record its first attempt
    # wrote, so an app with no auth middleware keeps its keys.
    store = MemoryStore()
    client, _ = build(store=store)

    post(client, key="k1")

    assert store.lookup(operation_key("http", "POST", "/charge", "k1")) is not None


def test_a_custom_scope_keeps_api_keys_apart():
    def by_api_key(scope):
        for name, value in scope["headers"]:
            if name == b"x-api-key":
                return f"key-{value.decode()}"
        return None

    client, ran = build_with_auth(user_scope=by_api_key)

    order(client, key="1", **{"X-Api-Key": "a"})
    other = order(client, key="1", **{"X-Api-Key": "b"})

    assert "idempotent-replay" not in other.headers
    assert ran == ["anon", "anon"]


def test_an_unscoped_caller_cannot_spell_a_scoped_key():
    # The scope function returns None for requests without an API key, and the
    # client chooses the supplied key, ':' included. If a scoped key were the
    # unscoped key with the scope as one more part, `key-a:1` sent without an
    # API key would land on API key a's record for `1`.
    def by_api_key(scope):
        for name, value in scope["headers"]:
            if name == b"x-api-key":
                return f"key-{value.decode()}"
        return None

    client, ran = build_with_auth(user_scope=by_api_key)

    order(client, key="1", **{"X-Api-Key": "a"})
    probe = order(client, key="key-a:1")

    assert "idempotent-replay" not in probe.headers
    assert len(ran) == 2


def test_user_scope_none_turns_scoping_off():
    client, ran = build_with_auth(user_scope=None)

    order(client, "alice")
    bob = order(client, "bob")

    assert bob.headers["idempotent-replay"] == "true"
    assert ran == ["alice"]


def test_a_four_argument_key_is_handed_the_scope():
    store = MemoryStore()
    seen = []

    def key(method, path, scope, supplied):
        seen.append(scope)
        return operation_key("orders", scope, supplied)

    client, _ = build_with_auth(store=store, key=key)
    order(client, "alice")

    assert seen == ["user:alice"]
    assert store.lookup(operation_key("orders", "user:alice", "1")) is not None


def test_a_three_argument_key_still_works_and_warns():
    store = MemoryStore()
    with pytest.warns(DeprecationWarning, match="scope"):
        client, _ = build_with_auth(store=store, key=lambda m, p, supplied: f"legacy:{supplied}")

    order(client, "alice")

    assert store.lookup("legacy:1") is not None


def test_a_key_taking_star_args_is_called_with_the_scope():
    store = MemoryStore()
    client, _ = build_with_auth(store=store, key=lambda *parts: "|".join(map(str, parts)))

    order(client, "alice")

    assert store.lookup("POST|/orders|user:alice|1") is not None


def test_starlette_user_scope_prefers_identity_over_display_name():
    from justonce.integrations.asgi import starlette_user_scope

    class WithIdentity:
        is_authenticated = True
        identity = "u-42"
        display_name = "Alice"

    assert starlette_user_scope({"user": WithIdentity()}) == "user:u-42"
    assert starlette_user_scope({}) is None


def test_an_authenticated_user_without_an_identity_is_refused():
    from justonce.integrations.asgi import starlette_user_scope

    class Nameless:
        is_authenticated = True
        display_name = ""

        @property
        def identity(self):
            raise NotImplementedError

    # Falling back to "anon" would put every such user on one scope.
    with pytest.raises(ValueError, match="identity"):
        starlette_user_scope({"user": Nameless()})


def test_a_key_whose_signature_cannot_be_read_is_called_with_the_scope():
    from justonce.integrations._scoping import resolve_key

    # `max` has no introspectable signature. It is taken as the documented
    # four-argument shape rather than refused or wrapped.
    assert resolve_key(max) is max
