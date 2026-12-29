"""Django views deduplicated by `Idempotency-Key`.

Every test that claims a replay asserts on a side-effect counter as well as the
response, because "the second POST did not run the view again" is the property,
and a response body can look right while the view ran twice.

The views are called through Django's `RequestFactory` with the real request
and response classes, so `request.body`, `TemplateResponse` rendering and the
multipart stream behave exactly as they do under a server.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

django = pytest.importorskip("django", reason="pip install justonce[django]")

from django.conf import settings  # noqa: E402

# The same settings test_django_store.py configures. Django can be configured
# once per process, so whichever module is imported first wins and both have to
# be content with the result.
if not settings.configured:
    _TMP = Path(tempfile.mkdtemp(prefix="justonce-django-"))
    settings.configure(
        DATABASES={
            "default": {
                "ENGINE": "django.db.backends.sqlite3",
                "NAME": str(_TMP / "default.sqlite3"),
                "OPTIONS": {"timeout": 20},
            },
            "effects": {
                "ENGINE": "django.db.backends.sqlite3",
                "NAME": str(_TMP / "effects.sqlite3"),
                "OPTIONS": {"timeout": 20},
            },
        },
        INSTALLED_APPS=[],
        USE_TZ=True,
    )
    django.setup()

from django.http import (  # noqa: E402
    FileResponse,
    HttpResponse,
    JsonResponse,
    StreamingHttpResponse,
)
from django.middleware.csrf import CsrfViewMiddleware  # noqa: E402
from django.template import engines  # noqa: E402
from django.template.response import SimpleTemplateResponse  # noqa: E402
from django.test import AsyncRequestFactory, RequestFactory, override_settings  # noqa: E402
from django.utils.decorators import method_decorator  # noqa: E402
from django.views import View  # noqa: E402

import justonce  # noqa: E402
from justonce import AsyncIdempotent, Idempotent, OnInFlight  # noqa: E402
from justonce.integrations.django import REPLAY_HEADER, idempotent_view, user_scope  # noqa: E402
from justonce.keys import fingerprint, operation_key  # noqa: E402
from justonce.stores import MemoryStore  # noqa: E402

TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates"}]

rf = RequestFactory()
arf = AsyncRequestFactory()


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


def _post(path: str = "/charges", key: str | None = "k1", body: str = '{"amount": 500}',
          user: Any = None) -> Any:
    headers = {"Idempotency-Key": key} if key is not None else {}
    request = rf.post(path, data=body, content_type="application/json", headers=headers)
    if user is not None:
        request.user = user
    return request


def _user(pk: int) -> Any:
    return SimpleNamespace(pk=pk, is_authenticated=True)


class TestReplay:
    def test_a_repeat_is_answered_from_the_ledger_without_running_the_view(
        self, engine: Idempotent
    ) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return JsonResponse({"id": f"ch_{len(ran)}"}, status=201)

        first = charge(_post())
        second = charge(_post())

        assert ran == [1]
        assert first.status_code == second.status_code == 201
        assert first.content == second.content == b'{"id": "ch_1"}'
        assert second[REPLAY_HEADER] == "true"
        assert REPLAY_HEADER not in first
        assert second["Content-Type"] == "application/json"

    def test_a_different_key_is_a_different_operation(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok", status=201)

        charge(_post(key="a"))
        charge(_post(key="b"))
        assert ran == [1, 1]

    def test_binary_bodies_replay_byte_for_byte(self, engine: Idempotent) -> None:
        pdf = bytes(range(256)) * 4

        @idempotent_view(engine=engine)
        def invoice(request: Any) -> Any:
            return HttpResponse(pdf, content_type="application/pdf")

        invoice(_post())
        replay = invoice(_post())
        assert replay.content == pdf
        assert replay["Content-Type"] == "application/pdf"

    def test_a_view_that_forgot_an_await_is_not_run_again(self, engine: Idempotent) -> None:
        """It may have charged before it returned the coroutine, so the key is not released."""
        ran: list[int] = []

        async def write_audit() -> None: ...

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return write_audit()

        with pytest.raises(TypeError, match="returned a coroutine"):
            charge(_post())
        assert charge(_post()).status_code == 409
        assert ran == [1]

    def test_the_engine_is_the_configured_one_by_default(self) -> None:
        store = MemoryStore()
        justonce.configure(store)
        ran: list[int] = []

        @idempotent_view
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        charge(_post())
        charge(_post())
        assert ran == [1]
        assert store.lookup(operation_key("http", "POST", "/charges", "anon", "k1"))

    def test_the_engine_is_looked_up_per_request_not_at_import(self) -> None:
        """So `configure()` in `AppConfig.ready()`, after views are imported, works."""

        @idempotent_view
        def charge(request: Any) -> Any:
            return HttpResponse("ok")

        later = MemoryStore()
        justonce.configure(later)
        charge(_post())
        assert later.lookup(operation_key("http", "POST", "/charges", "anon", "k1"))


class TestUserScope:
    def test_two_users_sending_the_same_key_do_not_share_a_record(
        self, engine: Idempotent
    ) -> None:
        """The leak this exists to stop: user 2 handed user 1's receipt."""
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(request.user.pk)
            return JsonResponse({"receipt_for": request.user.pk})

        first = charge(_post(user=_user(1)))
        second = charge(_post(user=_user(2)))

        assert ran == [1, 2]
        assert first.content == b'{"receipt_for": 1}'
        assert second.content == b'{"receipt_for": 2}'
        assert REPLAY_HEADER not in second

    def test_one_user_repeating_a_key_is_still_a_replay(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        charge(_post(user=_user(7)))
        charge(_post(user=_user(7)))
        assert ran == [1]

    def test_the_scope_names_the_user_or_says_anon(self) -> None:
        assert user_scope(_user(42)) == "user:42"
        assert user_scope(SimpleNamespace(pk=None, is_authenticated=False)) == "anon"
        assert user_scope(None) == "anon"

    def test_a_custom_key_replaces_the_default(self, engine: Idempotent) -> None:
        seen: list[tuple[str, str]] = []

        def by_tenant(request: Any, scope: str, supplied: str) -> str:
            seen.append((scope, supplied))
            return operation_key("tenant", request.headers["X-Tenant"], supplied)

        @idempotent_view(engine=engine, key=by_tenant)
        def charge(request: Any) -> Any:
            return HttpResponse("ok")

        request = _post(user=_user(3))
        request.META["HTTP_X_TENANT"] = "acme"
        charge(request)
        assert seen == [("user:3", "k1")]
        assert engine.lookup(operation_key("tenant", "acme", "k1"))


class TestWhatIsNotRecorded:
    def test_a_server_error_is_not_cached_so_the_retry_runs(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def flaky(request: Any) -> Any:
            ran.append(1)
            return JsonResponse({"error": "upstream"}, status=502)

        assert flaky(_post()).status_code == 502
        assert flaky(_post()).status_code == 502
        assert ran == [1, 1]
        assert engine.lookup(operation_key("http", "POST", "/charges", "anon", "k1")) is None

    def test_a_raising_view_releases_the_claim(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def boom(request: Any) -> Any:
            ran.append(1)
            if len(ran) == 1:
                raise RuntimeError("provider timeout")
            return HttpResponse("ok", status=201)

        with pytest.raises(RuntimeError):
            boom(_post())
        assert boom(_post()).status_code == 201
        assert ran == [1, 1]

    def test_a_streamed_response_is_passed_through_and_the_claim_released(
        self, engine: Idempotent
    ) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def export(request: Any) -> Any:
            ran.append(1)
            return StreamingHttpResponse(iter([b"a,b\n", b"1,2\n"]))

        response = export(_post())
        assert b"".join(response.streaming_content) == b"a,b\n1,2\n"
        export(_post())
        assert ran == [1, 1]
        assert engine.lookup(operation_key("http", "POST", "/charges", "anon", "k1")) is None

    def test_a_file_response_is_not_drained(self, engine: Idempotent, tmp_path: Path) -> None:
        path = tmp_path / "statement.csv"
        path.write_bytes(b"x" * 10_000)

        @idempotent_view(engine=engine)
        def download(request: Any) -> Any:
            return FileResponse(path.open("rb"))

        response = download(_post())
        assert b"".join(response.streaming_content) == b"x" * 10_000

    def test_a_cookie_the_view_sets_is_sent_once_and_never_replayed(
        self, engine: Idempotent
    ) -> None:
        @idempotent_view(engine=engine)
        def login_ish(request: Any) -> Any:
            response = JsonResponse({"ok": True}, status=201)
            response.set_cookie("session", "secret-for-the-first-caller")
            response["X-Request-Id"] = "req-1"
            return response

        first = login_ish(_post())
        second = login_ish(_post())
        assert first.cookies["session"].value == "secret-for-the-first-caller"
        assert first["X-Request-Id"] == "req-1"
        assert "session" not in second.cookies
        assert "X-Request-Id" not in second
        stored = engine.lookup(operation_key("http", "POST", "/charges", "anon", "k1"))
        assert stored is not None
        assert "secret" not in str(stored.response)

    def test_store_headers_chooses_what_survives_a_replay(self, engine: Idempotent) -> None:
        @idempotent_view(engine=engine, store_headers=("Content-Type", "Location"))
        def create(request: Any) -> Any:
            response = HttpResponse(status=201)
            response["Location"] = "/charges/ch_1"
            return response

        create(_post())
        assert create(_post())["Location"] == "/charges/ch_1"

    def test_no_content_type_is_invented_when_it_was_not_kept(self, engine: Idempotent) -> None:
        """Django defaults to text/html; a replay must not claim that for JSON."""

        @idempotent_view(engine=engine, store_headers=())
        def create(request: Any) -> Any:
            return JsonResponse({"id": 1}, status=201)

        create(_post())
        replay = create(_post())
        assert "Content-Type" not in replay
        assert replay.content == b'{"id": 1}'

    def test_cacheable_decides_which_statuses_are_recorded(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine, cacheable=lambda status: status < 400)
        def declined(request: Any) -> Any:
            ran.append(1)
            return JsonResponse({"error": "card declined"}, status=402)

        declined(_post())
        declined(_post())
        assert ran == [1, 1]


class TestTemplateResponse:
    @override_settings(TEMPLATES=TEMPLATES)
    def test_a_template_response_is_rendered_and_recorded(self, engine: Idempotent) -> None:
        """Django renders it after the view returns, too late to read it."""
        engines._engines = {}  # type: ignore[attr-defined]
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def receipt(request: Any) -> Any:
            ran.append(1)
            template = engines["django"].from_string("charged {{ amount }}")
            return SimpleTemplateResponse(template, {"amount": 500}, status=201)

        first = receipt(_post())
        second = receipt(_post())
        assert ran == [1]
        assert first.is_rendered
        assert first.content == second.content == b"charged 500"
        # The handler renders again after the view; that must be a no-op.
        assert first.render().content == b"charged 500"


class TestPayloadCheck:
    def test_the_same_key_with_a_different_body_is_refused(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok", status=201)

        charge(_post(body='{"amount": 500}'))
        refused = charge(_post(body='{"amount": 9000}'))
        assert refused.status_code == 422
        assert refused["Content-Type"] == "application/json"
        assert ran == [1]

    def test_a_multipart_body_already_read_by_csrf_middleware_still_works(
        self, engine: Idempotent
    ) -> None:
        """`request.body` raises once the multipart stream has been parsed.

        `CsrfViewMiddleware` parses it for a form post whose token is in the
        form, which is every ordinary upload form.
        """
        ran: list[str] = []

        @idempotent_view(engine=engine)
        def upload(request: Any) -> Any:
            ran.append(request.FILES["doc"].read().decode())
            return HttpResponse("stored", status=201)

        def request_with(content: bytes) -> Any:
            from django.core.files.uploadedfile import SimpleUploadedFile

            request = rf.post(
                "/upload",
                data={"doc": SimpleUploadedFile("kyc.txt", content), "note": "id"},
                headers={"Idempotency-Key": "u1"},
            )
            request.POST  # what CsrfViewMiddleware.process_view does  # noqa: B018
            with pytest.raises(django.http.request.RawPostDataException):
                request.body  # noqa: B018
            return request

        assert upload(request_with(b"passport")).status_code == 201
        assert upload(request_with(b"passport"))[REPLAY_HEADER] == "true"
        assert upload(request_with(b"forged")).status_code == 422
        # The view read the whole file: the digest left it rewound.
        assert ran == ["passport"]

    def test_real_csrf_middleware_then_the_view(self, engine: Idempotent) -> None:
        """The same, with Django's own middleware doing the reading."""
        from django.core.files.uploadedfile import SimpleUploadedFile

        @idempotent_view(engine=engine)
        def upload(request: Any) -> Any:
            return HttpResponse(request.FILES["doc"].read(), status=201)

        request = rf.post(
            "/upload",
            data={"doc": SimpleUploadedFile("a.txt", b"payload"), "csrfmiddlewaretoken": "x" * 32},
            headers={"Idempotency-Key": "u2"},
        )
        request.COOKIES[settings.CSRF_COOKIE_NAME] = "x" * 32
        middleware = CsrfViewMiddleware(lambda r: HttpResponse())
        assert middleware.process_view(request, upload, (), {}) is None
        assert upload(request).content == b"payload"


class TestHeaderHandling:
    def test_a_missing_key_is_refused_by_default(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        refused = charge(_post(key=None))
        assert refused.status_code == 400
        assert b"Idempotency-Key header is required" in refused.content
        assert ran == []

    def test_the_error_names_the_header_as_configured(self, engine: Idempotent) -> None:
        @idempotent_view(engine=engine, header="X-Request-Key")
        def charge(request: Any) -> Any:
            return HttpResponse("ok")

        assert b"X-Request-Key header is required" in charge(_post(key=None)).content

    def test_require_false_runs_an_unkeyed_request_unguarded(self, engine: Idempotent) -> None:
        ran: list[int] = []

        @idempotent_view(engine=engine, require=False)
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        charge(_post(key=None))
        charge(_post(key=None))
        assert ran == [1, 1]

    def test_an_empty_header_is_not_a_key(self, engine: Idempotent) -> None:
        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            return HttpResponse("ok")

        assert charge(_post(key="")).status_code == 400

    def test_a_key_held_in_flight_is_answered_with_409(self) -> None:
        store = MemoryStore()
        engine = Idempotent(store, on_in_flight=OnInFlight.RAISE)
        key = operation_key("http", "POST", "/charges", "anon", "k1")
        store.claim(key, fingerprint({"body": "eyJhbW91bnQiOiA1MDB9"}), 60)
        ran: list[int] = []

        @idempotent_view(engine=engine)
        def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        response = charge(_post())
        assert response.status_code == 409
        assert ran == []


class TestDecoratorShape:
    def test_the_view_keeps_its_name(self) -> None:
        @idempotent_view
        def create_charge(request: Any) -> Any:
            return HttpResponse()

        assert create_charge.__name__ == "create_charge"

    def test_a_class_based_view_through_method_decorator(self, engine: Idempotent) -> None:
        ran: list[int] = []

        class Charges(View):
            @method_decorator(idempotent_view(engine=engine))
            def post(self, request: Any) -> Any:
                ran.append(1)
                return HttpResponse("created", status=201)

        view = Charges.as_view()
        view(_post())
        assert view(_post())[REPLAY_HEADER] == "true"
        assert ran == [1]

    def test_an_async_engine_on_a_sync_view_is_refused_at_decoration(self) -> None:
        with pytest.raises(TypeError, match="sync but engine= is AsyncIdempotent"):

            @idempotent_view(engine=AsyncIdempotent(MemoryStore()))
            def charge(request: Any) -> Any:
                return HttpResponse()

    def test_a_sync_engine_on_an_async_view_is_refused_at_decoration(
        self, engine: Idempotent
    ) -> None:
        with pytest.raises(TypeError, match="async"):

            @idempotent_view(engine=engine)
            async def charge(request: Any) -> Any:
                return HttpResponse()


class TestAsyncViews:
    def test_an_async_view_runs_once(self) -> None:
        engine = AsyncIdempotent(MemoryStore())
        ran: list[int] = []

        @idempotent_view(engine=engine)
        async def charge(request: Any) -> Any:
            ran.append(1)
            await asyncio.sleep(0)
            return JsonResponse({"id": "ch_1"}, status=201)

        assert asyncio.iscoroutinefunction(charge)

        async def twice() -> tuple[Any, Any]:
            def request() -> Any:
                return arf.post("/charges", data="{}", content_type="application/json",
                                headers={"Idempotency-Key": "a1"})
            return await charge(request()), await charge(request())

        first, second = asyncio.run(twice())
        assert ran == [1]
        assert first.content == second.content
        assert second[REPLAY_HEADER] == "true"

    def test_an_async_view_scopes_by_user_through_auser(self) -> None:
        """`request.user` may hit the database, which Django forbids here."""
        engine = AsyncIdempotent(MemoryStore())
        ran: list[int] = []

        @idempotent_view(engine=engine)
        async def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        async def as_user(pk: int) -> Any:
            request = arf.post("/charges", data="{}", content_type="application/json",
                               headers={"Idempotency-Key": "a1"})

            async def auser() -> Any:
                return _user(pk)

            request.auser = auser
            return await charge(request)

        async def scenario() -> None:
            await as_user(1)
            await as_user(2)
            await as_user(1)

        asyncio.run(scenario())
        assert ran == [1, 1]

    def test_an_async_view_without_auser_reads_user_in_a_thread(self) -> None:
        """Django before 5.0 has no `auser`."""
        engine = AsyncIdempotent(MemoryStore())
        ran: list[int] = []

        @idempotent_view(engine=engine)
        async def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        class Request:
            """Just what the wrapper reads, with no `auser`."""

            def __init__(self, pk: int) -> None:
                inner = arf.post("/charges", data="{}", content_type="application/json",
                                 headers={"Idempotency-Key": "a1"})
                self.headers = inner.headers
                self.method = inner.method
                self.path = inner.path
                self.body = inner.body
                self.user = _user(pk)

        async def scenario() -> None:
            await charge(Request(1))
            await charge(Request(2))
            await charge(Request(2))

        asyncio.run(scenario())
        assert ran == [1, 1]

    def test_an_async_view_with_no_user_at_all_is_anon(self) -> None:
        store = MemoryStore()
        engine = AsyncIdempotent(store)

        @idempotent_view(engine=engine)
        async def charge(request: Any) -> Any:
            return HttpResponse("ok")

        class Request:
            def __init__(self) -> None:
                inner = arf.post("/charges", data="{}", content_type="application/json",
                                 headers={"Idempotency-Key": "a1"})
                self.headers = inner.headers
                self.method = inner.method
                self.path = inner.path
                self.body = inner.body

        asyncio.run(charge(Request()))
        assert store.lookup(operation_key("http", "POST", "/charges", "anon", "a1"))

    def test_an_async_view_uses_the_configured_async_engine(self) -> None:
        store = MemoryStore()
        justonce.configure_async(store)
        ran: list[int] = []

        @idempotent_view
        async def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        def request() -> Any:
            return arf.post("/charges", data="{}", content_type="application/json",
                            headers={"Idempotency-Key": "a2"})

        async def twice() -> None:
            await charge(request())
            await charge(request())

        asyncio.run(twice())
        assert ran == [1]

    def test_async_errors_map_like_sync_ones(self) -> None:
        engine = AsyncIdempotent(MemoryStore())

        @idempotent_view(engine=engine)
        async def charge(request: Any) -> Any:
            return HttpResponse("ok")

        @idempotent_view(engine=engine)
        async def stream(request: Any) -> Any:
            return StreamingHttpResponse(iter([b"x"]))

        def request(body: str, key: str | None = "a3") -> Any:
            headers = {"Idempotency-Key": key} if key else {}
            return arf.post("/charges", data=body, content_type="application/json",
                            headers=headers)

        async def scenario() -> list[int]:
            return [
                (await charge(request('{"a": 1}'))).status_code,
                (await charge(request('{"a": 2}'))).status_code,
                (await charge(request("{}", key=None))).status_code,
                (await stream(request("{}", key="s1"))).status_code,
            ]

        assert asyncio.run(scenario()) == [200, 422, 400, 200]

    def test_async_require_false_and_in_flight(self) -> None:
        store = MemoryStore()
        engine = AsyncIdempotent(store)
        ran: list[int] = []

        @idempotent_view(engine=engine, require=False)
        async def charge(request: Any) -> Any:
            ran.append(1)
            return HttpResponse("ok")

        key = operation_key("http", "POST", "/charges", "anon", "held")
        store.claim(key, fingerprint({"body": "e30="}), 60)

        def request(key: str | None) -> Any:
            headers = {"Idempotency-Key": key} if key else {}
            return arf.post("/charges", data="{}", content_type="application/json",
                            headers=headers)

        async def scenario() -> list[int]:
            return [
                (await charge(request(None))).status_code,
                (await charge(request("held"))).status_code,
            ]

        assert asyncio.run(scenario()) == [200, 409]
        assert ran == [1]
