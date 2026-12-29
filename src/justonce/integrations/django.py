"""Django views, deduplicated by their `Idempotency-Key` header.

    from django.views.decorators.http import require_POST
    from justonce.integrations.django import idempotent_view

    @require_POST
    @idempotent_view
    def create_charge(request):
        charge = payments.charge(request.POST["order"])
        return JsonResponse({"id": charge.id}, status=201)

The engine is whatever `justonce.configure` set, looked up when a request
arrives rather than at import, so configuring it in `AppConfig.ready()` works.
Pass ``engine=`` to use a specific one. `async def` views are guarded by the
async engine (`justonce.configure_async`).

Opt-in per view, as in the Flask integration, and for the same reasons: a
decorated view is an explicit statement that *this* endpoint is not safe to run
twice, so a missing header is a ``400`` by default, and ``require=False`` exists
for the migration where clients have not started sending one yet.

Four things here are Django's own, and each one breaks the obvious version.

**The key is scoped to the user.** Clients pick idempotency keys, and two
clients can pick the same one. Two signed-in users who both send
``Idempotency-Key: 1`` with the same body to the same endpoint would otherwise
share a record, and the second would be handed the first one's response:
someone else's order number, receipt or card summary. The default key includes
the authenticated user's primary key, or ``anon`` when there is no user. Pass
``key=`` to scope by tenant or anything else.

**A `TemplateResponse` is rendered before it is recorded.** Django renders it
after the view returns, so at the point a decorator sees it there is no content
yet, and reading it raises. It is rendered inside the effect, so a template
error releases the claim like any other failure.

**A multipart body may already have been read.** `CsrfViewMiddleware` reads
``request.POST`` on a form post that carries its token in the form rather than
a header, and for ``multipart/form-data`` that consumes the stream, after which
``request.body`` raises. The payload check then fingerprints the parsed form
and every uploaded file's bytes instead, so a decorated upload view neither
breaks nor loses the check that catches a key reused for a different upload.

**Streaming responses are not recorded.** A `StreamingHttpResponse` or
`FileResponse` cannot be read without draining what the client is about to be
sent. It is returned untouched and the claim is released, so a retry runs the
view again rather than replaying nothing.

As everywhere else in justonce: a ``5xx`` is not recorded, so the client's retry
runs; only ``store_headers`` (``content-type`` by default) are written to the
ledger, so a cookie set by the view is never handed to the next caller of the
key; and the first, non-replayed response goes back exactly as the view built
it. A replay carries ``Idempotent-Replay: true``.

With ``ATOMIC_REQUESTS`` and a `DjangoStore` on the same alias, the claim and
the record commit or roll back with the view's transaction. That is right when
the effect is a write to that database and wrong when it is a call to someone
else's API; the README's "Django: the transaction trap" section covers it.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import inspect
from collections.abc import Iterable
from typing import Any, Callable, cast

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.http.request import RawPostDataException

from .._unfinished import is_async as calls_async
from .._unfinished import name_of
from ..asyncio import AsyncIdempotent, get_default_async
from ..core import Idempotent
from ..errors import KeyReuseError, OperationInFlightError
from ..keys import operation_key

__all__ = ["REPLAY_HEADER", "idempotent_view", "user_scope"]

#: Set on a response that came from the ledger rather than from the view. The
#: same spelling the Flask and ASGI integrations use.
REPLAY_HEADER = "Idempotent-Replay"

KeyFunction = Callable[[HttpRequest, str, str], str]


class _Uncacheable(Exception):
    """Carries a response the engine must not record.

    Raised out of the effect on purpose, because that is how the claim gets
    released. Never escapes `idempotent_view`.
    """

    def __init__(self, response: HttpResponse) -> None:
        super().__init__("response is not cacheable")
        self.response = response


def user_scope(user: Any) -> str:
    """The part of the default key that keeps one user's key from another's.

    ``user:<pk>`` for an authenticated user, ``anon`` otherwise, including when
    the request has no ``user`` at all because the auth middleware is not
    installed.
    """
    if user is not None and getattr(user, "is_authenticated", False):
        return f"user:{user.pk}"
    return "anon"


def idempotent_view(
    view: Callable[..., Any] | None = None,
    *,
    engine: Idempotent | AsyncIdempotent | None = None,
    header: str = "Idempotency-Key",
    require: bool = True,
    cacheable: Callable[[int], bool] = lambda status: status < 500,
    store_headers: Iterable[str] = ("content-type",),
    key: KeyFunction | None = None,
) -> Any:
    """Run this view at most once per `Idempotency-Key`.

    Usable bare (``@idempotent_view``) or with arguments
    (``@idempotent_view(require=False)``), and on a class-based view through
    ``method_decorator``.

    Args:
        engine: an `Idempotent` for a sync view, an `AsyncIdempotent` for an
            async one. Defaults to the configured engine, looked up per request.
        header: the request header carrying the key.
        require: whether a request without the header is refused with ``400``.
            ``False`` runs the view unguarded instead.
        cacheable: given the status code, whether the response may be recorded.
            A response that fails it releases the claim.
        store_headers: response headers recorded and replayed, matched without
            regard to case.
        key: builds the key from ``(request, scope, supplied_key)``, where
            ``scope`` is what `user_scope` returned. The default is
            ``operation_key("http", method, path, scope, supplied_key)``.

    Raises:
        TypeError: at decoration time, if `engine` is the wrong kind for the
            view.
    """
    keep = frozenset(name.lower() for name in store_headers)
    build_key = key if key is not None else _default_key

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        is_async = calls_async(target)
        if engine is not None and isinstance(engine, AsyncIdempotent) != is_async:
            raise TypeError(
                f"{name_of(target)} is {'async' if is_async else 'sync'} but engine= is "
                f"{type(engine).__name__}; use "
                f"{'AsyncIdempotent' if is_async else 'Idempotent'} for this view"
            )

        if is_async:

            @functools.wraps(target)
            async def async_wrapper(request: HttpRequest, *args: Any, **kwargs: Any) -> Any:
                supplied = request.headers.get(header)
                if not supplied:
                    if require:
                        return _problem(400, f"{header} header is required")
                    return await target(request, *args, **kwargs)

                user = await _auser(request)
                stored = build_key(request, user_scope(user), supplied)
                payload = _payload(request)
                live: list[HttpResponse] = []

                async def effect() -> Any:
                    response = await target(request, *args, **kwargs)
                    if inspect.isawaitable(response):
                        return response  # not finished, which is for the engine to judge
                    live.append(response)
                    return _recordable(response, cacheable, keep)

                active = (
                    cast(AsyncIdempotent, engine) if engine is not None else get_default_async()
                )
                try:
                    result = await active.run(stored, effect, payload=payload)
                except _Uncacheable as uncacheable:
                    return uncacheable.response
                except OperationInFlightError as exc:
                    return _problem(409, str(exc))
                except KeyReuseError as exc:
                    return _problem(422, str(exc))
                if result.executed:
                    return live[0]
                return _replayed(result.value)

            return async_wrapper

        @functools.wraps(target)
        def wrapper(request: HttpRequest, *args: Any, **kwargs: Any) -> Any:
            supplied = request.headers.get(header)
            if not supplied:
                if require:
                    # The spelling the view was configured with, not Django's
                    # normalised one.
                    return _problem(400, f"{header} header is required")
                return target(request, *args, **kwargs)

            stored = build_key(request, user_scope(getattr(request, "user", None)), supplied)
            payload = _payload(request)
            # The live response goes back exactly as the view built it, cookies
            # and all. Only the copy bound for the ledger is filtered.
            live: list[HttpResponse] = []

            def effect() -> Any:
                response = target(request, *args, **kwargs)
                if inspect.isawaitable(response):
                    return response  # not finished, which is for the engine to judge
                live.append(response)
                return _recordable(response, cacheable, keep)

            active = cast(Idempotent, engine) if engine is not None else _default_engine()
            try:
                result = active.run(stored, effect, payload=payload)
            except _Uncacheable as uncacheable:
                return uncacheable.response
            except OperationInFlightError as exc:
                return _problem(409, str(exc))
            except KeyReuseError as exc:
                return _problem(422, str(exc))
            if result.executed:
                return live[0]
            return _replayed(result.value)

        return wrapper

    if view is not None:
        return decorate(view)
    return decorate


def _default_engine() -> Idempotent:
    from ..decorators import get_default

    return get_default()


def _default_key(request: HttpRequest, scope: str, supplied: str) -> str:
    method = (request.method or "").upper()
    return operation_key("http", method, request.path, scope, supplied)


async def _auser(request: HttpRequest) -> Any:
    """The request's user, read without blocking the event loop.

    ``request.user`` is a lazy object that may query the database on first
    access, which Django refuses inside an async view. ``request.auser()`` is
    the async form, from Django 5.0; before that, the sync read runs in a
    thread.
    """
    auser = getattr(request, "auser", None)
    if auser is not None:
        return await auser()
    if not hasattr(request, "user"):
        return None
    from asgiref.sync import sync_to_async

    def read() -> Any:
        user = request.user
        # Touch it here, in the thread, so the lazy object is resolved before
        # it goes back to the event loop.
        getattr(user, "is_authenticated", False)
        return user

    return await sync_to_async(read)()


def _payload(request: HttpRequest) -> dict[str, Any]:
    """What the key is checked against, so the same key on a different request
    is refused as reuse rather than replayed as if it were the first.

    The raw body when it can still be read. When a middleware has already parsed
    a multipart body, the stream is gone and ``request.body`` raises; the parsed
    form and a digest of each uploaded file stand in for it.
    """
    try:
        body = request.body
    except RawPostDataException:
        return {"form": _parsed_form(request)}
    return {"body": base64.b64encode(body).decode("ascii")}


def _parsed_form(request: HttpRequest) -> dict[str, Any]:
    fields = sorted((name, sorted(values)) for name, values in request.POST.lists())
    files = []
    for name, uploads in sorted(request.FILES.lists()):
        for upload in uploads:
            digest = hashlib.sha256()
            for chunk in upload.chunks():
                digest.update(chunk)
            # Leave the file where the view expects to find it.
            upload.seek(0)
            files.append([name, upload.name, digest.hexdigest()])
    return {"fields": fields, "files": files}


def _recordable(
    response: HttpResponse, cacheable: Callable[[int], bool], keep: frozenset[str]
) -> dict[str, Any]:
    """The part of a response worth storing, or `_Uncacheable`."""
    if getattr(response, "streaming", False):
        raise _Uncacheable(response)
    render = getattr(response, "render", None)
    if callable(render) and not getattr(response, "is_rendered", True):
        # A TemplateResponse: Django would render it after the view returns,
        # which is too late to record it. Rendering is idempotent, so the
        # handler's own render later is a no-op.
        render()
    if not cacheable(response.status_code):
        raise _Uncacheable(response)
    return {
        "status": response.status_code,
        "headers": [
            [name, value] for name, value in response.items() if name.lower() in keep
        ],
        "body_b64": base64.b64encode(response.content).decode("ascii"),
    }


def _replayed(stored: Any) -> HttpResponse:
    response = HttpResponse(base64.b64decode(stored["body_b64"]), status=stored["status"])
    # Replace rather than add: HttpResponse has already set a default content
    # type, and the recorded one is what the first caller was told.
    if not any(name.lower() == "content-type" for name, _ in stored["headers"]):
        del response["Content-Type"]
    for name, value in stored["headers"]:
        response[name] = value
    response[REPLAY_HEADER] = "true"
    return response


_TITLES = {
    400: "Missing idempotency key",
    409: "Operation in flight",
    422: "Idempotency key reused",
}


def _problem(status: int, detail: str) -> JsonResponse:
    return JsonResponse(
        {"title": _TITLES[status], "status": status, "detail": detail}, status=status
    )
