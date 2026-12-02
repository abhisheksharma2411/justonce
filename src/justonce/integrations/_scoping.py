"""Key derivation shared by the Flask and ASGI integrations.

Both take a ``key=`` callable. It used to receive ``(method, path, supplied)``,
which left nowhere to put the caller's identity, so two callers who picked the
same ``Idempotency-Key`` shared one record. It now receives
``(method, path, scope, supplied)``. A three-argument callable written against
the old signature still works and is called as before, without the scope, with
a `DeprecationWarning` at construction so the gap is visible.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable

from ..keys import operation_key

#: ``(method, path, scope, supplied) -> key``. ``scope`` is ``None`` when the
#: integration could not tell who the caller is.
KeyFunction = Callable[[str, str, "str | None", str], str]


def default_key(method: str, path: str, scope: str | None, supplied: str) -> str:
    """The key both integrations use unless given ``key=``.

    Unscoped keys are spelled exactly as before this change, so a retry that
    straddles an upgrade still finds its record when there is no user to
    scope by.

    Scoped keys use a different operation name, ``http-scoped``, rather than
    the scope as one more part of an ``http`` key. The supplied key is chosen
    by the client and may contain ``:``. An application whose scope function
    returns ``None`` for some requests, say those without an API key, would
    otherwise let an unscoped caller send ``Idempotency-Key: tenant-a:k1`` and
    produce exactly the key ``tenant-a`` built for ``k1``, and be handed that
    tenant's response. No unscoped key starts with ``http-scoped:``.
    """
    if scope is None:
        return operation_key("http", method, path, supplied)
    return operation_key("http-scoped", scope, method, path, supplied)


def resolve_key(key: Callable[..., str] | None) -> KeyFunction:
    """Accept the four-argument form, and the old three-argument one.

    The arity is read once, here, rather than on every request, so a key
    function that does not fit either shape fails at startup instead of
    turning every keyed request into a ``500``.
    """
    if key is None:
        return default_key
    if _positional_arity(key) == 3:
        warnings.warn(
            "key= now receives (method, path, scope, supplied). A three-argument "
            "key is called without the caller's scope, so two callers who send "
            "the same Idempotency-Key share one record. Add the scope parameter "
            "and include it in the key.",
            DeprecationWarning,
            stacklevel=3,
        )
        legacy = key

        def adapted(method: str, path: str, scope: str | None, supplied: str) -> str:
            return legacy(method, path, supplied)

        return adapted
    return key


def _positional_arity(function: Callable[..., Any]) -> int | None:
    """How many positional arguments `function` takes, or None for ``*args``.

    None also covers a callable whose signature cannot be read; it is then
    called with four arguments, the documented shape.
    """
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return None
    count = 0
    for parameter in parameters:
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count
