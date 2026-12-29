"""An effect that was called and did not run, or did not finish.

Calling an ``async def`` function runs none of its body. It returns a coroutine
and raises nothing, so an engine that only looks for exceptions records a success
for an effect that never happened, and every retry is skipped.

Two questions, because they have different answers for the key:

* **Does calling it run anything?** (`refuse_effect`) If not, that is certain
  before the claim. The call is refused and nothing is recorded.
* **Is what it returned still to be awaited?** (`check_finished`) Then the function
  that returned it did run, and may have had its effect:

      def charge(order):
          provider.charge(order)       # this happened
          return write_audit(order)    # async, and nobody awaits it

  Releasing the key would charge again on every retry, and a success would hide
  that a part is missing. So the key is left ``UNKNOWN``.

Functions with a ``yield`` do not run when called either. They are refused only
where nothing would iterate them: a codec that turns the generator into a list
does run the body, and inside the claim. A generator that a normal function
returned is a value like any other.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

from .codecs import ResponseCodec

__all__ = ["check_finished", "is_async", "name_of", "refuse_async", "refuse_effect", "runs_nothing"]


def _calls(func: Any, kind: Callable[[Any], bool]) -> bool:
    """Whether calling `func` calls a function of this kind."""
    while isinstance(func, functools.partial):
        func = func.func
    # For an object it is its class's __call__ that runs, and inspect does not
    # look there.
    return kind(func) or kind(getattr(type(func), "__call__", None))  # noqa: B004


def name_of(func: Any) -> str:
    """A name for an error message, also for a callable that has none."""
    while isinstance(func, functools.partial):
        func = func.func
    return str(getattr(func, "__name__", type(func).__name__))


def is_async(func: Any) -> bool:
    """Whether calling `func` gives a coroutine, as far as can be seen without calling it."""
    return _calls(func, inspect.iscoroutinefunction)


def runs_nothing(func: Any) -> bool:
    """Whether calling `func` runs none of its body: an ``async def``, or a ``yield``."""
    return (
        is_async(func)
        or _calls(func, inspect.isasyncgenfunction)
        or _calls(func, inspect.isgeneratorfunction)
    )


def refuse_async(func: Any, name: str, instead: str) -> None:
    """Raise if a sync `name` was given an async `func`. For use at decoration time.

    Not for a plain ``yield``: whether that is wrong depends on the engine's codec,
    and a decorator may not have an engine yet.
    """
    if is_async(func) or _calls(func, inspect.isasyncgenfunction):
        raise TypeError(
            f"{name} calls {name_of(func)} and does not await it, and it is an async def: "
            f"none of its body would run. {instead}"
        )


def refuse_effect(effect: Any, name: str, codec: Any, store_response: bool) -> None:
    """Raise if calling `effect` would run nothing, and nothing after it would either."""
    if _calls(effect, inspect.isasyncgenfunction):
        raise TypeError(
            f"{name} cannot run {name_of(effect)}: it is an async generator function, and "
            "calling it runs none of its body. Nothing was recorded."
        )
    # The default codec hands the value on as it is, and no store can keep a generator.
    iterated = store_response and getattr(type(codec), "encode", None) is not ResponseCodec.encode
    if _calls(effect, inspect.isgeneratorfunction) and not iterated:
        raise TypeError(
            f"{name} cannot run {name_of(effect)}: it has a yield, so calling it runs none of "
            "its body, and nothing here would iterate it. Nothing was recorded. Return a "
            "list, or use a codec that makes one."
        )


def check_finished(value: Any, *, recorded: bool = True) -> Any:
    """Return `value`, unless it still has to be awaited.

    A coroutine that never started is closed, because now nobody will await it and
    Python would warn about that. A task or a future is left alone: its work may
    be running already.

    Raises:
        TypeError: `value` is awaitable. The caller must not record a success.
    """
    if not inspect.isawaitable(value):
        return value
    if inspect.iscoroutine(value) and inspect.getcoroutinestate(value) == inspect.CORO_CREATED:
        value.close()
    what_now = (
        "so its key is UNKNOWN. Check what it did, then settle the key with `justonce "
        "resolve` or a reconciler"
        if recorded
        else "and the store was unavailable, so nothing was recorded. Check what it did"
    )
    raise TypeError(
        f"the effect returned a {type(value).__name__} that nobody awaited. The function ran "
        f"and may have done a part of its work, {what_now}. To fix the code, await it "
        "inside the effect; AsyncIdempotent takes an async def."
    )
