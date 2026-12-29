"""Agent tool calls: run a side-effecting tool once per agent run.

    from justonce.integrations.agent_tools import agent_run, idempotent_tool, run_effects

    @idempotent_tool()
    def send_invoice(customer_id: str, amount_cents: int) -> str:
        return billing.send_invoice(customer_id, amount_cents)

    with agent_run("run_8f2c"):        # one task, conversation, or agent run
        agent.loop(tools=[send_invoice])

    run_effects("run_8f2c")            # what did that run actually do?

An agent repeats tool calls for reasons no queue ever had. It retries a call
that timed out, though the tool may well have finished. It loses track of a
call it already made when its context is compacted, and makes it again. Two
agents working one task both decide the invoice needs sending. Every one of
those re-executes the side effect, and none of them is a bug in the agent: the
model cannot know what it no longer sees.

The key is **the run plus the call**: the tool's name and its arguments, bound
to the signature so ``send_invoice("c1", 500)`` and ``send_invoice(
amount_cents=500, customer_id="c1")`` are the same call. Inside one run, the
same call returns the recorded result instead of running again. A different
run is a different intent and runs normally.

Two things here are deliberate:

**No run, no call.** Outside `agent_run` a tool raises rather than falling back
to a global key. A global key would collapse two users' identical requests —
"send the weekly report to finance" from two different runs — into one, and
the second user's effect would silently never happen.

**Arguments that cannot be keyed stably are refused.** A model's tool
arguments are JSON, so this is rarely hit, but an object whose only rendering
is ``repr()`` embeds a memory address, which differs on every replay and turns
dedup off without a sound. Name such a parameter in ``ignore=``, which is also
where a framework-injected context object belongs.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import inspect
import json
from collections.abc import Collection, Iterator, Mapping
from typing import Any, Callable, cast

from .._unfinished import is_async as calls_async
from ..asyncio import AsyncIdempotent, get_default_async
from ..core import Idempotent
from ..keys import operation_key
from ..stores.base import Record

__all__ = [
    "agent_run",
    "current_run",
    "idempotent_tool",
    "run_effects",
    "tool_call_key",
]

#: Every key this module builds starts with this, so the run's records can be
#: read back by prefix. Changing it orphans every recorded call.
_OPERATION = "tool"
_VERSION = "v1"

_run: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "justonce_agent_run", default=None
)


def _check_component(value: str, what: str) -> None:
    # The run id and tool name sit side by side in the key, separated by ':'.
    # If either could contain one, run "a:b" calling tool "c" and run "a"
    # calling tool "b:c" would build the same key, and one run's call would
    # replay as the other's.
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    if ":" in value:
        raise ValueError(
            f"{what} {value!r} contains ':', the key separator; two different "
            "runs or tools could then build the same key"
        )


@contextlib.contextmanager
def agent_run(run_id: str) -> Iterator[str]:
    """Scope every `idempotent_tool` call inside the block to `run_id`.

    Use whatever identifies one unit of agent work and *survives a restart of
    it*: a task id, a conversation id, a ticket number. A fresh `uuid4()` per
    process defeats the point, because the replay after a crash is a new
    process.

    Runs nest; the inner one wins until its block exits. The scope is a
    context variable, so asyncio tasks started inside inherit it, and so does
    `asyncio.to_thread`. A bare `ThreadPoolExecutor` does not copy context; a
    tool run there finds no run and raises, rather than guessing.
    """
    _check_component(run_id, "run_id")
    token = _run.set(run_id)
    try:
        yield run_id
    finally:
        _run.reset(token)


def current_run() -> str | None:
    """The run id set by the innermost `agent_run`, or `None` outside one."""
    return _run.get()


def tool_call_key(name: str, arguments: Mapping[str, Any], *, run_id: str | None = None) -> str:
    """The key for one tool call, from its name and its (named) arguments.

    For dispatchers that hold a tool call as a name and an argument dict —
    which is how every model API hands one over — and want to check the
    ledger before routing it. `idempotent_tool` uses the same derivation, so
    the two agree.

    Raises:
        RuntimeError: no `run_id` given and no `agent_run` active.
        TypeError: an argument has no stable rendering; see the module doc.
    """
    return _key(name, _canonical(dict(arguments), path="arguments"), run_id)


def _key(name: str, canonical: dict[str, Any], run_id: str | None) -> str:
    scope = run_id if run_id is not None else _require_run(name)
    _check_component(scope, "run_id")
    _check_component(name, "tool name")
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    # 128 bits: collision-free for any realistic number of calls in one run,
    # and short enough to stay inside every store's key limit.
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:32]
    return operation_key(_OPERATION, scope, name, digest, version=_VERSION)


def _require_run(name: str) -> str:
    run = _run.get()
    if run is None:
        raise RuntimeError(
            f"tool {name!r} was called outside agent_run(). Without a run there is "
            "nothing to scope the call to, and a global key would merge two "
            "different runs' identical calls into one. Wrap the agent loop in "
            "`with agent_run(task_id):`."
        )
    return run


def _canonical(value: Any, *, path: str) -> Any:
    """A JSON-shaped rendering that is identical on every replay, or a TypeError."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        # nan is not equal to itself and json.dumps writes it as non-standard
        # JSON; neither it nor inf is a meaningful tool argument.
        if value != value or value in (float("inf"), float("-inf")):
            raise TypeError(f"{path} is {value!r}, which has no stable key")
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"{path} has a non-string key {k!r}; tool arguments are JSON objects"
                )
            out[k] = _canonical(v, path=f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [_canonical(v, path=f"{path}[{i}]") for i, v in enumerate(value)]
    dump = getattr(value, "model_dump", None)  # pydantic v2 models
    if callable(dump):
        return _canonical(dump(mode="json"), path=path)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _canonical(dataclasses.asdict(value), path=path)
    raise TypeError(
        f"{path} is a {type(value).__name__}, which has no stable rendering to key on. "
        "Pass JSON-shaped values, or name the parameter in ignore= if it is not "
        "part of what the call does."
    )


def idempotent_tool(
    name: str | None = None,
    *,
    ignore: Collection[str] = (),
    on_replay: Callable[[Any], Any] | None = None,
    engine: Idempotent | AsyncIdempotent | None = None,
    retry_on_failure: bool = True,
    ttl_seconds: float | None = None,
    retention_seconds: float | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Run this tool at most once per (run, arguments).

    Works on ``def`` and ``async def`` tools. The wrapper keeps the original
    signature and annotations (`inspect.signature` follows ``__wrapped__``), so
    an agent framework that builds the tool's JSON schema from them sees the
    same tool.

    Args:
        name: the tool's name in the key. Defaults to the function's
            ``__name__``, which is what most frameworks expose to the model.
            Renaming a tool changes its keys; pass the old name to keep them.
        ignore: parameters that are not part of what the call *does* — an
            injected framework context, a free-text "reason" the model
            rephrases on every attempt. Left out of the key entirely.
        on_replay: applied to the recorded result when the call is a replay,
            so the model can be told it already did this, e.g.
            ``lambda r: f"Already done earlier in this run: {r}"``. Without it
            the replay returns the recorded result unchanged.
        engine: an `Idempotent` for a sync tool, an `AsyncIdempotent` for an
            async one. Defaults to the one set by `justonce.configure` or
            `justonce.configure_async` respectively.
        retry_on_failure: whether a tool that raises may be called again in
            the same run. True (the default) matches how agents use errors: the
            model reads the error and tries again.
        ttl_seconds: claim lease. Must exceed the tool's worst-case runtime,
            unless the engine has `renew_for_seconds`.
        retention_seconds: how long a call stays replayable. It should outlive
            the longest run, including one resumed after a crash.

    Raises:
        TypeError: at decoration time, if `engine` is the wrong kind for the
            tool, or `ignore` names a parameter the tool does not have.
    """
    ignored = frozenset(ignore)

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name if name is not None else func.__name__
        _check_component(tool_name, "tool name")
        signature = inspect.signature(func)
        unknown = ignored - set(signature.parameters)
        if unknown:
            # A typo here would leave the parameter in the key, and with it the
            # per-attempt value it was meant to exclude — dedup quietly off.
            raise TypeError(f"ignore= names {sorted(unknown)}, which {tool_name} does not take")
        is_async = calls_async(func)
        if engine is not None and isinstance(engine, AsyncIdempotent) != is_async:
            raise TypeError(
                f"{tool_name} is {'async' if is_async else 'sync'} but engine= is "
                f"{type(engine).__name__}; use "
                f"{'AsyncIdempotent' if is_async else 'Idempotent'}"
            )

        def key_for(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            canonical = _canonical(
                {k: v for k, v in bound.arguments.items() if k not in ignored},
                path=tool_name,
            )
            return _key(tool_name, canonical, None), canonical

        def finish(value: Any, executed: bool) -> Any:
            if not executed and on_replay is not None:
                return on_replay(value)
            return value

        if is_async:

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                key, arguments = key_for(args, kwargs)
                active = (
                    cast(AsyncIdempotent, engine) if engine is not None else get_default_async()
                )
                result = await active.run(
                    key,
                    functools.partial(func, *args, **kwargs),
                    payload=arguments,
                    retry_on_failure=retry_on_failure,
                    ttl_seconds=ttl_seconds,
                    retention_seconds=retention_seconds,
                )
                return finish(result.value, result.executed)

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key, arguments = key_for(args, kwargs)
            active = cast(Idempotent, engine) if engine is not None else _default_engine()
            result = active.run(
                key,
                functools.partial(func, *args, **kwargs),
                payload=arguments,
                retry_on_failure=retry_on_failure,
                ttl_seconds=ttl_seconds,
                retention_seconds=retention_seconds,
            )
            return finish(result.value, result.executed)

        return wrapper

    return decorate


def _default_engine() -> Idempotent:
    from ..decorators import get_default

    return get_default()


def run_effects(
    run_id: str, *, engine: Idempotent | None = None, limit: int = 100
) -> list[Record]:
    """Every tool call recorded for `run_id`, in any state.

    The question an operator asks after an agent misbehaves is "what did it
    actually do?" — and the model's transcript is the wrong place to look,
    because a call that timed out may have run and a call the model thinks
    it made may not have. This reads the ledger instead. A record in
    ``UNKNOWN`` is a call that started and never reported back.

    Raises `UnsupportedByStore` on a store without the query protocol.
    """
    _check_component(run_id, "run_id")
    active = engine if engine is not None else _default_engine()
    prefix = f"{_OPERATION}:{_VERSION}:{run_id}:"
    return active.query(prefix=prefix, limit=limit)
