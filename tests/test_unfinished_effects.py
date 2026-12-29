"""An effect that was called and never ran, or not to its end.

Calling an ``async def`` runs none of it and raises nothing. An engine that only
looks for exceptions recorded a success, and every retry was skipped.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import Callable
from typing import Any

import pytest

import justonce
from justonce import AsyncIdempotent, Idempotent
from justonce.errors import OperationInFlightError, StoreError
from justonce.machine import OnStoreUnavailable
from justonce.stores import MemoryStore, SqliteStore
from justonce.stores.base import State

#: A coroutine that nobody closed is a leftover of the engine, and fails the test.
#: Python reports it while it frees the coroutine, where an exception cannot be
#: raised, so pytest turns it into a warning of its own and that needs a filter too.
#: Only this one: something another test left open must not fail a test here.
pytestmark = [
    pytest.mark.filterwarnings("error:coroutine .* was never awaited:RuntimeWarning"),
    pytest.mark.filterwarnings(
        "error:(?s).*was never awaited:pytest.PytestUnraisableExceptionWarning"
    ),
]

both = pytest.mark.parametrize("store_response", [True, False])


async def nothing(*_: Any) -> None: ...


def yields(*_: Any) -> Any:
    yield 1
    yield 2


async def yields_async(*_: Any) -> Any:
    yield 1


class AsyncCall:
    async def __call__(self, *_: Any) -> None: ...


ASYNC = [nothing, functools.partial(nothing), AsyncCall(), functools.partial(AsyncCall())]
ASYNC_IDS = ["async def", "partial", "__call__", "partial __call__"]


class ListCodec(justonce.ResponseCodec):
    def encode(self, value: Any) -> Any:
        return list(value)


# --- the effect itself is async: certain, so nothing is recorded ---------------


@both
@pytest.mark.parametrize("retry_on_failure", [True, False])
@pytest.mark.parametrize("effect", [*ASYNC, yields_async], ids=[*ASYNC_IDS, "async generator"])
def test_an_async_effect_is_refused_before_the_claim(
    effect: Any, retry_on_failure: bool, store_response: bool
) -> None:
    """It was recorded as done, or as UNKNOWN, and had never run."""
    engine = Idempotent(MemoryStore(), store_response=store_response)

    with pytest.raises(TypeError, match="none of its body"):
        engine.run("k", effect, retry_on_failure=retry_on_failure)

    assert engine.lookup("k") is None


@pytest.mark.parametrize(
    "options",
    [{}, {"store_response": False}, {"store_response": False, "codec": ListCodec()}],
    ids=["default", "no body", "a codec that is not asked"],
)
def test_a_generator_function_that_nothing_iterates_is_refused(options: Any) -> None:
    engine = Idempotent(MemoryStore(), **options)

    with pytest.raises(TypeError, match="has a yield"):
        engine.run("k", yields)

    assert engine.lookup("k") is None


def test_a_codec_that_makes_a_list_may_be_given_a_generator_function() -> None:
    """The codec runs the body, and inside the claim, so there is nothing wrong with it."""
    engine = Idempotent(MemoryStore(), codec=ListCodec())

    engine.run("k", yields)

    assert engine.run("k", yields).value == [1, 2]


def test_a_generator_that_a_function_returned_is_a_value() -> None:
    """The function ran. What is left in the generator is the caller's to iterate."""
    engine = Idempotent(MemoryStore(), store_response=False)

    result = engine.run("k", lambda: yields())

    assert list(result.value) == [1, 2]
    assert result.record is not None and result.record.state is State.SUCCEEDED


# --- a normal function that returned something to await: it did run ------------


@both
@pytest.mark.parametrize("retry_on_failure", [True, False])
def test_work_done_before_a_forgotten_await_is_never_repeated(
    retry_on_failure: bool, store_response: bool
) -> None:
    """Why the key is not released, although the coroutine itself never ran.

    The engine cannot tell this function from a lambda that only forwards.
    """
    engine = Idempotent(MemoryStore(), store_response=store_response)
    charges: list[str] = []

    async def write_audit() -> None: ...

    def charge() -> Any:
        charges.append("ch_1")  # this happened
        return write_audit()  # async, and nobody awaits it

    with pytest.raises(TypeError, match="may have done a part of its work"):
        engine.run("k", charge, retry_on_failure=retry_on_failure)
    for _ in range(3):
        with pytest.raises(OperationInFlightError):
            engine.run("k", charge, retry_on_failure=retry_on_failure)

    assert charges == ["ch_1"]
    assert [record.key for record in engine.unresolved()] == ["k"]


def test_the_error_says_what_to_do() -> None:
    engine = Idempotent(MemoryStore())

    with pytest.raises(TypeError) as caught:
        engine.run("k", lambda: nothing())

    message = str(caught.value)
    for part in ("returned a coroutine", "UNKNOWN", "justonce resolve", "await it"):
        assert part in message


@both
async def test_a_task_is_left_running_and_the_key_is_unknown(store_response: bool) -> None:
    """Its work may be under way already, so it is neither cancelled nor called done."""
    engine = Idempotent(MemoryStore(), store_response=store_response)
    done: list[int] = []
    tasks: list[asyncio.Task[None]] = []

    async def charge() -> None:
        done.append(1)

    def start() -> Any:
        tasks.append(asyncio.create_task(charge()))
        return tasks[0]

    with pytest.raises(TypeError, match="returned a Task"):
        engine.run("k", start)
    await tasks[0]

    assert done == [1]
    assert engine.lookup("k").state is State.UNKNOWN  # type: ignore[union-attr]


def test_unknown_is_reported_like_any_other() -> None:
    seen: list[str] = []

    class Seen(justonce.Hooks):
        def unknown_recorded(self, key: str) -> None:
            seen.append(key)

    with pytest.raises(TypeError):
        Idempotent(MemoryStore(), hooks=Seen()).run("k", lambda: nothing())

    assert seen == ["k"]


def test_the_key_is_unknown_with_lease_renewal_too(tmp_path: Any) -> None:
    with contextlib.closing(SqliteStore(str(tmp_path / "effects.db"))) as store:
        engine = Idempotent(store, ttl_seconds=60, renew_for_seconds=600)

        with pytest.raises(TypeError):
            engine.run("k", lambda: nothing())

        assert engine.lookup("k").state is State.UNKNOWN  # type: ignore[union-attr]


def test_a_job_that_lost_its_key_does_not_disturb_the_next_one() -> None:
    """Its UNKNOWN says less than the next caller's success, and must not replace it."""
    engine = Idempotent(MemoryStore(), ttl_seconds=0.01)

    def slow() -> Any:
        import time

        time.sleep(0.05)
        assert engine.run("k", lambda: "by the next caller").executed
        return nothing()

    with pytest.raises(TypeError):
        engine.run("k", slow)

    assert engine.run("k", lambda: "again").value == "by the next caller"


class Down(MemoryStore):
    def claim(self, *_: Any, **__: Any) -> Any:
        raise StoreError("down")


async def test_without_a_store_it_is_still_an_error() -> None:
    """Fail-open runs without a record, so this error is the only trace there is."""
    policy = OnStoreUnavailable.FAIL_OPEN

    async def twice() -> Any:
        return nothing()

    with pytest.raises(TypeError, match="nothing was recorded"):
        Idempotent(Down(), on_store_unavailable=policy).run("k", lambda: nothing())
    with pytest.raises(TypeError, match="nothing was recorded"):
        await AsyncIdempotent(Down(), on_store_unavailable=policy).run("k", twice)


# --- the async engine ----------------------------------------------------------


@both
async def test_a_sync_effect_in_the_async_engine_happens_once(store_response: bool) -> None:
    """It ran, awaiting its result raised, the key was released, and it ran again."""
    engine = AsyncIdempotent(MemoryStore(), store_response=store_response)
    charges: list[int] = []

    def charge() -> Any:
        charges.append(1)
        return {"id": "ch_1"}

    first = await engine.run("k", charge)  # type: ignore[arg-type]
    again = await engine.run("k", charge)  # type: ignore[arg-type]

    assert charges == [1]
    assert (first.value, first.executed, again.deduplicated) == ({"id": "ch_1"}, True, True)
    assert again.value == ({"id": "ch_1"} if store_response else None)


@pytest.mark.parametrize("retry_on_failure", [True, False])
async def test_a_sync_effect_that_raises_ends_like_an_async_one(retry_on_failure: bool) -> None:
    async def state_after(effect: Any) -> Any:
        store = MemoryStore()
        engine = AsyncIdempotent(store)
        with pytest.raises(RuntimeError, match="declined"):
            await engine.run("k", effect, retry_on_failure=retry_on_failure)
        record = store.lookup("k")
        return record and record.state

    def sync() -> Any:
        raise RuntimeError("declined")

    async def not_sync() -> Any:
        raise RuntimeError("declined")

    expected = None if retry_on_failure else State.FAILED
    assert await state_after(sync) is await state_after(not_sync) is expected


async def test_a_sync_effect_whose_value_cannot_be_stored_ends_like_an_async_one() -> None:
    async def state_after(effect: Any) -> Any:
        store = MemoryStore()
        with pytest.raises(TypeError, match="not JSON serializable"):
            await AsyncIdempotent(store).run("k", effect)
        return store.lookup("k").state  # type: ignore[union-attr]

    async def not_sync() -> Any:
        return object()

    assert await state_after(object) is await state_after(not_sync) is State.UNKNOWN


@both
async def test_an_async_effect_that_returns_another_coroutine_is_unknown(
    store_response: bool,
) -> None:
    store = MemoryStore()

    async def outer() -> Any:
        return nothing()

    with pytest.raises(TypeError, match="returned a coroutine"):
        await AsyncIdempotent(store, store_response=store_response).run("k", outer)

    assert store.lookup("k").state is State.UNKNOWN  # type: ignore[union-attr]


@pytest.mark.parametrize("effect", [yields, yields_async])
async def test_the_async_engine_refuses_a_yield_as_well(effect: Any) -> None:
    store = MemoryStore()

    with pytest.raises(TypeError, match="Nothing was recorded"):
        await AsyncIdempotent(store).run("k", effect)

    assert store.lookup("k") is None


# --- decorators and wrappers -----------------------------------------------------


def wrappers() -> dict[str, Callable[[Any], Callable[[Any], Any]]]:
    """Each wrapper that takes a sync function, as `engine -> decorator`."""
    from justonce.integrations.agent_tools import idempotent_tool
    from justonce.integrations.aws_lambda import idempotent_handler, idempotent_sqs_handler

    found: dict[str, Callable[[Any], Callable[[Any], Any]]] = {
        "idempotent": lambda e: justonce.idempotent(key=lambda *_: "k", engine=e),
        "lambda": lambda e: idempotent_handler(key=lambda *_: "k", engine=e),
        "sqs": lambda e: idempotent_sqs_handler(engine=e),
        "agent tool": lambda e: idempotent_tool(engine=e),
    }
    with_extras = {
        "celery": ("celery", "idempotent_task"),
        "dramatiq": ("dramatiq", "idempotent_actor"),
        "rq": ("rq", "idempotent_job"),
    }
    for name, (module, decorator) in with_extras.items():
        try:
            wrap = getattr(
                __import__(f"justonce.integrations.{module}", fromlist=[decorator]), decorator
            )
        except ImportError:  # the client is not installed
            continue
        found[name] = lambda e, wrap=wrap: wrap(key=lambda *_: "k", engine=e)
    return found


#: These take either kind and pick the engine by it, so they refuse the pair.
EITHER = {"rq", "agent tool"}


@pytest.mark.parametrize("target", ASYNC, ids=ASYNC_IDS)
@pytest.mark.parametrize("name", sorted(wrappers()))
def test_a_wrapper_refuses_an_async_function_when_it_is_defined(name: str, target: Any) -> None:
    """At import, not at the first message. The SQS one deleted that message."""
    if name == "agent tool" and target is not nothing:
        pytest.skip("a tool needs a name, and these have none")
    expected = "use AsyncIdempotent" if name in EITHER else "none of its body would run"

    with pytest.raises(TypeError, match=expected):
        wrappers()[name](Idempotent(MemoryStore()))(target)


@pytest.mark.parametrize("name", sorted(set(wrappers()) - {"sqs", "agent tool"}))
def test_a_wrapper_leaves_no_record_for_a_generator_function(name: str) -> None:
    """Only the engine knows the codec, so this is refused at the call."""
    engine = Idempotent(MemoryStore(), store_response=False)
    args = ({}, None) if name == "lambda" else (1,)

    with pytest.raises(TypeError, match="has a yield"):
        wrappers()[name](engine)(yields)(*args)

    assert engine.lookup("k") is None


@pytest.mark.parametrize("handler", [lambda *_: nothing(), yields], ids=["coroutine", "yield"])
def test_sqs_keeps_a_message_whose_handler_did_not_run(handler: Any) -> None:
    """With no failure reported, SQS deletes it, and nobody ever handled it."""
    from justonce.integrations.aws_lambda import idempotent_sqs_handler

    engine = Idempotent(MemoryStore(), store_response=False)
    wrapped = idempotent_sqs_handler(engine=engine)(handler)
    event = {"Records": [{"messageId": "m1", "body": "b"}]}

    assert wrapped(event, None) == {"batchItemFailures": [{"itemIdentifier": "m1"}]}


@pytest.mark.parametrize("shape", ["__call__", "partial"])
async def test_a_wrapper_that_takes_both_kinds_sees_an_async_object(shape: str) -> None:
    pytest.importorskip("rq")
    from justonce.integrations import rq

    ran: list[int] = []

    class Charge:
        async def __call__(self, order: int) -> None:
            ran.append(order)

    target: Any = Charge() if shape == "__call__" else functools.partial(Charge())
    job = rq.idempotent_job(key=lambda _: "k", engine=AsyncIdempotent(MemoryStore()))(target)

    await job(1)
    await job(1)

    assert ran == [1]


def test_async_idempotent_takes_an_async_object_and_refuses_a_sync_one() -> None:
    wrap = justonce.async_idempotent(key=lambda *_: "k", engine=AsyncIdempotent(MemoryStore()))

    wrap(AsyncCall())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is synchronous"):
        wrap(lambda: None)  # type: ignore[arg-type,return-value]


def test_a_flask_view_that_forgot_an_await_is_not_run_again() -> None:
    flask = pytest.importorskip("flask")
    from justonce.integrations.flask import JustOnce, idempotent_view

    app, charges = flask.Flask("test"), []
    engine = Idempotent(MemoryStore())
    JustOnce(app, engine=engine)

    @app.post("/charge")
    @idempotent_view
    def charge() -> Any:
        charges.append(1)
        return nothing()

    with pytest.raises(TypeError, match="none of its body would run"):
        idempotent_view(nothing)
    client, headers = app.test_client(), {"Idempotency-Key": "a"}

    assert client.post("/charge", headers=headers).status_code == 500
    assert client.post("/charge", headers=headers).status_code == 409
    assert charges == [1]
    assert len(engine.unresolved()) == 1


def test_functions_that_return_normally_are_untouched() -> None:
    engine = Idempotent(MemoryStore())
    values = [None, 0, "", [], {"id": "ch_1"}, [1, [2]]]

    for number, value in enumerate(values):
        assert engine.run(f"k{number}", lambda value=value: value).value == value
        assert engine.run(f"k{number}", lambda value=value: value).deduplicated
