"""Agent tool calls — the repeats an agent makes that no queue ever did.

Each test is one way an agent re-issues a call: a retry after a timeout, a
re-plan after its context was compacted, a second agent on the same task. The
assertion is always about the side effect, counted at the tool body.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
import threading
import typing
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

import justonce
from justonce import AsyncIdempotent, Idempotent, OperationInFlightError, State
from justonce.integrations.agent_tools import (
    agent_run,
    current_run,
    idempotent_tool,
    run_effects,
    tool_call_key,
)
from justonce.stores import MemoryStore, SqliteStore


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


class Outbox:
    """Stands in for an email/billing API: counts how often the effect happened."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, int]] = []

    def send_invoice(self, customer_id: str, amount_cents: int) -> str:
        self.sent.append((customer_id, amount_cents))
        return f"inv-{len(self.sent)}"


def make_tool(engine: Idempotent, outbox: Outbox, **options: Any) -> Any:
    @idempotent_tool(engine=engine, **options)
    def send_invoice(customer_id: str, amount_cents: int, currency: str = "usd") -> str:
        return outbox.send_invoice(customer_id, amount_cents)

    return send_invoice


def test_the_same_call_in_one_run_sends_once(engine: Idempotent) -> None:
    """The retry after a timeout: the model asks again, the invoice goes out once."""
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with agent_run("run-1"):
        first = send_invoice("cust-9", 500)
        second = send_invoice("cust-9", 500)

    assert outbox.sent == [("cust-9", 500)]
    assert second == first == "inv-1", "the replay returns what the first call returned"


def test_argument_spelling_does_not_make_a_new_call(engine: Idempotent) -> None:
    """Positional, keyword, and default-filled spellings are one call.

    A model re-planning after compaction emits keyword arguments in whatever
    order it likes; a Python caller passes them positionally. Hashing the raw
    `args`/`kwargs` would see three different calls and send three invoices.
    """
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with agent_run("run-1"):
        send_invoice("cust-9", 500)
        send_invoice(amount_cents=500, customer_id="cust-9")
        send_invoice("cust-9", amount_cents=500, currency="usd")

    assert outbox.sent == [("cust-9", 500)]


def test_different_arguments_are_a_different_call(engine: Idempotent) -> None:
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with agent_run("run-1"):
        send_invoice("cust-9", 500)
        send_invoice("cust-9", 700)
        send_invoice("cust-9", 500, currency="eur")

    assert outbox.sent == [("cust-9", 500), ("cust-9", 700), ("cust-9", 500)]


def test_a_different_run_is_a_different_intent(engine: Idempotent) -> None:
    """Two runs asking for the same thing are two requests, not one replayed."""
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with agent_run("run-1"):
        send_invoice("cust-9", 500)
    with agent_run("run-2"):
        send_invoice("cust-9", 500)

    assert len(outbox.sent) == 2


def test_a_call_outside_any_run_is_refused_before_it_runs(engine: Idempotent) -> None:
    """No silent global key: it would merge two runs' identical calls into one."""
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with pytest.raises(RuntimeError, match="outside agent_run"):
        send_invoice("cust-9", 500)

    assert outbox.sent == []


@pytest.mark.parametrize("run_id", ["a:b", "", "tenant:42"])
def test_a_run_id_that_could_collide_is_refused(run_id: str) -> None:
    """Run "a:b" calling tool "c" and run "a" calling tool "b:c" would share a key."""
    with pytest.raises(ValueError), agent_run(run_id):
        pass  # pragma: no cover - never entered


def test_a_tool_name_that_could_collide_is_refused(engine: Idempotent) -> None:
    with pytest.raises(ValueError, match="':'"):

        @idempotent_tool("billing:send", engine=engine)
        def send() -> None:  # pragma: no cover - never decorated
            pass


def test_ignored_parameters_do_not_split_a_call(engine: Idempotent) -> None:
    """A free-text field the model rephrases on every attempt is not the intent."""
    outbox = Outbox()

    @idempotent_tool(engine=engine, ignore=("reason",))
    def send_invoice(customer_id: str, amount_cents: int, reason: str) -> str:
        return outbox.send_invoice(customer_id, amount_cents)

    with agent_run("run-1"):
        send_invoice("cust-9", 500, reason="the customer asked for it")
        send_invoice("cust-9", 500, reason="Customer requested an invoice.")

    assert outbox.sent == [("cust-9", 500)]


def test_ignoring_a_parameter_that_does_not_exist_is_a_typo_caught_early(
    engine: Idempotent,
) -> None:
    """A misspelt ignore= would leave the real parameter in the key, dedup quietly off."""
    with pytest.raises(TypeError, match="reasn"):

        @idempotent_tool(engine=engine, ignore=("reasn",))
        def send(reason: str) -> None:  # pragma: no cover - never decorated
            pass


def test_an_argument_without_a_stable_rendering_is_refused(engine: Idempotent) -> None:
    """repr() of a plain object embeds an address: a new key on every replay."""
    runs: list[object] = []

    class Handle:
        pass

    @idempotent_tool(engine=engine)
    def use(handle: Any) -> None:
        runs.append(handle)

    with agent_run("run-1"), pytest.raises(TypeError, match="Handle"):
        use(Handle())

    assert runs == []


@pytest.mark.parametrize(
    "bad",
    [float("nan"), {1: "non-string key"}, [object()]],
    ids=["nan", "int-key", "nested-object"],
)
def test_arguments_that_are_not_json_shaped_are_refused(engine: Idempotent, bad: Any) -> None:
    @idempotent_tool(engine=engine)
    def use(value: Any) -> None:  # pragma: no cover - refused before running
        pass

    with agent_run("run-1"), pytest.raises(TypeError):
        use(bad)


def test_structured_arguments_are_keyed_by_content(engine: Idempotent) -> None:
    """Dataclasses and pydantic models: two equal values are one call."""
    pydantic = pytest.importorskip("pydantic")

    @dataclasses.dataclass
    class Line:
        sku: str
        qty: int

    class Address(pydantic.BaseModel):  # type: ignore[name-defined,misc]
        city: str

    runs: list[Any] = []

    @idempotent_tool(engine=engine)
    def ship(line: Line, to: Any) -> None:
        runs.append((line, to))

    with agent_run("run-1"):
        ship(Line("sku-1", 2), Address(city="Pune"))
        ship(Line("sku-1", 2), Address(city="Pune"))
        ship(Line("sku-1", 3), Address(city="Pune"))

    assert len(runs) == 2


def test_on_replay_tells_the_model_it_already_did_this(engine: Idempotent) -> None:
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox, on_replay=lambda r: f"already sent: {r}")

    with agent_run("run-1"):
        first = send_invoice("cust-9", 500)
        second = send_invoice("cust-9", 500)

    assert first == "inv-1", "the call that did the work is not marked as a replay"
    assert second == "already sent: inv-1"


def test_a_failed_call_can_be_retried_in_the_same_run(engine: Idempotent) -> None:
    """The model reads the error and tries again; that must reach the tool."""
    attempts: list[int] = []

    @idempotent_tool(engine=engine)
    def flaky(customer_id: str) -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError("billing API timed out")
        return "ok"

    with agent_run("run-1"):
        with pytest.raises(TimeoutError):
            flaky("cust-9")
        assert flaky("cust-9") == "ok"
        assert flaky("cust-9") == "ok"

    assert len(attempts) == 2


def test_two_agents_racing_one_call_send_once(engine: Idempotent) -> None:
    """Multi-agent: several workers on one task issue the same call at once."""
    outbox = Outbox()
    lock = threading.Lock()
    started = threading.Barrier(8)

    @idempotent_tool(engine=engine)
    def send_invoice(customer_id: str, amount_cents: int) -> str:
        with lock:
            return outbox.send_invoice(customer_id, amount_cents)

    outcomes: list[str] = []

    def agent() -> None:
        started.wait()
        try:
            send_invoice("cust-9", 500)
            outcomes.append("returned")
        except OperationInFlightError:
            outcomes.append("in-flight")

    with agent_run("run-1"):
        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(agent,))
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert outbox.sent == [("cust-9", 500)]
    assert len(outcomes) == 8


def test_a_thread_without_the_run_context_raises_instead_of_guessing(
    engine: Idempotent,
) -> None:
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with agent_run("run-1"), ThreadPoolExecutor(1) as pool:
        future = pool.submit(send_invoice, "cust-9", 500)
        with pytest.raises(RuntimeError, match="outside agent_run"):
            future.result()

    assert outbox.sent == []


def test_runs_nest_and_restore() -> None:
    assert current_run() is None
    with agent_run("outer"):
        with agent_run("inner"):
            assert current_run() == "inner"
        assert current_run() == "outer"
    assert current_run() is None


async def test_an_async_tool_sends_once_and_tasks_inherit_the_run() -> None:
    engine = AsyncIdempotent(MemoryStore())
    sent: list[str] = []

    @idempotent_tool(engine=engine)
    async def notify(user: str) -> str:
        sent.append(user)
        return f"msg-{len(sent)}"

    with agent_run("run-1"):
        first = await asyncio.create_task(notify("ana"))
        second = await notify(user="ana")

    assert sent == ["ana"]
    assert first == second == "msg-1"


async def test_async_on_replay_is_applied() -> None:
    engine = AsyncIdempotent(MemoryStore())

    @idempotent_tool(engine=engine, on_replay=lambda r: ("replayed", r))
    async def notify(user: str) -> str:
        return "msg"

    with agent_run("run-1"):
        assert await notify("ana") == "msg"
        assert await notify("ana") == ("replayed", "msg")


def test_an_engine_of_the_wrong_kind_is_refused_at_decoration() -> None:
    with pytest.raises(TypeError, match="AsyncIdempotent"):

        @idempotent_tool(engine=Idempotent(MemoryStore()))
        async def notify(user: str) -> None:  # pragma: no cover - never decorated
            pass

    with pytest.raises(TypeError, match="use Idempotent"):

        @idempotent_tool(engine=AsyncIdempotent(MemoryStore()))
        def send(user: str) -> None:  # pragma: no cover - never decorated
            pass


def test_the_default_engines_come_from_configure() -> None:
    import justonce.asyncio as jasync
    import justonce.decorators as jdec

    previous_sync, previous_async = jdec._default, jasync._default
    sent: list[str] = []
    try:
        justonce.configure(MemoryStore())
        justonce.configure_async(MemoryStore())

        @idempotent_tool()
        def send(user: str) -> None:
            sent.append(user)

        @idempotent_tool()
        async def notify(user: str) -> None:
            sent.append(user)

        with agent_run("run-1"):
            send("ana")
            send("ana")
            asyncio.run(notify("ana"))
            asyncio.run(notify("ana"))
            assert len(run_effects("run-1")) == 1, "run_effects reads the configured engine"
    finally:
        jdec._default, jasync._default = previous_sync, previous_async

    assert sent == ["ana", "ana"]


def test_the_wrapper_keeps_the_signature_a_framework_builds_a_schema_from(
    engine: Idempotent,
) -> None:
    """MCP servers and agent SDKs derive the tool's JSON schema from these."""

    def send_invoice(customer_id: str, amount_cents: int, currency: str = "usd") -> str:
        """Send an invoice."""
        return ""

    wrapped = idempotent_tool(engine=engine)(send_invoice)

    assert inspect.signature(wrapped) == inspect.signature(send_invoice)
    assert typing.get_type_hints(wrapped) == typing.get_type_hints(send_invoice)
    assert wrapped.__name__ == "send_invoice"
    assert wrapped.__doc__ == "Send an invoice."


def test_run_effects_lists_what_one_run_did_and_nothing_else(tmp_path: Any) -> None:
    """The incident question, answered from the ledger rather than the transcript.

    `run-1` is a prefix of `run-10` as text; it must not be one as a run.
    """
    engine = Idempotent(SqliteStore(str(tmp_path / "ledger.db")))
    outbox = Outbox()
    send_invoice = make_tool(engine, outbox)

    with agent_run("run-1"):
        send_invoice("cust-9", 500)
        send_invoice("cust-9", 700)
    with agent_run("run-10"):
        send_invoice("cust-9", 500)

    records = run_effects("run-1", engine=engine)

    assert len(records) == 2
    assert all(r.state is State.SUCCEEDED for r in records)
    assert {r.key for r in records} == {
        tool_call_key(
            "send_invoice",
            {"customer_id": "cust-9", "amount_cents": a, "currency": "usd"},
            run_id="run-1",
        )
        for a in (500, 700)
    }, "a dispatcher using tool_call_key must find the records the decorator wrote"


def test_tool_call_key_reads_the_active_run() -> None:
    with agent_run("run-1"):
        inside = tool_call_key("send", {"to": "ana"})
    assert inside == tool_call_key("send", {"to": "ana"}, run_id="run-1")
    assert inside.startswith("tool:v1:run-1:send:")
    assert tool_call_key("pay", {"amount": 1.5}, run_id="r") == tool_call_key(
        "pay", {"amount": 1.5}, run_id="r"
    )
    with pytest.raises(RuntimeError):
        tool_call_key("send", {"to": "ana"})
