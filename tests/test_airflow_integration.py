"""Airflow integration (#16) — tasks that are cleared and run again.

Driven through ``dag.test()``, so a task goes through Airflow's own execution
path: TaskFlow, its context injection, XCom, dynamic mapping. Running a DAG
again for the same logical date is what clearing it does: the same dag, task
and logical date, and a body that runs a second time.

Airflow pins hundreds of packages, so it is not in the dev extra and these skip
without it. CI runs them in their own job, on Airflow 2 and 3:

    pip install apache-airflow && pytest tests/test_airflow_integration.py
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import tempfile
from collections.abc import Iterator
from typing import Any, Callable

import pytest

if importlib.util.find_spec("airflow") is None:
    pytest.skip("pip install apache-airflow", allow_module_level=True)

# Read when airflow is first imported, so it has to come before that.
os.environ["AIRFLOW_HOME"] = tempfile.mkdtemp(prefix="justonce-airflow-")
os.environ["AIRFLOW__CORE__LOAD_EXAMPLES"] = "False"
os.environ["AIRFLOW__CORE__UNIT_TEST_MODE"] = "False"

import airflow

if airflow.__version__.startswith("2."):  # the authoring API moved in Airflow 3
    from airflow.decorators import dag, task
    from airflow.exceptions import AirflowSkipException
    from airflow.operators.python import PythonOperator
else:
    from airflow.providers.standard.operators.python import PythonOperator
    from airflow.sdk import dag, task
    from airflow.sdk.exceptions import AirflowSkipException

import justonce.decorators as jdec
from justonce import Idempotent
from justonce.integrations.airflow import airflow_task_key, idempotent_task
from justonce.keys import operation_key
from justonce.stores import MemoryStore
from justonce.stores.base import State

AIRFLOW_2 = airflow.__version__.startswith("2.")
UTC = dt.timezone.utc
DAY_1 = dt.datetime(2026, 1, 1, tzinfo=UTC)
DAY_2 = dt.datetime(2026, 1, 2, tzinfo=UTC)

#: Every effect a task body performs. The assertions are about this list,
#: because the side effect is the thing that must happen once.
RUNS: list[Any] = []


@pytest.fixture(scope="session", autouse=True)
def _database() -> None:
    from airflow.utils.db import initdb

    initdb()
    if not AIRFLOW_2:
        from airflow.dag_processing.bundles.manager import DagBundlesManager

        DagBundlesManager().sync_bundles_to_db()


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    RUNS.clear()
    yield


@pytest.fixture()
def engine() -> Idempotent:
    return Idempotent(MemoryStore())


def run(build: Callable[[], Any], logical_date: dt.datetime = DAY_1) -> str:
    """Run a one-off DAG whose tasks `build` declares; return its final state.

    Calling it again with the same date is the re-run: ``dag.test()`` clears the
    task instances of that date before it starts.
    """

    @dag(dag_id="pay", schedule=None, start_date=DAY_1, catchup=False)
    def pay() -> None:
        build()

    declared = pay()
    if AIRFLOW_2:
        result = declared.test(execution_date=logical_date)
    else:
        # Airflow 3 only runs a DAG it has serialized, which it does by reading
        # the DAGs folder. This one exists only here.
        from airflow.dag_processing.dagbag import DagBag, sync_bag_to_db

        bag = DagBag(dag_folder=os.devnull)
        bag.bag_dag(declared)
        sync_bag_to_db(bag, "dags-folder", None)
        result = declared.test(logical_date=logical_date)
    return str(getattr(result.state, "value", result.state))


def test_without_it_a_rerun_charges_twice() -> None:
    """The failure this integration exists for."""

    @task
    def charge(order: str) -> None:
        RUNS.append(order)

    run(lambda: charge("o1"))
    run(lambda: charge("o1"))
    assert RUNS == ["o1", "o1"]


def test_a_rerun_of_the_same_logical_date_charges_once(engine: Idempotent) -> None:
    @task
    @idempotent_task(engine=engine)
    def charge(order: str) -> None:
        RUNS.append(order)

    assert run(lambda: charge("o1")) == "success"
    assert run(lambda: charge("o1")) == "success"
    assert RUNS == ["o1"]


def test_the_next_logical_date_is_a_different_effect(engine: Idempotent) -> None:
    @task
    @idempotent_task(engine=engine)
    def charge(order: str) -> None:
        RUNS.append(order)

    run(lambda: charge("o1"), DAY_1)
    run(lambda: charge("o1"), DAY_2)
    assert RUNS == ["o1", "o1"]


def test_a_downstream_task_gets_the_first_runs_return_value(engine: Idempotent) -> None:
    """Clearing a task deletes its XCom. The re-run has to put it back."""
    seen: list[Any] = []

    @task
    @idempotent_task(engine=engine)
    def charge(order: str) -> dict[str, Any]:
        RUNS.append(order)
        return {"id": f"ch_{len(RUNS)}"}

    @task
    def book(result: dict[str, Any]) -> None:
        seen.append(result)

    run(lambda: book(charge("o1")))
    run(lambda: book(charge("o1")))
    assert seen == [{"id": "ch_1"}, {"id": "ch_1"}]


def test_the_airflow_context_is_not_part_of_the_payload(engine: Idempotent) -> None:
    """Airflow passes ``ti`` and friends to a body that asks for them, and they
    differ on every try. Fingerprinted, each re-run would be refused as key
    reuse."""

    @task
    @idempotent_task(engine=engine)
    def charge(order: str, ti: Any = None, **context: Any) -> None:
        RUNS.append((order, ti.task_id, "run_id" in context))

    assert run(lambda: charge("o1")) == "success"
    assert run(lambda: charge("o1")) == "success"
    assert RUNS == [("o1", "charge", True)]


def test_a_rerun_with_a_changed_argument_is_refused(engine: Idempotent) -> None:
    """An upstream task recomputed the amount after the charge went out."""

    @task
    @idempotent_task(engine=engine)
    def charge(amount: int) -> None:
        RUNS.append(amount)

    run(lambda: charge(500))
    assert run(lambda: charge(900)) == "failed"
    assert RUNS == [500]


def test_each_mapped_task_is_its_own_effect(engine: Idempotent) -> None:
    @task
    @idempotent_task(engine=engine)
    def charge(order: str) -> None:
        RUNS.append(order)

    run(lambda: charge.expand(order=["o1", "o2", "o3"]))
    run(lambda: charge.expand(order=["o1", "o2", "o3"]))
    assert sorted(RUNS) == ["o1", "o2", "o3"]


def test_a_key_from_the_arguments_covers_other_dates_too(engine: Idempotent) -> None:
    @task
    @idempotent_task(key=lambda order: operation_key("charge", order), engine=engine)
    def charge(order: str) -> None:
        RUNS.append(order)

    run(lambda: charge("o1"), DAY_1)
    run(lambda: charge("o1"), DAY_2)
    assert RUNS == ["o1"]
    assert engine.lookup("charge:v1:o1") is not None


def test_a_key_function_is_not_given_the_context(engine: Idempotent) -> None:
    @task
    @idempotent_task(key=lambda order: operation_key("charge", order), engine=engine)
    def charge(order: str, ti: Any = None) -> None:
        RUNS.append(ti.task_id)

    assert run(lambda: charge("o1")) == "success"
    assert RUNS == ["charge"]


def test_a_python_operator_callable_is_guarded_too(engine: Idempotent) -> None:
    @idempotent_task(engine=engine)
    def charge(order: str, **context: Any) -> None:
        RUNS.append(order)

    for _ in range(2):
        state = run(
            lambda: PythonOperator(task_id="c", python_callable=charge, op_args=["o1"])
        )
        assert state == "success"
    assert RUNS == ["o1"]


def test_a_skipped_task_can_run_later(engine: Idempotent) -> None:
    skip = [True]

    @task
    @idempotent_task(engine=engine)
    def charge(order: str) -> None:
        if skip.pop() if skip else False:
            raise AirflowSkipException("not ready")
        RUNS.append(order)

    run(lambda: charge("o1"))
    run(lambda: charge("o1"))
    assert RUNS == ["o1"]


def test_the_lease_comes_from_the_execution_timeout(engine: Idempotent) -> None:
    leases: list[float] = []

    def body() -> None:
        (record,) = engine.query(states=[State.IN_PROGRESS])
        assert record.expires_at is not None and record.created_at is not None
        leases.append(record.expires_at - record.created_at)

    timed = idempotent_task(key=lambda: "timed", engine=engine)(body)
    untimed = idempotent_task(key=lambda: "untimed", engine=engine)(body)

    def build() -> None:
        task(execution_timeout=dt.timedelta(hours=1), task_id="timed")(timed)()

    run(build)
    run(lambda: task(task_id="untimed")(untimed)())
    assert leases == [pytest.approx(3660, abs=1), pytest.approx(900, abs=1)]


def test_a_lease_shorter_than_the_timeout_is_refused_before_claiming(
    engine: Idempotent,
) -> None:
    @task(execution_timeout=dt.timedelta(hours=1))
    @idempotent_task(key=lambda: "short", engine=engine, ttl_seconds=60)
    def charge() -> None:
        RUNS.append("ran")

    assert run(lambda: charge()) == "failed"
    assert RUNS == []
    assert engine.lookup("short") is None


def test_the_engine_can_be_built_inside_the_task() -> None:
    """A store opened at module level is opened every time the DAG is parsed."""
    store, built = MemoryStore(), []

    def make() -> Idempotent:
        built.append(1)
        return Idempotent(store)

    @task
    @idempotent_task(engine=make)
    def charge(order: str) -> None:
        RUNS.append(order)

    def parse() -> None:
        charge("o1")
        assert len(built) == parsed_with

    parsed_with = 0
    run(parse)
    parsed_with = 1
    run(parse)
    assert RUNS == ["o1"] and len(built) == 2


def test_the_configured_engine_is_the_default(
    engine: Idempotent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jdec, "_default", engine)

    @task
    @idempotent_task
    def charge(order: str) -> None:
        RUNS.append(order)

    run(lambda: charge("o1"))
    run(lambda: charge("o1"))
    assert RUNS == ["o1"]


# -- the key itself, from the context Airflow gives a task --------------------


def key_for(monkeypatch: pytest.MonkeyPatch, **context: Any) -> str:
    class TaskInstance:
        dag_id, task_id, map_index = "pay", "charge", context.pop("map_index", -1)

    context = {"ti": TaskInstance(), "run_id": "r1", **context}
    monkeypatch.setattr(
        "justonce.integrations.airflow.get_current_context", lambda: context
    )
    return airflow_task_key()


def test_the_key_names_the_dag_task_and_logical_date(monkeypatch: pytest.MonkeyPatch) -> None:
    assert key_for(monkeypatch, logical_date=DAY_1) == (
        "airflow:v1:pay:charge:-1:logical:2026-01-01T00:00:00+00:00"
    )


def test_one_instant_in_two_time_zones_is_one_key(monkeypatch: pytest.MonkeyPatch) -> None:
    ist = DAY_1.astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    assert key_for(monkeypatch, logical_date=ist) == key_for(monkeypatch, logical_date=DAY_1)


@pytest.mark.parametrize("missing", [{}, {"logical_date": None}])
def test_runs_without_a_logical_date_do_not_share_a_key(
    monkeypatch: pytest.MonkeyPatch, missing: dict[str, Any]
) -> None:
    """Airflow 3 gives none to a manual or asset-triggered run. Keyed on
    ``None``, every one of them after the first would be skipped."""
    first = key_for(monkeypatch, run_id="r1", **missing)
    second = key_for(monkeypatch, run_id="r2", **missing)
    assert first == "airflow:v1:pay:charge:-1:run:r1"
    assert first != second


def test_a_mapped_index_cannot_be_mistaken_for_part_of_a_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert key_for(monkeypatch, run_id="r:3", map_index=-1) != key_for(
        monkeypatch, run_id="r", map_index=3
    )


# -- misuse -------------------------------------------------------------------


def test_called_directly_it_needs_a_key(engine: Idempotent) -> None:
    keyed = idempotent_task(key=lambda order: order, engine=engine)(RUNS.append)
    keyed("o1")
    keyed("o1")
    assert RUNS == ["o1"]
    with pytest.raises(RuntimeError, match="key="):
        idempotent_task(engine=engine)(RUNS.append)("o1")


def test_above_the_task_decorator_is_refused() -> None:
    """There it would guard declaring the task, at parse time, not running it."""

    @task
    def charge() -> None: ...

    with pytest.raises(TypeError, match="under @task"):
        idempotent_task(charge)


def test_an_async_task_is_refused() -> None:
    async def charge() -> None: ...

    with pytest.raises(TypeError, match="async"):
        idempotent_task(charge)
