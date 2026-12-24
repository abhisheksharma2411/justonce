"""Airflow integration (#16).

    from airflow.sdk import dag, task
    from justonce.integrations.airflow import idempotent_task

    def engine():
        return Idempotent(PostgresStore(os.environ["JUSTONCE_DSN"]))

    @task(retries=3, execution_timeout=timedelta(minutes=10))
    @idempotent_task(engine=engine)
    def pay_suppliers(batch_id):
        return provider.pay(batch_id)

Clearing a task is how Airflow is operated: a downstream task failed, someone
clears the run, and every task in it runs again. So does a task whose worker
stopped sending heartbeats, and one that raised with retries left. None of that
is wrong for a scheduler. It is wrong for a task that moved money.

**The key is the dag, the task, the map index and the logical date.** Not the
wall clock: a re-run of Monday's work is Monday's key whenever it happens, and
Tuesday's run has another. Airflow 3 gives a manual run no logical date unless
asked, and an asset-triggered run never has one. Those are keyed on the run id,
which clearing keeps; keyed on the missing date, every such run after the first
would be skipped.

**A re-run returns the first run's return value**, so it is pushed to XCom
again. Clearing a task deletes its XCom, and a downstream task reading an empty
one is how "we skipped the duplicate" becomes a different bug.

**The lease comes from ``execution_timeout``** when the task has one, since
Airflow stops the body there. Without one the engine's applies, fifteen minutes
by default, and a longer task needs ``ttl_seconds``. When a worker dies mid-body
its claim is held until the lease runs out, and a retry before then fails with
`OperationInFlightError`: the first attempt may still be paying. Give the task
enough ``retries`` and ``retry_delay`` to outlast the lease.

**Put it under ``@task``.** Above, it would wrap declaring the task, which
happens each time the file is parsed, and never the work. It wraps the function
given to ``PythonOperator(python_callable=...)`` the same way. It does not work
with ``@task.virtualenv``, ``@task.docker`` and the others that run the body in
another interpreter, where this process's engine does not exist.

**The module is named `airflow` and imports Airflow.** Python 3 resolves
``import airflow`` absolutely, so this is the real package, not itself.
"""

from __future__ import annotations

import datetime as dt
import functools
import inspect
from collections.abc import Mapping
from typing import Any, Callable

from ..core import Idempotent
from ..decorators import _default_payload, get_default
from ..keys import operation_key

try:
    from airflow.sdk import get_current_context
except ImportError:
    try:  # Airflow 2
        from airflow.operators.python import get_current_context
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "the Airflow integration requires Airflow 2 or 3: pip install apache-airflow"
        ) from exc

__all__ = ["airflow_task_key", "idempotent_task"]

#: Added to ``execution_timeout`` to get the lease. The timeout is raised inside
#: the body, which then still has its own cleanup to run.
TIMEOUT_GRACE_SECONDS = 60


def _context() -> Mapping[str, Any]:
    """The running task's context, or an empty one outside a task."""
    try:
        context: Mapping[str, Any] = get_current_context()
    except Exception:
        # Airflow 2 raises AirflowException and Airflow 3 RuntimeError, both
        # only to say there is no task running.
        return {}
    return context


def airflow_task_key() -> str:
    """Key one task instance's work: the default when no `key=` is given.

    Built from the dag id, task id, map index and logical date, or the run id
    for a run with no logical date. It is the same for every retry and every
    clear of that task instance.

    It does **not** cover the same intent in two runs. If two runs can both be
    asked to pay order 17, pass `key=` and build it from the order. Do the same
    for a mapped task whose input list can change order: the map index is a
    position in that list, not an identity.

    Raises:
        RuntimeError: called outside an Airflow task.
    """
    context = _context()
    if not context:
        raise RuntimeError(
            "this needs a running Airflow task, and there is none. Called directly, "
            "the function has no dag run to key on; pass key= built from the "
            "arguments instead."
        )
    ti = context["ti"]
    logical_date: dt.datetime | None = context.get("logical_date")
    # The map index comes before the run id, which may itself contain a ':'.
    instance = (ti.dag_id, ti.task_id, ti.map_index)
    if logical_date is None:
        return operation_key("airflow", *instance, "run", context["run_id"])
    # In UTC, so changing the DAG's time zone does not change past keys.
    moment = logical_date.astimezone(dt.timezone.utc).isoformat()
    return operation_key("airflow", *instance, "logical", moment)


def _lease(context: Mapping[str, Any], explicit: float | None) -> float | None:
    """The claim lease: ``execution_timeout`` plus grace, or `explicit`.

    `None` means the engine's own.
    """
    timeout = getattr(context.get("task"), "execution_timeout", None)
    if timeout is None:
        return explicit
    seconds: float = timeout.total_seconds()
    if explicit is None:
        return seconds + TIMEOUT_GRACE_SECONDS
    if explicit < seconds:
        # Before the claim, so a refused task leaves no IN_PROGRESS row behind.
        raise ValueError(
            f"ttl_seconds={explicit} is shorter than this task's execution_timeout of "
            f"{seconds:.0f}s. Airflow lets the body run that long, and a lease that "
            "expires first lets a cleared copy claim the key while this one is still "
            "running. Omit ttl_seconds to derive it from the timeout, or raise it."
        )
    return explicit


def idempotent_task(
    func: Callable[..., Any] | None = None,
    *,
    key: Callable[..., str] | None = None,
    payload: Callable[..., Any] | None = None,
    engine: Idempotent | Callable[[], Idempotent] | None = None,
    ttl_seconds: float | None = None,
    retention_seconds: float | None = None,
) -> Any:
    """Run this task's body at most once per key.

    A later run with the same key does not run the body, and returns the
    recorded value, which Airflow pushes to XCom as usual. The value must be
    JSON-serialisable.

    Args:
        key: builds the key from the task's own arguments. The Airflow context
            is left out of the call. Omit it for `airflow_task_key`.
        payload: fingerprinted to catch a key reused for a changed intent, and
            also called without the context. Defaults to the task's arguments,
            so a re-run whose upstream now computes a different amount raises
            `KeyReuseError` instead of reporting the old payment as the new one.
        engine: an `Idempotent`, or a function returning one. Prefer the
            function: Airflow imports the DAG file over and over to parse it,
            and a store opened at module level connects every time. Defaults to
            the engine `justonce.configure` set.
        ttl_seconds: claim lease. Leave it out for a task with an
            ``execution_timeout``. If given, it must be at least that.
        retention_seconds: how long the result stays replayable. It must
            outlive the oldest run anyone would clear.

    A body that raises releases its claim, ``AirflowSkipException`` included,
    so Airflow's own ``retries`` keep working.

    Raises:
        TypeError: at decoration time, for an ``async def`` task or when placed
            above ``@task``.
    """

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        if hasattr(target, "expand") and hasattr(target, "override"):
            raise TypeError(
                "put @idempotent_task under @task, next to the function. Above it, it "
                "would guard declaring the task when the DAG is parsed, not running it."
            )
        if inspect.iscoroutinefunction(target):
            raise TypeError("@idempotent_task does not support async def tasks")

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            context = _context()
            # Airflow passes `ti`, `run_id` and the rest to a body that names
            # them. They change on every try, so they are not part of the
            # intent. Airflow refuses a task argument with one of their names.
            own = {name: value for name, value in kwargs.items() if name not in context}
            effect_key = key(*args, **own) if key is not None else airflow_task_key()
            body = payload(*args, **own) if payload is not None else _default_payload(args, own)
            lease = _lease(context, ttl_seconds)
            if engine is None:
                active = get_default()
            else:
                active = engine if isinstance(engine, Idempotent) else engine()
            return active.run(
                effect_key,
                lambda: target(*args, **kwargs),
                payload=body,
                retry_on_failure=True,
                ttl_seconds=lease,
                retention_seconds=retention_seconds,
            ).value

        return wrapper

    if func is not None:
        return decorate(func)
    return decorate
