"""RQ integration.

    from justonce.integrations.rq import idempotent_job
    from justonce.keys import operation_key

    justonce.configure(PostgresStore(dsn))

    @idempotent_job(key=lambda order_id: operation_key("charge", order_id))
    def charge(order_id):
        provider.charge(order_id)

    queue.enqueue(charge, order.id, retry=Retry(max=3))

RQ runs a job again under the same job id in three ordinary ways. A worker
that dies mid-job leaves it in the started registry, and the cleanup that finds
it there re-enqueues it if it has retries left. `Retry` re-enqueues a job whose
body raised. And ``rq requeue`` puts a failed job back by hand. Each runs the
body again, and none of that is wrong for a queue. It is wrong for a body that
moves money.

**The lease comes from the job's own timeout.** RQ stops a body at the job's
``timeout``, and its forking worker kills the work horse outright once the job
has run ``timeout + 60`` seconds, checked every ``job_monitoring_interval``
(30 s by default). So unlike a generic decorator, this one knows how long the
body can possibly run, and uses that as the claim's lease instead of the
engine's fifteen-minute default. The default is wrong in both directions here:
a one-hour job would lose its lease while still running, and a thirty-second
job that crashed would hold its key long after RQ wanted to retry it. An
explicit ``ttl_seconds`` shorter than the job timeout is refused before the
claim, because that is the lease that expires under a live body.

**Decorator order does not matter.** RQ stores a job's function as a dotted
path and imports it in the worker, so it runs whatever the module name is
bound to. Above or below ``@rq.decorators.job``, that is this wrapper.

**The module is named `rq` and imports RQ.** Python 3 resolves ``import rq``
absolutely, so this is the real package, not itself.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, cast

from .._unfinished import is_async as calls_async
from .._unfinished import name_of
from ..asyncio import AsyncIdempotent, get_default_async
from ..core import Idempotent
from ..keys import operation_key

try:  # pragma: no cover - import guard
    from rq import get_current_job
    from rq.job import Job
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "the RQ integration requires rq. Install with: pip install justonce[rq]"
    ) from exc

__all__ = ["idempotent_job", "rq_job_key"]

#: Added to the job timeout to get the lease. RQ's forking worker kills the
#: work horse once the job has run ``timeout + 60`` seconds, and only looks
#: every ``job_monitoring_interval`` (30 s by default), so a body can outlive
#: its timeout by up to 90 s. 120 leaves room for a slow check; a worker with a
#: monitoring interval above 60 s needs an explicit ``ttl_seconds``.
HARD_KILL_GRACE_SECONDS = 120


def _current_job() -> Job:
    job = get_current_job()
    if job is None:
        raise RuntimeError(
            "this needs the RQ job being processed, and there is none: it is not "
            "running inside an RQ job. Called directly, the function has no job id "
            "to key on; pass key= built from the arguments instead."
        )
    return job


def rq_job_key() -> str:
    """Key one *job*, from RQ's own job id.

    The default when no `key=` is given, and the weaker of the two guarantees.
    It deduplicates every re-run of one job — the abandoned-job retry, `Retry`,
    ``rq requeue`` — because RQ keeps the id across all of them. The function's
    dotted path is part of the key, so a custom ``job_id`` reused for a
    different function is still a different effect.

    It does **not** deduplicate two enqueues of the same intent:
    ``queue.enqueue(charge, order)`` twice is two jobs with two ids, and both
    run. If what you need is "this order is charged once however many times
    anything enqueues it", pass `key=` and build it from the order.

    Raises:
        RuntimeError: called outside an RQ job.
    """
    job = _current_job()
    return operation_key("rq", job.func_name, job.id)


def _lease(explicit: float | None) -> float | None:
    """The claim lease for the job running now: the job's timeout, plus grace.

    `None` means "use the engine's", which is right when there is no job (a
    direct call) or the job has no timeout (``-1``), because then RQ will not
    stop the body and there is nothing to derive a lease from.
    """
    job = get_current_job()
    timeout = job.timeout if job is not None else None
    if timeout is None or timeout < 0:
        return explicit
    if explicit is None:
        return float(timeout + HARD_KILL_GRACE_SECONDS)
    if explicit < timeout:
        # Before the claim, so a refused job leaves no IN_PROGRESS row behind.
        raise ValueError(
            f"ttl_seconds={explicit} is shorter than this job's timeout of {timeout}s. "
            "RQ lets the body run that long, and a lease that expires first lets "
            "another worker claim the key while this one is still running. Omit "
            "ttl_seconds to derive it from the timeout, or raise it."
        )
    return explicit


def idempotent_job(
    func: Callable[..., Any] | None = None,
    *,
    key: Callable[..., str] | None = None,
    payload: Callable[..., Any] | None = None,
    engine: Idempotent | AsyncIdempotent | None = None,
    ttl_seconds: float | None = None,
    retention_seconds: float | None = None,
) -> Any:
    """Run this job's body at most once per key.

    A later run with the same key does not run the body. It returns the
    recorded return value, so the result RQ stores for the re-run is the first
    run's, not `None`.

    Works on ``def`` and ``async def`` jobs; RQ runs a coroutine job with
    ``asyncio.run``, and an async job is guarded by the async engine.

    Args:
        key: builds the key from the job's own arguments. Omit it to key on
            the job id — see `rq_job_key` for what that does and does not
            promise.
        payload: fingerprinted to catch the same key used for a changed intent.
            Defaults to the job's arguments, which is almost always right.
        engine: an `Idempotent` for a sync job, an `AsyncIdempotent` for an
            async one. Defaults to the one `justonce.configure` or
            `justonce.configure_async` set.
        ttl_seconds: claim lease. Leave it out: inside a worker it is derived
            from the job's timeout. If given, it must be at least that timeout.
        retention_seconds: how long the result stays replayable. It must
            outlive the longest path back onto the queue, including a failed
            job someone requeues by hand next week.

    **There is deliberately no "burn the key on failure" option.** RQ owns the
    retry decision through `Retry`, and a key burned here would turn every
    retry it schedules into a silent no-op: the re-run carries the same job id,
    would find a terminal record, and would return without running. A raising
    body always releases the claim.

    Raises:
        TypeError: at decoration time, if `engine` is the wrong kind for the
            job.
    """

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        is_async = calls_async(target)
        if engine is not None and isinstance(engine, AsyncIdempotent) != is_async:
            raise TypeError(
                f"{name_of(target)} is {'async' if is_async else 'sync'} but engine= is "
                f"{type(engine).__name__}; use "
                f"{'AsyncIdempotent' if is_async else 'Idempotent'}"
            )

        def plan(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, Any, float | None]:
            effect_key = key(*args, **kwargs) if key is not None else rq_job_key()
            fingerprint = payload(*args, **kwargs) if payload is not None else [args, kwargs]
            return effect_key, fingerprint, _lease(ttl_seconds)

        if is_async:

            @functools.wraps(target)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                effect_key, fingerprint, lease = plan(args, kwargs)
                active = (
                    cast(AsyncIdempotent, engine) if engine is not None else get_default_async()
                )
                result = await active.run(
                    effect_key,
                    functools.partial(target, *args, **kwargs),
                    payload=fingerprint,
                    retry_on_failure=True,
                    ttl_seconds=lease,
                    retention_seconds=retention_seconds,
                )
                return result.value

            return async_wrapper

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            effect_key, fingerprint, lease = plan(args, kwargs)
            active = cast(Idempotent, engine) if engine is not None else _default_engine()
            # retry_on_failure=True: the claim is released when the body
            # raises, so the re-run `Retry` schedules, which carries the very
            # job id a job-keyed call is holding, can claim it again.
            result = active.run(
                effect_key,
                functools.partial(target, *args, **kwargs),
                payload=fingerprint,
                retry_on_failure=True,
                ttl_seconds=lease,
                retention_seconds=retention_seconds,
            )
            return result.value

        return wrapper

    if func is not None:
        return decorate(func)
    return decorate


def _default_engine() -> Idempotent:
    from ..decorators import get_default

    return get_default()
