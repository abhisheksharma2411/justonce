"""RQ integration — jobs that run again with the same id.

Driven through a real `SimpleWorker` against a real Redis, so a job goes
through RQ's own execution path: `get_current_job`, `Retry`, the result it
stores. A redelivery is arranged the way RQ produces one: the same job, with
the same id, put back on the queue. That is what the abandoned-job cleanup and
`Retry` both do.

RQ imports a job's function by its dotted path, so every job here is defined at
module level; a function defined inside a test cannot be found by the worker.

Without a Redis server these skip, like the Redis store's tests:

    JUSTONCE_TEST_REDIS_URL=redis://localhost:6379/0 pytest tests/test_rq_integration.py
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

rq = pytest.importorskip("rq", reason="pip install justonce[rq]")
redis_py = pytest.importorskip("redis", reason="pip install justonce[rq]")

from rq import Queue, Retry, SimpleWorker  # noqa: E402
from rq.decorators import job as rq_job  # noqa: E402
from rq.job import Job, JobStatus  # noqa: E402

import justonce  # noqa: E402
import justonce.asyncio as jasync  # noqa: E402
import justonce.decorators as jdec  # noqa: E402
from justonce import AsyncIdempotent, Idempotent  # noqa: E402
from justonce.integrations.rq import idempotent_job, rq_job_key  # noqa: E402
from justonce.keys import operation_key  # noqa: E402
from justonce.stores import MemoryStore  # noqa: E402
from justonce.stores.base import State  # noqa: E402

REDIS_URL = os.environ.get("JUSTONCE_TEST_REDIS_URL")

pytestmark = pytest.mark.skipif(
    not REDIS_URL, reason="set JUSTONCE_TEST_REDIS_URL to run the RQ integration tests"
)

#: Every effect a job body performs, in order. The assertions are always about
#: this list, because the side effect is the thing that must happen once.
RUNS: list[Any] = []
#: Claim leases observed from inside a running body.
LEASES: list[float] = []
#: Bodies that should fail once before succeeding, by order id.
FLAKY: set[str] = set()


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    RUNS.clear()
    LEASES.clear()
    FLAKY.clear()
    yield


@pytest.fixture()
def engine() -> Iterator[Idempotent]:
    """The process default, which is what an RQ job sees when it is imported."""
    previous_sync, previous_async = jdec._default, jasync._default
    store = MemoryStore()
    configured = justonce.configure(store)
    justonce.configure_async(store)
    try:
        yield configured
    finally:
        jdec._default, jasync._default = previous_sync, previous_async


@pytest.fixture()
def queue() -> Iterator[Queue]:
    assert REDIS_URL is not None
    connection = redis_py.Redis.from_url(REDIS_URL)
    # A queue of its own, so a job left behind by one test is never run by
    # another. Job ids are uuids, so their keys cannot collide either.
    q = Queue(f"jo-test-{uuid.uuid4().hex[:12]}", connection=connection)
    try:
        yield q
    finally:
        q.empty()
        connection.close()


def work(queue: Queue) -> None:
    SimpleWorker([queue], connection=queue.connection).work(burst=True)


def redeliver(queue: Queue, job: Job) -> None:
    """Put the same job, same id, back on the queue.

    What RQ's abandoned-job cleanup does when a worker died before marking the
    job finished, and what `Retry` and `rq requeue` do too.
    """
    queue.enqueue_job(job)


# -- jobs ---------------------------------------------------------------------


@idempotent_job
def charge_by_job(order_id: str) -> str:
    RUNS.append(order_id)
    return f"ch_{len(RUNS)}"


@idempotent_job(key=lambda order_id, amount=100: operation_key("charge", order_id))
def charge_by_order(order_id: str, amount: int = 100) -> str:
    RUNS.append((order_id, amount))
    return f"ch_{len(RUNS)}"


@idempotent_job(key=lambda order_id: operation_key("charge", order_id))
def charge_flaky(order_id: str) -> str:
    if order_id in FLAKY:
        FLAKY.discard(order_id)
        raise ConnectionError("provider timed out")
    RUNS.append(order_id)
    return "ok"


@idempotent_job
def record_lease(order_id: str) -> None:
    record = jdec.get_default().store.lookup(rq_job_key())
    assert record is not None and record.state is State.IN_PROGRESS
    assert record.expires_at is not None and record.created_at is not None
    LEASES.append(record.expires_at - record.created_at)
    RUNS.append(order_id)


@idempotent_job(ttl_seconds=60)
def short_lease(order_id: str) -> None:
    RUNS.append(order_id)


@idempotent_job(ttl_seconds=900)
def long_enough_lease(order_id: str) -> None:
    RUNS.append(order_id)


@idempotent_job
async def charge_async(order_id: str) -> str:
    RUNS.append(order_id)
    return f"ch_{len(RUNS)}"


@rq_job("default", connection=None)  # type: ignore[arg-type]
@idempotent_job
def wrapped_under_rq_job(order_id: str) -> None:
    RUNS.append(order_id)


@idempotent_job
@rq_job("default", connection=None)  # type: ignore[arg-type]
def wrapped_over_rq_job(order_id: str) -> None:
    RUNS.append(order_id)


# -- redelivery ---------------------------------------------------------------


def test_a_redelivered_job_runs_the_body_once(queue: Queue, engine: Idempotent) -> None:
    """The whole point: RQ runs one job twice, the effect happens once."""
    job = queue.enqueue(charge_by_job, "order-1")
    work(queue)
    redeliver(queue, job)
    work(queue)

    assert RUNS == ["order-1"]
    assert job.get_status(refresh=True) == JobStatus.FINISHED


def test_the_redelivery_returns_the_first_result(queue: Queue, engine: Idempotent) -> None:
    """RQ stores what the job returned; a replay must store the same thing, not None."""
    job = queue.enqueue(charge_by_order, "order-1")
    work(queue)
    redeliver(queue, job)
    work(queue)

    job.refresh()
    assert RUNS == [("order-1", 100)]
    assert job.return_value() == "ch_1"
    results = job.results()
    assert len(results) == 2  # RQ executed the job twice...
    assert {r.return_value for r in results} == {"ch_1"}  # ...and both report the charge


def test_the_job_key_does_not_dedupe_two_enqueues_of_one_intent(
    queue: Queue, engine: Idempotent
) -> None:
    """Keyed on the job id, two enqueues are two jobs. This is the documented limit."""
    queue.enqueue(charge_by_job, "order-1")
    queue.enqueue(charge_by_job, "order-1")
    work(queue)

    assert RUNS == ["order-1", "order-1"]


def test_an_intent_key_dedupes_two_enqueues(queue: Queue, engine: Idempotent) -> None:
    """With `key=` built from the order, enqueueing twice still charges once."""
    first = queue.enqueue(charge_by_order, "order-1")
    second = queue.enqueue(charge_by_order, "order-1")
    work(queue)

    assert RUNS == [("order-1", 100)]
    assert first.return_value() == second.return_value() == "ch_1"


def test_the_same_key_with_different_arguments_fails_the_job(
    queue: Queue, engine: Idempotent
) -> None:
    """Same order, different amount: a changed intent, refused rather than replayed."""
    queue.enqueue(charge_by_order, "order-1", 100)
    second = queue.enqueue(charge_by_order, "order-1", 250)
    work(queue)

    assert RUNS == [("order-1", 100)]
    assert second.get_status(refresh=True) == JobStatus.FAILED
    assert "KeyReuseError" in (second.latest_result().exc_string or "")


def test_a_failed_body_releases_the_key_so_retry_can_run(queue: Queue, engine: Idempotent) -> None:
    """`Retry` re-runs the same job id. A burned key would make that retry a no-op."""
    FLAKY.add("order-1")
    job = queue.enqueue(charge_flaky, "order-1", retry=Retry(max=1))
    work(queue)

    assert RUNS == ["order-1"]
    assert job.get_status(refresh=True) == JobStatus.FINISHED


def test_the_key_is_scoped_to_the_function(queue: Queue, engine: Idempotent) -> None:
    """Two functions given one custom job id are still two effects."""
    queue.enqueue(charge_by_job, "order-1", job_id="nightly-1")
    work(queue)
    queue.enqueue(charge_async, "order-2", job_id="nightly-1")
    work(queue)

    assert RUNS == ["order-1", "order-2"]


# -- the lease ----------------------------------------------------------------


def test_the_lease_follows_the_job_timeout(queue: Queue, engine: Idempotent) -> None:
    """A one-hour job must not hold a fifteen-minute lease.

    The engine default is 15 minutes. If that were the lease for a job RQ lets
    run for an hour, a second worker could reclaim the key while the body was
    still running.
    """
    assert engine.ttl_seconds == 15 * 60
    queue.enqueue(record_lease, "order-1", job_timeout=3600)
    work(queue)

    assert RUNS == ["order-1"]
    (lease,) = LEASES
    assert 3600 + 60 < lease <= 3600 + 120 + 1


def test_the_lease_follows_a_short_job_timeout_too(queue: Queue, engine: Idempotent) -> None:
    """A short job frees its key sooner after a crash, so RQ's retry can claim it."""
    queue.enqueue(record_lease, "order-1", job_timeout=30)
    work(queue)

    (lease,) = LEASES
    assert 30 + 60 < lease <= 30 + 120 + 1


def test_a_job_without_a_timeout_uses_the_engine_lease(queue: Queue, engine: Idempotent) -> None:
    """`job_timeout=-1` means RQ never stops the body, so there is nothing to derive from."""
    queue.enqueue(record_lease, "order-1", job_timeout=-1)
    work(queue)

    (lease,) = LEASES
    assert lease == pytest.approx(engine.ttl_seconds, abs=1)


def test_a_lease_shorter_than_the_job_timeout_is_refused(queue: Queue, engine: Idempotent) -> None:
    """RQ lets this body run for ten minutes; a one-minute lease can expire under it."""
    job = queue.enqueue(short_lease, "order-1", job_timeout=600)
    work(queue)

    assert RUNS == []
    assert job.get_status(refresh=True) == JobStatus.FAILED
    assert "ttl_seconds" in (job.latest_result().exc_string or "")
    # Refused before the claim: no IN_PROGRESS row left for a call that never ran.
    assert engine.store.lookup(operation_key("rq", job.func_name, job.id)) is None


def test_an_explicit_lease_that_covers_the_timeout_is_used(
    queue: Queue, engine: Idempotent
) -> None:
    job = queue.enqueue(long_enough_lease, "order-1", job_timeout=600)
    work(queue)

    assert RUNS == ["order-1"]
    assert job.get_status(refresh=True) == JobStatus.FINISHED


# -- shapes -------------------------------------------------------------------


def test_an_async_job_runs_once(queue: Queue, engine: Idempotent) -> None:
    """RQ runs a coroutine job with asyncio.run; the async engine guards it."""
    job = queue.enqueue(charge_async, "order-1")
    work(queue)
    redeliver(queue, job)
    work(queue)

    assert RUNS == ["order-1"]
    assert job.return_value() == "ch_1"


@pytest.mark.parametrize("fn", [wrapped_under_rq_job, wrapped_over_rq_job])
def test_either_order_with_rq_job_decorator_is_guarded(
    queue: Queue, engine: Idempotent, fn: Any
) -> None:
    """RQ imports the job by name, so whichever decorator is outermost, the wrapper runs."""
    job = queue.enqueue(fn, "order-1")
    work(queue)
    redeliver(queue, job)
    work(queue)

    assert RUNS == ["order-1"]


def test_rq_job_key_outside_a_job_raises() -> None:
    with pytest.raises(RuntimeError, match="inside an RQ job"):
        rq_job_key()


def test_calling_the_job_directly_without_key_raises(engine: Idempotent) -> None:
    """Outside a worker there is no job id; guessing a key would be worse than failing."""
    with pytest.raises(RuntimeError, match="inside an RQ job"):
        charge_by_job("order-1")
    assert RUNS == []


def test_calling_the_job_directly_with_key_is_guarded(engine: Idempotent) -> None:
    """A key built from the arguments needs no job, so a direct call is deduplicated too."""
    assert charge_by_order("order-1") == "ch_1"
    assert charge_by_order("order-1") == "ch_1"
    assert RUNS == [("order-1", 100)]


def test_the_wrong_engine_kind_is_refused_at_decoration() -> None:
    with pytest.raises(TypeError, match="AsyncIdempotent"):

        @idempotent_job(engine=Idempotent(MemoryStore()))
        async def a(order_id: str) -> None: ...

    with pytest.raises(TypeError, match="Idempotent"):

        @idempotent_job(engine=AsyncIdempotent(MemoryStore()))
        def b(order_id: str) -> None: ...


def test_an_explicit_engine_is_used(queue: Queue) -> None:
    """`engine=` wins over the process default."""
    mine = Idempotent(MemoryStore())
    calls: list[str] = []

    @idempotent_job(engine=mine, key=lambda order_id: operation_key("x", order_id))
    def direct(order_id: str) -> None:
        calls.append(order_id)

    direct("o1")
    direct("o1")
    assert calls == ["o1"]
    assert mine.lookup(operation_key("x", "o1")) is not None
