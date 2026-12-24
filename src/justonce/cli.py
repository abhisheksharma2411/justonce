"""`justonce` command line entry point.

Sweeping exists as `Engine.sweep()` and works, but nothing calls it, so in
practice the table grows until somebody notices (#45). Retention here is a
correctness parameter — it has to outlive the longest replay chain — so leaving
it to "the operator will remember" is not good enough.

A console script rather than a Django management command, for two reasons. The
Django store is deliberately app-less ("No app to install, no migration to run
through `INSTALLED_APPS`"), and a management command would require exactly the
app that design avoids. And a script serves every store, not only Django, which
is what the "cron one-liner for everyone else" in #45 actually needs.

The engine is named the way gunicorn names an app — `package.module:attribute` —
because the sweeper has to operate on the *same* store configuration as the
application, and re-deriving that from flags would let the two drift apart.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from typing import Any

from .errors import StoreError

TARGET_HELP = "import path of the engine to sweep, as package.module:attribute"


class EngineLoadError(Exception):
    """The `module:attribute` target could not be resolved to an engine."""


def load_engine(target: str, requires: Sequence[str] = ("sweep", "oldest_unresolved_age")) -> Any:
    """Import `package.module:attribute` and return it.

    Failures are raised as one error type carrying the reason, because the
    three ways this goes wrong — bad syntax, unimportable module, missing
    attribute — are indistinguishable to the operator from the outside, and a
    bare ImportError traceback from cron tells them nothing actionable.
    """
    if target.count(":") != 1:
        raise EngineLoadError(
            f"expected package.module:attribute, got {target!r}"
        )
    module_name, _, attribute = target.partition(":")
    if not module_name or not attribute:
        raise EngineLoadError(
            f"expected package.module:attribute, got {target!r}"
        )
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise EngineLoadError(f"cannot import {module_name!r}: {exc}") from exc
    try:
        engine = getattr(module, attribute)
    except AttributeError as exc:
        raise EngineLoadError(
            f"{module_name!r} has no attribute {attribute!r}"
        ) from exc
    # Per command, not one global list. A Store has `sweep` too, so checking
    # only that accepts the likeliest mistake — naming the store instead of the
    # engine — and then dies on an unbound-method TypeError from inside cron.
    # But demanding every method any subcommand might want would reject a
    # legitimate minimal engine from a command that never calls them, so each
    # command asks for what it actually uses.
    missing = [name for name in requires if not callable(getattr(engine, name, None))]
    if missing:
        raise EngineLoadError(
            f"{target!r} is {type(engine).__name__}, which has no "
            f"{' or '.join(missing)}(); point this at a justonce engine, "
            "not at a store"
        )
    return engine


_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> float:
    """`90`, `30s`, `15m`, `1h`, `7d` as seconds.

    A bare number is seconds. Anything else is rejected rather than guessed:
    an operator who types `1hr` during an incident should be told, not silently
    given one second and an empty list that looks like good news.
    """
    raw = text.strip().lower()
    if not raw:
        raise ValueError("empty duration")
    unit = _DURATION_UNITS.get(raw[-1])
    if unit is None:
        number, unit = raw, 1
    else:
        number = raw[:-1]
    try:
        value = float(number)
    except ValueError:
        raise ValueError(
            f"expected a duration like 30s, 15m, 1h, 7d — got {text!r}"
        ) from None
    if value < 0:
        raise ValueError(f"duration cannot be negative: {text!r}")
    return value * unit


def _age(record: Any, now: float) -> float | None:
    written = record.updated_at or record.created_at
    return None if written is None else max(0.0, now - written)


def _record_row(record: Any, now: float) -> str:
    age = _age(record, now)
    age_text = "unknown" if age is None else f"{age:.0f}s"
    return f"{record.key}\t{record.state.value}\tattempts={record.attempts}\tage={age_text}"


def _unresolved(args: argparse.Namespace, out: Any) -> int:
    try:
        engine = load_engine(args.engine, requires=("unresolved", "now"))
    except EngineLoadError as exc:
        print(f"justonce unresolved: {exc}", file=sys.stderr)
        return 2

    older_than = None
    if args.older_than is not None:
        try:
            older_than = parse_duration(args.older_than)
        except ValueError as exc:
            print(f"justonce unresolved: {exc}", file=sys.stderr)
            return 2

    records = engine.unresolved(older_than=older_than, limit=args.limit)
    now = engine.now()
    for record in records:
        print(_record_row(record, now), file=out)
    # A count on stderr so piping stdout into something stays clean, and an
    # empty list is still visibly an answer rather than a command that did
    # nothing.
    print(f"{len(records)} unresolved record(s)", file=sys.stderr)
    return 0


def _abandoned(args: argparse.Namespace, out: Any) -> int:
    try:
        engine = load_engine(args.engine, requires=("abandoned", "now"))
    except EngineLoadError as exc:
        print(f"justonce abandoned: {exc}", file=sys.stderr)
        return 2

    expired_for = 0.0
    if args.expired_for is not None:
        try:
            expired_for = parse_duration(args.expired_for)
        except ValueError as exc:
            print(f"justonce abandoned: {exc}", file=sys.stderr)
            return 2

    from .errors import UnsupportedByStore

    try:
        records = engine.abandoned(expired_for=expired_for, limit=args.limit)
    except UnsupportedByStore as exc:
        print(f"justonce abandoned: {exc}", file=sys.stderr)
        return 2
    now = engine.now()
    for record in records:
        expired = max(0.0, now - record.expires_at)
        print(
            f"{record.key}\t{record.state.value}\tattempts={record.attempts}"
            f"\tlease_expired={expired:.0f}s ago",
            file=out,
        )
    print(f"{len(records)} abandoned claim(s)", file=sys.stderr)
    return 0


def _inspect(args: argparse.Namespace, out: Any) -> int:
    try:
        engine = load_engine(args.engine, requires=("lookup", "now"))
    except EngineLoadError as exc:
        print(f"justonce inspect: {exc}", file=sys.stderr)
        return 2

    record = engine.lookup(args.key)
    if record is None:
        # Distinct exit code: "no such key" and "the key is fine" are different
        # answers during an incident, and a script should be able to tell them
        # apart without parsing text.
        print(f"no record for {args.key!r}", file=sys.stderr)
        return 1

    now = engine.now()
    age = _age(record, now)
    print(f"key:          {record.key}", file=out)
    print(f"state:        {record.state.value}", file=out)
    print(f"attempts:     {record.attempts}", file=out)
    print(f"request_hash: {record.request_hash}", file=out)
    print(f"age:          {'unknown' if age is None else f'{age:.0f}s'}", file=out)
    print(f"has_response: {record.response is not None}", file=out)
    return 0


def _sweep(args: argparse.Namespace, out: Any) -> int:
    try:
        engine = load_engine(args.engine)
    except EngineLoadError as exc:
        print(f"justonce sweep: {exc}", file=sys.stderr)
        return 2

    removed = engine.sweep()
    # Reported together on purpose. A removal count alone looks healthy while a
    # backlog of unresolved outcomes sits behind it untouched — sweep never
    # deletes IN_PROGRESS or UNKNOWN, so a growing age is invisible in the
    # count that an operator would otherwise be watching.
    age = engine.oldest_unresolved_age()
    age_text = "none" if age is None else f"{age:.0f}s"
    print(f"swept {removed} record(s); oldest unresolved: {age_text}", file=out)
    return 0


def _load_provider(target: str) -> Any:
    """Import a reconciliation adapter, with the same contract as `--engine`."""
    provider = load_engine(target, requires=("outcome_for",))
    return provider


def _reconcile(args: argparse.Namespace, out: Any) -> int:
    try:
        engine = load_engine(args.engine, requires=("unresolved", "now", "lookup"))
    except EngineLoadError as exc:
        print(f"justonce reconcile: {exc}", file=sys.stderr)
        return 2
    try:
        provider = _load_provider(args.provider)
    except EngineLoadError as exc:
        print(f"justonce reconcile: --provider {exc}", file=sys.stderr)
        return 2

    older_than = None
    if args.older_than is not None:
        try:
            older_than = parse_duration(args.older_than)
        except ValueError as exc:
            print(f"justonce reconcile: {exc}", file=sys.stderr)
            return 2

    plan = engine.plan_reconciliation(
        provider, older_than=older_than, limit=args.limit
    )
    for step in plan.steps:
        detail = step.error if step.error else (step.outcome.value if step.outcome else "")
        print(f"{step.key}\t{step.action.value}\t{detail}", file=out)

    counts = plan.counts()
    summary = ", ".join(f"{action.value}={counts[action]}" for action in counts)
    print(f"{len(plan)} record(s): {summary}", file=sys.stderr)

    if not args.apply:
        # The default. Nothing has been written, and the exit code says the
        # plan was produced — not that anything was resolved.
        print("dry run: nothing written. Pass --apply to carry this out.", file=sys.stderr)
        return 0

    result = engine.apply_reconciliation(plan)
    print(
        f"applied: completed={result.completed} released={result.released} "
        f"skipped_stale={len(result.stale)} failed={len(result.failed)}",
        file=sys.stderr,
    )
    for key, error in result.failed:
        print(f"failed: {key}: {error}", file=sys.stderr)
    # A write that failed is not a successful run, however many others landed.
    return 1 if result.failed else 0


def _resolve(args: argparse.Namespace, out: Any) -> int:
    from .reconcile import Outcome

    def refuse(message: object, code: int) -> int:
        print(f"justonce resolve: {message}", file=sys.stderr)
        return code

    try:
        engine = load_engine(args.engine, requires=("plan_resolution", "apply_reconciliation"))
    except EngineLoadError as exc:
        return refuse(exc, 2)

    response = None
    if args.response is not None:
        if not args.applied:
            return refuse("--response goes with --applied", 2)
        try:
            response = json.loads(args.response)
            # Python reads NaN and 1e999; a JSON column may not take them back.
            json.dumps(response, allow_nan=False)
        except ValueError as exc:
            return refuse(f"--response is not JSON: {exc}", 2)

    outcome = Outcome.APPLIED if args.applied else Outcome.NOT_APPLIED
    try:
        plan = engine.plan_resolution(args.key, outcome, response)
    except (LookupError, ValueError) as exc:
        # Exit 1, as inspect does for a missing key: the command worked and the
        # answer is "there is nothing here to resolve".
        return refuse(exc.args[0] if exc.args else exc, 1)
    except StoreError as exc:
        return refuse(exc, 2)

    (step,) = plan.steps
    if args.seen is not None and step.updated_at != args.seen:
        return refuse(
            f"{args.key!r} changed since you looked (seen {args.seen!r}, now "
            f"{step.updated_at!r}). Your answer is about an earlier attempt; check again",
            1,
        )
    print(f"{step.key}\t{step.action.value}\t{outcome.value}\tseen={step.updated_at!r}", file=out)
    if args.applied and response is None:
        print("no --response: a retry of this key will get None back", file=sys.stderr)
    if args.not_applied:
        print("the next retry of this key will run the effect", file=sys.stderr)

    if not args.apply:
        print(
            "dry run: nothing written. To carry this out, repeat it with "
            f"--apply --seen {step.updated_at!r}",
            file=sys.stderr,
        )
        return 0

    result = engine.apply_reconciliation(plan)
    print(
        f"applied: completed={result.completed} released={result.released} "
        f"skipped_stale={len(result.stale)} failed={len(result.failed)}",
        file=sys.stderr,
    )
    for key in result.stale:
        print(f"skipped: {key} changed after it was read; nothing written", file=sys.stderr)
    for key, error in result.failed:
        print(f"failed: {key}: {error}", file=sys.stderr)
    return 1 if (result.failed or result.stale) else 0


def _at_least(minimum: int) -> Any:
    """An argparse type for a whole number no smaller than `minimum`."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


def _bench(args: argparse.Namespace, out: Any) -> int:

    from .bench import NotBenchable, format_report, run_bench

    try:
        engine = load_engine(args.engine, requires=("run",))
    except EngineLoadError as exc:
        print(f"justonce bench: {exc}", file=sys.stderr)
        return 2
    try:
        report = run_bench(
            engine, iterations=args.iterations, workers=args.workers, rounds=args.rounds
        )
    except NotBenchable as exc:
        print(f"justonce bench: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.as_dict(), indent=2), file=out)
    else:
        print(format_report(report), file=out)

    if not report.ok:
        # A failed run, however fast. Exit non-zero so a CI job that benchmarks
        # a store cannot publish numbers from one whose claim is not atomic.
        if report.duplicate_rounds:
            print(
                f"justonce bench: {report.duplicate_rounds} contended round(s) ran the "
                "effect more than once; this store's claim is not atomic",
                file=sys.stderr,
            )
        else:
            print(
                f"justonce bench: {report.first_run_executed} of {report.iterations} "
                f"fresh keys ran their effect and {report.replay_executed} replays "
                "ran it again",
                file=sys.stderr,
            )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="justonce",
        description="Operate on a justonce store.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sweep = sub.add_parser(
        "sweep",
        help="delete terminal records past their retention window",
        description=(
            "Deletes terminal records whose retention window has passed. "
            "IN_PROGRESS and UNKNOWN records are never deleted: an unresolved "
            "outcome that gets swept is a duplicate charge nobody can trace."
        ),
    )
    sweep.add_argument("--engine", required=True, help=TARGET_HELP)
    sweep.set_defaults(func=_sweep)

    unresolved = sub.add_parser(
        "unresolved",
        help="list effects whose outcome was never observed",
        description=(
            "Lists records in UNKNOWN — effects that ran, or may have run, with "
            "no recorded outcome. This is reconciliation's work list. Read-only."
        ),
    )
    unresolved.add_argument("--engine", required=True, help=TARGET_HELP)
    unresolved.add_argument(
        "--older-than",
        default=None,
        help="only records older than this, e.g. 30s, 15m, 1h, 7d",
    )
    unresolved.add_argument("--limit", type=int, default=100, help="maximum rows (default 100)")
    unresolved.set_defaults(func=_unresolved)

    abandoned = sub.add_parser(
        "abandoned",
        help="list claims whose holder died and nobody came back for",
        description=(
            "Lists IN_PROGRESS records whose lease has run out: a worker took "
            "the claim, then died before writing any outcome, and no retry has "
            "reclaimed it. The effect may have run. `unresolved` does not list "
            "these and `sweep` never deletes them. Read-only."
        ),
    )
    abandoned.add_argument("--engine", required=True, help=TARGET_HELP)
    abandoned.add_argument(
        "--expired-for",
        default=None,
        help="only leases that ran out at least this long ago, e.g. 30s, 15m, 1h, 7d",
    )
    abandoned.add_argument("--limit", type=int, default=100, help="maximum rows (default 100)")
    abandoned.set_defaults(func=_abandoned)

    inspect = sub.add_parser(
        "inspect",
        help="show what the store knows about one key",
        description=(
            "Prints the stored record for a key. Read-only. Exits 1 when no "
            "record exists, so a script can tell 'nothing here' from 'fine'."
        ),
    )
    inspect.add_argument("--engine", required=True, help=TARGET_HELP)
    inspect.add_argument("key", help="the idempotency key, in the caller's namespace")
    inspect.set_defaults(func=_inspect)

    reconcile = sub.add_parser(
        "reconcile",
        help="resolve UNKNOWN records against a provider",
        description=(
            "Asks a provider adapter what happened to each unresolved key, "
            "then prints the plan. Writes NOTHING unless --apply is passed: a "
            "reconciliation tool that acts before you have read its plan is "
            "not one you will run against production."
        ),
    )
    reconcile.add_argument("--engine", required=True, help=TARGET_HELP)
    reconcile.add_argument(
        "--provider",
        required=True,
        help="import path of the reconciliation adapter, as package.module:attribute",
    )
    reconcile.add_argument(
        "--older-than",
        default=None,
        help=(
            "only records older than this, e.g. 30s, 15m, 1h. Worth setting: a "
            "record that went UNKNOWN seconds ago may still be in flight."
        ),
    )
    reconcile.add_argument("--limit", type=int, default=100, help="maximum records (default 100)")
    reconcile.add_argument(
        "--apply",
        action="store_true",
        help="carry out the plan. Without this the command is read-only.",
    )
    reconcile.set_defaults(func=_reconcile)

    resolve = sub.add_parser(
        "resolve",
        help="resolve one UNKNOWN record from your own answer",
        description=(
            "For a record no reconciliation adapter can settle: you checked the "
            "provider by hand and know whether the effect landed. --applied "
            "completes the record (with --response, the JSON a retry gets back); "
            "--not-applied releases the key so the next retry RUNS THE EFFECT. "
            "UNKNOWN is written after the effect returned, so --applied is the "
            "usual answer. Only an UNKNOWN record can be resolved. Writes "
            "NOTHING unless --apply is passed."
        ),
    )
    resolve.add_argument("--engine", required=True, help=TARGET_HELP)
    resolve.add_argument("key", help="the idempotency key, in the caller's namespace")
    answer = resolve.add_mutually_exclusive_group(required=True)
    answer.add_argument("--applied", action="store_true", help="the effect landed")
    answer.add_argument("--not-applied", action="store_true", help="the effect never landed")
    resolve.add_argument(
        "--response",
        default=None,
        help="with --applied: what the effect would have returned, as JSON",
    )
    resolve.add_argument(
        "--seen",
        type=float,
        default=None,
        help="the seen= value from the dry run. Refuses if the record was written "
        "since, so an answer about one attempt is never applied to the next.",
    )
    resolve.add_argument(
        "--apply",
        action="store_true",
        help="write the resolution. Without this the command is read-only.",
    )
    resolve.set_defaults(func=_resolve)

    bench = sub.add_parser(
        "bench",
        help="measure what a claim costs on this engine's store",
        description=(
            "Times the first run, the deduplicated replay, a contended race on "
            "one key and throughput, against the store the engine writes to. "
            "Writes 2 x iterations + rounds records under a fresh namespace, all "
            "terminal with zero retention, so the next sweep removes them. "
            "Exits 1 if any contended round ran the effect more than once."
        ),
    )
    bench.add_argument("--engine", required=True, help=TARGET_HELP)
    bench.add_argument(
        "--iterations", type=_at_least(1), default=200,
        help="fresh keys for the first-run, replay and throughput phases (default 200)",
    )
    bench.add_argument(
        "--workers", type=_at_least(2), default=8,
        help="concurrent callers for the contended and throughput phases (default 8)",
    )
    bench.add_argument(
        "--rounds", type=_at_least(1), default=20,
        help="contended rounds, each on its own key (default 20)",
    )
    bench.add_argument("--json", action="store_true", help="print the report as JSON")
    bench.set_defaults(func=_bench)

    return parser


def main(argv: Sequence[str] | None = None, out: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args, out or sys.stdout))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
