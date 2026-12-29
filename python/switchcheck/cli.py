"""The command line."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from switchcheck import plan as planning
from switchcheck._core import Rule
from switchcheck.plan import HOSTS, Model, Plan
from switchcheck.problem import Problem
from switchcheck.report import Report, describe, odds_table, report, report_check
from switchcheck.results import load
from switchcheck.run import run
from switchcheck.store import Check

# Errors keep 1 and 2, so a crash in CI can never pass for a verdict.
EXIT_CODES = {"switch": 0, "dont_switch": 10, "not_enough_data": 20}
EXITS = (
    "Exits with 0 for switch, 10 for don't switch, 20 for not enough data yet "
    "and 2 for a problem you can fix."
)
BAR = (
    "lowest change you accept: -0.05 means up to 5 points worse is fine, "
    "0.02 means at least 2 points better. Choose it before you look at the results"
)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # Some terminals cannot print an arrow. That must not turn a verdict into a crash.
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    try:
        return args.command(args)
    except Problem as problem:
        print(f"switchcheck: {problem}", file=sys.stderr)
    except UnicodeDecodeError as problem:
        print(f"switchcheck: a file is not UTF-8 text: {problem}", file=sys.stderr)
    except OSError as problem:
        print(f"switchcheck: {problem.filename}: {problem.strerror}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nStopped. Everything answered is saved: run it again to go on.", file=sys.stderr)
        return 130
    return 2


def _plan(args: argparse.Namespace) -> int:
    new_check = {
        "--questions": args.questions,
        "--old": args.old,
        "--new": args.new,
    }
    if args.add:
        fixed = {**new_check, "--bar": args.bar, "--reuse": args.reuse}
        if given := [name for name, value in fixed.items() if value is not None]:
            raise Problem(f"--add keeps the locked plan, so leave out {', '.join(given)}")
        check = Check(args.folder).add(planning.load_questions(args.add))
        print(describe(check))
        return 0

    if missing := [name for name, value in new_check.items() if value is None]:
        raise Problem(f"a new plan needs {', '.join(missing)}")
    if args.bar is None:
        print(odds_table())
        raise Problem("choose a bar with --bar. Only you know what a lost point is worth")
    _rule(args.bar)
    hosts = dict(HOSTS)
    for text in args.host:
        name, equals, url = text.partition("=")
        if not name or not equals or "/" in name:
            raise Problem(f"--host needs NAME=URL (got '{text}')")
        hosts[name] = url
    if (args.old_price is None) != (args.new_price is None):
        raise Problem("give both --old-price and --new-price, or neither")
    prices = args.old_price and {
        "as_of": date.today().isoformat(),
        "old": args.old_price,
        "new": args.new_price,
    }
    plan = Plan(
        bar=args.bar,
        old=Model.named(args.old, hosts),
        new=Model.named(args.new, hosts),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        created=date.today().isoformat(),
        questions=[],
        prices=prices,
    )
    rows = planning.load_questions(args.questions)
    print(describe(Check.create(args.folder, plan, rows, args.reuse)))
    print(f"\nNothing has been asked yet. Start with: switchcheck run {args.folder}")
    return 0


def _run(args: argparse.Namespace) -> int:
    check = Check(args.folder)
    stopped = run(
        check,
        limit=args.limit,
        parallel=args.parallel,
        progress=lambda message: print(message, file=sys.stderr),
    )
    return _show(report_check(check, stopped))


def _verdict(args: argparse.Namespace) -> int:
    path = args.results
    if path.is_dir():
        for name in ("bar", "old", "new"):
            if getattr(args, name) is not None:
                raise Problem(f"--{name} is already locked in {path}, so leave it out")
        return _show(report_check(Check(path)))
    if args.bar is None:
        raise Problem("a CSV file needs --bar")
    rule = _rule(args.bar)
    old, new = args.old or "old", args.new or "new"
    try:
        topics = load(path, old, new)
    except (ValueError, csv.Error) as problem:
        raise Problem(f"{path}: {problem}") from problem
    return _show(report(rule, topics, old, new))


def _show(result: Report) -> int:
    print(result.text)
    return EXIT_CODES[result.verdict]


def _rule(bar: float) -> Rule:
    try:
        return Rule(bar)
    except ValueError as problem:
        raise Problem(str(problem)) from problem


def _number(kind: type, least: float, most: float = float("inf")) -> Callable[[str], float]:
    def parse(text: str) -> float:
        value = kind(text)
        if not least <= value <= most or value == float("inf"):
            raise argparse.ArgumentTypeError(f"{text} is out of range")
        return value

    parse.__name__ = "number"
    return parse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchcheck", description="Should you switch to another model?"
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    plan = commands.add_parser(
        "plan",
        help="check your questions, show the odds and the cost, and lock the rules",
        description="Check your questions, show the odds and the cost, and lock the rules. "
        "Asks nothing. Without --bar it only shows the odds.",
    )
    plan.set_defaults(command=_plan)
    plan.add_argument("folder", type=Path, help="new folder for the check")
    plan.add_argument(
        "--questions",
        type=Path,
        metavar="FILE",
        help="one JSON object per line with 'prompt', 'expect' and perhaps 'group'",
    )
    plan.add_argument("--old", metavar="MODEL", help="the model you use, as host/model")
    plan.add_argument("--new", metavar="MODEL", help="the model you are considering")
    plan.add_argument("--bar", type=float, help=BAR)
    price = _number(float, 0)
    for side in ("old", "new"):
        plan.add_argument(
            f"--{side}-price",
            type=price,
            nargs=2,
            metavar=("IN", "OUT"),
            help=f"the {side} model's list price, in dollars per million tokens",
        )
    plan.add_argument(
        "--max-tokens",
        type=_number(int, 1),
        default=2048,
        metavar="N",
        help="longest answer, with any reasoning. A cut-off answer fails (default: 2048)",
    )
    plan.add_argument(
        "--temperature", type=_number(float, 0, 2), metavar="T", help="default: the host's own"
    )
    plan.add_argument(
        "--host",
        action="append",
        default=[],
        metavar="NAME=URL",
        help="add a host that speaks OpenAI's chat format. Its key comes from NAME_API_KEY",
    )
    plan.add_argument(
        "--reuse", type=Path, metavar="FOLDER", help="copy the answers that fit from another check"
    )
    plan.add_argument(
        "--add", type=Path, metavar="FILE", help="add questions on new topics to a locked check"
    )

    ask = commands.add_parser(
        "run",
        help="ask, score and stop when settled",
        description="Ask both models, score the answers and stop when the verdict is settled. "
        "Safe to stop and run again: saved answers are never asked twice.",
        epilog=EXITS,
    )
    ask.set_defaults(command=_run)
    ask.add_argument("folder", type=Path, help="folder made by `switchcheck plan`")
    ask.add_argument(
        "--limit", type=_number(int, 1), metavar="N", help="ask at most N questions in this run"
    )
    ask.add_argument(
        "--parallel",
        type=_number(int, 1, 64),
        default=2,
        metavar="N",
        help="calls to each model at the same time (default: 2)",
    )

    verdict = commands.add_parser(
        "verdict",
        help="read saved results, with no model calls",
        description="Read a check's saved answers, or a file of scores you already have. "
        "Calls no models.",
        epilog=EXITS,
    )
    verdict.set_defaults(command=_verdict)
    verdict.add_argument(
        "results",
        type=Path,
        help="a check's folder, or a CSV with a header and one question per row, in the order "
        "they were asked. Scores go from 0 to 1. Rows with the same 'group' share one vote",
    )
    verdict.add_argument("--bar", type=float, help=f"for a CSV: {BAR}")
    verdict.add_argument("--old", help="for a CSV: column with the old model's scores")
    verdict.add_argument("--new", help="for a CSV: column with the new model's scores")
    return parser
