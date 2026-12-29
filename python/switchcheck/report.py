"""Turn a check into the text people read."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from switchcheck._core import Reading, Rule, forecast, odds, read
from switchcheck.client import estimate_tokens
from switchcheck.judge import INSTRUCTIONS
from switchcheck.plan import Model, Question
from switchcheck.results import Topic
from switchcheck.store import SIDES, STRIKES, Check, Trust

HEADLINES = {
    "switch": "SWITCH",
    "dont_switch": "DON'T SWITCH",
    "not_enough_data": "NOT ENOUGH DATA YET",
}
MORE = [250, 500, 1_000, 2_000]
MAX_DROPPED = 0.02
MIN_KEPT = 0.5  # Scoring that hides more than half of a difference decides nothing
# For the table in a plan: equally good models that disagree on 1 question in 8, as v1's did
EQUALLY_GOOD = [(-1.0, 1 / 16), (0.0, 7 / 8), (1.0, 1 / 16)]
SIZES = [100, 200, 300, 500, 1_000]
TYPICAL_ANSWER = 500  # Tokens, for a cost before the first call


@dataclass(frozen=True)
class Report:
    verdict: str
    text: str


@dataclass(frozen=True)
class Decision:
    """The verdict after the guards. `reading` is what the votes alone say."""

    verdict: str
    reading: Reading
    held_back: str | None
    final: bool  # More questions cannot change it


def decide(
    rule: Rule, topics: Sequence[Topic], dropped: int = 0, trust: Trust | None = None
) -> Decision:
    if trust and trust.kept < MIN_KEPT:
        reading = read(rule, [topic.vote for topic in topics])
        return Decision("not_enough_data", reading, "scoring", True)
    rule = _fair(rule, trust)
    reading = read(rule, [topic.vote for topic in topics])
    if not reading.settled_at:
        return Decision(reading.verdict, reading, None, False)
    # Questions that both models fail look like agreement, and agreement reads as "switch".
    before = fmean(fmean(topic.old) for topic in topics[: reading.settled_at])
    if reading.verdict == "switch" and before < 0.5:
        return Decision("not_enough_data", reading, "old_fails", True)
    if dropped > MAX_DROPPED * (dropped + sum(len(topic.old) for topic in topics)):
        return Decision("not_enough_data", reading, "dropped", False)
    return Decision(reading.verdict, reading, None, True)


def _fair(rule: Rule, trust: Trust | None) -> Rule:
    """Mistakes in the scoring make every difference look smaller, so the bar shrinks as much."""
    kept = max(trust.kept, MIN_KEPT) if trust else 1.0
    return rule if kept == 1 else Rule(rule.bar * kept, rule.error_rate)


def report(
    rule: Rule,
    topics: Sequence[Topic],
    old: str,
    new: str,
    *,
    dropped: int = 0,
    trust: Trust | None = None,
    extra: Sequence[tuple[str, str]] = (),
) -> Report:
    """Read the topics' votes and explain the result. `old` and `new` are the models' names."""
    decision = decide(rule, topics, dropped, trust)
    fair = _fair(rule, trust)
    counts_as = ""
    if fair.bar != rule.bar and decision.held_back != "scoring":
        points = abs(100 * fair.bar)
        counts_as = f". Counts as {points:.1f}, to make up for the scoring's mistakes"
    lines = [("Your bar", f"{_bar(rule.bar)}{counts_as}")]
    if topics:
        lines += _so_far(topics, decision, old)
    else:
        lines.append(("So far", "no finished questions"))
    lines += extra
    if decision.held_back != "scoring":
        lines += _what_next(fair, [topic.vote for topic in topics], decision.reading)
    headline = f"{HEADLINES[decision.verdict]}   {old} → {new}"
    return Report(decision.verdict, f"{headline}\n\n{_table(lines)}")


def _so_far(topics: Sequence[Topic], decision: Decision, old: str) -> list[tuple[str, str]]:
    reading = decision.reading
    counted = topics[: reading.settled_at]
    before = fmean(fmean(topic.old) for topic in counted)
    after = fmean(fmean(topic.new) for topic in counted)
    pairs = [pair for topic in counted for pair in zip(topic.old, topic.new, strict=True)]
    both_failed = sum(pair == (0, 0) for pair in pairs)
    unit = "passed" if all(score in (0, 1) for pair in pairs for score in pair) else "average score"

    scores = (
        f"{before:.1%} → {after:.1%} {unit} ({_points(reading.change)} points), "
        f"{_count(len(pairs), 'question')} on {_count(len(counted), 'topic')}"
    )
    lines = [
        ("Counted" if reading.settled_at else "So far", scores),
        ("Both failed", f"{both_failed:,} of {_count(len(pairs), 'question')}"),
        (
            "True change",
            f"between {_points(reading.at_least)} and {_points(reading.at_most)} points",
        ),
    ]
    if decision.held_back == "old_fails":
        reason = (
            f"the votes say switch, but {old} scores under 50%. "
            "Check the questions and the scoring: more of the same will not help"
        )
        lines.append(("Held back", reason))
    if decision.held_back == "dropped":
        reason = f"the votes are settled, but more than {MAX_DROPPED:.0%} of questions were dropped"
        lines.append(("Held back", reason))
    if decision.held_back == "scoring":
        reason = (
            "the review found that the scoring hides more than half of any difference. "
            "Start a new check with a better judge or clearer references"
        )
        lines.append(("Held back", reason))
    return lines


def report_check(check: Check, stopped: str | None = None) -> Report:
    """Explain a check's saved answers. `stopped` says why a run ended early."""
    plan = check.plan
    topics, dropped = check.counted()
    extra = []
    if scoring := _scoring(check):
        extra.append(scoring)
    if cost := _cost(check):
        extra.append(("Cost", cost))
    if dropped:
        lines = ", ".join(str(check.questions.index(question) + 1) for question in dropped)
        why = f"no answer or no score in {STRIKES} rounds. Lines in questions.jsonl: {lines}"
        extra.append(("Dropped", f"{_count(len(dropped), 'question')} got {why}"))
    if plan.seen_before:
        note = "these answers were there to see before this bar was chosen, so the 5% limit on"
        extra.append(("Careful", f"{note} wrong verdicts may not hold"))
    if stopped:
        extra.append(("Stopped", f"{stopped}. Everything so far is saved"))
    result = report(
        Rule(plan.bar),
        topics,
        *_short_names(plan.old, plan.new),
        dropped=len(dropped),
        trust=check.trust,
        extra=extra,
    )
    left = len(check.unfinished())
    if result.verdict != "not_enough_data" or (check.trust and check.trust.kept < MIN_KEPT):
        return result
    if left:
        last = f"{left:,} of {_count(len(check.questions), 'question')} still to ask"
    else:
        last = "all questions are asked. Add more on new topics with `switchcheck plan --add`"
    return Report(result.verdict, f"{result.text}\n{_table([('Left', last)])}")


def describe(check: Check) -> str:
    """What a plan will ask, where it goes, what it costs and what the odds are."""
    plan = check.plan
    topics = len({question.topic for question in check.questions})
    lines = [
        ("Your bar", _bar(plan.bar)),
        ("Questions", f"{len(check.questions):,} on {_count(topics, 'topic')}"),
    ]
    hosts = sorted({model.address for model in plan.models.values()})
    lines.append(("They go to", " and ".join(hosts) + ", and nowhere else"))
    tests = check.judge_tests()
    if plan.judge:
        right = sum(passes for _, _, passes in tests)
        judged = sum(question.expect is None for question in check.questions)
        test = f"First it is tested on {right} right and {len(tests) - right} wrong answers"
        lines.append(("Judge", f"{plan.judge.name}, for {_count(judged, 'question')}. {test}"))
    settings = f"up to {plan.max_tokens:,} tokens per answer, " + (
        "each host's own temperature"
        if plan.temperature is None
        else f"temperature {plan.temperature:g}"
    )
    lines.append(("Settings", settings))
    waiting = check.unfinished()
    calls = {side: [q for q in waiting if not check.answer(side, q)] for side in SIDES}
    # What the judge reads: the tests, and at most both answers to each question
    material = [(q, text) for q, text, _ in tests if not check.grade(q, text)]
    material += [(q, "") for q in waiting if q.expect is None for _ in SIDES]
    total = sum(map(len, calls.values())) + len(material)
    saved = f", {len(check.answers):,} answers reused" if check.answers else ""
    lines.append(("Calls", f"at most {total:,}{saved}. It stops sooner if the verdict settles"))
    if plan.prices:
        asked = {side: sum(estimate_tokens(q.prompt) for q in calls[side]) for side in SIDES}
        usual = min(TYPICAL_ANSWER, plan.max_tokens)
        typical, most = (
            sum(_dollars(plan.prices[s], asked[s], len(calls[s]) * tokens) for s in SIDES)
            + _judging(plan.prices.get("judge"), material, tokens)
            for tokens in (usual, plan.max_tokens)
        )
        cost = f"about {_money(typical)} if answers take {usual} tokens, {_money(most)}"
        cost += " if every one is as long as allowed"
        if plan.judge and "judge" not in plan.prices:
            cost += ". The judge is extra: give its price with --judge-price"
        lines.append(("Cost", cost))
    else:
        lines.append(("Cost", "unknown. Give the prices with --old-price and --new-price"))
    old, new = _short_names(plan.old, plan.new)
    return f"PLAN LOCKED   {old} → {new}\n\n{_table(lines)}\n\n{odds_table(plan.bar)}"


def _judging(
    price: Sequence[float] | None, material: list[tuple[Question, str]], answer_tokens: int
) -> float:
    """Dollars for the judge to read this material, if answers have that many tokens."""
    if not price:
        return 0.0
    read_tokens = sum(
        estimate_tokens(INSTRUCTIONS + question.prompt + (question.reference or ""))
        + (estimate_tokens(text) if text else answer_tokens)
        for question, text in material
    )
    return _dollars(price, read_tokens, len(material) * min(TYPICAL_ANSWER, answer_tokens))


def judge_failed(check: Check, mistakes: list[tuple[Question, str, bool]]) -> str:
    """Name the tests the judge got wrong, because the reference may be at fault."""
    kinds = []
    for passes, what in ((True, "failed the reference answer"), (False, "passed a wrong answer")):
        lines = sorted(check.questions.index(q) + 1 for q, _, p in mistakes if p is passes)
        if lines:
            kinds.append(f"{what} to {_count(len(lines), 'question')} (lines {_list(lines)})")
    return (
        f"the judge {' and '.join(kinds)} in questions.jsonl, so its word cannot count. "
        "If those references are clear, start a new check with another judge"
    )


def _scoring(check: Check) -> tuple[str, str] | None:
    """Who scored the answers, and whether anyone has looked over the scorer's shoulder."""
    trust, judge = check.trust, check.plan.judge
    if trust:
        rates = (
            f"It passes about {trust.passes_right:.0%} of right answers and fails about "
            f"{trust.fails_wrong:.0%} of wrong ones"
        )
        agreed = f"{trust.agreed} of {_count(trust.marked, 'answer')}"
        return ("Scoring", f"agreed with your review on {agreed}. {rates}")
    if not judge:
        return None
    if mistakes := check.judge_mistakes():
        return ("Judge", judge_failed(check, mistakes))
    if mistakes is None:
        return ("Judge", f"{judge.name} has not finished its test yet")
    advice = "Its mistakes hide differences: run `switchcheck review`"
    return ("Judge", f"{judge.name} passed its test, but nobody has reviewed it. {advice}")


def _list(numbers: list[int]) -> str:
    return ", ".join(map(str, numbers))


def odds_table(yours: float | None = None) -> str:
    """The chance of a verdict for some bars, to show what each one costs in questions."""
    bars = sorted({-0.10, -0.05, -0.03, -0.02} | ({yours} if yours is not None else set()))
    rows = [
        "Chance of a verdict if both are equally good and disagree on 1 question in 8",
        f"{'Topics':<30}" + "".join(f"{size:>7,}" for size in SIZES),
    ]
    for bar in bars:
        chances = odds(Rule(bar), EQUALLY_GOOD, SIZES)
        mark = "  <- your bar" if bar == yours else ""
        cells = "".join(f"{after.switch + after.dont_switch:>7.0%}" for after in chances)
        rows.append(f"{_bar(bar):<30}{cells}{mark}")
    return "\n".join(rows)


def _cost(check: Check) -> str | None:
    """What each model costs per question, from the tokens it used."""
    prices = check.plan.prices
    done = [question for question in check.questions if check.finished(question)]
    if not prices or not done:
        return None
    each = {}
    for side in SIDES:
        answers = [check.answer(side, question) for question in done]
        used = (sum(a.prompt_tokens for a in answers), sum(a.completion_tokens for a in answers))
        each[side] = 1_000 * _dollars(prices[side], *used) / len(done)
    amounts = f"{_money(each['old'])} → {_money(each['new'])} per 1,000 questions"
    amounts += f" (list prices, {prices['as_of']})"
    if not each["old"]:
        return amounts
    change = each["new"] / each["old"] - 1
    return f"{abs(change):.0%} {'less' if change <= 0 else 'more'} per question, {amounts}"


def _dollars(price: Sequence[float], prompt_tokens: int, completion_tokens: int) -> float:
    return (price[0] * prompt_tokens + price[1] * completion_tokens) / 1_000_000


def _money(dollars: float) -> str:
    return f"${dollars:,.2f}" if dollars >= 0.1 or not dollars else f"${dollars:.2g}"


def _short_names(old: Model, new: Model) -> tuple[str, str]:
    short = [model.id.rpartition("/")[2] for model in (old, new)]
    return (old.name, new.name) if short[0] == short[1] else (short[0], short[1])


def _table(lines: Sequence[tuple[str, str]]) -> str:
    return "\n".join(f"{label:<15} {text}" for label, text in lines)


def _what_next(rule: Rule, votes: list[float], reading: Reading) -> list[tuple[str, str]]:
    if reading.settled_at:
        later = len(votes) - reading.settled_at
        ignored = f". The {_count(later, 'later topic')} cannot undo it" if later else ""
        return [("Settled", f"after {_count(reading.settled_at, 'topic')}{ignored}")]
    ahead = forecast(rule, votes, MORE)
    (first, chance), *rest = ahead.chance_by
    chances = [f"{first:,} on new topics: {chance:.0%} chance of a verdict"]
    chances += [f"{extra:,}: {chance:.0%}" for extra, chance in rest]
    if ahead.even_chance_at is None:
        even = "even 10,000 would not give an even chance"
    else:
        even = f"about {_rounded(ahead.even_chance_at):,} for an even chance"
    return [("More questions", " | ".join(chances)), ("", even)]


def _bar(bar: float) -> str:
    if bar == 0:
        return "at least as good"
    points = f"{abs(100 * bar):g} {'point' if round(abs(100 * bar), 9) == 1 else 'points'}"
    return f"up to {points} worse is fine" if bar < 0 else f"at least {points} better"


def _points(change: float) -> str:
    return f"{100 * change:+z.1f}"


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _rounded(votes: int) -> int:
    """The forecast is simulated, so its last digits mean nothing."""
    return round(votes, -2 if votes >= 1_000 else -1 if votes >= 100 else 0)
