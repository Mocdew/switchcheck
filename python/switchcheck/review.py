"""Compare the scoring with a person's own judgment, and work out how far to trust it."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from switchcheck.plan import Look, Question
from switchcheck.store import SIDES, Check, Taste, Trust

ALIKE = 20  # Questions to look at where the two scores match
DECIDED = 20  # Side by side, scores differ too often to look at every question where they do

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@dataclass(frozen=True)
class _Seen:
    """One answer as the scoring sees it."""

    side: str
    question: Question
    text: str
    passed: bool
    key: str | None  # Names the person's mark. None if it fails without anyone reading it


def _seen(check: Check, question: Question) -> list[_Seen]:
    answers = []
    for side in SIDES:
        text = check.told(side, question)
        key = None if text is None else check.plan.mark_key(question, text)
        passed = bool(check.result(side, question))
        answers.append(_Seen(side, question, text or "", passed, key))
    return answers


def _mixed(name: str) -> str:
    """A fixed order that says nothing about the scores."""
    return hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()


def chosen(check: Check) -> list[tuple[Question, bool]]:
    """Every question where the two scores differ, and some where they match, in mixed order. Side
    by side it is some of each."""
    scored = [question for question in check.questions if check.finished(question)]
    scored.sort(key=lambda question: _mixed(question.prompt))
    differ, match = _split(check, scored)
    if check.plan.side_by_side:
        differ = differ[:DECIDED]
    picked = [(q, True) for q in differ] + [(q, False) for q in match[:ALIKE]]
    return sorted(picked, key=lambda pair: _mixed(pair[0].prompt))


def _split(check: Check, scored: list[Question]) -> tuple[list[Question], list[Question]]:
    differ = [q for q in scored if check.result("old", q) != check.result("new", q)]
    match = [q for q in scored if check.result("old", q) == check.result("new", q)]
    return differ, match


def review(
    check: Check, ask: Callable[[str], str], show: Callable[[str], None]
) -> Trust | Taste | None:
    """Ask a person about each answer without saying who wrote it or how it was scored.

    Every mark is saved at once. Returns None if they stop before the end.
    """
    picked = chosen(check)
    with check.writing():
        for number, (question, _) in enumerate(picked, start=1):
            title = (
                f"\n{'=' * 72}\nQuestion {number} of {len(picked)}\n\n{clean(question.prompt)}\n"
            )
            if check.plan.side_by_side:
                pair = _pair(check, question)
                if pair and check.plan.mark_key(question, *pair) not in check.marks:
                    show(title)
                    for place, text in zip(("First", "Second"), pair, strict=True):
                        show(f"--- {place} answer ---\n{clean(text)}\n")
                    mark = _ask(ask, "Which is better? [1] first, [2] second, [e]qual", CHOICES)
                    if mark == "q":
                        return None
                    check.mark(check.plan.mark_key(question, *pair), CHOICES[mark])
                continue
            waiting = {seen.key: seen for seen in _seen(check, question)}
            waiting = {k: s for k, s in waiting.items() if k and k not in check.marks}
            if not waiting:
                continue
            show(title)
            show(f"A right answer: {clean(_right(question))}")
            for key in sorted(waiting, key=_mixed):
                show(f"\n--- Answer ---\n{clean(waiting[key].text)}\n")
                mark = _ask(ask, "Is this answer right? [y]es, [n]o", RIGHT)
                if mark == "q":
                    return None
                check.mark(key, RIGHT[mark])
        trust = (measure_taste if check.plan.side_by_side else measure)(check, picked)
        check.trust_from_now(trust)
    return trust


RIGHT = {"y": True, "n": False, "s": None}
CHOICES = {"1": "first", "2": "second", "e": "same", "s": None}


def _ask(ask: Callable[[str], str], question: str, replies: dict[str, object]) -> str:
    """The key of one of `replies`, or q to quit."""
    while True:
        try:
            reply = ask(f"{question}, [s]kip, [q]uit: ").strip().lower()[:1]
        except EOFError:
            return "q"
        if reply == "q" or reply in replies:
            return reply


def _pair(check: Check, question: Question) -> list[str] | None:
    """The two answers in the order a person sees them, which says nothing about who wrote them.
    None if there is nothing to choose between."""
    texts = {check.told(side, question) for side in SIDES}
    return None if None in texts or len(texts) < 2 else sorted(texts, key=_mixed)


def _vote(check: Check, question: Question) -> float:
    """1 if the new answer is preferred, -1 if the old one is, else 0."""
    vote = check.result("new", question) - check.result("old", question)
    return (vote > 0) - (vote < 0)


def _own_vote(check: Check, question: Question) -> int | None:
    """The same from the person's mark. None if they skipped it."""
    pair = _pair(check, question)
    if not pair:
        return _vote(check, question)  # Settled without anyone reading it
    mark = check.marks.get(check.plan.mark_key(question, *pair))
    if mark is None or mark == "same":
        return None if mark is None else 0
    better = pair[0] if mark == "first" else pair[1]
    return 1 if better == check.told("new", question) else -1


def measure_taste(check: Check, picked: list[tuple[Question, bool]]) -> Taste:
    """How much of a true difference survives the judge's mistakes, side by side.

    If it shares a person's preference with chance `a` and has the opposite one with chance `b`, a
    true difference shrinks to a - b of its size. What it does where the person sees no difference
    adds noise, but favours neither model.
    """
    scored = [question for question in check.questions if check.finished(question)]
    sizes = dict(zip((True, False), map(len, _split(check, scored)), strict=True))
    weight = {1: 0.0, 0: 0.0, -1: 0.0}  # Same preference, none, and the opposite one
    agreed = marked = 0
    for decided in (True, False):
        rows = [(q, _own_vote(check, q)) for q, kind in picked if kind is decided]
        rows = [(question, own) for question, own in rows if own is not None]
        for question, own in rows:
            vote = _vote(check, question)
            if own:
                weight[own * vote] += sizes[decided] / len(rows)
            if _pair(check, question):
                marked += 1
                agreed += own == vote
    total = sum(weight.values())
    if not total:
        return Taste(1.0, 0.0, agreed, marked)
    return Taste(weight[1] / total, weight[-1] / total, agreed, marked)


def measure(check: Check, picked: list[tuple[Question, bool]]) -> Trust:
    """How much of a true difference survives the scoring's mistakes.

    If it passes a right answer with chance `a` and fails a wrong one with chance `b`, a true
    difference shrinks to a + b - 1 of its size. One figure for "how often it is right" would not
    do: a lenient judge can be right 90% of the time and still miss most wrong answers.
    """
    scored = [question for question in check.questions if check.finished(question)]
    sizes = dict(zip((True, False), map(len, _split(check, scored)), strict=True))
    # (is it right, did it pass) -> how many answers, scaled up from the sample to all questions
    weight = dict.fromkeys([(r, p) for r in (True, False) for p in (True, False)], 0.0)
    agreed: dict[str, bool] = {}  # Two answers in the same words share one mark
    for differs in (True, False):
        rows = []
        for question, kind in picked:
            if kind is not differs:
                continue
            seen = _seen(check, question)
            truths = [False if s.key is None else check.marks[s.key] for s in seen]
            if None in truths:
                continue  # Skipped
            rows += zip(seen, truths, strict=True)
        for seen, truth in rows:
            weight[truth, seen.passed] += 2 * sizes[differs] / len(rows)
            if seen.key:
                agreed[seen.key] = truth == seen.passed

    def rate(truth: bool) -> float:
        total = weight[truth, True] + weight[truth, False]
        return weight[truth, truth] / total if total else 1.0

    return Trust(rate(True), rate(False), sum(agreed.values()), len(agreed))


def findings(check: Check) -> str:
    """The questions where the scores differ or a person disagreed, now with the names."""
    if check.plan.side_by_side:
        return _taste_findings(check)
    blocks = []
    lines = {question.prompt: number for number, question in enumerate(check.questions, start=1)}
    for question, differs in chosen(check):
        rows = []
        for seen in _seen(check, question):
            mark = check.marks.get(seen.key) if seen.key else None
            wrong = mark is not None and mark != seen.passed
            grade = check.grade(Look(question, seen.text)) if question.expect is None else None
            why = "no usable answer" if seen.key is None else grade.reason if grade else "facts"
            verdict = "passed" if seen.passed else "failed"
            note = f"  <- you said {'right' if mark else 'wrong'}" if wrong else ""
            name = check.plan.models[seen.side].name
            rows.append((wrong, f"  {name}: {verdict} ({clean(why)[:200]}){note}"))
        if differs or any(wrong for wrong, _ in rows):
            first = clean(question.prompt).strip().replace("\n", " ")[:100]
            text = "\n".join(row for _, row in rows)
            blocks.append(
                (lines[question.prompt], f"Line {lines[question.prompt]}: {first}\n{text}")
            )
    return "\n\n".join(text for _, text in sorted(blocks))


def _taste_findings(check: Check) -> str:
    blocks = []
    names = {1: check.plan.new.name, -1: check.plan.old.name, 0: "neither"}
    for number, question in enumerate(check.questions, start=1):
        if not check.finished(question):
            continue
        own, vote = _own_vote(check, question), _vote(check, question)
        if own is not None and own != vote:
            first = clean(question.prompt).strip().replace("\n", " ")[:100]
            blocks.append(
                f"Line {number}: {first}\n"
                f"  you preferred {names[own]}, the judge preferred {names[vote]}"
            )
    return "\n\n".join(blocks)


def _right(question: Question) -> str:
    if question.expect is None:
        return question.reference or ""
    facts = (fact if isinstance(fact, str) else " or ".join(fact) for fact in question.expect)
    return f"contains {'; '.join(facts)}"


def clean(text: str) -> str:
    """An answer must not be able to control the terminal it is shown in."""
    return _CONTROL.sub("", text.replace("\r\n", "\n"))
