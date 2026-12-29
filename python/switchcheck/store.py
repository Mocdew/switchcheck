"""A check's folder: its locked plan, its questions, and every answer as soon as it exists."""

from __future__ import annotations

import contextlib
import json
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from switchcheck import plan as planning
from switchcheck.plan import Look, Plan, Question
from switchcheck.problem import Problem
from switchcheck.results import Topic
from switchcheck.score import normalize, score, told, usable

try:
    import fcntl
except ImportError:  # Windows has no such lock
    fcntl = None

SIDES = ("old", "new")
FILES = ("answers.jsonl", "scores.jsonl", "review.jsonl")
JUDGE_TESTS = 20  # Of each kind: right answers and wrong ones, or pairs of answers
# Pairs are made from the old model's answers, and one of those may really be no better than an
# answer to another question. References have no such excuse.
PAIRS_FORGIVEN = 0.1
STRIKES = 3  # Rounds in which a question may fail before it is dropped


@dataclass(frozen=True)
class Answer:
    key: str
    model: str
    text: str
    finish: str | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    model_id: str | None  # What the host says answered
    fingerprint: str | None
    asked_at: str


@dataclass(frozen=True)
class Grade:
    key: str
    judge: str
    passed: bool
    reason: str
    finish: str | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    model_id: str | None
    fingerprint: str | None
    asked_at: str


@dataclass(frozen=True)
class Choice:
    """Which of two answers the judge found better."""

    key: str
    judge: str
    better: str  # first, second or same
    reason: str
    finish: str | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    model_id: str | None
    fingerprint: str | None
    asked_at: str


@dataclass(frozen=True)
class Trust:
    """What a finished review found out about the scoring."""

    passes_right: float  # The share of right answers that it passes
    fails_wrong: float  # The share of wrong answers that it fails
    agreed: int
    marked: int

    @property
    def kept(self) -> float:
        """How much of a true difference between the models survives the scoring's mistakes."""
        return self.passes_right + self.fails_wrong - 1


@dataclass(frozen=True)
class Taste:
    """What a finished side-by-side review found out about the judge."""

    follows: float  # The share of a person's preferences that the judge shares
    reverses: float  # The share where it prefers the other answer
    agreed: int
    marked: int

    @property
    def kept(self) -> float:
        """How much of a true difference between the models survives the judge's mistakes."""
        return self.follows - self.reverses


class Check:
    """Everything is worked out from the saved files, so there is no hidden state to lose."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        if not (folder / "plan.json").exists():
            raise Problem(f"no check in {folder}. Start one with `switchcheck plan`")
        self.plan = Plan.loads((folder / "plan.json").read_text(encoding="utf-8"))
        self.questions = [planning.as_question(r) for r in planning.locked_rows(folder, self.plan)]
        self.answers: dict[str, Answer] = {}
        self.strikes: Counter[str] = Counter()
        for row in _read_lines(folder / "answers.jsonl"):
            if "error" in row:
                self.strikes[row["key"]] += 1
            else:
                self.answers.setdefault(row["key"], Answer(**row))
        self.grades: dict[str, Grade | Choice] = {}
        for row in _read_lines(folder / "scores.jsonl"):
            if "error" in row:
                self.strikes[row["key"]] += 1
            else:
                kind = Choice if "better" in row else Grade
                self.grades.setdefault(row["key"], kind(**row))
        # Right or not, or which of two answers is better. None if the person skipped it.
        self.marks: dict[str, bool | str | None] = {}
        self.trust: Trust | Taste | None = None
        for row in _read_lines(folder / "review.jsonl"):
            if "key" in row:
                self.marks[row["key"]] = row["better"] if "better" in row else row["right"]
            else:
                self.trust = Taste(**row) if "follows" in row else Trust(**row)
        self._files: dict[str, Any] = {}
        self._writing = threading.Lock()

    @classmethod
    def create(
        cls, folder: Path, plan: Plan, rows: list[dict[str, Any]], reuse: Path | None
    ) -> Check:
        """Lock a plan in a new folder. The folder appears complete or not at all."""
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise Problem(
                f"{folder} already exists. Choose a new folder, or use --add to add questions"
            )
        rows = planning.shuffled(rows)
        plan = replace(plan, questions=[planning.receipt(rows)])
        source = Check(reuse) if reuse else None
        kept, plan = _reused(source, plan, rows) if source else ([], plan)
        grades = map(asdict, source.grades.values()) if source else []
        marks = source.marks.items() if source else []
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as temporary:
            draft = Path(temporary) / "check"
            draft.mkdir()
            planning.replace(draft / "questions.jsonl", planning.to_lines(rows))
            planning.replace(draft / "answers.jsonl", planning.to_lines(map(asdict, kept)))
            planning.replace(draft / "scores.jsonl", planning.to_lines(grades))
            planning.replace(
                draft / "review.jsonl",
                planning.to_lines(_mark_row(key, mark) for key, mark in marks),
            )
            planning.replace(draft / "plan.json", plan.dumps())
            if folder.exists():
                folder.rmdir()
            draft.rename(folder)
        return cls(folder)

    def add(self, rows: list[dict[str, Any]]) -> Check:
        """Put more questions at the end. They must be on new topics: changing a vote that was
        already counted would break the guarantee."""
        with self.only_writer():
            check = Check(self.folder)  # Another `--add` may have finished since this was read
            known = {question.topic for question in check.questions}
            prompts = {question.prompt for question in check.questions}
            for row in rows:
                question = planning.as_question(row)
                if question.topic in known or question.prompt in prompts:
                    raise Problem(
                        "new questions must be on new topics, and this one is not: "
                        f"{question.prompt[:80]!r}"
                    )
            rows = planning.shuffled(rows)
            before = planning.locked_rows(self.folder, check.plan)
            plan = replace(check.plan, questions=[*check.plan.questions, planning.receipt(rows)])
            # In this order, a crash in between leaves lines that the old plan does not cover.
            planning.replace(
                self.folder / "questions.jsonl",
                planning.to_lines(before) + planning.to_lines(rows),
            )
            planning.replace(self.folder / "plan.json", plan.dumps())
        return Check(self.folder)

    @contextlib.contextmanager
    def only_writer(self) -> Iterator[None]:
        """Two runs at once would pay for the same answers twice."""
        with (self.folder / ".lock").open("w") as lock:
            if fcntl:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    raise Problem(f"another command is using {self.folder}") from error
            yield

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        """Open the files for appending, first dropping a line that a killed run left half
        written."""
        with self.only_writer(), contextlib.ExitStack() as files:
            opened = {}
            for name in FILES:
                file = opened[name] = files.enter_context((self.folder / name).open("a+b"))
                file.seek(0)
                file.truncate(file.read().rfind(b"\n") + 1)
            # What another command saved after this one read the files
            fresh = Check(self.folder)
            self.answers, self.grades, self.strikes = fresh.answers, fresh.grades, fresh.strikes
            self.marks, self.trust = fresh.marks, fresh.trust
            self._files = opened
            try:
                yield
            finally:
                self._files = {}

    def save(self, result: Answer | Grade | Choice) -> None:
        with self._writing:
            if isinstance(result, Answer):
                self._append("answers.jsonl", asdict(result))
                self.answers[result.key] = result
            else:
                self._append("scores.jsonl", asdict(result))
                self.grades[result.key] = result

    def strike(self, role: str, key: str, error: str) -> None:
        """Note that a call brought nothing to use, through no fault of its host."""
        name = "scores.jsonl" if role == "judge" else "answers.jsonl"
        row = {"key": key, "model": self.plan.models[role].name, "error": error[:300]}
        with self._writing:
            self._append(name, row)
            self.strikes[key] += 1

    def mark(self, key: str, mark: bool | str | None) -> None:
        """Save a person's own judgment. None means they skipped it."""
        self._append("review.jsonl", _mark_row(key, mark))
        self.marks[key] = mark

    def trust_from_now(self, trust: Trust | Taste) -> None:
        """A review's result holds until the next finished one, so that the bar does not move while
        questions are being asked."""
        self._append("review.jsonl", asdict(trust))
        self.trust = trust

    def _append(self, name: str, row: dict[str, Any]) -> None:
        self._files[name].write(planning.to_lines([row]).encode("utf-8", "replace"))
        self._files[name].flush()

    @cached_property
    def _keys(self) -> dict[tuple[str, str], str]:
        return {
            (side, question.prompt): self.plan.key(side, question.prompt)
            for question in self.questions
            for side in SIDES
        }

    def answer(self, side: str, question: Question) -> Answer | None:
        return self.answers.get(self._keys[side, question.prompt])

    def told(self, side: str, question: Question) -> str | None:
        """What a user would read, or None if there is no answer or nothing usable in it."""
        answer = self.answer(side, question)
        return told(answer.text) if answer and usable(answer.text, answer.finish) else None

    def grade(self, look: Look) -> Grade | Choice | None:
        return self.grades.get(self.plan.look_key(look))

    def result(self, side: str, question: Question) -> float | None:
        """The answer's score: by rules if the question has any, else by the judge. None if it is
        still to come. Side by side, the preferred answer gets 1 and the other 0."""
        answer = self.answer(side, question)
        if not answer:
            return None
        if self.plan.side_by_side:
            return self._compared(side, question)
        if question.expect is not None:
            return score(answer.text, answer.finish, question.expect)
        text = self.told(side, question)
        if text is None:
            return 0.0
        grade = self.grade(Look(question, text))
        return float(grade.passed) if grade else None

    def _compared(self, side: str, question: Question) -> float | None:
        if not all(self.answer(each, question) for each in SIDES):
            return None
        mine, other = (self.told(each, question) for each in (side, _other(side)))
        if mine is None or other is None:
            return float(mine is not None)  # Nothing usable loses, and two of them both score 0
        winners = self.winners(question)
        if winners is None:
            return None
        # The judge must pick the same answer in both orders. Otherwise neither is preferred.
        agreed = winners[0] if len(set(winners)) == 1 else None
        return 0.5 if agreed is None else float(agreed == mine)

    def winners(self, question: Question) -> list[str | None] | None:
        """The answer that each look prefers, None for a look that finds them the same. No looks
        if there is nothing to compare, and None in place of the list if one is still to come."""
        looks = self._looks(question)
        choices = [self.grade(look) for look in looks]
        if not all(choices):
            return None
        return [
            {"first": look.first, "second": look.second, "same": None}[choice.better]
            for look, choice in zip(looks, choices, strict=True)
        ] or [None]

    def _looks(self, question: Question) -> list[Look]:
        """All that the judge has to see of a question. The order does not tell it, or anyone who
        reads the files, which model wrote what."""
        if question.expect is not None:
            return []
        texts = sorted({self.told(side, question) for side in SIDES} - {None})
        if not self.plan.side_by_side:
            return [Look(question, text) for text in texts]
        if len(texts) < 2:
            return []  # The same words, or nothing usable to compare with
        return [Look(question, *texts), Look(question, *reversed(texts))]

    def ungraded(self, question: Question) -> list[Look]:
        if self.plan.side_by_side and not all(self.answer(side, question) for side in SIDES):
            return []
        return [look for look in self._looks(question) if not self.grade(look)]

    def _first_locked(self) -> list[Question]:
        """Only the questions locked first, so that --add cannot change the judge's test."""
        return self.questions[: self.plan.questions[0]["count"]]

    def test_pool(self) -> list[Question]:
        """Questions whose answers the test needs before it can start."""
        return self._first_locked()[:JUDGE_TESTS] if self.plan.side_by_side else []

    def unanswered(self, questions: list[Question]) -> list[Question]:
        return [
            question
            for question in questions
            if not self.dropped(question) and not all(self.answer(side, question) for side in SIDES)
        ]

    def judge_tests(self) -> list[tuple[Look, bool | str]]:
        """What the judge must get right before anything counts, with the right reply to each."""
        if not self.plan.judge:
            return []
        if not self.plan.side_by_side:
            return judge_tests(self._first_locked())
        pool = self.test_pool()
        if self.unanswered(pool):
            return []
        told = [(question, self.told("old", question)) for question in pool]
        return pair_tests([(question, text) for question, text in told if text])

    def judge_mistakes(self) -> list[tuple[Look, bool | str]] | None:
        """The tests that the judge failed, or None if it has not finished them. An empty list
        means that its word counts."""
        tests = self.judge_tests()
        if self.plan.side_by_side and not tests:
            return None
        grades = [(test, self.grade(test[0])) for test in tests]
        if not all(grade for _, grade in grades):
            return None
        if not self.plan.side_by_side:
            return [test for test, grade in grades if grade.passed != test[1]]
        wrong = [test for test, grade in grades if grade.better != test[1]]
        pairs = len(tests) // 2
        forgiven = len({look.question.prompt for look, _ in wrong}) <= PAIRS_FORGIVEN * pairs
        return [] if forgiven else wrong

    def dropped(self, question: Question) -> bool:
        keys = [self._keys[side, question.prompt] for side in SIDES]
        keys += [self.plan.look_key(look) for look in self.ungraded(question)]
        return any(self.strikes[key] >= STRIKES for key in keys)

    def finished(self, question: Question) -> bool:
        return all(self.result(side, question) is not None for side in SIDES)

    def unfinished(self) -> list[Question]:
        return [q for q in self.questions if not self.finished(q) and not self.dropped(q)]

    def counted(self) -> tuple[list[Topic], list[Question]]:
        """The topics that count, and the questions dropped among them.

        They count in asking order, up to the first unfinished one. Fast answers may be the easy
        ones, so they must not count early.
        """
        if self.judge_mistakes() != []:
            return [], []  # Nothing counts on the word of an untested judge
        waiting = {question.topic for question in self.unfinished()}
        topics: dict[tuple[str, str], Topic] = {}
        dropped = []
        for question in self.questions:
            if question.topic in waiting:
                break
            if self.dropped(question):
                dropped.append(question)
                continue
            topic = topics.setdefault(question.topic, Topic([], []))
            for side, scores in (("old", topic.old), ("new", topic.new)):
                scores.append(self.result(side, question))
        return list(topics.values()), dropped


def _reused(source: Check, plan: Plan, rows: list[dict[str, Any]]) -> tuple[list[Answer], Plan]:
    """The answers in another check that fit this plan."""
    kept, seen = [], False
    for row in rows:
        found = [source.answers.get(plan.key(side, row["prompt"])) for side in SIDES]
        kept += [answer for answer in found if answer]
        seen = seen or all(found)
    return kept, replace(plan, seen_before=seen)


def judge_tests(questions: list[Question]) -> list[tuple[Look, bool]]:
    """Up to 20 right answers and 20 wrong ones, with whether each should pass.

    The right answers are references. The wrong ones are references to other questions.
    """
    known = [(question, question.reference) for question in questions if question.reference]
    right = [(Look(question, text), True) for question, text in known[:JUDGE_TESTS]]
    wrong = [(Look(question, other), False) for question, _, other in _mismatched(known)]
    return right + wrong[:JUDGE_TESTS]


def pair_tests(answers: list[tuple[Question, str]]) -> list[tuple[Look, str]]:
    """Each answer beside an answer to another question, in both orders. The judge must prefer the
    one that fits, wherever it stands: one that always picks the first would see only ties."""
    tests = []
    for question, own, other in _mismatched(answers):
        tests += [(Look(question, own, other), "first"), (Look(question, other, own), "second")]
    return tests


def _mismatched(known: list[tuple[Question, str]]) -> Iterator[tuple[Question, str, str]]:
    """Each question with its own text and one that belongs to another question."""
    for place, (question, own) in enumerate(known):
        for other_question, other in known[place + 1 :] + known[:place]:
            here, there = normalize(own).strip("."), normalize(other).strip(".")
            # "No" may well fit both
            if question.topic != other_question.topic and here not in there and there not in here:
                yield question, own, other
                break


def _other(side: str) -> str:
    return "new" if side == "old" else "old"


def _mark_row(key: str, mark: bool | str | None) -> dict[str, Any]:
    return {"key": key, "better" if isinstance(mark, str) else "right": mark}


def _read_lines(path: Path) -> list[dict[str, Any]]:
    """Read saved lines. The last one counts only once its line break is written."""
    if not path.exists():
        return []
    rows = []
    lines = path.read_bytes().split(b"\n")[:-1]
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except ValueError as error:
            raise Problem(f"{path}, line {number} is damaged: {error}") from error
    return rows
