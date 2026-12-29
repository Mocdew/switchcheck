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
from switchcheck.plan import Plan, Question
from switchcheck.problem import Problem
from switchcheck.results import Topic
from switchcheck.score import normalize, score, told, usable

try:
    import fcntl
except ImportError:  # Windows has no such lock
    fcntl = None

SIDES = ("old", "new")
FILES = ("answers.jsonl", "scores.jsonl", "review.jsonl")
JUDGE_TESTS = 20  # Of each kind: right answers and wrong ones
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
        self.grades: dict[str, Grade] = {}
        for row in _read_lines(folder / "scores.jsonl"):
            if "error" in row:
                self.strikes[row["key"]] += 1
            else:
                self.grades.setdefault(row["key"], Grade(**row))
        self.marks: dict[str, bool | None] = {}
        self.trust: Trust | None = None
        for row in _read_lines(folder / "review.jsonl"):
            if "key" in row:
                self.marks[row["key"]] = row["right"]
            else:
                self.trust = Trust(**row)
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
                planning.to_lines({"key": key, "right": right} for key, right in marks),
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

    def save(self, result: Answer | Grade) -> None:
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

    def mark(self, key: str, right: bool | None) -> None:
        """Save a person's own judgment of an answer. None means they skipped it."""
        self._append("review.jsonl", {"key": key, "right": right})
        self.marks[key] = right

    def trust_from_now(self, trust: Trust) -> None:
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

    def grade(self, question: Question, text: str) -> Grade | None:
        return self.grades.get(self.plan.grade_key(question, text))

    def result(self, side: str, question: Question) -> float | None:
        """The answer's score: by rules if the question has any, else by the judge. None if it is
        still to come."""
        answer = self.answer(side, question)
        if not answer:
            return None
        if question.expect is not None:
            return score(answer.text, answer.finish, question.expect)
        text = self.told(side, question)
        if text is None:
            return 0.0
        grade = self.grade(question, text)
        return float(grade.passed) if grade else None

    def ungraded(self, question: Question) -> list[str]:
        """The answers that wait for the judge, each text once and in an order that does not tell
        which model wrote it."""
        if question.expect is not None:
            return []
        texts = {self.told(side, question) for side in SIDES} - {None}
        return sorted(text for text in texts if not self.grade(question, text))

    def judge_tests(self) -> list[tuple[Question, str, bool]]:
        """What the judge must get right before anything counts."""
        if not self.plan.judge:
            return []
        # Only the questions locked first, so that --add cannot change the test
        return judge_tests(self.questions[: self.plan.questions[0]["count"]])

    def judge_mistakes(self) -> list[tuple[Question, str, bool]] | None:
        """The tests that the judge got wrong, or None if it has not finished them."""
        grades = [(test, self.grade(test[0], test[1])) for test in self.judge_tests()]
        if not all(grade for _, grade in grades):
            return None
        return [test for test, grade in grades if grade.passed != test[2]]

    def dropped(self, question: Question) -> bool:
        keys = [self._keys[side, question.prompt] for side in SIDES]
        keys += [self.plan.grade_key(question, text) for text in self.ungraded(question)]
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


def judge_tests(questions: list[Question]) -> list[tuple[Question, str, bool]]:
    """Up to 20 right answers and 20 wrong ones, as (question, answer, whether it should pass).

    The right answers are references. The wrong ones are references to other questions.
    """
    known = [question for question in questions if question.reference]
    right = [(question, question.reference, True) for question in known[:JUDGE_TESTS]]
    wrong = []
    for place, question in enumerate(known):
        others = known[place + 1 :] + known[:place]
        other = next((o for o in others if _unlike(question, o)), None)
        if other and len(wrong) < JUDGE_TESTS:
            wrong.append((question, other.reference, False))
    return right + wrong


def _unlike(question: Question, other: Question) -> bool:
    """Is the other question's reference surely a wrong answer here? "No" may well fit both."""
    if question.topic == other.topic:
        return False
    here, there = normalize(question.reference).strip("."), normalize(other.reference).strip(".")
    return here not in there and there not in here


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
