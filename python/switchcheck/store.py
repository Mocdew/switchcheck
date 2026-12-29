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
from switchcheck.score import score

try:
    import fcntl
except ImportError:  # Windows has no such lock
    fcntl = None

SIDES = ("old", "new")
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
        self._file: Any = None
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
        kept, plan = _reused(Check(reuse), plan, rows) if reuse else ([], plan)
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as temporary:
            draft = Path(temporary) / "check"
            draft.mkdir()
            planning.replace(draft / "questions.jsonl", planning.to_lines(rows))
            planning.replace(draft / "answers.jsonl", planning.to_lines(map(asdict, kept)))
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
        """Open the answers for appending, first dropping a line that a killed run left half
        written."""
        with self.only_writer(), (self.folder / "answers.jsonl").open("a+b") as file:
            file.seek(0)
            file.truncate(file.read().rfind(b"\n") + 1)
            # Answers that another run saved after this one read the file
            fresh = Check(self.folder)
            self.answers, self.strikes = fresh.answers, fresh.strikes
            self._file = file
            try:
                yield
            finally:
                self._file = None

    def save(self, answer: Answer) -> None:
        with self._writing:
            self._append(asdict(answer))
            self.answers[answer.key] = answer

    def strike(self, side: str, question: Question, error: str) -> None:
        """Note that a question got no answer, through no fault of its host."""
        key = self.plan.key(side, question.prompt)
        with self._writing:
            self._append({"key": key, "model": self.plan.models[side].name, "error": error[:300]})
            self.strikes[key] += 1

    def _append(self, row: dict[str, Any]) -> None:
        self._file.write(planning.to_lines([row]).encode("utf-8", "replace"))
        self._file.flush()

    @cached_property
    def _keys(self) -> dict[tuple[str, str], str]:
        return {
            (side, question.prompt): self.plan.key(side, question.prompt)
            for question in self.questions
            for side in SIDES
        }

    def answer(self, side: str, question: Question) -> Answer | None:
        return self.answers.get(self._keys[side, question.prompt])

    def dropped(self, question: Question) -> bool:
        return any(self.strikes[self._keys[side, question.prompt]] >= STRIKES for side in SIDES)

    def finished(self, question: Question) -> bool:
        return all(self.answer(side, question) for side in SIDES)

    def unfinished(self) -> list[Question]:
        return [q for q in self.questions if not self.finished(q) and not self.dropped(q)]

    def counted(self) -> tuple[list[Topic], list[Question]]:
        """The topics that count, and the questions dropped among them.

        They count in asking order, up to the first unfinished one. Fast answers may be the easy
        ones, so they must not count early.
        """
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
                answer = self.answer(side, question)
                scores.append(score(answer.text, answer.finish, question.expect))
        return list(topics.values()), dropped


def _reused(source: Check, plan: Plan, rows: list[dict[str, Any]]) -> tuple[list[Answer], Plan]:
    """The answers in another check that fit this plan."""
    kept, seen = [], False
    for row in rows:
        found = [source.answers.get(plan.key(side, row["prompt"])) for side in SIDES]
        kept += [answer for answer in found if answer]
        seen = seen or all(found)
    return kept, replace(plan, seen_before=seen)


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
