"""Lock what a check asks, and by which rule, before anything is asked."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from switchcheck.problem import Problem
from switchcheck.score import normalize

HOSTS = {
    "cerebras": "https://api.cerebras.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
VERSION = 1


@dataclass(frozen=True)
class Model:
    """`name` is the host, a slash and the host's own name for the model."""

    name: str
    url: str

    @classmethod
    def named(cls, name: str, hosts: dict[str, str]) -> Model:
        host, _, model = name.partition("/")
        if host not in hosts or not model:
            raise Problem(
                f"'{name}' should be a host, a slash and a model, such as "
                f"groq/openai/gpt-oss-20b. Known hosts: {', '.join(sorted(hosts))}. "
                "Add another with --host NAME=URL"
            )
        url = hosts[host].rstrip("/")
        parts = urlsplit(url)
        if not parts.hostname or parts.scheme not in ("http", "https"):
            raise Problem(f"the address of '{host}' is not a web address: {url}")
        found = cls(name, url)
        if parts.scheme == "http" and not found.local:
            raise Problem(f"the address of '{host}' must start with https: {url}")
        return found

    @property
    def host(self) -> str:
        return self.name.partition("/")[0]

    @property
    def id(self) -> str:
        return self.name.partition("/")[2]

    @property
    def address(self) -> str:
        return urlsplit(self.url).hostname or ""

    @property
    def local(self) -> bool:
        return self.address in ("localhost", "127.0.0.1", "::1")

    @property
    def key_name(self) -> str:
        """The environment variable that holds the host's API key."""
        return re.sub(r"\W", "_", self.host).upper() + "_API_KEY"


@dataclass(frozen=True)
class Question:
    prompt: str
    expect: list[str | list[str]]
    group: str | None = None

    @property
    def topic(self) -> tuple[str, str]:
        """Questions with the same topic share one vote."""
        return ("group", self.group) if self.group else ("prompt", self.prompt)


@dataclass(frozen=True)
class Plan:
    bar: float
    old: Model
    new: Model
    max_tokens: int
    temperature: float | None
    created: str
    # One entry each time questions were added: how many, and a hash of their lines.
    questions: list[dict[str, Any]]
    # True if both models' answers were there to look at before this bar was chosen.
    seen_before: bool = False
    # Dollars per million tokens, as {"as_of": date, "old": [in, out], "new": [in, out]}. Not
    # locked, because they never touch the verdict: correct them in plan.json at any time.
    prices: dict[str, Any] | None = None

    @cached_property
    def models(self) -> dict[str, Model]:
        return {"old": self.old, "new": self.new}

    def key(self, side: str, prompt: str) -> str:
        """Names an answer by everything that shapes it, so that other checks can reuse it."""
        model = self.models[side]
        # To test a model against itself, each side needs its own answers.
        copy = side if self.old == self.new else ""
        parts = [model.name, model.url, prompt, self.max_tokens, self.temperature, copy]
        return _hash(json.dumps(parts))[:24]

    def dumps(self) -> str:
        fields = asdict(self)
        locked = {name: value for name, value in fields.items() if name != "prices"}
        lock = _hash(json.dumps(locked, sort_keys=True))
        return json.dumps({"version": VERSION, **fields, "lock": lock}, indent=2) + "\n"

    @classmethod
    def loads(cls, text: str) -> Plan:
        try:
            fields = json.loads(text)
            version, lock = fields.pop("version"), fields.pop("lock")
            if version != VERSION:
                raise Problem(f"plan.json has version {version}, and this is version {VERSION}")
            models = {side: Model(**fields.pop(side)) for side in ("old", "new")}
            plan = cls(**models, **fields)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise Problem(f"plan.json is damaged: {error}") from error
        if json.loads(plan.dumps())["lock"] != lock:
            raise Problem(
                "plan.json was edited after it was locked. Undo the edit, or start a new check "
                "with `plan` (--reuse keeps the answers you have)"
            )
        return plan


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Read questions and check that rules can score every one of them."""
    rows = []
    seen: dict[str, int] = {}
    # Not splitlines(): it also breaks on characters that JSON leaves alone, such as U+2028.
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        where = f"{path}, line {number}"
        try:
            row = json.loads(line)
        except ValueError as error:
            raise Problem(f"{where}: not valid JSON ({error})") from error
        _check_question(row, where)
        if first := seen.get(row["prompt"]):
            raise Problem(f"{where}: the same prompt as line {first}")
        seen[row["prompt"]] = number
        rows.append(row)
    if not rows:
        raise Problem(f"{path} has no questions")
    return rows


def _check_question(row: Any, where: str) -> None:
    if not isinstance(row, dict) or not _is_text(row.get("prompt")):
        raise Problem(f"{where}: needs a 'prompt'")
    if row.get("expect") is None:
        raise Problem(
            f"{where}: needs 'expect', the facts a right answer contains. "
            "Questions without it need the judge, which is not built yet"
        )
    facts = row["expect"]
    ways = [
        way
        for fact in (facts if isinstance(facts, list) else [])
        for way in (fact if isinstance(fact, list) and fact else [fact])
    ]
    if not ways or not all(map(_is_text, ways)):
        raise Problem(f"{where}: 'expect' must be a list of facts, such as [\"30 days\"]")
    if row.get("group") is not None and not _is_text(row["group"]):
        raise Problem(f"{where}: 'group' must be text")


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(normalize(value))


def as_question(row: dict[str, Any]) -> Question:
    return Question(row["prompt"], row["expect"], row.get("group"))


def shuffled(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put the topics in an order that has nothing to do with the file's, so that easy or related
    ones do not come first. The same questions always get the same order, so checks can share
    answers."""
    return sorted(rows, key=lambda row: _hash(json.dumps(as_question(row).topic)))


def to_lines(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def receipt(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"count": len(rows), "sha256": _hash(to_lines(rows))}


def locked_rows(folder: Path, plan: Plan) -> list[dict[str, Any]]:
    """The questions the plan covers. Lines after them are from an `--add` that did not finish."""
    lines = (folder / "questions.jsonl").read_text(encoding="utf-8").split("\n")
    start, rows = 0, []
    for part in plan.questions:
        chunk = lines[start : start + part["count"]]
        if _hash("".join(line + "\n" for line in chunk)) != part["sha256"]:
            raise Problem(
                f"{folder / 'questions.jsonl'} was edited after it was locked. Undo the edit, or "
                "start a new check with `plan` (--reuse keeps the answers you have)"
            )
        rows += map(json.loads, chunk)
        start += part["count"]
    return rows


def replace(path: Path, text: str) -> None:
    """Write a file so that a crash leaves the old one or the new one, never half of each."""
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as file:
        file.write(text)
    os.replace(file.name, path)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
