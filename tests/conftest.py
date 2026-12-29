"""A bench to run whole commands on, with no real model behind them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fake_host import FakeHost, right
from switchcheck import run as running
from switchcheck.cli import main


class Bench:
    """A folder to work in, and a host that can be told how to behave."""

    def __init__(self, folder: Path, capsys) -> None:
        self.root, self.folder, self.capsys = folder, folder / "check", capsys
        self.host = FakeHost(right)

    def questions(self, count: int, *, start: int = 0, name: str = "q.jsonl", **more) -> Path:
        rows = [
            {"prompt": f"Question {n}", "expect": [f"fact{n}"], **more}
            for n in range(start, start + count)
        ]
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def command(self, *words: object) -> tuple[int, str]:
        code = main([str(word) for word in words])
        printed = self.capsys.readouterr()
        return code, printed.out + printed.err

    def plan(self, questions: Path, *options: object, folder: Path | None = None, **models):
        return self.command(
            *("plan", folder or self.folder, "--questions", questions),
            *("--old", models.get("old", "fake/big"), "--new", models.get("new", "fake/small")),
            *("--bar", models.get("bar", "-0.05")),
            *(("--judge", models["judge"]) if "judge" in models else ()),
            *("--host", f"fake={self.host.url}", *options),
        )

    def run(self, *options: object, folder: Path | None = None) -> tuple[int, str]:
        return self.command("run", folder or self.folder, *options)

    def saved(self, folder: Path | None = None) -> list[dict]:
        path = (folder or self.folder) / "answers.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def bench(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(running, "BACKOFF", (0.01, 0.01))
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    bench = Bench(tmp_path, capsys)
    yield bench
    bench.host.close()
