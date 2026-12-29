"""`plan`, `run` and `verdict` on a check's folder, against a fake host."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sysconfig
import time
from collections import Counter
from pathlib import Path

import pytest

from fake_host import FakeHost, reply
from switchcheck import run as running
from switchcheck.cli import main

COMMAND = Path(sysconfig.get_path("scripts")) / "switchcheck"


def right(model: str, prompt: str, count: int) -> dict:
    return reply(f"It is fact{prompt.split()[-1]}.")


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
            *("--bar", models.get("bar", "-0.05"), "--host", f"fake={self.host.url}", *options),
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


# -- plan --------------------------------------------------------------------------------------


def test_a_plan_shows_everything_and_asks_nothing(bench):
    code, text = bench.plan(
        bench.questions(200), "--old-price", 0.15, 0.6, "--new-price", 0.075, 0.3
    )
    assert code == 0
    assert "PLAN LOCKED   big → small" in text
    assert "up to 5 points worse is fine" in text
    assert "200 on 200 topics" in text
    assert "127.0.0.1, and nowhere else" in text
    assert "at most 400" in text
    # 200 * (3 * 0.225 + 500 * 0.9) / 1,000,000, and 2,048 tokens instead of 500
    assert "about $0.09 if answers take 500 tokens, $0.37 if" in text
    assert re.search(
        r"up to 5 points worse is fine +1\d% +3\d% +4\d% +7\d% +9\d%  <- your bar", text
    )
    assert not bench.host.calls


def test_without_a_bar_a_plan_shows_the_odds_and_locks_nothing(bench):
    code, text = bench.command(
        "plan",
        bench.folder,
        "--questions",
        bench.questions(5),
        "--old",
        "groq/a",
        "--new",
        "groq/b",
    )
    assert code == 2
    assert "Chance of a verdict" in text and "choose a bar" in text
    assert not bench.folder.exists()


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('{"prompt": "Hi"}', "line 2: needs 'expect'"),
        ('{"prompt": " ", "expect": ["a"]}', "line 2: needs a 'prompt'"),
        ('{"prompt": "Hi", "expect": "a"}', "'expect' must be a list"),
        ('{"prompt": "Hi", "expect": []}', "'expect' must be a list"),
        ('{"prompt": "Hi", "expect": ["*"]}', "'expect' must be a list"),
        ('{"prompt": "Hi", "expect": [[]]}', "'expect' must be a list"),
        ('{"prompt": "Hi", "expect": 5}', "'expect' must be a list"),
        ('{"prompt": "Hi", "expect": ["a"], "group": 1}', "'group' must be text"),
        ('{"prompt": "First", "expect": ["a"]}', "the same prompt as line 1"),
        ("nonsense", "line 2: not valid JSON"),
        ("[]", "line 2: needs a 'prompt'"),
    ],
)
def test_bad_questions_are_refused(bench, line: str, problem: str):
    path = bench.root / "bad.jsonl"
    path.write_text('{"prompt": "First", "expect": ["a"]}\n' + line + "\n")
    code, text = bench.plan(path)
    assert code == 2
    assert problem in text
    assert not bench.folder.exists()


def test_bad_plans_are_refused(bench):
    questions = bench.questions(3)
    for models, problem in (
        ({"old": "gpt-oss-20b"}, "a host, a slash and a model"),
        ({"new": "nobody/x"}, "Known hosts"),
        ({"bar": "-5"}, "5 points is 0.05"),
    ):
        code, text = bench.plan(questions, **models)
        assert code == 2 and problem in text
    code, text = bench.plan(questions, "--host", "far=http://example.com/v1", old="far/x")
    assert code == 2 and "must start with https" in text
    assert bench.plan(questions)[0] == 0
    code, text = bench.plan(questions)
    assert code == 2 and "already exists" in text


def test_an_edited_plan_or_question_is_refused_but_a_new_price_is_not(bench):
    prices = ("--old-price", 1, 1, "--new-price", 1, 1)
    bench.plan(bench.questions(3), *prices)
    bench.run()
    plan, questions = bench.folder / "plan.json", bench.folder / "questions.jsonl"
    good = plan.read_text()

    plan.write_text(good.replace('"bar": -0.05', '"bar": -0.2'))
    assert "plan.json was edited" in bench.command("verdict", bench.folder)[1]
    fields = json.loads(good)
    fields["prices"]["new"] = [0.5, 0.5]
    plan.write_text(json.dumps(fields))
    assert "50% less per question" in bench.command("verdict", bench.folder)[1]

    questions.write_text(questions.read_text().replace("fact1", "fact2"))
    code, text = bench.run()
    assert code == 2 and "questions.jsonl was edited" in text


# -- run ---------------------------------------------------------------------------------------


def test_run_stops_by_itself_when_settled(bench):
    bench.plan(bench.questions(200), "--old-price", 2, 2, "--new-price", 1, 1)
    code, text = bench.run()
    assert code == 0
    assert "SWITCH   big → small" in text
    assert "after 88 topics" in text
    assert "50% less per question, $0.30 → $0.15 per 1,000 questions" in text
    assert len(bench.saved()) == 2 * 90  # The batch of 10 in which it settled
    assert set(bench.host.calls.values()) == {1}

    calls = bench.host.calls.total()
    assert bench.run() == bench.command("verdict", bench.folder)
    assert bench.host.calls.total() == calls


def test_dont_switch(bench):
    bench.host.behave = lambda model, prompt, count: (
        right(model, prompt, count) if model == "big" else reply("No idea.")
    )
    bench.plan(bench.questions(60))
    code, text = bench.run()
    assert code == 10 and "DON'T SWITCH" in text


def test_a_check_that_starts_with_no_answers_has_no_verdict(bench):
    bench.plan(bench.questions(3))
    code, text = bench.command("verdict", bench.folder)
    assert (
        code == 20 and "no finished questions" in text and "3 of 3 questions still to ask" in text
    )


def test_a_limit_then_more_questions(bench):
    bench.plan(bench.questions(40))
    code, text = bench.run("--limit", 25)
    assert code == 20 and "Stopped" in text and "15 of 40 questions still to ask" in text
    assert bench.host.calls.total() == 50
    code, text = bench.run()
    assert code == 20 and "all questions are asked. Add more" in text

    code, text = bench.command("plan", bench.folder, "--add", bench.questions(5, start=38))
    assert code == 2 and "must be on new topics" in text
    before = (bench.folder / "questions.jsonl").read_text()
    code, text = bench.command("plan", bench.folder, "--add", bench.questions(60, start=40))
    assert code == 0 and "100 on 100 topics" in text and "at most 120" in text
    assert (bench.folder / "questions.jsonl").read_text().startswith(before)
    code, text = bench.run()
    assert code == 0 and "after 88 topics" in text
    assert set(bench.host.calls.values()) == {1}


def test_questions_in_a_group_share_one_vote(bench):
    bench.plan(bench.questions(100, group="returns"))
    code, text = bench.run()
    assert code == 20 and "100 questions on 1 topic" in text


def test_what_is_sent(bench, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", " secret ")
    bench.plan(bench.questions(1), "--temperature", 0, "--max-tokens", 64)
    bench.run()
    headers, body = bench.host.requests[0]
    assert headers["Authorization"] == "Bearer secret"
    assert body["max_tokens"] == 64 and body["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "Question 0"}]
    assert "secret" not in "".join(p.read_text() for p in bench.folder.iterdir())


def test_a_missing_key_stops_before_the_first_call(bench, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    bench.plan(bench.questions(3), new="groq/small")
    code, text = bench.run()
    assert code == 2 and "set GROQ_API_KEY" in text
    assert not bench.host.calls


def test_empty_and_cut_off_answers_fail(bench):
    bench.host.behave = lambda model, prompt, count: {
        "big": right(model, prompt, count),
        "small": reply(None) if prompt.endswith("0") else reply("fact1", finish="length"),
    }[model]
    bench.plan(bench.questions(2))
    assert "100.0% → 0.0% passed" in bench.run()[1]


# -- when things go wrong ------------------------------------------------------------------------


def test_a_rate_limit_is_waited_out(bench):
    bench.host.behave = lambda model, prompt, count: (
        (429, {"Retry-After": "0.05"}, {"error": {"message": "per minute"}})
        if count == 1
        else right(model, prompt, count)
    )
    bench.plan(bench.questions(5))
    code, text = bench.run()
    assert code == 20 and "all questions are asked" in text


@pytest.mark.parametrize(
    "trouble",
    [
        (429, {}, {"error": {"message": "Limit reached: requests per day (RPD)"}}),
        (429, {"Retry-After": "3600"}, {"error": {"message": "slow down"}}),
        (401, {}, {"error": {"message": "bad key"}}),
        (307, {"Location": "http://127.0.0.1:1/"}, {}),
    ],
)
def test_a_quota_or_a_refusal_stops_and_the_next_run_goes_on(bench, trouble):
    bench.host.behave = lambda model, prompt, count: (
        trouble if bench.host.calls.total() > 30 else right(model, prompt, count)
    )
    bench.plan(bench.questions(60))
    code, text = bench.run()
    assert code == 20 and "Stopped" in text and "Everything so far is saved" in text
    saved = len(bench.saved())
    assert 20 <= saved <= 30

    bench.host.behave = right
    bench.host.calls.clear()
    code, text = bench.run()
    assert "all questions are asked" in text
    assert bench.host.calls.total() == 120 - saved


def test_a_question_that_never_gets_an_answer_is_dropped(bench):
    first = "Question 7"
    bench.host.behave = lambda model, prompt, count: (
        (500, {}, {}) if (model, prompt) == ("small", first) else right(model, prompt, count)
    )
    bench.plan(bench.questions(150))
    code, text = bench.run()
    assert code == 0
    assert "1 question got no answer in 3 rounds" in text
    line = int(re.search(r"Lines in questions.jsonl: (\d+)", text)[1])
    assert first in (bench.folder / "questions.jsonl").read_text().splitlines()[line - 1]
    assert bench.host.calls["small", first] == 9  # 3 rounds of 3 tries


def test_too_many_dropped_questions_block_a_verdict(bench):
    bench.host.behave = lambda model, prompt, count: (
        (500, {}, {}) if model == "small" and prompt[-1] == "7" else right(model, prompt, count)
    )
    bench.plan(bench.questions(150))
    code, text = bench.run()
    assert code == 20 and "Held back" in text and "more than 2%" in text


def test_an_outage_drops_nothing(bench):
    bench.host.behave = lambda model, prompt, count: (503, {}, {})
    bench.plan(bench.questions(20))
    for _ in range(4):
        code, text = bench.run()
        assert code == 20 and "has not answered a single question" in text
    assert not bench.saved()
    bench.host.behave = right
    assert "Stopped" in bench.run("--limit", 18)[1]
    saved = bench.saved()
    # Two questions are left, too few to look like an outage by themselves.
    bench.host.behave = lambda model, prompt, count: (503, {}, {})
    for _ in range(4):
        code, text = bench.run()
        assert code == 20 and "is not answering" in text
    assert bench.saved() == saved
    bench.host.behave = right
    assert "all questions are asked" in bench.run()[1]


def test_a_host_that_cannot_be_reached_stops_the_run(bench):
    bench.plan(bench.questions(5))
    bench.host.close()
    code, text = bench.run()
    assert code == 20 and "cannot reach the host" in text and not bench.saved()


def test_a_model_swapped_behind_its_name_stops_the_run(bench):
    bench.host.behave = lambda model, prompt, count: {
        **right(model, prompt, count),
        "model": f"{model}-v2" if bench.host.calls.total() > 50 else f"{model}-v1",
    }
    bench.plan(bench.questions(60))
    code, text = bench.run()
    assert code == 20 and "the host changed the model behind" in text
    assert {row["model_id"] for row in bench.saved()} == {"big-v1", "small-v1"}


def test_two_runs_at_once_are_refused(bench):
    fcntl = pytest.importorskip("fcntl")
    bench.plan(bench.questions(5))
    with (bench.folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        code, text = bench.run()
    assert code == 2 and "another command is using" in text
    assert not bench.host.calls


# -- reuse ---------------------------------------------------------------------------------------


def test_a_third_model_does_not_ask_the_old_one_again(bench):
    questions = bench.questions(30)
    bench.plan(questions)
    bench.run()
    third = bench.root / "third"
    code, text = bench.plan(questions, "--reuse", bench.folder, folder=third, new="fake/tiny")
    assert code == 0 and "at most 30, 30 answers reused" in text
    code, text = bench.run(folder=third)
    assert "Careful" not in text
    assert Counter(model for model, _ in bench.host.calls.elements()) == {
        "big": 30,
        "small": 30,
        "tiny": 30,
    }


def test_a_new_bar_reuses_the_answers_and_says_so(bench):
    questions = bench.questions(60)
    bench.plan(questions)
    bench.run()
    calls = bench.host.calls.total()
    wide = bench.root / "wide"
    bench.plan(questions, "--reuse", bench.folder, folder=wide, bar="-0.1")
    code, text = bench.run(folder=wide)
    assert code == 0 and "Careful" in text
    assert bench.host.calls.total() == calls


def test_a_model_against_itself_is_asked_twice(bench):
    rng = random.Random(1)
    bench.host.behave = lambda model, prompt, count: (
        right(model, prompt, count) if rng.random() < 0.8 else reply("No idea.")
    )
    bench.plan(bench.questions(100), new="fake/big")
    code, _ = bench.run()
    assert code != 10
    assert set(bench.host.calls.values()) == {2}


# -- crashes -------------------------------------------------------------------------------------


def _coin(model: str, prompt: str, count: int) -> dict:
    """The same answer every time, right for most prompts."""
    time.sleep(0.03)
    lucky = random.Random(f"{model} {prompt}").random() < (0.9 if model == "big" else 0.93)
    return right(model, prompt, count) if lucky else reply("No idea.")


def test_killed_runs_reach_the_same_verdict_and_repeat_no_saved_call(bench):
    bench.host.behave = _coin
    questions = bench.questions(300)
    calm = bench.root / "calm"
    bench.plan(questions, folder=calm)
    bench.run(folder=calm)
    expected = bench.command("verdict", calm)
    bench.host.calls.clear()

    bench.plan(questions)
    rng, kills = random.Random(5), 0
    while True:
        assert kills < 200
        going = subprocess.Popen(
            [COMMAND, "run", bench.folder], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        try:
            going.wait(rng.uniform(0.1, 0.5))
            break
        except subprocess.TimeoutExpired:
            going.kill()
            going.communicate()
            kills += 1
    assert kills >= 3
    # A restart shifts the batches, so only the number of extra topics may differ.
    code, text = bench.command("verdict", bench.folder)
    same, expected_same = (t.partition(". The ")[0].strip() for t in (text, expected[1]))
    assert (code, same) == (expected[0], expected_same)
    assert going.returncode == expected[0]

    keys = Counter(row["key"] for row in bench.saved())
    assert set(keys.values()) == {1}
    # A call can only repeat if a kill came before its answer was saved: 4 at a time are waiting.
    assert bench.host.calls.total() - len(keys) <= 4 * kills


def test_a_half_written_answer_is_asked_again(bench):
    bench.plan(bench.questions(5))
    bench.run()
    path = bench.folder / "answers.jsonl"
    whole = path.read_bytes()
    path.write_bytes(whole[:-20])
    assert "4 questions on 4 topics" in bench.command("verdict", bench.folder)[1]
    bench.run()
    assert len(bench.saved()) == 10
    assert bench.host.calls.total() == 11


def test_an_add_that_was_cut_short_changes_nothing(bench):
    bench.plan(bench.questions(5))
    with (bench.folder / "questions.jsonl").open("a") as file:
        file.write('{"prompt": "Half an --add"}\n')
    assert "5 of 5 questions still to ask" in bench.command("verdict", bench.folder)[1]
    bench.command("plan", bench.folder, "--add", bench.questions(5, start=5))
    assert "Half" not in (bench.folder / "questions.jsonl").read_text()
    assert "all questions are asked" in bench.run()[1]


def test_ctrl_c_keeps_what_was_answered(bench):
    bench.host.behave = _coin
    bench.plan(bench.questions(300))
    going = subprocess.Popen(
        [COMMAND, "run", bench.folder], env={**os.environ}, stderr=subprocess.PIPE, text=True
    )
    while len(bench.saved()) < 20:
        time.sleep(0.02)
    going.send_signal(2)
    _, errors = going.communicate(timeout=10)
    assert going.returncode == 130 and "Everything answered is saved" in errors
    assert bench.host.calls.total() == len(bench.saved())
