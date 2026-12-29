"""The blind judge, the test it must pass first, and `review`."""

from __future__ import annotations

import json
import random
import subprocess
import sysconfig
import time
from collections import Counter
from pathlib import Path

import pytest

from fake_host import reply, right
from switchcheck import judge
from switchcheck.review import review
from switchcheck.store import Check

COMMAND = Path(sysconfig.get_path("scripts")) / "switchcheck"


def verdict(passes: bool) -> dict:
    return reply(json.dumps({"reason": "Because.", "pass": passes}))


def fair(material: dict) -> dict:
    """The verdict of a judge that makes no mistakes."""
    return verdict(material["reference"].strip(".") in material["answer"])


def hosts(models, judging=fair):
    """One host for the two models and the judge."""

    def behave(model: str, prompt: str, count: int):
        if model == "judge":
            return judging(json.loads(prompt))
        return models(model, prompt, count)

    return behave


def coin(model: str, prompt: str, count: int) -> dict:
    """Right for about 80% of prompts, always the same ones."""
    lucky = random.Random(f"{model} {prompt}").random() < 0.8
    return right(model, prompt, count) if lucky else reply(f"No idea, says {model}.")


def judged(bench, count: int, *, start: int = 0, name: str = "j.jsonl") -> Path:
    path = bench.root / name
    rows = [
        {"prompt": f"Question {n}", "reference": f"It is fact{n}."}
        for n in range(start, start + count)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def calls(bench) -> Counter:
    return Counter(model for model, _ in bench.host.calls.elements())


def scores(bench, folder: Path | None = None) -> list[dict]:
    path = (folder or bench.folder) / "scores.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- the judge's reply ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "passed"),
    [
        ('{"reason": "ok", "pass": true}', True),
        ('Sure:\n```json\n{"pass": false, "reason": "{no}"}\n```', False),
        ('<think>{"pass": true}</think>{"pass": false}', False),
        ('{"note": {"pass": true}, "pass": false}', False),
    ],
)
def test_replies_that_are_clear(text: str, passed: bool):
    assert judge.parse(text)[0] is passed


@pytest.mark.parametrize(
    "text",
    [
        "",
        "It passes.",
        '{"pass": "true"}',
        '{"pass": 1}',
        '{"pass": tr',
        '{"pass": true}{"pass": false}',
    ],
)
def test_replies_that_are_not_are_never_guessed(text: str):
    with pytest.raises(ValueError, match="no clear"):
        judge.parse(text)


# -- plan ----------------------------------------------------------------------------------------


def test_a_plan_names_the_judge_and_counts_its_calls_and_cost(bench):
    prices = ("--old-price", 1, 1, "--new-price", 1, 1)
    code, text = bench.plan(judged(bench, 100), *prices, judge="fake/judge")
    assert code == 0
    assert "fake/judge, for 100 questions. First it is tested on 20 right and 20 wrong" in text
    assert "at most 440" in text  # 200 answers, 200 grades and 40 tests
    assert "The judge is extra" in text
    _, priced = bench.plan(
        *(judged(bench, 100), *prices, "--judge-price", 1, 1),
        judge="fake/judge",
        folder=bench.root / "priced",
    )
    assert "The judge is extra" not in priced
    assert not bench.host.calls


def test_plans_without_a_fair_judge_are_refused(bench):
    questions = judged(bench, 30)
    alike = bench.root / "alike.jsonl"
    alike.write_text(
        "".join(json.dumps({"prompt": f"Q{n}", "reference": "Yes."}) + "\n" for n in range(30))
    )
    for path, options, problem in (
        (questions, {}, "needs a judge"),
        (questions, {"judge": "fake/big"}, "would grade its own answers"),
        (questions, {"judge": "fake/other/SMALL"}, "would grade its own answers"),
        (bench.questions(5), {"judge": "fake/judge"}, "Leave out --judge"),
        (alike, {"judge": "fake/judge"}, "too alike"),
    ):
        code, text = bench.plan(path, **options)
        assert code == 2 and problem in text
        assert not bench.folder.exists()


def test_a_plan_without_a_judge_looks_as_it_did_before_there_was_one(bench):
    bench.plan(bench.questions(5))
    assert "judge" not in (bench.folder / "plan.json").read_text()
    (bench.folder / "scores.jsonl").unlink()
    (bench.folder / "review.jsonl").unlink()
    assert "all questions are asked" in bench.run()[1]


# -- run -----------------------------------------------------------------------------------------


def test_a_judged_check_reaches_a_verdict(bench):
    bench.host.behave = hosts(right)
    bench.plan(judged(bench, 150), judge="fake/judge")
    code, text = bench.run()
    assert code == 0 and "after 88 topics" in text
    assert "passed its test, but nobody has reviewed it" in text
    # Both models gave the same words, so one grade serves both. The test already covered some.
    assert calls(bench)["big"] == 90
    assert calls(bench)["judge"] <= 40 + 90
    assert set(bench.host.calls.values()) == {1}


def test_the_judge_is_blind(bench):
    bench.host.behave = hosts(lambda model, prompt, count: reply(f"Hm {random.random()}"))
    bench.plan(judged(bench, 30), judge="fake/judge")
    bench.run()
    seen = [body for _, body in bench.host.requests if body["model"] == "judge"]
    assert len(seen) > 40
    for body in seen:
        assert "big" not in json.dumps(body) and "small" not in json.dumps(body)
        assert set(json.loads(body["messages"][-1]["content"])) == {
            "question",
            "reference",
            "answer",
        }


def test_rules_and_the_judge_mix(bench):
    path = bench.root / "mix.jsonl"
    path.write_text(judged(bench, 30).read_text() + bench.questions(70, start=30).read_text())
    bench.host.behave = hosts(right)
    bench.plan(path, judge="fake/judge")
    code, _ = bench.run()
    assert code == 0
    assert calls(bench)["judge"] <= 40 + 30


@pytest.mark.parametrize(
    ("always", "problem"),
    [(True, "passed a wrong answer to 20 questions"), (False, "failed the reference answer to 20")],
)
def test_a_careless_judge_is_turned_away_before_anything_else_is_paid(bench, always, problem):
    bench.host.behave = hosts(right, lambda material: verdict(always))
    bench.plan(judged(bench, 100), judge="fake/judge")
    for _ in range(2):
        code, text = bench.run()
        assert code == 20 and problem in text
    assert dict(calls(bench)) == {"judge": 40}
    assert problem in bench.command("verdict", bench.folder)[1]


def test_empty_and_cut_off_answers_never_reach_the_judge(bench):
    bench.host.behave = hosts(
        lambda model, prompt, count: (
            right(model, prompt, count) if model == "big" else reply("fact", finish="length")
        )
    )
    bench.plan(judged(bench, 60), judge="fake/judge")
    code, _ = bench.run()
    assert code == 10
    assert not any(row["passed"] for row in scores(bench)[40:] if "fact." in row["reason"])
    judged_answers = [json.loads(p)["answer"] for m, p in bench.host.calls if m == "judge"]
    assert "fact" not in judged_answers


def test_an_unreadable_reply_drops_the_question_and_is_never_a_score(bench):
    def judging(material: dict) -> dict:
        if material["question"] == "Question 7" and "says" in material["answer"]:
            return reply("Hard to say.")
        return fair(material)

    def models(model: str, prompt: str, count: int) -> dict:
        return right(model, prompt, count) if prompt != "Question 7" else reply(f"says {model}")

    bench.host.behave = hosts(models, judging)
    bench.plan(judged(bench, 150), judge="fake/judge")
    code, text = bench.run()
    assert code == 0 and "1 question got no answer or no score in 3 rounds" in text
    assert "unreadable reply" in next(row["error"] for row in scores(bench) if "error" in row)


def test_a_judge_that_goes_down_drops_nothing(bench):
    bench.host.behave = hosts(coin)
    bench.plan(judged(bench, 60), judge="fake/judge")
    bench.run("--limit", 20)
    bench.host.behave = hosts(coin, lambda material: (503, {}, {}))
    for _ in range(4):
        code, text = bench.run()
        assert code == 20 and "fake/judge is not answering" in text
    assert not any("error" in row for row in scores(bench))
    bench.host.behave = hosts(coin)
    assert "Dropped" not in bench.run()[1]


def test_reuse_keeps_the_grades(bench):
    bench.host.behave = hosts(coin)
    questions = judged(bench, 60)
    bench.plan(questions, judge="fake/judge")
    bench.run()
    before = bench.host.calls.total()
    wide = bench.root / "wide"
    bench.plan(questions, "--reuse", bench.folder, folder=wide, bar="-0.04", judge="fake/judge")
    bench.run(folder=wide)
    assert bench.host.calls.total() == before


def test_killed_runs_never_pay_the_judge_twice(bench):
    def slow(model: str, prompt: str, count: int) -> dict:
        time.sleep(0.03)
        return coin(model, prompt, count)

    def slow_judge(material: dict) -> dict:
        time.sleep(0.03)
        return fair(material)

    bench.host.behave = hosts(slow, slow_judge)
    questions = judged(bench, 80)
    calm = bench.root / "calm"
    bench.plan(questions, folder=calm, judge="fake/judge")
    bench.run(folder=calm)
    expected = bench.command("verdict", calm)
    bench.host.calls.clear()

    bench.plan(questions, judge="fake/judge")
    rng, kills = random.Random(5), 0
    while True:
        assert kills < 200
        going = subprocess.Popen(
            [COMMAND, "run", bench.folder], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        try:
            # Ever longer, or a busy machine would never get past the start
            going.wait(rng.uniform(0.2, 0.6) * (1 + kills / 10))
            break
        except subprocess.TimeoutExpired:
            going.kill()
            going.wait()
            kills += 1
    assert kills >= 3
    assert bench.command("verdict", bench.folder) == expected
    keys = Counter(row["key"] for row in [*bench.saved(), *scores(bench)])
    assert set(keys.values()) == {1}
    assert bench.host.calls.total() - len(keys) <= 4 * kills


# -- review --------------------------------------------------------------------------------------


def lenient(material: dict) -> dict:
    """Never fails a right answer, but lets 4 in 10 wrong ones pass. It is not caught by its test,
    because the wrong answers there are plainly wrong."""
    if material["answer"].startswith("No idea"):
        return verdict(random.Random(material["question"] + material["answer"]).random() < 0.4)
    return fair(material)


class Person:
    """Marks every answer correctly, and remembers what was on the screen."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.screen = ""
        self.marks = 0
        self.stop_after = stop_after

    def show(self, text: str) -> None:
        self.screen += text + "\n"

    def ask(self, _: str) -> str:
        if self.marks == self.stop_after:
            return "quit"
        self.marks += 1
        return "n" if "No idea" in self.screen.rpartition("--- Answer ---")[2] else "Yes"


def finished_check(bench, judging, count: int = 400) -> Check:
    bench.host.behave = hosts(coin, judging)
    bench.plan(judged(bench, count), bar="-0.01", judge="fake/judge")
    bench.run("--parallel", 8)
    return Check(bench.folder)


def test_a_review_measures_the_judge_and_shrinks_the_bar(bench):
    check = finished_check(bench, lenient)
    person = Person()
    trust = review(check, person.ask, person.show)
    # What it would find by marking every single answer
    wrong = [
        check.result(side, question)
        for question in check.questions
        for side in ("old", "new")
        if "No idea" in check.told(side, question)
    ]
    truth = 1 - sum(wrong) / len(wrong)
    assert trust.passes_right == 1
    assert trust.fails_wrong == pytest.approx(truth, abs=0.15)
    assert "fake/" not in person.screen and "assed" not in person.screen

    _, text = bench.command("verdict", bench.folder)
    assert "agreed with your review on" in text and "nobody has reviewed" not in text
    assert f"Counts as {trust.kept:.1f}, to make up" in text


def test_a_judge_without_mistakes_leaves_the_bar_alone(bench):
    check = finished_check(bench, fair, 100)
    person = Person()
    trust = review(check, person.ask, person.show)
    assert trust.kept == 1 and trust.agreed == trust.marked == person.marks
    assert "Counts as" not in bench.command("verdict", bench.folder)[1]


def test_a_review_can_stop_and_go_on(bench):
    check = finished_check(bench, lenient, 100)
    first = Person(stop_after=5)
    assert review(check, first.ask, first.show) is None
    assert "nobody has reviewed it" in bench.command("verdict", bench.folder)[1]
    second = Person()
    trust = review(Check(bench.folder), second.ask, second.show)
    assert trust.marked == 5 + second.marks

    third = Person()
    assert review(Check(bench.folder), third.ask, third.show) == trust
    assert third.marks == 0


def test_scoring_that_hides_too_much_decides_nothing(bench):
    def blind(material: dict) -> dict:
        return verdict(True) if material["answer"].startswith("No idea") else fair(material)

    bench.host.behave = hosts(coin, blind)
    bench.plan(judged(bench, 150), judge="fake/judge")
    assert bench.run()[0] == 0  # Everything passes, so the models look alike
    person = Person()
    trust = review(Check(bench.folder), person.ask, person.show)
    assert trust.kept < 0.5
    before = bench.host.calls.total()
    code, text = bench.run()
    assert code == 20 and "hides more than half" in text
    assert bench.host.calls.total() == before


def test_the_review_command(bench, monkeypatch):
    code, text = bench.command("review", bench.folder)
    assert code == 2 and "no check in" in text
    bench.host.behave = hosts(coin, lenient)
    bench.plan(judged(bench, 60), judge="fake/judge")
    code, text = bench.command("review", bench.folder)
    assert code == 2 and "nothing to review" in text
    bench.run()

    def closed(_: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    code, text = bench.command("review", bench.folder)
    assert code == 0 and "Run it again to go on" in text
    replies = iter(["what?", *["y"] * 500])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    code, text = bench.command("review", bench.folder)
    assert code == 0
    assert "Where the scores differ" in text
    assert "fake/small: failed (Because.)  <- you said right" in text


def test_a_review_of_rules_alone(bench):
    bench.host.behave = coin
    bench.plan(bench.questions(40))
    bench.run()
    person = Person()
    assert review(Check(bench.folder), person.ask, person.show).kept == 1
    assert "A right answer: contains fact" in person.screen


def test_an_answer_cannot_control_the_terminal(bench):
    bench.host.behave = hosts(lambda model, prompt, count: reply("\x1b[2J\x9bNo idea"))
    bench.plan(judged(bench, 30), judge="fake/judge")
    bench.run()
    person = Person()
    review(Check(bench.folder), person.ask, person.show)
    assert "\x1b" not in person.screen and "\x9b" not in person.screen
    assert "No idea" in person.screen
