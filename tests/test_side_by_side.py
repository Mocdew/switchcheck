"""Questions without a reference: the judge compares the two answers, in both orders."""

from __future__ import annotations

import json
import random
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import pytest

from fake_host import reply
from switchcheck import judge
from switchcheck.review import review
from switchcheck.store import Check
from test_judge import COMMAND, calls, hosts, scores


def bare(bench, count: int, *, start: int = 0, name: str = "b.jsonl") -> Path:
    path = bench.root / name
    rows = [{"prompt": f"Question {n}"} for n in range(start, start + count)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def quality(model: str, prompt: str) -> int:
    """From 1 to 3, always the same. The small model is a little worse."""
    luck = random.Random(f"{model} {prompt}").random()
    return 1 + (luck > (0.3 if model == "big" else 0.4)) + (luck > 0.8)


def writer(model: str, prompt: str, count: int) -> dict:
    style = "Well" if model == "big" else "So"
    return reply(f"{style}, on number {prompt.split()[-1]}: grade {quality(model, prompt)}.")


def worth(material: dict, place: str) -> int:
    number = material["question"].split()[-1]
    found = re.search(rf"number {number}: grade (\d)", material[place])
    return int(found[1]) if found else 0


def choice(better: str) -> dict:
    return reply(json.dumps({"reason": "Because.", "better": better}))


def fair(material: dict) -> dict:
    gap = worth(material, "first") - worth(material, "second")
    return choice("first" if gap > 0 else "second" if gap < 0 else "same")


def plan(bench, count: int = 300, *options, **more):
    return bench.plan(bare(bench, count), *options, judge="fake/judge", **more)


# -- the judge's reply ---------------------------------------------------------------------------


def test_choices_are_read_and_never_guessed():
    assert judge.parse_choice('{"reason": "ok", "better": "second"}') == ("second", "ok")
    for text in ("", "The first.", '{"better": "both"}', '{"better": true}', '{"pass": true}'):
        with pytest.raises(ValueError, match="no clear"):
            judge.parse_choice(text)


# -- plan ----------------------------------------------------------------------------------------


def test_a_plan_shows_its_own_odds_and_asks_nothing(bench):
    prices = ("--old-price", 1, 1, "--new-price", 1, 1, "--judge-price", 1, 1)
    code, text = plan(bench, 100, *prices, bar="-0.1")
    assert code == 0
    assert "preferred up to 10 points less often is fine" in text
    assert "twice, in both orders. First it is tested on 20 pairs" in text
    assert "at most 440" in text  # 200 answers, 200 looks and 40 tests
    assert "one is preferred on half of the questions" in text
    # 200 answers of 500 tokens, and 240 looks that read two of them and write as much again
    dollars = float(re.search(r"about \$([\d.]+)", text)[1])
    assert 0.1 + 0.36 < dollars < 0.1 + 0.36 + 0.1
    assert not bench.host.calls


def test_the_two_kinds_of_question_do_not_mix(bench):
    code, text = bench.plan(bare(bench, 5))
    assert code == 2 and "choose a judge with --judge" in text
    mixed = bench.root / "mixed.jsonl"
    mixed.write_text(bare(bench, 3).read_text() + bench.questions(3, start=3).read_text())
    code, text = bench.plan(mixed, judge="fake/judge")
    assert code == 2 and "line 4: has an 'expect' or a 'reference'" in text
    assert not bench.folder.exists()

    plan(bench, 30)
    code, text = bench.command("plan", bench.folder, "--add", bench.questions(3, start=50))
    assert code == 2 and "check of their own" in text
    more = bare(bench, 5, start=30, name="more.jsonl")
    assert bench.command("plan", bench.folder, "--add", more)[0] == 0


# -- run -----------------------------------------------------------------------------------------


def test_each_side_can_win(bench):
    def one_sided(model: str, prompt: str, count: int) -> dict:
        number = prompt.split()[-1]
        return reply(f"{model} on number {number}: grade {3 if model == best else 1}.")

    bench.host.behave = hosts(one_sided, fair)
    for best, expected in (("small", 0), ("big", 10)):
        folder = bench.root / best
        plan(bench, 60, folder=folder)
        code, text = bench.run(folder=folder)
        assert code == expected
        assert f"{best} preferred" in text and "Both unusable" in text


def test_a_vote_needs_the_same_winner_in_both_orders(bench):
    bench.host.behave = hosts(writer, fair)
    plan(bench, 60, bar="-0.01")
    _, text = bench.run()
    check = Check(bench.folder)
    for question in check.questions:
        gap = quality("small", question.prompt) - quality("big", question.prompt)
        vote = check.result("new", question) - check.result("old", question)
        assert vote == (gap > 0) - (gap < 0)
    assert "changed its mind on 0 of 60 pairs" in text
    assert set(bench.host.calls.values()) == {1}


@pytest.mark.parametrize("always", ["first", "second", "same"])
def test_a_judge_that_looks_only_at_the_place_is_turned_away(bench, always):
    """Its two looks cancel out, so without the test every pair would read as a tie: "switch"."""
    bench.host.behave = hosts(writer, lambda material: choice(always))
    plan(bench)
    for _ in range(2):
        code, text = bench.run()
        assert code == 20 and "in 20 of 20 pairs" in text
    assert dict(calls(bench)) == {"big": 20, "small": 20, "judge": 40}
    assert "so its word cannot count" in bench.command("verdict", bench.folder)[1]


def test_two_odd_pairs_are_forgiven_but_not_three(bench):
    for wrong, passes in ((2, True), (3, False)):
        folder = bench.root / str(wrong)
        plan(bench, 40, folder=folder)
        odd = {q.prompt for q in Check(folder).questions[:wrong]}

        def judging(material: dict, odd=odd) -> dict:
            return choice("same") if material["question"] in odd else fair(material)

        bench.host.behave = hosts(writer, judging)
        _, text = bench.run(folder=folder)
        assert ("so its word cannot count" not in text) == passes


def test_the_judge_is_blind_and_sees_both_orders(bench):
    bench.host.behave = hosts(writer, fair)
    plan(bench, 40, bar="-0.01")
    bench.run()
    seen = [json.loads(prompt) for model, prompt in bench.host.calls if model == "judge"]
    for material in seen:
        assert set(material) == {"question", "first", "second"}
        assert {**material, "first": material["second"], "second": material["first"]} in seen
    everything = json.dumps([body for _, body in bench.host.requests if body["model"] == "judge"])
    assert "fake/" not in everything and "small" not in everything


def test_answers_that_need_no_judge(bench):
    def models(model: str, prompt: str, count: int) -> dict:
        number = int(prompt.split()[-1])
        if number % 3 == 0:
            return reply(f"The same on number {number}.")
        if number % 3 == 1 and model == "small":
            return reply("", finish="length")
        return writer("big", prompt, count)

    bench.host.behave = hosts(models, lambda material: choice(first_fits(material)))
    plan(bench, 60, bar="-0.5")
    bench.run()
    check = Check(bench.folder)
    for question in check.questions:
        if not check.finished(question):
            continue
        lost = int(question.prompt.split()[-1]) % 3 == 1
        assert check.result("new", question) == (0 if lost else 0.5)
    assert calls(bench)["judge"] == 40  # Only its test


def first_fits(material: dict) -> str:
    number = material["question"].split()[-1]
    return "first" if f"number {number}" in material["first"] else "second"


def test_two_models_that_say_nothing_are_not_alike(bench):
    def models(model: str, prompt: str, count: int) -> dict:
        early = prompt in {q.prompt for q in Check(bench.folder).questions[:20]}
        return writer(model, prompt, count) if early else reply("", finish="length")

    bench.host.behave = hosts(models, fair)
    plan(bench, 300)
    code, text = bench.run()
    assert code == 20 and "neither model gave a usable answer to most questions" in text

    bench.host.behave = hosts(lambda model, prompt, count: reply("", finish="length"), fair)
    silent = bench.root / "silent"
    plan(bench, 100, folder=silent)
    code, text = bench.run(folder=silent)
    assert code == 20 and "the judge cannot be tested" in text


def test_a_limit_smaller_than_the_test(bench):
    bench.host.behave = hosts(writer, fair)
    plan(bench, 60, bar="-0.01")
    code, text = bench.run("--limit", 12)
    assert code == 20 and "asked 12 questions, the --limit" in text
    assert dict(calls(bench)) == {"big": 12, "small": 12}
    bench.run("--limit", 10)
    assert calls(bench)["big"] == 20
    bench.run()
    assert calls(bench)["big"] == 60 and set(bench.host.calls.values()) == {1}


def test_an_unreadable_choice_is_never_a_tie(bench):
    def judging(material: dict) -> dict:
        both = {material["first"].split(",")[0], material["second"].split(",")[0]}
        if material["question"] == "Question 7" and both == {"Well", "So"}:
            return reply("Hard to say.")
        return fair(material)

    bench.host.behave = hosts(writer, judging)
    plan(bench, 60, bar="-0.01")
    _, text = bench.run()
    assert "1 question got no answer or no score in 3 rounds" in text


def test_killed_runs_reach_the_same_verdict(bench):
    def slowly(behave):
        def slow(*args):
            time.sleep(0.03)
            return behave(*args)

        return slow

    bench.host.behave = hosts(slowly(writer), slowly(fair))
    calm = bench.root / "calm"
    plan(bench, 60, folder=calm, bar="-0.01")
    bench.run(folder=calm)
    expected = bench.command("verdict", calm)
    bench.host.calls.clear()

    plan(bench, 60, bar="-0.01")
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


class Person:
    """Prefers the higher grade, and remembers what was on the screen."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.screen, self.marks, self.stop_after = "", 0, stop_after

    def show(self, text: str) -> None:
        self.screen += text + "\n"

    def ask(self, _: str) -> str:
        if self.marks == self.stop_after:
            return "q"
        self.marks += 1
        first, second = re.findall(r"grade (\d)", self.screen)[-2:]
        return "1" if first > second else "2" if second > first else "e"


def shy(material: dict) -> dict:
    """Sees no difference in 3 of 10 pairs that differ, unless one answer is plainly beside it."""
    if min(worth(material, "first"), worth(material, "second")) > 0:
        texts = "".join(sorted((material["first"], material["second"])))
        if random.Random(texts).random() < 0.3:
            return choice("same")
    return fair(material)


def finished(bench, judging, count: int = 300) -> Check:
    bench.host.behave = hosts(writer, judging)
    plan(bench, count, bar="-0.01")
    bench.run("--parallel", 8)
    return Check(bench.folder)


def test_a_review_measures_a_shy_judge(bench):
    check = finished(bench, shy)
    person = Person()
    taste = review(check, person.ask, person.show)
    gaps = {q: quality("small", q.prompt) - quality("big", q.prompt) for q in check.questions}
    real = [q for q, gap in gaps.items() if gap]
    seen = sum(check.result("new", q) != 0.5 for q in real) / len(real)
    assert taste.reverses == 0
    assert taste.kept == pytest.approx(seen, abs=0.15)
    assert person.marks == taste.marked == 40
    assert "fake/" not in person.screen and "prefer" not in person.screen
    text = bench.command("verdict", bench.folder)[1]
    assert f"Counts as {taste.kept:.1f}" in text and "it agreed about" in text


def test_a_review_can_stop_go_on_and_find_a_perfect_judge(bench):
    check = finished(bench, fair, 60)
    first = Person(stop_after=5)
    assert review(check, first.ask, first.show) is None
    second = Person()
    taste = review(Check(bench.folder), second.ask, second.show)
    assert taste.kept == 1 and taste.agreed == taste.marked == 5 + second.marks
    assert "Counts as" not in bench.command("verdict", bench.folder)[1]
    assert Check(bench.folder).trust == taste


def test_a_judge_with_the_opposite_taste_decides_nothing(bench):
    def contrary(material: dict) -> dict:
        first, second = worth(material, "first"), worth(material, "second")
        return (
            fair(material)
            if 0 in (first, second)
            else fair({**material, "first": material["second"], "second": material["first"]})
        )

    check = finished(bench, contrary, 60)
    person = Person()
    assert review(check, person.ask, person.show).kept == -1
    code, text = bench.command("verdict", bench.folder)
    assert code == 20 and "Held back" in text


def test_the_review_command_names_the_disagreements(bench, monkeypatch):
    finished(bench, fair, 40)
    monkeypatch.setattr("builtins.input", lambda _: "e")
    code, text = bench.command("review", bench.folder)
    assert code == 0 and "which one\nis better" in text
    assert "you preferred neither, the judge preferred fake/" in text


def test_reuse_keeps_choices_and_marks(bench):
    check = finished(bench, fair, 60)
    person = Person()
    review(check, person.ask, person.show)
    before = bench.host.calls.total()
    again = bench.root / "again"
    plan(bench, 60, "--reuse", bench.folder, folder=again, bar="-0.02")
    bench.run(folder=again)
    assert bench.host.calls.total() == before
    copy = Person()
    review(Check(again), copy.ask, copy.show)
    assert copy.marks == 0
