"""Rules that score an answer. A wrong one here would quietly bend every verdict."""

from __future__ import annotations

import pytest

from switchcheck.score import score


@pytest.mark.parametrize(
    ("answer", "expect", "passes"),
    [
        ("You have **30 days**.", ["30 days"], True),
        ("You have 30\u202fdays.", ["30 days"], True),
        ("It costs $1,500.", ["1500"], True),
        ("It is GPT\u2011OSS.", ["gpt-oss"], True),
        ("You have 300 days.", ["30"], False),
        ("It is 1.5.", ["1"], False),
        ("It is 21.", ["1"], False),
        ("It is 1.", ["1"], True),
        ("Paris and Rome", ["Paris", "Rome"], True),
        ("Paris", ["Paris", "Rome"], False),
        ("thirty days", [["30 days", "thirty days"]], True),
        ("<think>30 days?</think>I do not know.", ["30 days"], False),
        ("<think>Hm.</think>30 days", ["30 days"], True),
        ("<think>30 days, or", ["30 days"], False),
        ("", ["30 days"], False),
    ],
)
def test_facts(answer: str, expect: list, passes: bool):
    assert score(answer, "stop", expect) == passes


def test_a_cut_off_answer_fails_even_with_the_fact():
    assert score("30 days", "length", ["30 days"]) == 0
    assert score("30 days", None, ["30 days"]) == 1
