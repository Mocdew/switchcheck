"""The example in DESIGN.md, replayed from the published v1 answers with no model calls.

`data/v1_results.csv` holds whether each model passed each question, in labeling order, copied from
https://github.com/Mocdew/rag-aware-routing/tree/main/data/benchmark/runs/live.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pytest

from switchcheck import Rule, forecast, read

ROWS = list(csv.DictReader((Path(__file__).parent / "data/v1_results.csv").open(encoding="utf-8")))


def _votes(old: str, new: str) -> list[float]:
    """One vote per group of related questions: the average of new minus old."""
    groups = defaultdict(list)
    for row in ROWS:
        groups[row["group"]].append(int(row[new]) - int(row[old]))
    return [sum(group) / len(group) for group in groups.values()]


def test_the_worked_example():
    votes = _votes("top", "cheap")
    assert (len(ROWS), len(votes)) == (111, 95)

    reading = read(Rule(-0.05), votes)
    assert reading.verdict == "not_enough_data"
    points = [round(100 * x, 1) for x in (reading.change, reading.at_least, reading.at_most)]
    assert points == [-3.7, -14.9, 6.9]

    ahead = forecast(Rule(-0.05), votes, [250, 500, 1_000, 2_000])
    chances = [chance for _, chance in ahead.chance_by]
    assert chances == pytest.approx([0.13, 0.30, 0.46, 0.60], abs=0.02)
    assert ahead.even_chance_at == pytest.approx(1_200, abs=100)


def test_a_wider_bar_needs_far_fewer_votes():
    ahead = forecast(Rule(-0.10), _votes("top", "cheap"), [])
    assert ahead.even_chance_at == pytest.approx(105, abs=10)


@pytest.mark.parametrize(("old", "new"), [("top", "cheap"), ("mid", "cheap"), ("mid", "top")])
def test_no_v1_switch_to_a_cheaper_model_is_settled_at_5_points(old: str, new: str):
    assert read(Rule(-0.05), _votes(old, new)).verdict == "not_enough_data"
