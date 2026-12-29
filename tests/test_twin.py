"""The Rust core and its NumPy twin must agree. If they ever differ, one of them is wrong."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from switchcheck import Rule, forecast, odds, read
from twin import LOST_EQUAL_WON, exact_chances, rules_out, settle


def _random_votes(rng: np.random.Generator) -> np.ndarray:
    """Up to 400 votes, with wins, losses, draws and part marks."""
    lose, win = rng.uniform(0, 0.3, 2)
    count = rng.integers(1, 400)
    signs = rng.choice([-1, 0, 1], size=count, p=[lose, 1 - lose - win, win])
    return signs * rng.integers(1, 4, size=count) / 3


def test_readings_match():
    rng = np.random.default_rng(3)
    seen = Counter()
    for _ in range(1_500):
        votes, bar = _random_votes(rng), rng.uniform(-0.2, 0.2)
        error_rate = rng.choice([0.01, 0.05, 0.10])
        reading = read(Rule(bar, error_rate), votes)

        assert (reading.verdict, reading.settled_at) == settle(votes, bar, error_rate)
        counted = votes[: reading.settled_at]
        assert reading.change == pytest.approx(counted.mean(), abs=1e-12)
        # Just outside the range is ruled out, and just inside is not.
        for side, edge in ((counted, reading.at_least), (-counted, -reading.at_most)):
            assert not rules_out(side, edge + 1e-9, error_rate)
            assert edge == -1 or rules_out(side, edge - 1e-9, error_rate)
        seen[reading.verdict] += 1
    assert len(seen) == 3 and min(seen.values()) > 100, f"a verdict is hardly tested: {seen}"


@pytest.mark.parametrize(
    ("bar", "shares"),
    [
        (-0.05, (0.063, 0.874, 0.063)),  # Equally good, disagreeing as often as v1's top and cheap
        (-0.05, (0.12, 0.84, 0.04)),  # Worse than the bar
        (0.02, (0.02, 0.88, 0.10)),  # Better than a bar that asks for more
    ],
)
def test_simulated_odds_match_the_exact_chances(bar: float, shares: tuple[float, ...]):
    sizes = [50, 150, 400]
    exact = exact_chances((0, 0, 0), shares, bar, sizes, learning=False)
    mix = list(zip(LOST_EQUAL_WON, shares, strict=True))
    runs = [odds(Rule(bar), mix, sizes, seed) for seed in range(10)]
    for after in zip(*runs, strict=True):
        found = (np.mean([o.switch for o in after]), np.mean([o.dont_switch for o in after]))
        assert found == pytest.approx(exact[after[0].votes], abs=0.004), after[0].votes


@pytest.mark.parametrize(
    ("bar", "lost_equal_won"), [(-0.05, (8, 82, 5)), (-0.05, (0, 20, 0)), (0.02, (2, 40, 6))]
)
def test_forecasts_match_the_exact_chances(bar: float, lost_equal_won: tuple[int, ...]):
    votes = np.repeat(LOST_EQUAL_WON, lost_equal_won)
    np.random.default_rng(1).shuffle(votes)
    assert settle(votes, bar) == ("not_enough_data", None)
    # The votes so far plus the cautious guess: 2 lost, 26 equal, 2 won.
    weights = np.add(lost_equal_won, (2, 26, 2))
    sizes = [50, 150, 400]
    exact = exact_chances(lost_equal_won, weights, bar, sizes, learning=True)
    runs = [dict(forecast(Rule(bar), votes, sizes, seed).chance_by) for seed in range(10)]
    for size in sizes:
        found = np.mean([run[size] for run in runs])
        assert found == pytest.approx(sum(exact[size]), abs=0.006), size
