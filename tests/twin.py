"""The verdict maths a second time, in NumPy, to check the Rust core against.

They share no code and work differently. For a reading, the core multiplies the money vote by vote
and this adds up logs. For a forecast, the core simulates and this works out the exact chance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BET_SIZES = (np.arange(48) + 0.5) / 48
LOST_EQUAL_WON = np.array([-1.0, 0.0, 1.0])


def _log_growth(votes: np.ndarray, bar: float) -> np.ndarray:
    """What each vote adds to the log of each gambler's money, when betting on "above the bar"."""
    return np.log1p(np.outer((votes - bar) / (1 + bar), BET_SIZES))


def _evidence(votes: np.ndarray, bar: float) -> np.ndarray:
    """After each vote, how many times their stake the gamblers hold together."""
    return np.exp(np.cumsum(_log_growth(votes, bar), axis=0)).mean(axis=1)


def rules_out(votes: np.ndarray, bar: float, error_rate: float = 0.05) -> bool:
    """Whether all the votes together rule out a true change of `bar` or less."""
    return bool(_evidence(votes, bar)[-1] >= 1 / error_rate)


def settle(votes: np.ndarray, bar: float, error_rate: float = 0.05) -> tuple[str, int | None]:
    """The first verdict the votes reach, and how many votes it took."""
    for_switch = _evidence(votes, bar) >= 1 / error_rate
    for_stay = _evidence(-votes, -bar) >= 1 / error_rate
    settled = np.flatnonzero(for_switch | for_stay)
    if not len(settled):
        return "not_enough_data", None
    first = settled[0]
    return ("switch" if for_switch[first] else "dont_switch"), int(first) + 1


def exact_chances(
    start: Sequence[int],
    weights: Sequence[float],
    bar: float,
    sizes: Sequence[int],
    *,
    learning: bool,
    error_rate: float = 0.05,
) -> dict[int, tuple[float, float]]:
    """The exact chance of ("switch", "don't switch") within each number of extra votes.

    `start` counts the votes so far and `weights` says how likely each kind is next, both as (lost,
    equal, won). With `learning`, every vote drawn adds 1 to its weight. That gives the same chances
    as drawing the true shares once from a Dirichlet distribution, which is what the core does.

    The evidence depends on how many votes there are of each kind and not on their order. So it is
    enough to follow the chance of each (lost, won) count among checks that have not settled.
    """
    for_switch = _log_growth(LOST_EQUAL_WON, bar)
    for_stay = _log_growth(-LOST_EQUAL_WON, -bar)
    lose, draw, win = weights
    unsettled = np.zeros((max(sizes) + 1, max(sizes) + 1))
    unsettled[0, 0] = 1.0
    settled = [0.0, 0.0]
    chances = {}
    for extra in range(1, max(sizes) + 1):
        lost, won = np.nonzero(unsettled)
        equal = extra - 1 - lost - won
        added = 1 if learning else 0
        chance = unsettled[lost, won] / (sum(weights) + added * (extra - 1))
        unsettled = np.zeros_like(unsettled)
        unsettled[lost + 1, won] += chance * (lose + added * lost)
        unsettled[lost, won] += chance * (draw + added * equal)
        unsettled[lost, won + 1] += chance * (win + added * won)
        unsettled[unsettled < 1e-18] = 0.0  # Too rare to matter, and slow to follow

        lost, won = np.nonzero(unsettled)
        counts = np.column_stack([lost, extra - lost - won, won]) + np.array(start)
        for side, log_growth in enumerate((for_switch, for_stay)):
            over = np.exp(counts @ log_growth).mean(axis=1) >= 1 / error_rate
            settled[side] += unsettled[lost[over], won[over]].sum()
            unsettled[lost[over], won[over]] = 0.0
        if extra in sizes:
            chances[extra] = (settled[0], settled[1])
    return chances
