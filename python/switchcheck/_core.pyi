"""The verdict maths, written in Rust. See crates/core."""

from collections.abc import Sequence
from typing import Literal, final

@final
class Rule:
    """What counts as good enough, chosen before any result is seen.

    `bar` is the lowest true change you accept: -0.05 means "up to 5 points worse is fine" and 0.02
    means "at least 2 points better". `error_rate` caps the chance of a wrong verdict.
    """

    def __new__(cls, bar: float, error_rate: float = 0.05) -> Rule: ...
    @property
    def bar(self) -> float: ...
    @property
    def error_rate(self) -> float: ...

@final
class Reading:
    """What the votes say. A settled verdict stays settled, so the numbers count only the votes that
    settled it."""

    @property
    def verdict(self) -> Literal["switch", "dont_switch", "not_enough_data"]: ...
    @property
    def settled_at(self) -> int | None:
        """How many votes it took, or None if it is not settled."""
    @property
    def change(self) -> float | None:
        """The average vote, or None if there are no votes."""
    @property
    def at_least(self) -> float:
        """The true change is above this, except with a chance of at most `error_rate`."""
    @property
    def at_most(self) -> float:
        """The true change is below this, except with a chance of at most `error_rate`."""

@final
class Forecast:
    """How likely more votes are to settle the check."""

    @property
    def chance_by(self) -> list[tuple[int, float]]:
        """(extra votes, chance of a verdict by then)"""
    @property
    def even_chance_at(self) -> int | None:
        """The extra votes that give an even chance, or None if 10,000 do not."""

@final
class Odds:
    """How often a check settles each way within `votes` votes. The rest are not settled yet."""

    @property
    def votes(self) -> int: ...
    @property
    def switch(self) -> float: ...
    @property
    def dont_switch(self) -> float: ...

def read(rule: Rule, votes: Sequence[float]) -> Reading:
    """Read `votes` in asking order. Reading again after adding votes at the end is always safe."""

def forecast(rule: Rule, votes: Sequence[float], more: Sequence[int], seed: int = 0) -> Forecast:
    """Simulate 10,000 ways the check could continue from `votes`."""

def odds(
    rule: Rule, mix: Sequence[tuple[float, float]], sizes: Sequence[int], seed: int = 0
) -> list[Odds]:
    """Play 20,000 checks from the start, for a true `mix` of (vote, share of questions)."""
