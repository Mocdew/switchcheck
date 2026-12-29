"""Score an answer with rules alone: the expected facts must appear in it."""

from __future__ import annotations

import re
import unicodedata

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_QUOTES = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'}
# Some models write their reasoning into the answer. A fact there was not told to the user.
_THINKING = re.compile(r"^\s*<think>.*?(?:</think>|\Z)", re.DOTALL)


def normalize(text: str) -> str:
    """Lowercase, and fold the variants that models use around numbers and names."""
    folded = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES).lower()
    folded = re.sub(r"[*`]", "", folded)
    folded = re.sub(r"(?<=\d),(?=\d{3}\b)", "", folded)
    return re.sub(r"\s+", " ", folded).strip()


def contains(answer: str, fact: str) -> bool:
    """Whole words only, so '60' does not match '600' and '1' does not match '1.5'."""
    pattern = rf"(?<![\w.]){re.escape(normalize(fact))}(?!\w|\.\d)"
    return re.search(pattern, normalize(answer)) is not None


def score(answer: str, finish: str | None, expect: list[str | list[str]]) -> float:
    """1 if every fact appears, else 0. A list inside `expect` holds different ways to say one fact.

    An empty, refused or cut-off answer fails, as it would for a user.
    """
    if finish in ("length", "content_filter"):
        return 0.0
    told = _THINKING.sub("", answer)
    ways = ([fact] if isinstance(fact, str) else fact for fact in expect)
    return float(all(any(contains(told, way) for way in fact) for fact in ways))
