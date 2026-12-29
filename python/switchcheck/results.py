"""Read the scores you already have from a CSV file."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean


@dataclass(frozen=True)
class Topic:
    """The scores of one question, or of several about the same thing. They share one vote."""

    old: list[float]
    new: list[float]

    @property
    def vote(self) -> float:
        return fmean(new - old for old, new in zip(self.old, self.new, strict=True))


def load(path: Path, old: str, new: str) -> list[Topic]:
    """Read one question per row, in the order they were asked. `old` and `new` name the columns.

    Rows with the same `group` are one topic, placed where its first row is. A row without a group
    is a topic of its own. Raises ValueError rather than guess at a score.
    """
    if old == new:
        raise ValueError(f"the old and new scores are the same column, '{old}'")
    topics: list[Topic] = []
    groups: dict[str, Topic] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        columns = rows.fieldnames or []
        for name in (old, new):
            if name not in columns:
                raise ValueError(f"no column '{name}'. The file has: {', '.join(columns)}")
        for row in rows:
            if None in row:
                raise ValueError(f"line {rows.line_num} has more cells than the header")
            scores = [_score(row[name], name, rows.line_num) for name in (old, new)]
            group = (row.get("group") or "").strip()
            topic = groups.get(group) if group else None
            if topic is None:
                topic = Topic([], [])
                topics.append(topic)
                if group:
                    groups[group] = topic
            topic.old.append(scores[0])
            topic.new.append(scores[1])
    if not topics:
        raise ValueError("the file has no scores")
    return topics


def _score(text: str | None, column: str, line: int) -> float:
    try:
        score = float(text or "")
    except ValueError:
        score = -1.0
    if not 0 <= score <= 1:
        raise ValueError(
            f"line {line}: '{column}' must be a score from 0 to 1 (got '{text or ''}')"
        )
    return score
