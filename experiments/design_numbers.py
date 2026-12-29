"""The simulated numbers in DESIGN.md, measured with the real engine."""

import math

import numpy as np

from switchcheck import Rule, odds, read

DISAGREE = 0.126  # How often v1's top and cheap models did


def mix(change):
    """How common lost, equal and won votes are, for a true `change`."""
    return [(-1, (DISAGREE - change) / 2), (0, 1 - DISAGREE), (1, (DISAGREE + change) / 2)]


def settled(bar, votes, sizes, seeds):
    """The share of checks that reach a verdict by each size."""
    runs = [odds(Rule(bar), votes, sizes, seed) for seed in range(seeds)]
    return np.mean([[after.switch + after.dont_switch for after in run] for run in runs], axis=0)


sizes = [100, 200, 300, 500, 1_000]
print(f"Chance of a verdict if the models are equally good, by {sizes} questions")
for bar in (-0.10, -0.05, -0.03, -0.02):
    chances = settled(bar, mix(0), sizes, seeds=40)
    print(f"  bar {bar:+.0%}:", "  ".join(f"{chance:.1%}" for chance in chances))

sizes = range(200, 900)
chances = settled(-0.05, mix(0), sizes, seeds=10)
half, most = (sizes[np.argmax(chances >= share)] for share in (0.5, 0.8))
# A one-sided 5% test that finds a real difference 80% of the time
once = math.ceil((1.6449 + 0.8416) ** 2 * DISAGREE / 0.05**2)
print(f"At a 5-point bar, half settle by {half} and 4 in 5 by {most}. Looking once needs {once}.")

# 200 topics with 3 questions each. With a chance of 70%, a question copies its topic's result.
rng = np.random.default_rng(2)
(_, lose), (_, draw), _ = mix(-0.05)


def draw_votes(shape):
    return np.searchsorted([lose, lose + draw], rng.random(shape), side="right") - 1.0


checks, topics, questions = 10_000, 200, 3
copies = rng.random((checks, topics, questions)) < 0.7
votes = np.where(copies, draw_votes((checks, topics, 1)), draw_votes((checks, topics, questions)))
print("Wrong verdicts at a 5-point bar when questions share topics")
for name, rows in (
    ("one vote per question", votes.reshape(checks, -1)),
    ("one vote per topic", votes.mean(axis=2)),
):
    verdicts = [read(Rule(-0.05), row).verdict for row in rows]
    switch, stay = (np.mean([v == side for v in verdicts]) for side in ("switch", "dont_switch"))
    print(f'  {name}: "switch" {switch:.1%}, "don\'t switch" {stay:.1%}')
