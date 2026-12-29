"""How long one forecast takes: Rust, against NumPy looking after every vote or every 25."""

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from switchcheck import Rule, forecast

BAR, ENOUGH, FUTURES, HORIZON = -0.05, 20, 10_000, 10_000
BET_SIZES = (np.arange(48) + 0.5) / 48

groups = defaultdict(list)
with (Path(__file__).parents[1] / "tests/data/v1_results.csv").open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        groups[row["group"]].append(int(row["cheap"]) - int(row["top"]))
votes = np.array([np.mean(group) for group in groups.values()])

kinds, counts = np.unique(np.append(votes, [-1, 0, 1]), return_counts=True)
counts = counts - np.isin(kinds, [-1, 0, 1])
weights = counts + np.select([kinds == -1, kinds == 0, kinds == 1], [2, 26, 2], 0)
for_switch = 1 + np.outer((kinds - BAR) / (1 + BAR), BET_SIZES)
for_stay = 1 - np.outer((kinds - BAR) / (1 - BAR), BET_SIZES)


def numpy_every_vote():
    rng = np.random.default_rng(1)
    edges = np.cumsum(rng.dirichlet(weights, FUTURES), axis=1)[:, :-1]
    switch = np.tile(np.exp(counts @ np.log(for_switch)), (FUTURES, 1))
    stay = np.tile(np.exp(counts @ np.log(for_stay)), (FUTURES, 1))
    waits, open_ = np.full(FUTURES, np.inf), np.arange(FUTURES)
    for extra in range(1, HORIZON + 1):
        drawn = (rng.random(len(open_))[:, None] >= edges).sum(axis=1)
        switch *= for_switch[drawn]
        stay *= for_stay[drawn]
        settled = (switch.mean(axis=1) >= ENOUGH) | (stay.mean(axis=1) >= ENOUGH)
        if settled.any():
            waits[open_[settled]] = extra
            open_, switch, stay, edges = (a[~settled] for a in (open_, switch, stay, edges))
    return np.median(waits)


def numpy_every_25():
    rng = np.random.default_rng(1)
    shares = rng.dirichlet(weights, FUTURES)
    totals = np.tile(counts, (FUTURES, 1))
    waits, open_ = np.full(FUTURES, np.inf), np.arange(FUTURES)
    for extra in range(25, HORIZON + 1, 25):
        totals += rng.multinomial(25, shares)
        settled = np.zeros(len(open_), dtype=bool)
        for growth in (for_switch, for_stay):
            settled |= np.exp(totals @ np.log(growth)).mean(axis=1) >= ENOUGH
        waits[open_[settled]] = extra
        open_, totals, shares = (a[~settled] for a in (open_, totals, shares))
    return np.median(waits)


for name, run in (
    ("Rust, after every vote", lambda: forecast(Rule(BAR), votes, []).even_chance_at),
    ("NumPy, after every vote", numpy_every_vote),
    ("NumPy, every 25 votes", numpy_every_25),
):
    times = []
    for _ in range(3):
        start = time.perf_counter()
        even = run()
        times.append(time.perf_counter() - start)
    print(f"{name}: {min(times):.2f} seconds, even chance at {even:,.0f} more votes")
