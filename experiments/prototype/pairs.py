"""Paired v1 outcomes for every (old model, new model) direction. Reads the published run only."""

import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path("/Users/mac/Documents/Rag aware routing /data/benchmark")
labels = [
    json.loads(l) for l in (ROOT / "runs/live/labels.jsonl").read_text().split("\n") if l.strip()
]
items = {
    r["query_id"]: r
    for r in (json.loads(l) for l in (ROOT / "queries.jsonl").read_text().split("\n") if l.strip())
}
comps = [
    json.loads(l)
    for l in (ROOT / "runs/live/completions.jsonl").read_text().split("\n")
    if l.strip()
]
# list prices, USD per 1M tokens in/out (from the saved project note, read 2026-12-29)
LIST = {"cheap": (0.17, 0.36), "mid": (0.80, 4.00), "top": (0.33, 0.71)}
REF = {"cheap": (0.08, 0.30), "mid": (0.30, 1.00), "top": (1.00, 4.00)}

if __name__ == "__main__":
    print("labels", len(labels), "completions", len(comps))
    groups = [items[l["query_id"]]["group_id"] for l in labels]
    sizes = Counter(Counter(groups).values())
    print(
        "questions",
        len(groups),
        "groups",
        len(set(groups)),
        "group sizes",
        dict(sorted(sizes.items())),
    )
    all_groups = [i["group_id"] for i in items.values()]
    print(
        "full set:",
        len(all_groups),
        "questions",
        len(set(all_groups)),
        "groups",
        dict(sorted(Counter(Counter(all_groups).values()).items())),
    )
    P = {
        t: np.array([l["outcomes"][t]["passed"] for l in labels], float)
        for t in ("cheap", "mid", "top")
    }
    Q = {
        t: np.array([l["outcomes"][t]["quality"] for l in labels], float)
        for t in ("cheap", "mid", "top")
    }
    for t in P:
        print(t, "pass", P[t].mean().round(4), "quality", Q[t].mean().round(4))
    tok = {}
    for c in comps:
        g = c["generation"]
        tok[(c["query_id"], c["tier"])] = (g["prompt_tokens"], g["completion_tokens"])
    ids = [l["query_id"] for l in labels]

    def cost(t, table):
        p = table[t]
        return np.array([(tok[(q, t)][0] * p[0] + tok[(q, t)][1] * p[1]) / 1e6 for q in ids])

    for name, table in (("reference", REF), ("list", LIST)):
        print(name, {t: float(cost(t, table).mean().round(7)) for t in P})
    for old, new in (
        ("mid", "cheap"),
        ("top", "cheap"),
        ("top", "mid"),
        ("cheap", "mid"),
        ("cheap", "top"),
        ("mid", "top"),
    ):
        d = P[new] - P[old]
        lost, won = int((d < 0).sum()), int((d > 0).sum())
        cr = cost(new, LIST).sum() / cost(old, LIST).sum() - 1
        print(
            f"{old:>5} -> {new:<5} new wins {won:2d}  new loses {lost:2d}  same {int((d == 0).sum()):3d}  diff {d.mean() * 100:+.1f} pts  disagree {np.mean(d != 0):.1%}  list-price cost {cr:+.0%}"
        )
