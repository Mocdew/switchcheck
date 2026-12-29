"""The worked example under the full design: one vote per group, cautious forecast, any vote value."""

import numpy as np
from collections import defaultdict
from pairs import labels, items
from engine import interval, settle
from sim import bets


def votes(old, new):
    g = defaultdict(list)
    for l in labels:
        g[items[l["query_id"]]["group_id"]].append(
            float(l["outcomes"][new]["passed"]) - float(l["outcomes"][old]["passed"])
        )
    return np.array([np.mean(v) for v in g.values()])


def forecast(d, bar, cap=12000, R=6000, step=5, seed=7, G=48):
    vals, cnt = np.unique(np.r_[d, -1, 0, 1], return_counts=True)
    cnt = cnt.astype(float)
    cnt[np.isin(vals, (-1, 0, 1))] -= 1
    prior = np.zeros(len(vals))
    prior[vals == -1] = 2
    prior[vals == 0] = 26
    prior[vals == 1] = 2
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.maximum(cnt + prior, 1e-9), R)
    lu, wu = bets(bar, 1, "uniform", G)
    ld, wd = bets(bar, -1, "uniform", G)
    LU = np.log(1 + lu * (vals[:, None] - bar))
    LD = np.log(1 - ld * (vals[:, None] - bar))
    C = np.tile(cnt, (R, 1))
    alive = np.arange(R)
    when = np.full(R, 10**9)
    n = 0
    while n < cap and len(alive):
        s = step if n < 2000 else 50
        n += s
        C[alive] += rng.multinomial(s, p[alive])
        c = C[alive]
        hit = (np.exp(np.minimum(c @ LU, 700)) @ wu >= 20) | (
            np.exp(np.minimum(c @ LD, 700)) @ wd >= 20
        )
        when[alive[hit]] = n
        alive = alive[~hit]
    return when


for old, new, bar in (
    ("top", "cheap", -0.05),
    ("top", "cheap", -0.10),
    ("mid", "cheap", -0.05),
    ("mid", "top", -0.05),
    ("top", "mid", 0.02),
):
    d = votes(old, new)
    lo, hi = interval(d)
    w = forecast(d, bar)
    v, _ = settle(d[None], bar)
    r = 111 / 95
    print(
        f"{old}->{new} bar {bar * 100:+.0f}: {len(d)} votes, change {d.mean() * 100:+.1f} [{lo * 100:+.1f},{hi * 100:+.1f}] verdict {int(v[0])} | even chance +{int(np.median(w)):,} votes = +{int(np.median(w) * r):,} questions | by extra votes "
        + " ".join(f"+{b}:{np.mean(w <= b):.0%}" for b in (100, 250, 500, 1000, 2000))
    )
P = lambda t: np.mean(
    [
        np.mean(x)
        for x in (lambda g: [g[k] for k in g])(
            (
                lambda: (
                    lambda g: (
                        [
                            g[items[l["query_id"]]["group_id"]].append(
                                float(l["outcomes"][t]["passed"])
                            )
                            for l in labels
                        ]
                        and g
                    )
                )(defaultdict(list))
            )()
        )
    ]
)
print("group-weighted pass rates:", {t: round(P(t) * 100, 1) for t in ("cheap", "mid", "top")})
