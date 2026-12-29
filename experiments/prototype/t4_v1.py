import numpy as np
from sim import *
from engine import interval, settle
from pairs import labels, items, comps, LIST

ids = [l["query_id"] for l in labels]
P = {
    t: np.array([l["outcomes"][t]["passed"] for l in labels], float)
    for t in ("cheap", "mid", "top")
}
tok = {
    (c["query_id"], c["tier"]): (
        c["generation"]["prompt_tokens"],
        c["generation"]["completion_tokens"],
    )
    for c in comps
}
cost = lambda t: np.array(
    [(tok[(q, t)][0] * LIST[t][0] + tok[(q, t)][1] * LIST[t][1]) / 1e6 for q in ids]
)
PRIOR = np.array([0.5, 0.5, 0.5])
CAP = 20000


def forecast(d, bar, cap=CAP, reps=10000):
    k = (int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum()))
    n = sum(k)
    v, w = sim(reps, bar, counts=k, post=np.array(k) + PRIOR, nmax=cap, kind="uniform", seed=7)
    more = np.sort(np.where(v == 0, 10**9, w - n))
    q = lambda p: int(more[int(p * reps)])
    return (
        q(0.5),
        q(0.8),
        {b: np.mean(more <= b) for b in (100, 250, 500, 1000, 2000)},
        np.mean(v == 1),
        np.mean(v == -1),
    )


fmt = lambda x: "more than 20,000" if x >= 10**9 else f"{x:,}"
rng = np.random.default_rng(0)
for old, new in (("top", "cheap"), ("mid", "cheap"), ("mid", "top"), ("top", "mid")):
    d = P[new] - P[old]
    lo, hi = interval(d, G=48)
    cr = cost(new).sum() / cost(old).sum() - 1
    print(
        f"\n{old} -> {new}: pass {P[old].mean():.1%} -> {P[new].mean():.1%} ({d.mean() * 100:+.1f} pts, between {lo * 100:+.1f} and {hi * 100:+.1f}), list-price cost {cr:+.0%}"
    )
    for bar in (-0.10, -0.05, -0.03) if cr < 0 else (0.02, 0.05):
        # latched verdict over many random asking orders, since v1 has no locked order
        perm = np.array([rng.permutation(d) for _ in range(2000)])
        v, _ = settle(perm, bar, G=32)
        p50, p80, by, ps, pd = forecast(d, bar)
        print(
            f"  bar {bar * 100:+4.0f}: orders that settle: switch {np.mean(v == 1):.0%}, don't {np.mean(v == -1):.0%}, not yet {np.mean(v == 0):.0%} | more questions: half {fmt(p50)}, 80% {fmt(p80)} | chance settled by +100 {by[100]:.0%} +250 {by[250]:.0%} +500 {by[500]:.0%} +1000 {by[1000]:.0%} | would end switch {ps:.0%} don't {pd:.0%}"
        )
