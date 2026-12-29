"""Is the forecast honest?  Simulate many checks with hidden true rates, forecast at n=60/111/200, then keep asking and see."""

import numpy as np
from sim import *

rng = np.random.default_rng(3)
PRIOR = np.array([0.5, 0.5, 0.5])
CAP = 20000


def one(n0, bar, cases, reps=2000):
    out = []
    for c in range(cases):
        q = rng.uniform(0.04, 0.25)
        diff = np.clip(rng.normal(0, 0.05), -q, q)
        pl, pw = rates(q, diff)
        k = rng.multinomial(n0, [pl, 1 - pl - pw, pw])
        # skip checks already settled at n0 (final wealth only, enough for this purpose)
        v0, w0 = sim(
            1, bar, pl, pw, counts=tuple(k), nmax=n0 + 1, kind="uniform", seed=c + 1, threads=1
        )
        if v0[0] != 0:
            continue
        v, w = sim(
            reps, bar, counts=tuple(k), post=k + PRIOR, nmax=CAP, kind="uniform", seed=c + 11
        )
        more = np.sort(np.where(v == 0, 10**9, w - n0))
        p50, p80 = more[reps // 2], more[int(0.8 * reps)]
        vt, wt = sim(200, bar, pl, pw, counts=tuple(k), nmax=CAP, kind="uniform", seed=c + 99)
        real = np.where(vt == 0, 10**9, wt - n0)
        out.append((np.mean(real <= p50), np.mean(real <= p80), p80 >= 10**9, p80))
    a = np.array(out, float)
    return a


print("Settled by the forecast number (should be near 50% and 80%), averaged over hidden truths")
for bar in (-0.05, -0.03, 0.02):
    for n0 in (60, 111, 200):
        a = one(n0, bar, 400)
        f = a[a[:, 2] == 0]
        print(
            f"  bar {bar * 100:+.0f}, forecast made at {n0:3d} questions: by the 'half' number {a[:, 0].mean():.0%}, by the '80%' number {a[:, 1].mean():.0%}   (n={len(a)}; 80% number beyond 20,000 in {a[:, 2].mean():.0%}; median 80% number {np.median(a[:, 3]):,.0f})"
        )
