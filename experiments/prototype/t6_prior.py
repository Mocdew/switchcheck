"""Does a cautious starting guess make the forecast honest? It shapes only the forecast, never the verdict."""

import numpy as np
from sim import *

CAP = 20000


def run(n0, bar, prior, truth_sd, cases=400, reps=2000, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for c in range(cases):
        q = rng.uniform(0.04, 0.25)
        diff = np.clip(rng.normal(0, truth_sd), -q, q)
        pl, pw = rates(q, diff)
        k = rng.multinomial(n0, [pl, 1 - pl - pw, pw])
        v0, _ = sim(
            1, bar, pl, pw, counts=tuple(k), nmax=n0 + 1, kind="uniform", seed=c + 1, threads=1
        )
        if v0[0] != 0:
            continue
        v, w = sim(
            reps, bar, counts=tuple(k), post=k + prior, nmax=CAP, kind="uniform", seed=c + 11
        )
        more = np.sort(np.where(v == 0, 10**9, w - n0))
        p50, p80 = more[reps // 2], more[int(0.8 * reps)]
        b300 = np.mean(more <= 300)
        vt, wt = sim(200, bar, pl, pw, counts=tuple(k), nmax=CAP, kind="uniform", seed=c + 99)
        real = np.where(vt == 0, 10**9, wt - n0)
        out.append((np.mean(real <= p50), np.mean(real <= p80), b300, np.mean(real <= 300)))
    return np.array(out, float)


flat = np.array([0.5, 0.5, 0.5])
wary = np.array([2.0, 26.0, 2.0])
for tsd in (0.03, 0.05, 0.08):
    print(f"hidden true differences spread by {tsd * 100:.0f} points")
    for bar in (-0.05, -0.03, 0.02):
        for n0 in (60, 111, 200):
            r = []
            for p in (flat, wary):
                a = run(n0, bar, p, tsd, cases=250)
                r.append(
                    f"half {a[:, 0].mean():.0%}  80% {a[:, 1].mean():.0%}  '+300' said {a[:, 2].mean():.0%} was {a[:, 3].mean():.0%}"
                )
            print(
                f"  bar {bar * 100:+.0f} at {n0:3d} | flat guess: {r[0]} | cautious guess: {r[1]}"
            )
