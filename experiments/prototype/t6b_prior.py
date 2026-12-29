"""Forecast honesty, lean version. Reports what the tool would SAY against what then HAPPENED."""

import numpy as np, time
from sim import *

CAP = 6000
G = 24


def run(n0, bar, prior, truth_sd, cases, reps=1000, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < cases:
        q = rng.uniform(0.04, 0.25)
        diff = np.clip(rng.normal(0, truth_sd), -q, q)
        pl, pw = rates(q, diff)
        k = rng.multinomial(n0, [pl, 1 - pl - pw, pw])
        s = int(rng.integers(1, 2**31))
        v0, _ = sim(
            1, bar, pl, pw, counts=tuple(k), nmax=n0 + 1, kind="uniform", seed=s, threads=1, G=G
        )
        if v0[0] != 0:
            continue
        v, w = sim(
            reps, bar, counts=tuple(k), post=k + prior, nmax=CAP, kind="uniform", seed=s + 1, G=G
        )
        more = np.sort(np.where(v == 0, 10**9, w - n0))
        p50 = more[reps // 2]
        vt, wt = sim(200, bar, pl, pw, counts=tuple(k), nmax=CAP, kind="uniform", seed=s + 2, G=G)
        real = np.where(vt == 0, 10**9, wt - n0)
        out.append(
            (
                np.mean(real <= p50) if p50 < 10**9 else np.nan,
                np.mean(more <= 250),
                np.mean(real <= 250),
                np.mean(more <= 1000),
                np.mean(real <= 1000),
                p50 >= 10**9,
            )
        )
    return np.array(out, float)


priors = {"flat": np.array([0.5, 0.5, 0.5]), "cautious": np.array([2.0, 26.0, 2.0])}
t = time.time()
for name, p in priors.items():
    tot = []
    for tsd in (0.03, 0.05, 0.08):
        for bar in (-0.05, 0.02):
            for n0 in (60, 120, 200):
                a = run(n0, bar, p, tsd, 60)
                tot.append(a)
                print(
                    f"{name:8} spread {tsd * 100:.0f} bar {bar * 100:+.0f} at {n0:3d}: half-number hit {np.nanmean(a[:, 0]):4.0%} | within +250 said {a[:, 1].mean():4.0%} was {a[:, 2].mean():4.0%} | within +1000 said {a[:, 3].mean():4.0%} was {a[:, 4].mean():4.0%} | no half-number {a[:, 5].mean():.0%}",
                    flush=True,
                )
    A = np.vstack(tot)
    print(
        f"  == {name}: half-number hit {np.nanmean(A[:, 0]):.0%} | +250 said {A[:, 1].mean():.0%} was {A[:, 2].mean():.0%} | +1000 said {A[:, 3].mean():.0%} was {A[:, 4].mean():.0%}   [{time.time() - t:.0f}s]",
        flush=True,
    )
