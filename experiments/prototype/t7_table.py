import numpy as np
from sim import *

R = 20000
Ns = (100, 200, 300, 500, 1000, 2000)
print(
    "Chance of a verdict by N questions, if the two models are truly equal (disagree on 12.6%, as v1's top/cheap did)"
)
print("bar     " + "".join(f"{n:>7}" for n in Ns))
for bar in (-0.10, -0.05, -0.03, -0.02, 0.02):
    pl, pw = rates(0.126, 0)
    v, w = sim(R, bar, pl, pw, nmax=2000, kind="uniform")
    wrong = np.mean(v == (-1 if bar < 0 else 1))
    print(
        f"{bar * 100:+4.0f} pts " + "".join(f"{np.mean((v != 0) & (w <= n)):>7.0%}" for n in Ns),
        f"  wrong verdicts {wrong:.1%}",
    )
print("same, if the new model is truly 10 points worse (disagree on 18%)")
for bar in (-0.05, -0.03):
    pl, pw = rates(0.18, -0.10)
    v, w = sim(R, bar, pl, pw, nmax=2000, kind="uniform")
    print(
        f"{bar * 100:+4.0f} pts " + "".join(f"{np.mean((v != 0) & (w <= n)):>7.0%}" for n in Ns),
        f"  wrong verdicts {np.mean(v == 1):.1%}",
    )
print(
    "\nWorst case for the uniform bet prior: true difference exactly on the bar, looked at after every one of 5,000 questions"
)
for bar, q in (
    (-0.05, 0.06),
    (-0.05, 0.126),
    (-0.03, 0.126),
    (-0.03, 0.18),
    (0.02, 0.126),
    (-0.10, 0.18),
):
    pl, pw = rates(q, bar)
    v, _ = sim(R * 2, bar, pl, pw, nmax=5000, kind="uniform", seed=5)
    print(
        f"  bar {bar * 100:+.0f} disagree {q:.1%}: wrong switch {np.mean(v == 1):.2%}, wrong don't {np.mean(v == -1):.2%}"
    )
