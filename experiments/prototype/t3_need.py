import numpy as np
from sim import *

R = 20000
NMAX = 20000


def fixed_n(q, diff, bar, alpha=0.05, power=0.8):
    from scipy.stats import norm

    sd2 = q - diff**2
    return int(np.ceil((norm.ppf(1 - alpha) + norm.ppf(power)) ** 2 * sd2 / (diff - bar) ** 2))


print("A fairer ordinary interval: first look at 100 questions, then every 50, up to 2,000")
for bar, q in ((-0.05, 0.126), (-0.03, 0.126), (-0.03, 0.18), (0.02, 0.126)):
    pl, pw = rates(q, bar)
    v, _ = naive(R, bar, pl, pw, first=100, look=50)
    print(
        f"  bar {bar * 100:+.0f}, disagree {q:.1%}: wrong switch {np.mean(v == 1):.1%}, wrong don't {np.mean(v == -1):.1%}"
    )
print(
    "\nQuestions to settle: median / 80% of runs, by bet-size prior.  'one look' = classic fixed test, 80% power, looked at exactly once"
)
print(
    f"{'disagree':>8} {'true diff':>9} {'bar':>5} | {'one look':>8} | {'uniform':>13} {'log':>13} {'log+edge':>13} | right verdict"
)
cases = [
    (0.05, 0, -0.05),
    (0.126, 0, -0.05),
    (0.18, 0, -0.05),
    (0.05, 0, -0.03),
    (0.126, 0, -0.03),
    (0.18, 0, -0.03),
    (0.126, -0.036, -0.05),
    (0.126, -0.036, -0.03),
    (0.18, -0.09, -0.05),
    (0.18, -0.09, -0.03),
    (0.126, 0.036, -0.03),
    (0.18, 0.09, 0.02),
    (0.126, 0, 0.02),
    (0.108, 0.054, 0.02),
    (0.126, -0.10, -0.03),
]
for q, diff, bar in cases:
    pl, pw = rates(q, diff)
    cells = []
    for kind in ("uniform", "log", "log+edge"):
        v, w = sim(R, bar, pl, pw, nmax=NMAX, kind=kind)
        a, b = np.quantile(w, [0.5, 0.8])
        cells.append(f"{int(a):>5}/{int(b) if b <= NMAX else '>20k':>6}")
        good = np.mean(v == (1 if diff > bar else -1))
    print(
        f"{q:8.1%} {diff * 100:+8.1f}p {bar * 100:+4.0f}p | {fixed_n(q, diff, bar):8d} | {cells[0]:>13} {cells[1]:>13} {cells[2]:>13} | {good:.1%}"
    )
