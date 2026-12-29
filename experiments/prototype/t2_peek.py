import numpy as np
from sim import *

R = 20000
print(
    "Wrong verdicts when the true difference sits exactly ON the bar (worst case), by the end of 2,000 questions"
)
print(
    f"{'bar':>5} {'disagree':>9} | ordinary 95% interval, rerun every 25 questions | betting test, checked after EVERY question"
)
for bar in (-0.05, -0.03, -0.02, 0.02):
    for q in (0.06, 0.126, 0.18):
        if abs(bar) >= q:
            continue
        pl, pw = rates(q, bar)
        v, _ = naive(R, bar, pl, pw)
        b, _ = sim(R, bar, pl, pw, nmax=2000)
        print(
            f"{bar * 100:+4.0f}p {q:8.1%}  |   switch {np.mean(v == 1):5.1%}   don't {np.mean(v == -1):5.1%}               |  switch {np.mean(b == 1):5.1%}   don't {np.mean(b == -1):5.1%}"
        )
