import numpy as np
from engine import *

print("Questions needed when the two models NEVER disagree (both sides 5%)")
for bar in (-0.10, -0.05, -0.03, -0.02, -0.01):
    v, n = settle(np.zeros((1, 3000)), bar)
    exact = int(np.ceil(np.log(0.05) / np.log(1 + bar)))
    print(
        f"  bar {bar * 100:+.0f} pts: mixture settles at {n[0]}  (best possible for any valid test: {exact})"
    )
print("\nWhat a plain bootstrap / t interval says for the same data (5 questions, all the same):")
d = np.zeros(5)
print(
    "  mean",
    d.mean(),
    "sd",
    d.std(ddof=1),
    "-> interval [0, 0], entirely above any negative bar -> 'switch' after 5 questions",
)
