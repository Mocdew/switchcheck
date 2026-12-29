"""What the forecast says, against what then happens, in 1,080 simulated checks.

Takes about 5 minutes. Pass a smaller number of checks per case for a quick look (the default is 60).
"""

import sys
import time

import numpy as np

from switchcheck import Rule, forecast, read

K = np.array([-1.0, 0.0, 1.0])
rng = np.random.default_rng(3)
t = time.time()
rows = []
PER_CASE = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for spread in (0.03, 0.05, 0.08):
    for bar in (-0.05, 0.02):
        rule = Rule(bar)
        for n0 in (60, 120, 200):
            done = 0
            while done < PER_CASE:
                q = rng.uniform(0.04, 0.25)
                diff = np.clip(rng.normal(0, spread), -q, q)
                p = [(q - diff) / 2, 1 - q, (q + diff) / 2]
                start = rng.choice(K, size=n0, p=p)
                if read(rule, start).verdict != "not_enough_data":
                    continue
                f = forecast(rule, start, [250, 1000], seed=done)
                even = f.even_chance_at
                waits = [
                    read(rule, np.append(start, rng.choice(K, size=1000, p=p))).settled_at
                    for _ in range(60)
                ]
                waits = np.array([np.inf if w is None else w - n0 for w in waits])
                rows.append(
                    [
                        f.chance_by[0][1],
                        np.mean(waits <= 250),
                        f.chance_by[1][1],
                        np.mean(waits <= 1000),
                        np.mean(waits <= even) if even and even <= 1000 else np.nan,
                    ]
                )
                done += 1
A = np.array(rows)
m = np.nanmean(A, axis=0)
se = np.nanstd(A[:, 0] - A[:, 1]) / np.sqrt(len(A)), np.nanstd(A[:, 2] - A[:, 3]) / np.sqrt(len(A))
print(
    f"{len(A)} checks | +250 said {m[0]:.1%} was {m[1]:.1%} (+-{se[0]:.1%}) | +1000 said {m[2]:.1%} was {m[3]:.1%} (+-{se[1]:.1%}) | even-chance number hit {m[4]:.0%} (where it is 1,000 or less) | {time.time() - t:.0f}s"
)
