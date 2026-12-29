"""Questions about the same document pass or fail together. What if that is ignored?"""

import numpy as np
from engine import paths, first_cross

rng = np.random.default_rng(2)
R = 3000
bar = -0.05
q = 0.126
pl, pw = (q - bar) / 2, (q + bar) / 2


def sample(groups, size, rho):
    # with prob rho a question copies its group's shared outcome, else draws its own; marginal rates unchanged
    def d(shape):
        u = rng.random(shape)
        return np.where(u < pl, -1.0, np.where(u < pl + pw, 1.0, 0.0))

    shared = d((R, groups, 1))
    own = d((R, groups, size))
    return np.where(rng.random((R, groups, size)) < rho, shared, own)


print("true difference exactly on a -5 bar, 600 questions, looked at after every question/group")
for size, rho in ((1, 0), (3, 0.7), (6, 0.7), (10, 0.7)):
    x = sample(600 // size, size, rho)

    def rate(arr):
        up, dn = first_cross(paths(arr, bar, +1, 24), 20), first_cross(paths(arr, bar, -1, 24), 20)
        big = np.iinfo(np.int64).max
        return np.mean((up < dn)), np.mean((dn < up))

    a = rate(x.reshape(R, -1))
    b = rate(x.mean(axis=2))
    print(
        f"  groups of {size:2d}: every question its own vote: switch {a[0]:.1%} don't {a[1]:.1%} | one vote per group: switch {b[0]:.1%} don't {b[1]:.1%}"
    )
