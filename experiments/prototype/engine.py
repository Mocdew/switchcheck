"""Prototype of the verdict maths: two one-sided betting tests against one bar.

d_i = new score - old score for question i, in [-1, 1].  bar = smallest acceptable mean of d.
Wealth for "switch"  : average over bet sizes l of prod(1 + l*(d_i - bar))
Wealth for "don't"   : average over bet sizes l of prod(1 - l*(d_i - bar))
A side settles the first time its wealth reaches 1/error_rate. By Ville's inequality the chance of
ever settling wrongly is at most error_rate, no matter how often anyone looks.
"""

import numpy as np


def grid(bar, side, G=48):
    lmax = 1 / (1 + bar) if side > 0 else 1 / (1 - bar)
    x, w = np.polynomial.legendre.leggauss(G)  # uniform prior over bet sizes on (0, lmax)
    return (x + 1) / 2 * lmax, w / 2


def paths(d, bar, side, G=48):
    """Wealth after every question. d: (..., n). Returns (..., n)."""
    lam, w = grid(bar, side, G)
    x = side * (np.asarray(d, float) - bar)
    out = np.zeros(x.shape)
    for l, wi in zip(lam, w):
        out += wi * np.exp(np.cumsum(np.log1p(l * x), axis=-1))
    return out


def first_cross(W, thr):
    hit = W >= thr
    any_ = hit.any(axis=-1)
    idx = np.where(any_, hit.argmax(axis=-1) + 1, np.iinfo(np.int64).max)
    return idx


def settle(d, bar, alpha=0.05, G=48):
    """(+1 switch / -1 don't / 0 not settled, question number at which it settled)"""
    up, dn = (
        first_cross(paths(d, bar, +1, G), 1 / alpha),
        first_cross(paths(d, bar, -1, G), 1 / alpha),
    )
    v = np.where(up < dn, 1, np.where(dn < up, -1, 0))
    return v, np.minimum(up, dn)


def interval(d, alpha=0.05, G=48):
    """Range of bars that neither side can reject using all the data (final wealth, not running max)."""
    d = np.asarray(d, float)

    def rejects(bar, side):
        return paths(d, bar, side, G)[..., -1] >= 1 / alpha

    lo, hi = -0.999, d.mean()
    if not rejects(lo, +1):
        low = -1.0
    else:
        for _ in range(50):
            m = (lo + hi) / 2
            if rejects(m, +1):
                lo = m
            else:
                hi = m
        low = lo
    lo, hi = d.mean(), 0.999
    if not rejects(hi, -1):
        high = 1.0
    else:
        for _ in range(50):
            m = (lo + hi) / 2
            if rejects(m, -1):
                hi = m
            else:
                lo = m
        high = hi
    return low, high


def draw(rng, reps, n, lose, win):
    u = rng.random((reps, n))
    return np.where(u < lose, -1, np.where(u < lose + win, 1, 0)).astype(np.int8)
