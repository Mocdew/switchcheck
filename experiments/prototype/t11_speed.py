import numpy as np, time
from sim import *
from engine import paths

k = np.array([9, 97, 5])
PRIOR = np.array([2.0, 26.0, 2.0])
bar = -0.05
R = 10000
CAP = 5000
G = 48
thr = 20.0


def best(f, n=3):
    t = []
    for _ in range(n):
        a = time.perf_counter()
        r = f()
        t.append(time.perf_counter() - a)
    return min(t), r


f = lambda th: (
    lambda: sim(
        R, bar, counts=tuple(k), post=k + PRIOR, nmax=CAP, kind="uniform", seed=7, G=G, threads=th
    )
)
t1, (v, w) = best(f(1))
t8, _ = best(f(8))
print(f"\nForecast: {R:,} futures, up to {CAP:,} questions, {G} bet sizes per side")
print(
    f"  compiled, 1 thread  {t1 * 1000:7.0f} ms   half-number +{int(np.median(np.where(v == 0, 10**9, w - 111)))}"
)
print(f"  compiled, 8 threads {t8 * 1000:7.0f} ms", flush=True)
lu, wu = bets(bar, 1, "uniform", G)
ld, wd = bets(bar, -1, "uniform", G)
o = np.array([-1.0, 0, 1])[:, None]
LU = np.log(1 + lu * (o - bar))
LD = np.log(1 - ld * (o - bar))


def numpy_every():
    rng = np.random.default_rng(7)
    p = rng.dirichlet(k + PRIOR, R)
    U = np.exp(k @ LU)[None].repeat(R, 0)
    D = np.exp(k @ LD)[None].repeat(R, 0)
    FU, FD = np.exp(LU), np.exp(LD)
    alive = np.arange(R)
    when = np.full(R, 10**9)
    for n in range(112, CAP + 1):
        u = rng.random(len(alive))
        oc = np.where(u < p[alive, 0], 0, np.where(u < p[alive, 0] + p[alive, 2], 2, 1))
        U *= FU[oc]
        D *= FD[oc]
        hit = (U @ wu >= thr) | (D @ wd >= thr)
        if hit.any():
            when[alive[hit]] = n
            keep = ~hit
            alive = alive[keep]
            U = U[keep]
            D = D[keep]
    return when


def numpy_batches(step=25):
    rng = np.random.default_rng(7)
    p = rng.dirichlet(k + PRIOR, R)
    C = np.tile(k, (R, 1))
    alive = np.arange(R)
    when = np.full(R, 10**9)
    for n in range(111 + step, CAP + 1, step):
        C[alive] += rng.multinomial(step, p[alive])
        c = C[alive]
        hit = (np.exp(c @ LU) @ wu >= thr) | (np.exp(c @ LD) @ wd >= thr)
        when[alive[hit]] = n
        alive = alive[~hit]
    return when


ta, a = best(numpy_every, 1)
tb, b = best(numpy_batches, 2)
print(f"  NumPy, same work    {ta * 1000:7.0f} ms   half-number +{int(np.median(a)) - 111}")
print(
    f"  NumPy, checks only every 25 questions {tb * 1000:7.0f} ms   half-number +{int(np.median(b)) - 111}"
)
print(
    f"  NumPy same work / compiled 1 thread = {ta / t1:.0f}x, / 8 threads = {ta / t8:.0f}x; batched NumPy / 1 thread = {tb / t1:.1f}x, / 8 threads = {tb / t8:.0f}x",
    flush=True,
)
t, _ = best(
    lambda: sim(20000, -0.05, *rates(0.126, -0.05), nmax=5000, kind="uniform", threads=8), 2
)
print(f"  one calibration test (20,000 checks x 5,000 questions), 8 threads: {t:.1f} s")
d = np.zeros(111)
a0 = time.perf_counter()
[(paths(d, -0.05, 1), paths(d, -0.05, -1)) for _ in range(20)]
print(
    f"  one verdict on 111 questions in plain NumPy: {(time.perf_counter() - a0) / 20 * 1000:.1f} ms"
)
