import ctypes, numpy as np, pathlib

L = ctypes.CDLL(str(pathlib.Path(__file__).with_name("core.dylib")))
D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C")
I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C")
c = ctypes
L.sim.argtypes = [
    c.c_int,
    c.c_uint64,
    D,
    D,
    D,
    D,
    c.c_int,
    D,
    D,
    c.c_int,
    c.c_int,
    c.c_double,
    c.c_double,
    c.c_double,
    c.c_int,
    c.c_void_p,
    c.c_int,
    I,
    I,
    c.c_void_p,
]
L.naive.argtypes = [
    c.c_int,
    c.c_uint64,
    c.c_int,
    c.c_int,
    c.c_int,
    c.c_double,
    c.c_double,
    c.c_double,
    c.c_double,
    I,
    I,
]


def bets(bar, side, kind="uniform", G=48):
    lmax = 1 / (1 + bar) if side > 0 else 1 / (1 - bar)
    x, w = np.polynomial.legendre.leggauss(G)
    x = (x + 1) / 2
    w = w / 2
    if kind == "uniform":
        return x * lmax, w
    if kind == "log":  # equal weight per factor of two, from 1/64 of the largest bet up
        return lmax * np.exp(np.log(64) * (x - 1)), w
    if kind == "log+edge":  # same, with 10% held at the largest bet for "they never disagree"
        lam, ww = lmax * np.exp(np.log(64) * (x - 1)), 0.9 * w
        return np.append(lam, lmax * 0.999), np.append(ww, 0.1)
    raise ValueError(kind)


def sim(
    reps,
    bar,
    pl=0.0,
    pw=0.0,
    counts=(0, 0, 0),
    post=None,
    nmax=5000,
    alpha=0.05,
    look=1,
    kind="log+edge",
    G=48,
    seed=1,
    threads=8,
    truth=False,
):
    lu, wu = bets(bar, +1, kind, G)
    ld, wd = bets(bar, -1, kind, G)
    g = len(lu)
    o = np.array([-1.0, 0.0, 1.0])[:, None]
    fu = 1 + lu * (o - bar)
    fd = 1 - ld * (o - bar)
    k = np.array(counts, float)[:, None]
    su = np.exp((k * np.log(fu)).sum(0))
    sd = np.exp((k * np.log(fd)).sum(0))
    v = np.zeros(reps, np.int32)
    w = np.zeros(reps, np.int32)
    tp = np.zeros((reps, 2))
    P = None if post is None else np.ascontiguousarray(post, float)
    L.sim(
        reps,
        seed,
        np.ascontiguousarray(fu),
        np.ascontiguousarray(fd),
        wu.copy(),
        wd.copy(),
        g,
        su,
        sd,
        int(sum(counts)),
        nmax,
        pl,
        pw,
        1 / alpha,
        look,
        None if P is None else P.ctypes.data,
        threads,
        v,
        w,
        tp.ctypes.data if truth else None,
    )
    return (v, w, tp) if truth else (v, w)


def naive(reps, bar, pl, pw, first=25, look=25, nmax=2000, z=1.96, seed=1):
    v = np.zeros(reps, np.int32)
    w = np.zeros(reps, np.int32)
    L.naive(reps, seed, first, look, nmax, pl, pw, bar, z, v, w)
    return v, w


def rates(q, diff):  # disagreement rate q and mean difference -> (P new loses, P new wins)
    return (q - diff) / 2, (q + diff) / 2
