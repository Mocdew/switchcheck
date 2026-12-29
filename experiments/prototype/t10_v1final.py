import numpy as np
from sim import *
from engine import interval
from pairs import labels, items, comps, LIST

ids = [l["query_id"] for l in labels]
grp = [items[q]["group_id"] for q in ids]
P = {
    t: np.array([l["outcomes"][t]["passed"] for l in labels], float)
    for t in ("cheap", "mid", "top")
}
tok = {
    (c["query_id"], c["tier"]): (
        c["generation"]["prompt_tokens"],
        c["generation"]["completion_tokens"],
    )
    for c in comps
}
cost = lambda t: np.array(
    [(tok[(q, t)][0] * LIST[t][0] + tok[(q, t)][1] * LIST[t][1]) / 1e6 for q in ids]
)
PRIOR = np.array([2.0, 26.0, 2.0])
print("\nv1 pairs with the cautious forecast (one vote per question)")
for old, new, bar in (
    ("top", "cheap", -0.05),
    ("top", "cheap", -0.10),
    ("mid", "cheap", -0.05),
    ("mid", "top", -0.05),
    ("top", "mid", 0.02),
):
    d = P[new] - P[old]
    k = (int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum()))
    n = len(d)
    lo, hi = interval(d)
    v, w = sim(20000, bar, counts=k, post=np.array(k) + PRIOR, nmax=20000, kind="uniform", seed=7)
    more = np.sort(np.where(v == 0, 10**9, w - n))
    half = more[10000]
    print(
        f"  {old}->{new} bar {bar * 100:+.0f}: lose/same/win {k}, diff {d.mean() * 100:+.1f} [{lo * 100:+.1f},{hi * 100:+.1f}] cost {cost(new).sum() / cost(old).sum() - 1:+.0%} | even chance at +{half:,} | "
        + " ".join(f"+{b}:{np.mean(more <= b):.0%}" for b in (100, 250, 500, 1000, 2000))
    )
print("\n", len(set(grp)), "groups from", len(grp), "questions")
