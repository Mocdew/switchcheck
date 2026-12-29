import numpy as np
from collections import Counter
from pairs import labels, items, comps

P = {
    t: np.array([l["outcomes"][t]["passed"] for l in labels], float)
    for t in ("cheap", "mid", "top")
}
L = {
    t: np.array([l["outcomes"][t]["latency_ms"] for l in labels], float)
    for t in ("cheap", "mid", "top")
}
T = {t: np.array([l["outcomes"][t]["truncated"] for l in labels]) for t in ("cheap", "mid", "top")}
kind = np.array([items[l["query_id"]]["kind"] for l in labels])
print("1) Fast answers are not a random sample (v1, real latencies)")
for old, new in (("top", "cheap"), ("mid", "cheap"), ("mid", "top")):
    done = np.maximum(L[old], L[new])
    order = np.argsort(done)
    half = len(order) // 2
    f, s = order[:half], order[half:]
    d = P[new] - P[old]
    print(
        f"  {old}->{new}: fastest half: pass {P[old][f].mean():.0%}->{P[new][f].mean():.0%} (diff {d[f].mean() * 100:+.1f}); slowest half {P[old][s].mean():.0%}->{P[new][s].mean():.0%} (diff {d[s].mean() * 100:+.1f})"
    )
    # permutation check: could a gap this size be luck?
    rng = np.random.default_rng(1)
    g = d[f].mean() - d[s].mean()
    sims = []
    for _ in range(20000):
        p = rng.permutation(len(d))
        sims.append(d[p[:half]].mean() - d[p[half:]].mean())
    print(
        f"      gap {g * 100:+.1f} pts, p={np.mean(np.abs(sims) >= abs(g) - 1e-12):.2f};  kinds in fastest half {dict(Counter(kind[f]).most_common(4))}"
    )
print("  truncated answers:", {t: int(v.sum()) for t, v in T.items()})
print("\n2) A judge that makes mistakes shrinks every difference toward zero")
for acc in (1, 0.95, 0.9, 0.85, 0.8):
    k = 2 * acc - 1
    print(
        f"  judge right {acc:.0%} of the time on both good and bad answers: a true -6.0 pts looks like {-6 * k:+.1f}; hidden drop that still looks better than a -5 bar: up to {5 / k:.1f} pts"
    )
print(
    "\n3) How often the v1 scores came from rules rather than a judge:",
    Counter(l["outcomes"][t]["method"] for l in labels for t in ("cheap", "mid", "top")),
)
both = [
    (
        l["outcomes"][a]["passed"] != l["outcomes"][b]["passed"],
        {l["outcomes"][a]["method"], l["outcomes"][b]["method"]},
    )
    for l in labels
    for a, b in (("top", "cheap"),)
]
print(
    "   top/cheap disagreements to read by hand:",
    sum(x for x, _ in both),
    "of",
    len(both),
    "; decided by rules only:",
    sum(1 for x, m in both if x and m == {"rule"}),
)
