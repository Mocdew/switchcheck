import json, numpy as np
from collections import Counter
from pairs import labels, items, comps, ROOT, LIST
from engine import settle

J = [
    json.loads(l) for l in (ROOT / "runs/live/judgments.jsonl").read_text().split("\n") if l.strip()
]
print("judge models in v1:", Counter(j["judge_model"] for j in J))
print(
    "top model answers from:",
    Counter(c["generation"]["model"] for c in comps if c["tier"] == "top"),
)
O = [l["outcomes"] for l in labels]
dis = [o for o in O if o["top"]["passed"] != o["cheap"]["passed"]]
print(
    "top/cheap disagreements",
    len(dis),
    "| top answer judged",
    sum(o["top"]["method"] == "judge" for o in dis),
    "| cheap answer judged",
    sum(o["cheap"]["method"] == "judge" for o in dis),
    "| either",
    sum("judge" in (o["top"]["method"], o["cheap"]["method"]) for o in dis),
)
for a, b in (("top", "cheap"), ("mid", "cheap"), ("mid", "top")):
    print(
        a,
        b,
        "both pass",
        sum(o[a]["passed"] and o[b]["passed"] for o in O),
        "both fail",
        sum(not o[a]["passed"] and not o[b]["passed"] for o in O),
    )
tok = {
    (c["query_id"], c["tier"]): (
        c["generation"]["prompt_tokens"],
        c["generation"]["completion_tokens"],
    )
    for c in comps
}
ids = [l["query_id"] for l in labels]
for t in ("cheap", "mid", "top"):
    a = np.array([tok[(q, t)] for q in ids], float)
    print(
        t,
        "mean tokens in/out",
        a.mean(0).round(0),
        "list-price $ per question",
        (a @ np.array(LIST[t]) / 1e6).mean().round(6),
    )
print(
    "questions that are impossible for both (always 0): settles 'switch' at",
    {
        f"{b * 100:+.0f}": int(settle(np.zeros((1, 1000)), b)[1][0])
        for b in (-0.10, -0.05, -0.03, -0.02)
    },
)
print(
    "five in a row where only the old model passes, bar -5:",
    [int(settle(np.r_[np.full(k, -1.0), np.zeros(400)][None], -0.05)[0][0]) for k in (3, 4, 5, 6)],
    "| settles at",
    [int(settle(np.full((1, 50), -1.0), b)[1][0]) for b in (-0.05, -0.10)],
)
