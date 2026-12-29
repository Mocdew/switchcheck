"""Is a review of 20 matching questions enough? How often "switch" is wrong with and without it."""

import numpy as np
from judge_mistakes import BAR, TRUTH, judged

from switchcheck import Rule, odds

QUESTIONS, ALIKE, REVIEWS = 300, 20, 2_000
rng = np.random.default_rng(1)


def kept_by_review(passes_right, fails_wrong):
    """What `switchcheck review` would measure, for one random set of questions."""
    pairs = np.array(list(TRUTH))[rng.choice(4, QUESTIONS, p=list(TRUTH.values()))]
    luck = rng.random(pairs.shape)
    passed = np.where(pairs == 1, luck < passes_right, luck >= fails_wrong).astype(int)
    differ = passed[:, 0] != passed[:, 1]
    weight = np.zeros((2, 2))
    for kind in (np.flatnonzero(differ), np.flatnonzero(~differ)):
        seen = kind if differ[kind[0]] else kind[:ALIKE]
        np.add.at(weight, (pairs[seen].ravel(), passed[seen].ravel()), len(kind) / len(seen))
    totals = weight.sum(axis=1)
    return weight[1, 1] / totals[1] + weight[0, 0] / totals[0] - 1


print('Wrong "switch" within 2,000 questions, when the new model is exactly at the bar')
grid = np.linspace(0.5, 1, 21)
for passes_right, fails_wrong in ((0.98, 0.95), (0.9, 0.9), (1, 0.8), (1, 0.6)):
    votes = judged(passes_right, fails_wrong)
    wrong = [odds(Rule(BAR * kept), votes, [2_000])[0].switch for kept in grid]
    found = np.array([kept_by_review(passes_right, fails_wrong) for _ in range(REVIEWS)])
    # Below 0.5 the check gives no verdict at all.
    after = np.where(found < 0.5, 0, np.interp(found, grid, wrong)).mean()
    print(
        f"  passes {passes_right:.0%} of right answers, fails {fails_wrong:.0%} of wrong: "
        f"{wrong[-1]:.1%} without a review, {after:.1%} with one"
    )
