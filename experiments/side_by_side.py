"""Side-by-side checks: the questions they take, and whether a review can correct the judge."""

import numpy as np

from switchcheck import Rule, forecast, odds

SIZES = [100, 200, 300, 500, 1_000, 2_000]
BAR = -0.10
QUESTIONS, REVIEWS = 300, 1_000
rng = np.random.default_rng(1)


def mix(change, preferred):
    """Votes when one answer is preferred on this share of questions."""
    return [(-1, (preferred - change) / 2), (0, 1 - preferred), (1, (preferred + change) / 2)]


def judged(truth, follows, reverses, invents):
    """Votes after a judge that follows a real preference, reverses it, or sees one in a tie."""
    lost, tied, won = (share for _, share in truth)
    new_lost = lost * follows + won * reverses + tied * invents / 2
    new_won = won * follows + lost * reverses + tied * invents / 2
    return [(-1, new_lost), (0, 1 - new_lost - new_won), (1, new_won)]


def kept_by_review(truth, follows, reverses, invents, each):
    """What `switchcheck review` would measure from this many decided and undecided questions."""
    real = rng.choice([-1, 0, 1], QUESTIONS, p=[share for _, share in truth])
    luck = rng.random(QUESTIONS)
    seen = np.where(luck < follows, real, np.where(luck < follows + reverses, -real, 0))
    made_up = np.where(luck < invents / 2, -1, np.where(luck < invents, 1, 0))
    seen = np.where(real == 0, made_up, seen)
    right = total = 0.0
    for kind in (np.flatnonzero(seen), np.flatnonzero(seen == 0)):
        sample = kind[:each]
        for place in sample[real[sample] != 0]:
            weight = len(kind) / len(sample)
            total += weight
            right += weight * seen[place] * real[place]
    return right / total if total else 1.0


def main():
    print(f"Chance of a verdict if both are equally good, by {SIZES} questions")
    for preferred in (0.3, 0.5, 0.7):
        for bar in (-0.05, -0.10, -0.15):
            after = odds(Rule(bar), mix(0, preferred), SIZES)
            chances = "  ".join(f"{a.switch + a.dont_switch:4.0%}" for a in after)
            print(f"  preferred on {preferred:.0%}, bar {bar:+.0%}: {chances}")

    print("The forecast after some votes for 250 and 1,000 more, and what really happens")
    for count in (20, 50, 100):
        said = []
        for _ in range(200):
            votes = rng.choice([-1.0, 0.0, 1.0], count, p=[0.25, 0.5, 0.25])
            said.append([c for _, c in forecast(Rule(BAR), votes, [250, 1_000]).chance_by])
        after = odds(Rule(BAR), mix(0, 0.5), [count + 250, count + 1_000])
        real = "  ".join(f"{a.switch + a.dont_switch:.0%}" for a in after)
        found = "  ".join(f"{chance:.0%}" for chance in np.mean(said, axis=0))
        print(f"  {count} votes: says {found}, really {real}")

    print('Wrong "switch" within 2,000 questions, with the new model exactly at a 10-point bar')
    truth, grid = mix(BAR, 0.5), np.linspace(0.5, 1, 21)
    for judge in ((0.95, 0.01, 0.1), (0.8, 0.02, 0.1), (0.65, 0.05, 0.1), (0.8, 0.0, 0.0)):
        votes = judged(truth, *judge)
        wrong = [odds(Rule(BAR * kept), votes, [2_000])[0].switch for kept in grid]
        line = (
            f"  follows {judge[0]:.0%}, reverses {judge[1]:.0%}: {wrong[-1]:.1%} without a review"
        )
        for each in (20, 30, 40):
            found = np.array([kept_by_review(truth, *judge, each) for _ in range(REVIEWS)])
            after = np.where(found < 0.5, 0, np.interp(found, grid, wrong)).mean()
            line += f", {after:.1%} with {each}+{each} (no verdict {np.mean(found < 0.5):.0%})"
        print(line)


if __name__ == "__main__":
    main()
