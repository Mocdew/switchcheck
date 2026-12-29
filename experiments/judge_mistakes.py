"""How often a judge's mistakes lead to a wrong "switch", with two ways to shrink the bar."""

from switchcheck import Rule, odds

BAR = -0.05
# The new model really is 5 points worse, 85% against 80%, so every "switch" is wrong.
TRUTH = {(1, 0): 0.09, (0, 1): 0.04, (1, 1): 0.76, (0, 0): 0.11}  # (old, new) is right


def judged(passes_right, fails_wrong):
    """How common lost, equal and won votes are once the judge has made its mistakes."""
    chance = {1: passes_right, 0: 1 - fails_wrong}
    lost = sum(share * chance[o] * (1 - chance[n]) for (o, n), share in TRUTH.items())
    won = sum(share * (1 - chance[o]) * chance[n] for (o, n), share in TRUTH.items())
    return [(-1, lost), (0, 1 - lost - won), (1, won)]


def main():
    print('Wrong "switch" within 5,000 questions, for judges that are right 90% of the time')
    for name, passes_right, fails_wrong in (
        ("even-handed", 0.90, 0.90),
        ("lenient", 1.00, 0.43),
        ("strict", 0.88, 1.00),
    ):
        right = 0.825 * passes_right + 0.175 * fails_wrong
        print(
            f"  {name}: passes {passes_right:.0%} of right answers, fails {fails_wrong:.0%} of wrong"
        )
        for how, kept in (
            ("bar as it is", 1),
            ("one figure, 2 * accuracy - 1", 2 * right - 1),
            ("both figures, added, - 1", passes_right + fails_wrong - 1),
        ):
            after = odds(Rule(BAR * kept), judged(passes_right, fails_wrong), [5_000])[0]
            print(f"    {how:<30} bar {100 * BAR * kept:+.1f}: {after.switch:.1%}")


if __name__ == "__main__":
    main()
