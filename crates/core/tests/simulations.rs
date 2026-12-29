//! The promise behind every verdict, tested on 20,000 simulated checks per case.

use switchcheck_core::{BadInput, HORIZON, Rule, odds};

const THIRD: f64 = 1.0 / 3.0;

type Mix = &'static [(f64, f64)];

/// Each mix has a true change exactly at its bar, where a wrong verdict is most likely. There, both
/// "switch" and "don't switch" must stay at or under the error rate.
const AT_THE_BAR: [(&str, f64, Mix); 12] = [
    (
        "disagree as often as v1",
        -0.05,
        &[(-1.0, 0.088), (0.0, 0.874), (1.0, 0.038)],
    ),
    ("only losses", -0.05, &[(-1.0, 0.05), (0.0, 0.95)]),
    (
        "disagree half the time",
        -0.05,
        &[(-1.0, 0.275), (0.0, 0.5), (1.0, 0.225)],
    ),
    ("always disagree", -0.05, &[(-1.0, 0.525), (1.0, 0.475)]),
    (
        "rare big wins hide small losses",
        -0.05,
        &[(-0.1, 0.95), (0.9, 0.05)],
    ),
    (
        "rare big losses hide small wins",
        -0.05,
        &[(-1.0, 0.1), (0.05 / 0.9, 0.9)],
    ),
    (
        "groups of three",
        -0.05,
        &[
            (-1.0, 0.03),
            (-2.0 * THIRD, 0.03),
            (-THIRD, 0.09),
            (0.0, 0.76),
            (THIRD, 0.09),
        ],
    ),
    (
        "tight bar",
        -0.02,
        &[(-1.0, 0.07), (0.0, 0.88), (1.0, 0.05)],
    ),
    ("wide bar", -0.10, &[(-1.0, 0.15), (0.0, 0.8), (1.0, 0.05)]),
    (
        "no worse at all",
        0.0,
        &[(-1.0, 0.063), (0.0, 0.874), (1.0, 0.063)],
    ),
    (
        "must be better",
        0.02,
        &[(-1.0, 0.053), (0.0, 0.874), (1.0, 0.073)],
    ),
    ("only wins", 0.05, &[(0.0, 0.95), (1.0, 0.05)]),
];

#[test]
fn wrong_verdicts_stay_under_the_error_rate_when_looking_after_every_vote() {
    for error_rate in [0.05, 0.01] {
        for (name, bar, mix) in AT_THE_BAR {
            let change: f64 = mix.iter().map(|(vote, share)| vote * share).sum();
            assert!(
                (change - bar).abs() < 1e-12,
                "{name}: the true change is {change}, not {bar}"
            );
            let rule = Rule::new(bar, error_rate).unwrap();
            let after = odds(&rule, mix, &[5_000], 7).unwrap()[0];
            println!(
                "{error_rate} {name}: switch {:.2}%, don't switch {:.2}%",
                after.switch * 100.0,
                after.dont_switch * 100.0
            );
            assert!(after.switch <= error_rate, "{name}: {after:?}");
            assert!(after.dont_switch <= error_rate, "{name}: {after:?}");
        }
    }
}

#[test]
fn the_odds_match_a_case_worked_out_by_hand() {
    // With an error rate of 0.4, a side settles at 2.5 times its stake. At a bar of 0, two votes in a
    // row multiply it by 2.33 and three by 3.75, so a run of three from the start settles it.
    let rule = Rule::new(0.0, 0.4).unwrap();
    let after = odds(&rule, &[(-1.0, 0.7), (1.0, 0.3)], &[2, 3], 1).unwrap();
    assert_eq!((after[0].switch, after[0].dont_switch), (0.0, 0.0));
    assert!(
        (after[1].switch - 0.3_f64.powi(3)).abs() < 0.005,
        "{after:?}"
    );
    assert!(
        (after[1].dont_switch - 0.7_f64.powi(3)).abs() < 0.015,
        "{after:?}"
    );
}

#[test]
fn bad_mixes_are_refused() {
    let rule = Rule::new(-0.05, 0.05).unwrap();
    let mixes: [&[(f64, f64)]; 4] = [
        &[],
        &[(0.0, 0.9)],
        &[(0.0, 1.5), (1.0, -0.5)],
        &[(0.0, f64::NAN)],
    ];
    for mix in mixes {
        assert_eq!(odds(&rule, mix, &[10], 1), Err(BadInput::Shares), "{mix:?}");
    }
    let too_far = odds(&rule, &[(0.0, 1.0)], &[10, HORIZON + 1], 1);
    assert_eq!(too_far, Err(BadInput::TooFar(HORIZON + 1)));
    let off_the_scale = odds(&rule, &[(0.0, 0.5), (2.0, 0.5)], &[10], 1);
    assert_eq!(
        off_the_scale,
        Err(BadInput::Vote {
            position: 2,
            value: 2.0
        })
    );
}
