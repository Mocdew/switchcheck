//! What a reading must do, on votes where the answer is known.

use rand::rngs::ChaCha12Rng;
use rand::{RngExt, SeedableRng};
use switchcheck_core::{BadInput, Reading, Rule, Verdict, read};

fn rule(bar: f64) -> Rule {
    Rule::new(bar, 0.05).unwrap()
}

/// 2,000 random checks: up to 400 votes each, with wins, losses, draws and part marks.
fn random_checks() -> impl Iterator<Item = (f64, Vec<f64>)> {
    let mut rng = ChaCha12Rng::seed_from_u64(1);
    (0..2_000).map(move |_| {
        let (lose, win) = (rng.random_range(0.0..0.3), rng.random_range(0.0..0.3));
        let count = rng.random_range(0..400);
        let votes = (0..count)
            .map(|_| {
                let drawn: f64 = rng.random();
                let size = f64::from(rng.random_range(1..=3)) / 3.0;
                if drawn < lose {
                    -size
                } else if drawn < lose + win {
                    size
                } else {
                    0.0
                }
            })
            .collect();
        (rng.random_range(-0.2..0.2), votes)
    })
}

#[test]
fn models_that_always_agree_need_more_votes_at_a_tighter_bar() {
    for (bar, votes) in [
        (-0.10, 43),
        (-0.05, 88),
        (-0.03, 148),
        (-0.02, 224),
        (-0.01, 449),
    ] {
        let reading = read(&rule(bar), &[0.0; 500]).unwrap();
        assert_eq!(reading.verdict, Verdict::Switch, "bar {bar}");
        assert_eq!(reading.settled_at, Some(votes), "bar {bar}");
    }
}

#[test]
fn a_model_that_always_loses_is_turned_down_quickly() {
    for (bar, votes) in [(-0.10, 8), (-0.05, 7)] {
        let reading = read(&rule(bar), &[-1.0; 20]).unwrap();
        assert_eq!(reading.verdict, Verdict::DontSwitch, "bar {bar}");
        assert_eq!(reading.settled_at, Some(votes), "bar {bar}");
        assert_eq!(reading.at_least, -1.0, "bar {bar}");
    }
}

#[test]
fn swapping_the_models_swaps_the_verdict() {
    for (bar, votes) in random_checks() {
        let flipped: Vec<f64> = votes.iter().map(|vote| -vote).collect();
        let (one, other) = (
            read(&rule(bar), &votes).unwrap(),
            read(&rule(-bar), &flipped).unwrap(),
        );
        let swapped = match one.verdict {
            Verdict::Switch => Verdict::DontSwitch,
            Verdict::DontSwitch => Verdict::Switch,
            Verdict::NotEnoughData => Verdict::NotEnoughData,
        };
        assert_eq!((other.verdict, other.settled_at), (swapped, one.settled_at));
        // Adding the same numbers in another order rounds differently, so not quite equal.
        assert!((other.at_least + one.at_most).abs() < 1e-12);
        assert!((other.at_most + one.at_least).abs() < 1e-12);
    }
}

#[test]
fn later_votes_cannot_undo_a_verdict() {
    let mut settled = 0;
    for (bar, votes) in random_checks() {
        let reading = read(&rule(bar), &votes).unwrap();
        let Some(count) = reading.settled_at else {
            continue;
        };
        settled += 1;
        assert_eq!(read(&rule(bar), &votes[..count]).unwrap(), reading);
        let earlier = read(&rule(bar), &votes[..count - 1]).unwrap();
        assert_eq!(earlier.verdict, Verdict::NotEnoughData);
    }
    assert!(
        settled > 500,
        "only {settled} checks settled, so this tests too little"
    );
}

#[test]
fn the_range_agrees_with_the_verdict() {
    let mut seen = [0; 3];
    for (bar, votes) in random_checks() {
        let Reading {
            verdict,
            change,
            at_least,
            at_most,
            ..
        } = read(&rule(bar), &votes).unwrap();
        match verdict {
            Verdict::Switch => assert!(at_least > bar - 1e-9),
            Verdict::DontSwitch => assert!(at_most < bar + 1e-9),
            Verdict::NotEnoughData => assert!(at_least < bar && bar < at_most),
        }
        if let Some(change) = change {
            assert!(at_least <= change && change <= at_most);
        }
        seen[verdict as usize] += 1;
    }
    assert!(
        seen.iter().all(|&count| count > 100),
        "a verdict is hardly tested: {seen:?}"
    );
}

#[test]
fn no_votes_rule_nothing_out() {
    let reading = read(&rule(-0.05), &[]).unwrap();
    let nothing = Reading {
        verdict: Verdict::NotEnoughData,
        settled_at: None,
        change: None,
        at_least: -1.0,
        at_most: 1.0,
    };
    assert_eq!(reading, nothing);
}

#[test]
fn bad_input_is_refused() {
    for bar in [-1.0, 1.0, 5.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(Rule::new(bar, 0.05), Err(BadInput::Bar(_))),
            "bar {bar}"
        );
    }
    for rate in [-0.05, 0.0, 0.5, 5.0, f64::NAN] {
        assert!(
            matches!(Rule::new(-0.05, rate), Err(BadInput::ErrorRate(_))),
            "rate {rate}"
        );
    }
    for vote in [-1.01, 1.01, f64::NAN, f64::INFINITY] {
        let refused = read(&rule(-0.05), &[0.0, 1.0, vote]);
        assert!(
            matches!(refused, Err(BadInput::Vote { position: 3, .. })),
            "vote {vote}"
        );
    }
}
