//! What a forecast must do. How honest its chances are is measured in DESIGN.md.

use rayon::ThreadPoolBuilder;
use switchcheck_core::{Forecast, Rule, Verdict, forecast, read};

/// 110 votes, much like v1: 9 lost, 5 won.
fn votes() -> Vec<f64> {
    (0..110)
        .map(|i| match i % 22 {
            3 | 14 if i < 99 => -1.0,
            9 => 1.0,
            _ => 0.0,
        })
        .collect()
}

fn rule(bar: f64) -> Rule {
    Rule::new(bar, 0.05).unwrap()
}

#[test]
fn the_same_seed_gives_the_same_answer_on_any_number_of_threads() {
    let run = |threads| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| forecast(&rule(-0.05), &votes(), &[100, 1_000], 42).unwrap())
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(7));
    assert_ne!(
        one,
        forecast(&rule(-0.05), &votes(), &[100, 1_000], 43).unwrap()
    );
}

#[test]
fn an_even_chance_is_where_the_chance_first_reaches_half() {
    let seen = forecast(&rule(-0.05), &votes(), &[], 5).unwrap();
    let even = seen.even_chance_at.unwrap();
    let around = forecast(&rule(-0.05), &votes(), &[0, 100, even - 1, even, 10_000], 5).unwrap();
    let chances: Vec<f64> = around.chance_by.iter().map(|&(_, chance)| chance).collect();
    assert_eq!(chances[0], 0.0);
    assert!(
        chances.is_sorted(),
        "more votes must never lower the chance: {chances:?}"
    );
    assert!(chances[2] < 0.5 && chances[3] >= 0.5, "{chances:?}");
}

#[test]
fn a_settled_check_needs_no_more_votes() {
    let settled = [0.0; 88];
    assert_eq!(
        read(&rule(-0.05), &settled).unwrap().verdict,
        Verdict::Switch
    );
    assert_eq!(
        forecast(&rule(-0.05), &settled, &[0, 50], 1).unwrap(),
        Forecast {
            chance_by: vec![(0, 1.0), (50, 1.0)],
            even_chance_at: Some(0)
        }
    );
}

#[test]
fn an_even_chance_can_be_out_of_reach() {
    // 4,000 votes with 1 loss in 20 put the change right at the bar, where nothing settles it.
    let at_the_bar: Vec<f64> = (0..4_000)
        .map(|i| if i % 20 == 10 { -1.0 } else { 0.0 })
        .collect();
    assert_eq!(
        read(&rule(-0.05), &at_the_bar).unwrap().verdict,
        Verdict::NotEnoughData
    );
    assert_eq!(
        forecast(&rule(-0.05), &at_the_bar, &[], 1)
            .unwrap()
            .even_chance_at,
        None
    );
}
