//! The betting test. 48 gamblers each bet a different share of their money, on every vote, that the
//! new model clears the bar. If it does not, none of them can expect to gain, so together they reach
//! 1 / error_rate times their stake with a chance of at most error_rate, however often you look.
//! A second group bets that it misses the bar.

use crate::reading::Verdict;
use crate::rule::Rule;

pub(crate) const BETS: usize = 48;
/// Bets are updated and added up in blocks of this size, which the compiler can vectorise.
const LANES: usize = 8;

/// The share of its money that gambler `k` bets on every vote.
pub(crate) fn bet_size(k: usize) -> f64 {
    (k as f64 + 0.5) / BETS as f64
}

/// What one vote multiplies each gambler's money by.
pub(crate) struct Growth {
    for_switch: [f64; BETS],
    for_stay: [f64; BETS],
}

impl Growth {
    pub(crate) fn new(bar: f64, vote: f64) -> Self {
        // Betting that a model misses the bar is the same bet with both signs flipped.
        Self {
            for_switch: growth(bar, vote),
            for_stay: growth(-bar, -vote),
        }
    }
}

/// Never negative, and at most 1 on average when the true change is at or below `bar`.
fn growth(bar: f64, vote: f64) -> [f64; BETS] {
    let gain = (vote - bar) / (1.0 + bar);
    std::array::from_fn(|k| 1.0 + bet_size(k) * gain)
}

/// Each gambler's money, starting from 1.
#[derive(Clone)]
pub(crate) struct Evidence {
    for_switch: [f64; BETS],
    for_stay: [f64; BETS],
    enough: f64,
}

impl Evidence {
    pub(crate) fn new(rule: &Rule) -> Self {
        Self {
            for_switch: [1.0; BETS],
            for_stay: [1.0; BETS],
            enough: BETS as f64 / rule.error_rate(),
        }
    }

    /// Adds one vote and returns the verdict if that settles it. One vote cannot settle both sides,
    /// because it never helps both.
    pub(crate) fn add(&mut self, vote: &Growth) -> Option<Verdict> {
        let for_switch = multiply(&mut self.for_switch, &vote.for_switch);
        let for_stay = multiply(&mut self.for_stay, &vote.for_stay);
        if for_switch >= self.enough {
            Some(Verdict::Switch)
        } else if for_stay >= self.enough {
            Some(Verdict::DontSwitch)
        } else {
            None
        }
    }
}

/// Multiplies each gambler's money by its growth and returns the total.
fn multiply(money: &mut [f64; BETS], growth: &[f64; BETS]) -> f64 {
    let mut totals = [0.0; LANES];
    let blocks = money.as_chunks_mut::<LANES>().0.iter_mut();
    for (money, growth) in blocks.zip(growth.as_chunks::<LANES>().0) {
        for ((money, growth), total) in money.iter_mut().zip(growth).zip(&mut totals) {
            *money *= growth;
            *total += *money;
        }
    }
    totals.iter().sum()
}
