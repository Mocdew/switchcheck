//! Turns the test round: instead of asking whether the votes rule out one bar, it finds every bar
//! they leave open.

use crate::evidence::{BETS, bet_size};

/// The lowest and highest true change that the votes leave open.
pub(crate) fn range(votes: &[f64], error_rate: f64) -> (f64, f64) {
    let counts = tally(votes.iter().map(|&vote| (vote, 1.0)));
    let flipped: Vec<_> = counts.iter().map(|&(vote, count)| (-vote, count)).collect();
    (
        lowest_open(&counts, error_rate),
        -lowest_open(&flipped, error_rate),
    )
}

/// Adds up the weight of equal votes, in order of vote.
pub(crate) fn tally(votes: impl IntoIterator<Item = (f64, f64)>) -> Vec<(f64, f64)> {
    let mut counts: Vec<_> = votes.into_iter().collect();
    counts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    counts.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 += next.1;
        }
        same
    });
    counts
}

/// A higher bar is never easier to rule out, so halving the gap finds the edge. No bar at or above
/// the average vote can be ruled out this way.
fn lowest_open(counts: &[(f64, f64)], error_rate: f64) -> f64 {
    let votes: f64 = counts.iter().map(|&(_, count)| count).sum();
    let sum: f64 = counts.iter().map(|&(vote, count)| vote * count).sum();
    if sum <= -votes {
        return -1.0; // No votes, or every vote is -1
    }
    let (mut ruled_out, mut open) = (-1.0, sum / votes);
    for _ in 0..50 {
        let middle = (ruled_out + open) / 2.0;
        if rules_out(counts, middle, error_rate) {
            ruled_out = middle;
        } else {
            open = middle;
        }
    }
    ruled_out
}

/// Whether the votes rule out a true change of `bar` or less. Same test as `Evidence`, but in logs,
/// because far from the average the money would overflow.
fn rules_out(counts: &[(f64, f64)], bar: f64, error_rate: f64) -> bool {
    let logs: [f64; BETS] = std::array::from_fn(|k| {
        let log_growth = |vote: f64| (bet_size(k) * (vote - bar) / (1.0 + bar)).ln_1p();
        counts
            .iter()
            .map(|&(vote, count)| count * log_growth(vote))
            .sum()
    });
    let largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = logs.iter().map(|log| (log - largest).exp()).sum();
    largest + total.ln() >= (BETS as f64 / error_rate).ln()
}
