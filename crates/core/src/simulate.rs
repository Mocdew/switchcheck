//! Plays out checks that have not happened yet.

use rand::rngs::ChaCha12Rng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use crate::evidence::{Evidence, Growth};
use crate::reading::Verdict;

/// How many votes ahead a simulation can look.
pub const HORIZON: usize = 10_000;

/// The verdict and how many votes it took, or None if the check never settled.
pub(crate) type Ending = Option<(Verdict, usize)>;

/// Plays `times` checks on all cores. Each check has its own random stream, so the number of threads
/// cannot change the answer.
pub(crate) fn repeat(
    times: usize,
    seed: u64,
    check: impl Fn(&mut ChaCha12Rng) -> Ending + Sync,
) -> Vec<Ending> {
    (0..times)
        .into_par_iter()
        .map(|number| {
            let mut rng = ChaCha12Rng::seed_from_u64(seed);
            rng.set_stream(number as u64);
            check(&mut rng)
        })
        .collect()
}

/// Draws up to `limit` votes and stops when they settle the check. Vote `i` is drawn when a random
/// number from 0 to 1 falls below `edges[i]` but not below an earlier edge.
pub(crate) fn play(
    mut evidence: Evidence,
    votes: &[Growth],
    edges: &[f64],
    limit: usize,
    rng: &mut ChaCha12Rng,
) -> Ending {
    (1..=limit).find_map(|count| {
        let drawn: f64 = rng.random();
        let vote = edges
            .iter()
            .position(|&edge| drawn < edge)
            .unwrap_or(edges.len() - 1);
        let verdict = evidence.add(&votes[vote])?;
        Some((verdict, count))
    })
}

/// Splits 0 to 1 in proportion to `weights` and returns where each part ends.
pub(crate) fn edges(weights: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut total = 0.0;
    let mut edges: Vec<f64> = weights
        .map(|weight| {
            total += weight;
            total
        })
        .collect();
    for edge in &mut edges {
        *edge /= total;
    }
    edges
}
