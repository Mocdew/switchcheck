use rand_distr::{Distribution, Gamma};

use crate::evidence::{Evidence, Growth};
use crate::range::tally;
use crate::rule::{BadInput, Rule, check_sizes, check_votes};
use crate::simulate::{HORIZON, edges, play, repeat};

const FUTURES: usize = 10_000;
/// A cautious guess, as (vote, weight), so that a few lucky votes cannot promise a quick verdict. It
/// shapes only the forecast, never the verdict.
const GUESS: [(f64, f64); 3] = [(-1.0, 2.0), (0.0, 26.0), (1.0, 2.0)];

/// How likely more votes are to settle the check.
#[derive(Clone, Debug, PartialEq)]
pub struct Forecast {
    /// (extra votes, chance of a verdict by then)
    pub chance_by: Vec<(usize, f64)>,
    /// The extra votes that give an even chance, or None if `HORIZON` votes do not.
    pub even_chance_at: Option<usize>,
}

/// Simulates 10,000 ways the check could continue. Each first draws how common every kind of vote
/// might really be, given the votes so far and the guess, then draws votes until one settles it.
pub fn forecast(
    rule: &Rule,
    votes: &[f64],
    more: &[usize],
    seed: u64,
) -> Result<Forecast, BadInput> {
    check_votes(votes.iter().copied())?;
    check_sizes(more)?;
    let mut evidence = Evidence::new(rule);
    if votes
        .iter()
        .any(|&vote| evidence.add(&Growth::new(rule.bar(), vote)).is_some())
    {
        return Ok(Forecast {
            chance_by: more.iter().map(|&extra| (extra, 1.0)).collect(),
            even_chance_at: Some(0),
        });
    }

    let weights = tally(votes.iter().map(|&vote| (vote, 1.0)).chain(GUESS));
    let growths: Vec<_> = weights
        .iter()
        .map(|&(vote, _)| Growth::new(rule.bar(), vote))
        .collect();
    // Independent gamma draws, scaled to add up to 1, are a draw from a Dirichlet distribution.
    let gammas: Vec<_> = weights
        .iter()
        .map(|&(_, weight)| Gamma::new(weight, 1.0).expect("every weight is at least 1"))
        .collect();
    let endings = repeat(FUTURES, seed, |rng| {
        let edges = edges(gammas.iter().map(|gamma| gamma.sample(rng)));
        play(evidence.clone(), &growths, &edges, HORIZON, rng)
    });

    let mut waits: Vec<usize> = endings
        .into_iter()
        .flatten()
        .map(|(_, extra)| extra)
        .collect();
    waits.sort_unstable();
    let chance = |extra| waits.partition_point(|&wait| wait <= extra) as f64 / FUTURES as f64;
    Ok(Forecast {
        chance_by: more.iter().map(|&extra| (extra, chance(extra))).collect(),
        even_chance_at: waits.get(FUTURES / 2 - 1).copied(),
    })
}
