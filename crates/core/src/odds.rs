use crate::evidence::{Evidence, Growth};
use crate::reading::Verdict;
use crate::rule::{BadInput, Rule, check_sizes, check_votes};
use crate::simulate::{edges, play, repeat};

const CHECKS: usize = 20_000;

/// How often a check settles each way within `votes` votes. The rest are not settled yet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Odds {
    pub votes: usize,
    pub switch: f64,
    pub dont_switch: f64,
}

/// Plays 20,000 checks from the start, for a true `mix` of (vote, share of questions). It shows what
/// a bar costs in questions before any are asked, and how often verdicts are wrong.
pub fn odds(
    rule: &Rule,
    mix: &[(f64, f64)],
    sizes: &[usize],
    seed: u64,
) -> Result<Vec<Odds>, BadInput> {
    check_votes(mix.iter().map(|&(vote, _)| vote))?;
    check_sizes(sizes)?;
    let shares = || mix.iter().map(|&(_, share)| share);
    let adds_up = (shares().sum::<f64>() - 1.0).abs() < 1e-9;
    if !adds_up || shares().any(|share| share < 0.0) {
        return Err(BadInput::Shares);
    }

    let growths: Vec<_> = mix
        .iter()
        .map(|&(vote, _)| Growth::new(rule.bar(), vote))
        .collect();
    let edges = edges(shares());
    let limit = sizes.iter().copied().max().unwrap_or(0);
    let endings = repeat(CHECKS, seed, |rng| {
        play(Evidence::new(rule), &growths, &edges, limit, rng)
    });

    let share = |wanted: Verdict, votes: usize| {
        let settled = endings.iter().flatten();
        let matching = settled.filter(|&&(verdict, count)| verdict == wanted && count <= votes);
        matching.count() as f64 / CHECKS as f64
    };
    Ok(sizes
        .iter()
        .map(|&votes| Odds {
            votes,
            switch: share(Verdict::Switch, votes),
            dont_switch: share(Verdict::DontSwitch, votes),
        })
        .collect())
}
