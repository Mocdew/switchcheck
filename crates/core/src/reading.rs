use crate::evidence::{Evidence, Growth};
use crate::range::range;
use crate::rule::{BadInput, Rule, check_votes};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The votes rule out that the new model misses the bar.
    Switch,
    /// The votes rule out that it clears the bar.
    DontSwitch,
    /// Neither is ruled out.
    NotEnoughData,
}

/// What the votes say. A settled verdict stays settled, so the numbers count only the votes that
/// settled it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub verdict: Verdict,
    /// How many votes it took, or None if it is not settled.
    pub settled_at: Option<usize>,
    /// The average vote, or None if there are no votes.
    pub change: Option<f64>,
    /// The true change is above this, except with a chance of at most `error_rate`.
    pub at_least: f64,
    /// The true change is below this, except with a chance of at most `error_rate`.
    pub at_most: f64,
}

/// Reads `votes` in asking order. Reading again after adding votes at the end is always safe.
pub fn read(rule: &Rule, votes: &[f64]) -> Result<Reading, BadInput> {
    check_votes(votes.iter().copied())?;
    let mut evidence = Evidence::new(rule);
    let settled = votes.iter().zip(1..).find_map(|(&vote, count)| {
        let verdict = evidence.add(&Growth::new(rule.bar(), vote))?;
        Some((verdict, count))
    });
    let settled_at = settled.map(|(_, count)| count);
    let counted = &votes[..settled_at.unwrap_or(votes.len())];
    let (at_least, at_most) = range(counted, rule.error_rate());
    Ok(Reading {
        verdict: settled.map_or(Verdict::NotEnoughData, |(verdict, _)| verdict),
        settled_at,
        change: (!counted.is_empty()).then(|| counted.iter().sum::<f64>() / counted.len() as f64),
        at_least,
        at_most,
    })
}
