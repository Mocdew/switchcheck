use std::fmt;

use crate::simulate::HORIZON;

/// What counts as good enough, chosen before any result is seen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    bar: f64,
    error_rate: f64,
}

impl Rule {
    /// `bar` is the lowest true change you accept: -0.05 means "up to 5 points worse is fine" and
    /// 0.02 means "at least 2 points better". `error_rate` caps the chance of a wrong verdict.
    pub fn new(bar: f64, error_rate: f64) -> Result<Self, BadInput> {
        if bar.is_nan() || bar.abs() >= 1.0 {
            return Err(BadInput::Bar(bar));
        }
        if error_rate.is_nan() || error_rate <= 0.0 || error_rate >= 0.5 {
            return Err(BadInput::ErrorRate(error_rate));
        }
        Ok(Self { bar, error_rate })
    }

    pub fn bar(&self) -> f64 {
        self.bar
    }

    pub fn error_rate(&self) -> f64 {
        self.error_rate
    }
}

/// Input that cannot give an honest answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BadInput {
    Bar(f64),
    ErrorRate(f64),
    /// `position` counts from 1.
    Vote {
        position: usize,
        value: f64,
    },
    Shares,
    TooFar(usize),
}

impl fmt::Display for BadInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bar(bar) => write!(
                f,
                "the bar must be between -1 and 1, where 5 points is 0.05 (got {bar})"
            ),
            Self::ErrorRate(rate) => {
                write!(
                    f,
                    "the error rate must be above 0 and below 0.5 (got {rate})"
                )
            }
            Self::Vote { position, value } => {
                write!(f, "vote {position} must be between -1 and 1 (got {value})")
            }
            Self::Shares => write!(f, "the shares must be 0 or more and add up to 1"),
            Self::TooFar(votes) => {
                write!(
                    f,
                    "cannot look more than {HORIZON} votes ahead (got {votes})"
                )
            }
        }
    }
}

impl std::error::Error for BadInput {}

pub(crate) fn check_votes(votes: impl IntoIterator<Item = f64>) -> Result<(), BadInput> {
    for (i, value) in votes.into_iter().enumerate() {
        if value.is_nan() || value.abs() > 1.0 {
            return Err(BadInput::Vote {
                position: i + 1,
                value,
            });
        }
    }
    Ok(())
}

pub(crate) fn check_sizes(sizes: &[usize]) -> Result<(), BadInput> {
    match sizes.iter().find(|&&votes| votes > HORIZON) {
        Some(&votes) => Err(BadInput::TooFar(votes)),
        None => Ok(()),
    }
}
