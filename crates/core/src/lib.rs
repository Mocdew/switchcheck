//! Decides whether a new model clears a bar, from paired votes.
//!
//! A vote is the new model's score minus the old model's, between -1 and 1. Nothing here touches a
//! network, file or clock, so the same votes always give the same answer.

#![forbid(unsafe_code)]

mod evidence;
mod forecast;
mod odds;
mod range;
mod reading;
mod rule;
mod simulate;

pub use forecast::{Forecast, forecast};
pub use odds::{Odds, odds};
pub use reading::{Reading, Verdict, read};
pub use rule::{BadInput, Rule};
pub use simulate::HORIZON;
