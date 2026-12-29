//! WebAssembly bindings, called by web/engine.js. They pass numbers across and leave every decision
//! to the core.
//!
//! The page asks for `input(count)`, writes that many numbers there and calls a function. Each
//! function returns how many numbers it left at `output()`, or -1 if it refused the input. Then
//! there are `problem_length()` bytes of text at `problem()`.

use std::cell::RefCell;

use switchcheck_core::{BadInput, Forecast, Odds, Reading, Rule, Verdict};

/// Fixed, so that the same results always give the same forecast, here and in Python.
const SEED: u64 = 0;

#[derive(Default)]
struct Shared {
    input: Vec<f64>,
    output: Vec<f64>,
    problem: String,
}

thread_local! {
    static SHARED: RefCell<Shared> = RefCell::default();
}

#[unsafe(no_mangle)]
pub extern "C" fn input(count: usize) -> *mut f64 {
    SHARED.with_borrow_mut(|shared| {
        shared.input = vec![0.0; count];
        shared.input.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn output() -> *const f64 {
    SHARED.with_borrow(|shared| shared.output.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn problem() -> *const u8 {
    SHARED.with_borrow(|shared| shared.problem.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn problem_length() -> usize {
    SHARED.with_borrow(|shared| shared.problem.len())
}

/// Input: votes. Output: verdict (1 switch, -1 don't switch, 0 not enough data), the votes that
/// settled it (0 if none did), change (NaN if there are no votes), at least, at most.
#[unsafe(no_mangle)]
pub extern "C" fn read(bar: f64, error_rate: f64) -> isize {
    answer(|votes| {
        let rule = Rule::new(bar, error_rate)?;
        let reading: Reading = switchcheck_core::read(&rule, votes)?;
        let verdict = match reading.verdict {
            Verdict::Switch => 1.0,
            Verdict::DontSwitch => -1.0,
            Verdict::NotEnoughData => 0.0,
        };
        Ok(vec![
            verdict,
            reading.settled_at.unwrap_or(0) as f64,
            reading.change.unwrap_or(f64::NAN),
            reading.at_least,
            reading.at_most,
        ])
    })
}

/// Input: `sizes` numbers of extra votes, then the votes. Output: the chance of a verdict by each
/// size, then the votes for an even chance (NaN if too many).
#[unsafe(no_mangle)]
pub extern "C" fn forecast(bar: f64, error_rate: f64, sizes: usize) -> isize {
    answer(|input| {
        let (more, votes) = input.split_at(sizes);
        let rule = Rule::new(bar, error_rate)?;
        let ahead: Forecast = switchcheck_core::forecast(&rule, votes, &counts(more), SEED)?;
        let mut output: Vec<f64> = ahead.chance_by.iter().map(|&(_, chance)| chance).collect();
        output.push(ahead.even_chance_at.map_or(f64::NAN, |votes| votes as f64));
        Ok(output)
    })
}

/// Input: `sizes` numbers of votes, then pairs of a vote and its share. Output: the chances of
/// "switch" and "don't switch" by each size.
#[unsafe(no_mangle)]
pub extern "C" fn odds(bar: f64, error_rate: f64, sizes: usize) -> isize {
    answer(|input| {
        let (sizes, mix) = input.split_at(sizes);
        let mix: Vec<_> = mix
            .as_chunks()
            .0
            .iter()
            .map(|&[vote, share]| (vote, share))
            .collect();
        let rule = Rule::new(bar, error_rate)?;
        let odds: Vec<Odds> = switchcheck_core::odds(&rule, &mix, &counts(sizes), SEED)?;
        Ok(odds
            .iter()
            .flat_map(|odds| [odds.switch, odds.dont_switch])
            .collect())
    })
}

fn counts(numbers: &[f64]) -> Vec<usize> {
    numbers.iter().map(|&number| number as usize).collect()
}

fn answer(work: impl FnOnce(&[f64]) -> Result<Vec<f64>, BadInput>) -> isize {
    SHARED.with_borrow_mut(|shared| match work(&shared.input) {
        Ok(output) => {
            shared.output = output;
            shared.output.len() as isize
        }
        Err(problem) => {
            shared.problem = problem.to_string();
            -1
        }
    })
}
