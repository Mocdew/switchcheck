//! Python bindings. They pass input and output across and leave every decision to the core.

use std::fmt::Debug;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use switchcheck_core as engine;

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{Forecast, Odds, Reading, Rule, forecast, odds, read};
}

fn refuse(problem: engine::BadInput) -> PyErr {
    PyValueError::new_err(problem.to_string())
}

fn or_none(value: Option<impl Debug>) -> String {
    value.map_or("None".to_owned(), |value| format!("{value:?}"))
}

#[pyclass(frozen, eq, module = "switchcheck")]
#[derive(PartialEq)]
struct Rule(engine::Rule);

#[pymethods]
impl Rule {
    #[new]
    #[pyo3(signature = (bar, error_rate = 0.05))]
    fn new(bar: f64, error_rate: f64) -> PyResult<Self> {
        engine::Rule::new(bar, error_rate).map(Self).map_err(refuse)
    }

    #[getter]
    fn bar(&self) -> f64 {
        self.0.bar()
    }

    #[getter]
    fn error_rate(&self) -> f64 {
        self.0.error_rate()
    }

    fn __repr__(&self) -> String {
        format!(
            "Rule(bar={:?}, error_rate={:?})",
            self.0.bar(),
            self.0.error_rate()
        )
    }
}

#[pyclass(frozen, get_all, eq, module = "switchcheck")]
#[derive(PartialEq)]
struct Reading {
    verdict: &'static str,
    settled_at: Option<usize>,
    change: Option<f64>,
    at_least: f64,
    at_most: f64,
}

#[pymethods]
impl Reading {
    fn __repr__(&self) -> String {
        format!(
            "Reading(verdict='{}', settled_at={}, change={}, at_least={:?}, at_most={:?})",
            self.verdict,
            or_none(self.settled_at),
            or_none(self.change),
            self.at_least,
            self.at_most
        )
    }
}

#[pyclass(frozen, get_all, eq, module = "switchcheck")]
#[derive(PartialEq)]
struct Forecast {
    chance_by: Vec<(usize, f64)>,
    even_chance_at: Option<usize>,
}

#[pymethods]
impl Forecast {
    fn __repr__(&self) -> String {
        format!(
            "Forecast(chance_by={:?}, even_chance_at={})",
            self.chance_by,
            or_none(self.even_chance_at)
        )
    }
}

#[pyclass(frozen, get_all, eq, module = "switchcheck")]
#[derive(PartialEq)]
struct Odds {
    votes: usize,
    switch: f64,
    dont_switch: f64,
}

#[pymethods]
impl Odds {
    fn __repr__(&self) -> String {
        format!(
            "Odds(votes={}, switch={:?}, dont_switch={:?})",
            self.votes, self.switch, self.dont_switch
        )
    }
}

#[pyfunction]
fn read(rule: &Rule, votes: Vec<f64>) -> PyResult<Reading> {
    let reading = engine::read(&rule.0, &votes).map_err(refuse)?;
    Ok(Reading {
        verdict: match reading.verdict {
            engine::Verdict::Switch => "switch",
            engine::Verdict::DontSwitch => "dont_switch",
            engine::Verdict::NotEnoughData => "not_enough_data",
        },
        settled_at: reading.settled_at,
        change: reading.change,
        at_least: reading.at_least,
        at_most: reading.at_most,
    })
}

#[pyfunction]
#[pyo3(signature = (rule, votes, more, seed = 0))]
fn forecast(
    py: Python<'_>,
    rule: &Rule,
    votes: Vec<f64>,
    more: Vec<usize>,
    seed: u64,
) -> PyResult<Forecast> {
    let forecast = py
        .detach(|| engine::forecast(&rule.0, &votes, &more, seed))
        .map_err(refuse)?;
    Ok(Forecast {
        chance_by: forecast.chance_by,
        even_chance_at: forecast.even_chance_at,
    })
}

#[pyfunction]
#[pyo3(signature = (rule, mix, sizes, seed = 0))]
fn odds(
    py: Python<'_>,
    rule: &Rule,
    mix: Vec<(f64, f64)>,
    sizes: Vec<usize>,
    seed: u64,
) -> PyResult<Vec<Odds>> {
    let odds = py
        .detach(|| engine::odds(&rule.0, &mix, &sizes, seed))
        .map_err(refuse)?;
    let copy = |odds: engine::Odds| Odds {
        votes: odds.votes,
        switch: odds.switch,
        dont_switch: odds.dont_switch,
    };
    Ok(odds.into_iter().map(copy).collect())
}
