//! Poisson spike source: a population whose neurons fire at given rates. Stimulus generators (for example
//! the retina) drive these.

use super::{NeuronModel, ParamSpec, pd};
use std::collections::BTreeMap;

pub struct Poisson;

const PARAMS: &[ParamSpec] = &[pd("rate_hz", "Hz", 0.0, 1e4, 0.0)];

impl NeuronModel for Poisson {
    fn name(&self) -> &'static str {
        "poisson"
    }
    fn params(&self) -> &'static [ParamSpec] {
        PARAMS
    }
    fn receptors(&self) -> &'static [&'static str] {
        &[]
    }
    fn weight_unit(&self) -> &'static str {
        "pA"
    }
    fn state_vars(&self) -> &'static [&'static str] {
        &[]
    }
    fn check(&self, _: &BTreeMap<String, f64>) -> Vec<String> {
        Vec::new()
    }
    fn default_state(&self, _: &BTreeMap<String, f64>) -> Vec<f64> {
        Vec::new()
    }
    fn param_block(&self, _: &BTreeMap<String, f64>, _: f64) -> Vec<f32> {
        Vec::new()
    }
    fn block_len(&self) -> usize {
        0
    }
    fn wgsl(&self) -> Option<&'static str> {
        Some(include_str!("../shaders/poisson.wgsl"))
    }
    fn rate_driven(&self) -> bool {
        true
    }
}
