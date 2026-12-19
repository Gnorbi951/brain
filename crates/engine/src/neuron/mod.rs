//! Neuron models. Each model is one GPU kernel behind the [`NeuronModel`] interface, so a new model
//! (for example a Hodgkin–Huxley-style cell) is added here without touching the rest of the engine.

use std::collections::BTreeMap;

mod adex;
mod lif;
mod poisson;

/// One model parameter: its unit and allowed range (inclusive). `default` is used when a model file leaves
/// it out; such a value is listed in the provenance with status `assumption`.
pub struct ParamSpec {
    pub name: &'static str,
    pub unit: &'static str,
    pub min: f64,
    pub max: f64,
    pub default: Option<f64>,
}

/// A point-neuron model.
pub trait NeuronModel: Sync {
    /// `"lif"`, `"adex"` or `"poisson"`.
    fn name(&self) -> &'static str;
    fn params(&self) -> &'static [ParamSpec];
    /// Ring-buffer input channels, in order.
    fn receptors(&self) -> &'static [&'static str];
    /// Unit of synaptic weights onto this model: `"pA"` or `"nS"`.
    fn weight_unit(&self) -> &'static str;
    /// State variables in the order of the SoA state buffer.
    fn state_vars(&self) -> &'static [&'static str];
    /// Rules between parameters, for example `V_reset < V_th`. One message per broken rule.
    fn check(&self, p: &BTreeMap<String, f64>) -> Vec<String>;
    /// Initial value of each state variable before `init` overrides: `V_m = E_L`, everything else 0.
    fn default_state(&self, p: &BTreeMap<String, f64>) -> Vec<f64>;
    /// The population's parameter block for the GPU kernel (`block_len()` floats).
    fn param_block(&self, p: &BTreeMap<String, f64>, dt_ms: f64) -> Vec<f32>;
    fn block_len(&self) -> usize;
    /// WGSL source of the update kernel (entry point `update`), or `None` while the model has no kernel.
    fn wgsl(&self) -> Option<&'static str>;
    /// True for spike sources whose rates are set from the CPU ([`crate::Sim::set_rates`]).
    fn rate_driven(&self) -> bool {
        false
    }
}

/// The model registered under `name`.
pub fn model_by_name(name: &str) -> Option<&'static dyn NeuronModel> {
    match name {
        "lif" => Some(&lif::Lif),
        "adex" => Some(&adex::Adex),
        "poisson" => Some(&poisson::Poisson),
        _ => None,
    }
}

const POS: f64 = f64::MIN_POSITIVE;
const MV: (f64, f64) = (-200.0, 100.0);

const fn p(name: &'static str, unit: &'static str, min: f64, max: f64) -> ParamSpec {
    ParamSpec {
        name,
        unit,
        min,
        max,
        default: None,
    }
}

const fn pd(name: &'static str, unit: &'static str, min: f64, max: f64, default: f64) -> ParamSpec {
    ParamSpec {
        name,
        unit,
        min,
        max,
        default: Some(default),
    }
}
