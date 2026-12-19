//! Leaky integrate-and-fire neuron with exponentially decaying synaptic currents (as NEST `iaf_psc_exp`).

use super::{MV, NeuronModel, POS, ParamSpec, p, pd};
use std::collections::BTreeMap;

pub struct Lif;

const PARAMS: &[ParamSpec] = &[
    p("C_m", "pF", POS, 1e6),
    p("tau_m", "ms", POS, 1e4),
    p("E_L", "mV", MV.0, MV.1),
    p("V_th", "mV", MV.0, MV.1),
    p("V_reset", "mV", MV.0, MV.1),
    p("t_ref", "ms", 0.0, 1e3),
    p("tau_syn_ex", "ms", POS, 1e4),
    p("tau_syn_in", "ms", POS, 1e4),
    pd("I_e", "pA", -1e6, 1e6, 0.0),
];

impl NeuronModel for Lif {
    fn name(&self) -> &'static str {
        "lif"
    }
    fn params(&self) -> &'static [ParamSpec] {
        PARAMS
    }
    fn receptors(&self) -> &'static [&'static str] {
        &["ex", "in"]
    }
    fn weight_unit(&self) -> &'static str {
        "pA"
    }
    fn state_vars(&self) -> &'static [&'static str] {
        &["V_m", "I_ex", "I_in", "refr"]
    }
    fn check(&self, p: &BTreeMap<String, f64>) -> Vec<String> {
        let mut errs = Vec::new();
        if p["V_reset"] >= p["V_th"] {
            errs.push("V_reset must be below V_th".into());
        }
        // shortcut: equal time constants rejected instead of using the limit propagator, add the limit form if a model needs it
        for s in ["tau_syn_ex", "tau_syn_in"] {
            if (p["tau_m"] - p[s]).abs() <= 1e-6 {
                errs.push(format!("{s} must differ from tau_m"));
            }
        }
        errs
    }
    fn default_state(&self, p: &BTreeMap<String, f64>) -> Vec<f64> {
        vec![p["E_L"], 0.0, 0.0, 0.0]
    }
    /// Exact-integration propagators (Rotter & Diesmann 1999), then E_L, V_th, V_reset, refractory steps, I_e.
    fn param_block(&self, p: &BTreeMap<String, f64>, dt: f64) -> Vec<f32> {
        let (c, tm) = (p["C_m"], p["tau_m"]);
        let p22 = (-dt / tm).exp();
        let p11 = |ts: f64| (-dt / ts).exp();
        let p21 = |ts: f64| tm * ts / (c * (ts - tm)) * (p11(ts) - p22);
        let (te, ti) = (p["tau_syn_ex"], p["tau_syn_in"]);
        [
            p22,
            p11(te),
            p11(ti),
            p21(te),
            p21(ti),
            tm / c * (1.0 - p22),
            p["E_L"],
            p["V_th"],
            p["V_reset"],
            (p["t_ref"] / dt).round(),
            p["I_e"],
        ]
        .map(|x| x as f32)
        .to_vec()
    }
    fn block_len(&self) -> usize {
        11
    }
    fn wgsl(&self) -> Option<&'static str> {
        Some(include_str!("../shaders/lif.wgsl"))
    }
}
