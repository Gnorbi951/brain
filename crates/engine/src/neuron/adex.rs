//! Adaptive exponential integrate-and-fire neuron (Brette & Gerstner 2005) with conductance-based
//! AMPA, NMDA (Mg²⁺ block, Jahr & Stevens 1990), GABA-A and GABA-B synapses.

use super::{MV, NeuronModel, POS, ParamSpec, p, pd};
use std::collections::BTreeMap;

pub struct Adex;

const PARAMS: &[ParamSpec] = &[
    p("C_m", "pF", POS, 1e6),
    p("g_L", "nS", POS, 1e5),
    p("E_L", "mV", MV.0, MV.1),
    p("V_T", "mV", MV.0, MV.1),
    p("Delta_T", "mV", POS, 100.0),
    p("V_reset", "mV", MV.0, MV.1),
    p("V_peak", "mV", MV.0, MV.1),
    p("t_ref", "ms", 0.0, 1e3),
    p("a", "nS", -1e4, 1e4),
    p("b", "pA", -1e6, 1e6),
    p("tau_w", "ms", POS, 1e5),
    pd("I_e", "pA", -1e6, 1e6, 0.0),
    p("E_ampa", "mV", MV.0, MV.1),
    p("tau_ampa", "ms", POS, 1e4),
    p("E_nmda", "mV", MV.0, MV.1),
    p("tau_nmda_rise", "ms", POS, 1e4),
    p("tau_nmda_decay", "ms", POS, 1e4),
    pd("mg_mM", "mM", 0.0, 100.0, 1.0),
    p("E_gaba_a", "mV", MV.0, MV.1),
    p("tau_gaba_a", "ms", POS, 1e4),
    p("E_gaba_b", "mV", MV.0, MV.1),
    p("tau_gaba_b_rise", "ms", POS, 1e4),
    p("tau_gaba_b_decay", "ms", POS, 1e4),
];

impl NeuronModel for Adex {
    fn name(&self) -> &'static str {
        "adex"
    }
    fn params(&self) -> &'static [ParamSpec] {
        PARAMS
    }
    fn receptors(&self) -> &'static [&'static str] {
        &["ampa", "nmda", "gaba_a", "gaba_b"]
    }
    fn weight_unit(&self) -> &'static str {
        "nS"
    }
    fn state_vars(&self) -> &'static [&'static str] {
        &[
            "V_m", "w", "g_ampa", "g_nmda", "h_nmda", "g_gaba_a", "g_gaba_b", "h_gaba_b", "refr",
        ]
    }
    fn check(&self, p: &BTreeMap<String, f64>) -> Vec<String> {
        let mut errs = Vec::new();
        if p["V_reset"] >= p["V_peak"] {
            errs.push("V_reset must be below V_peak".into());
        }
        if p["V_T"] >= p["V_peak"] {
            errs.push("V_T must be below V_peak".into());
        }
        for r in ["nmda", "gaba_b"] {
            if p[&format!("tau_{r}_rise")] >= p[&format!("tau_{r}_decay")] {
                errs.push(format!("tau_{r}_rise must be shorter than tau_{r}_decay"));
            }
        }
        errs
    }
    fn default_state(&self, p: &BTreeMap<String, f64>) -> Vec<f64> {
        let mut s = vec![0.0; 9];
        s[0] = p["E_L"];
        s
    }
    fn param_block(&self, _: &BTreeMap<String, f64>, _: f64) -> Vec<f32> {
        Vec::new()
    }
    fn block_len(&self) -> usize {
        0
    }
    fn wgsl(&self) -> Option<&'static str> {
        None
    }
}
