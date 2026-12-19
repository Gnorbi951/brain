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
    /// Layout documented at the top of `adex.wgsl`. Rates are pre-multiplied by dt; `f` normalises the
    /// dual-exponential receptors so a weight of w nS gives a peak conductance of w nS.
    fn param_block(&self, p: &BTreeMap<String, f64>, dt: f64) -> Vec<f32> {
        let r = |k: &str| dt / p[k];
        [
            dt / p["C_m"],
            p["g_L"],
            p["E_L"],
            p["V_T"],
            p["Delta_T"],
            p["V_reset"],
            p["V_peak"],
            (p["t_ref"] / dt).round(),
            p["a"],
            p["b"],
            r("tau_w"),
            p["I_e"],
            p["E_ampa"],
            r("tau_ampa"),
            p["E_nmda"],
            r("tau_nmda_rise"),
            r("tau_nmda_decay"),
            p["mg_mM"],
            peak_norm(p["tau_nmda_rise"], p["tau_nmda_decay"]),
            p["E_gaba_a"],
            r("tau_gaba_a"),
            p["E_gaba_b"],
            r("tau_gaba_b_rise"),
            r("tau_gaba_b_decay"),
            peak_norm(p["tau_gaba_b_rise"], p["tau_gaba_b_decay"]),
        ]
        .map(|x| x as f32)
        .to_vec()
    }
    fn block_len(&self) -> usize {
        25
    }
    fn wgsl(&self) -> Option<&'static str> {
        Some(include_str!("../shaders/adex.wgsl"))
    }
}

/// 1 / peak of g(t) = τr/(τr−τd)·(e^(−t/τr) − e^(−t/τd)), the response of dg/dt = (h−g)/τd, dh/dt = −h/τr
/// to a unit jump in h; the peak is at t* = τr·τd·ln(τd/τr)/(τd−τr).
fn peak_norm(tr: f64, td: f64) -> f64 {
    let tp = tr * td * (td / tr).ln() / (td - tr);
    1.0 / (tr / (tr - td) * ((-tp / tr).exp() - (-tp / td).exp()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn peak_norm_gives_unit_peak() {
        let (tr, td) = (2.0, 100.0);
        let f = super::peak_norm(tr, td);
        let peak = (0..100_000)
            .map(|i| i as f64 * 0.001)
            .map(|t| f * tr / (tr - td) * ((-t / tr).exp() - (-t / td).exp()))
            .fold(0.0, f64::max);
        assert!((peak - 1.0).abs() < 1e-9, "{peak}");
    }
}
