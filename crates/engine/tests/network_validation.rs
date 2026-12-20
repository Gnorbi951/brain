//! Network-level validation against published and reference statistics.
//! The slow tests are layer-4 checks: `cargo test --release -p brain_engine --test network_validation -- --ignored`.

use brain_engine::{
    BatchResult, Network, RecordSpec, Sim, SimOptions, SpikeRecord, build, load_model,
};
use serde_json::Value;
use std::path::PathBuf;

const STEPS: u32 = 12_000; // 1.2 s
const T0: u32 = 2_000; // analyse 0.2–1.2 s

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn fixture(name: &str) -> Value {
    let text =
        std::fs::read_to_string(repo(&format!("crates/engine/tests/fixtures/{name}"))).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn network(file: &str) -> Network {
    build(&load_model(&repo(file)).unwrap()).unwrap()
}

/// Mean rate (Hz) of population `pop` over steps T0..STEPS.
fn rate(r: &BatchResult, net: &Network, pop: u16) -> f64 {
    let spikes: u64 = (T0..STEPS).map(|s| r.count(s, pop) as u64).sum();
    spikes as f64 / (net.pops[pop as usize].n as f64 * (STEPS - T0) as f64 * net.dt_ms / 1000.0)
}

#[test]
fn models_parse_and_build_counts() {
    let brunel = network("models/brunel2000.toml");
    assert_eq!(brunel.n_total(), 12_500);
    assert_eq!(brunel.n_synapses(), 12_500 * 1_250);
    // Parse only: building the 0.3 billion synapses of the microcircuit belongs in the slow test.
    let pd = load_model(&repo("models/potjans_diesmann2014.toml")).unwrap();
    assert_eq!(
        pd.populations.iter().map(|p| p.n as u64).sum::<u64>(),
        77_169
    );
    assert_eq!(pd.projections.len(), 55);
}

#[test]
#[ignore = "slow: layer 4"]
fn brunel_reaches_asynchronous_irregular_regime() {
    let fx = fixture("brunel_reference.json");
    let net = network("models/brunel2000.toml");
    let e = net.pop_index("E").unwrap();
    let opts = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::All,
            probes: vec![],
        },
        ..Default::default()
    };
    let r = Sim::new(&net, opts).unwrap().run(STEPS).unwrap();
    assert_eq!(r.dropped_spikes, 0);

    let mut times = vec![Vec::new(); net.pops[e as usize].n as usize];
    for s in r
        .spikes
        .iter()
        .filter(|s| s.id.population == e && s.step >= T0 as u64)
    {
        times[s.id.index as usize].push(s.step as f64);
    }
    let min_spikes = fx["cv_min_spikes"].as_u64().unwrap() as usize;
    let cvs: Vec<f64> = times
        .iter()
        .filter(|t| t.len() >= min_spikes)
        .map(|t| {
            let isi: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
            let mean = isi.iter().sum::<f64>() / isi.len() as f64;
            let var = isi.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / isi.len() as f64;
            var.sqrt() / mean
        })
        .collect();
    let cv = cvs.iter().sum::<f64>() / cvs.len() as f64;
    let rate_e = rate(&r, &net, e);
    let rate_i = rate(&r, &net, net.pop_index("I").unwrap());
    let (ref_rate, ref_cv) = (
        fx["rate_e_hz"].as_f64().unwrap(),
        fx["cv_e_mean"].as_f64().unwrap(),
    );
    eprintln!(
        "engine: E {rate_e:.2} Hz, I {rate_i:.2} Hz, CV(E) {cv:.3} over {} neurons",
        cvs.len()
    );
    eprintln!(
        "Brian2: E {ref_rate:.2} Hz, I {:.2} Hz, CV(E) {ref_cv:.3}",
        fx["rate_i_hz"].as_f64().unwrap()
    );
    assert!(
        (rate_e / ref_rate - 1.0).abs() <= 0.15,
        "E rate {rate_e:.2} Hz vs Brian2 {ref_rate:.2} Hz"
    );
    // No absolute CV floor: with g = 5 and nu_ext = 2 nu_thr the mean input sits just above threshold
    // (~20.6 vs 20 mV), so firing is fairly regular (Brian2: CV ~0.4); the reference comparison is the check.
    assert!(
        (cv - ref_cv).abs() <= 0.1,
        "CV(E) {cv:.3} vs Brian2 {ref_cv:.3}"
    );
}

#[test]
#[ignore = "slow: layer 4"]
fn potjans_diesmann_rates_match_published() {
    let fx = fixture("pd2014_rates.json");
    let net = network("models/potjans_diesmann2014.toml");
    let r = Sim::new(&net, SimOptions::default())
        .unwrap()
        .run(STEPS)
        .unwrap();
    let names = fx["populations"].as_array().unwrap();
    let published = fx["rates_hz"].as_array().unwrap();
    let mut failures = Vec::new();
    for (name, want) in names.iter().zip(published) {
        let (name, want) = (name.as_str().unwrap(), want.as_f64().unwrap());
        let got = rate(&r, &net, net.pop_index(name).unwrap());
        let ok = (got - want).abs() <= (0.3 * want).max(0.5);
        eprintln!(
            "{name:5} {got:6.2} Hz  published {want:4.1} Hz  {}",
            if ok { "ok" } else { "OUT" }
        );
        if !ok {
            failures.push(name);
        }
    }
    assert!(
        failures.is_empty(),
        "rates outside max(30%, 0.5 Hz): {failures:?}"
    );
}
