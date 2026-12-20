//! Visual-pathway scenarios: fast Session tests on the tiny fixture model.

use brain_engine::session::Session;
use brain_engine::stim::Bar;
use brain_engine::{BatchResult, Network, SimOptions, build, load_model};
use std::path::PathBuf;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn tiny() -> Session {
    let model = load_model(&repo("crates/engine/tests/fixtures/tiny_pathway.toml")).unwrap();
    let net = build(&model).unwrap();
    Session::new(model, net, SimOptions::default()).unwrap()
}

/// A bar covering the whole simulated patch (az 0.5–10.5°, el −5–5°) when `az` is 5.5.
fn big_bar(az: f32) -> Bar {
    Bar {
        az_deg: az,
        el_deg: 0.0,
        width_deg: 10.0,
        length_deg: 10.0,
        orientation_deg: 0.0,
        contrast: 1.0,
        duration_ms: 100.0,
    }
}

/// Population rate (Hz) over batch steps [from, to).
fn rate(r: &BatchResult, net: &Network, pop: &str, from: u32, to: u32) -> f64 {
    let p = net.pop_index(pop).unwrap();
    let spikes: u64 = (from..to).map(|s| r.count(s, p) as u64).sum();
    spikes as f64 / (net.pops[p as usize].n as f64 * (to - from) as f64 * net.dt_ms / 1000.0)
}

#[test]
fn session_runs_tiny_pathway() {
    let mut s = tiny();
    let before = s.run(2000).unwrap();
    assert!(!s.flash(big_bar(5.5)).outside_field);
    let after = s.run(1000).unwrap();
    let baseline = rate(&before, &s.net, "lgn_relay", 1000, 2000);
    let response = rate(&after, &s.net, "lgn_relay", 200, 800);
    assert!(
        response > 2.0 * baseline,
        "lgn_relay {response:.1} Hz vs baseline {baseline:.1} Hz"
    );
    assert!((s.t_ms() - 300.0).abs() < 1e-9);
}

#[test]
fn new_flash_restarts_latency_tracking() {
    // The first flash is outside the field, so it changes nothing: if latencies are measured from the second
    // onset they equal those of a session that only saw the second flash.
    let mut twice = tiny();
    twice.run(2000).unwrap();
    assert!(twice.flash(big_bar(-20.0)).outside_field);
    twice.run(300).unwrap();
    twice.flash(big_bar(5.5));
    twice.run(3000).unwrap();
    let mut once = tiny();
    once.run(2300).unwrap();
    once.flash(big_bar(5.5));
    once.run(3000).unwrap();
    let lgn = once.net.pop_index("lgn_relay").unwrap() as usize;
    assert!(once.latencies()[lgn].is_some(), "{:?}", once.latencies());
    assert_eq!(twice.latencies(), once.latencies());
}

#[test]
fn reset_restores_fresh_state() {
    let mut s = tiny();
    s.run(100).unwrap();
    s.flash(big_bar(5.5));
    s.run(200).unwrap();
    s.reset().unwrap();
    assert_eq!(s.t_ms(), 0.0);
    assert!(s.latencies().iter().all(Option::is_none));
    let again = s.run(300).unwrap();
    let fresh = tiny().run(300).unwrap();
    assert_eq!(again.pop_counts, fresh.pop_counts);
}
