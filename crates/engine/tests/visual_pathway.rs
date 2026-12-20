//! Visual-pathway scenarios: fast Session tests on the tiny fixture model, a fast build test of the POC model,
//! and slow scenario tests of the POC model
//! (`cargo test --release -p brain_engine --test visual_pathway -- --ignored`).

use brain_engine::build::PopInfo;
use brain_engine::session::Session;
use brain_engine::stim::Bar;
use brain_engine::{
    BatchResult, Network, RecordSpec, SimOptions, SpikeRecord, build, load_model, readout,
};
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
    pop_rate(r, net, net.pop_index(pop).unwrap(), from, to)
}

fn pop_rate(r: &BatchResult, net: &Network, p: u16, from: u32, to: u32) -> f64 {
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

// ---------- the POC model ----------

const PINNED: [&str; 25] = [
    "ret_on_contra",
    "ret_off_contra",
    "ret_on_ipsi",
    "ret_off_ipsi",
    "lgn_relay",
    "lgn_inter",
    "trn",
    "v1_l23e",
    "v1_l23i",
    "v1_l4e",
    "v1_l4i",
    "v1_l5e",
    "v1_l5i",
    "v1_l6e",
    "v1_l6i",
    "v2_e",
    "v2_i",
    "mt_e",
    "mt_i",
    "it_e",
    "it_i",
    "spl_e",
    "spl_i",
    "sc_e",
    "sc_i",
];

#[test]
fn visual_pathway_model_builds() {
    let model = load_model(&repo("models/visual_pathway.toml")).unwrap(); // loading checks every number is sourced
    let names: Vec<&str> = model.populations.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, PINNED);
    let regions = ["retina", "LGN", "TRN", "V1", "V2", "MT", "IT", "SPL", "SC"];
    assert!(
        model
            .populations
            .iter()
            .all(|p| regions.contains(&p.region.as_str()))
    );
    let total: u32 = model.populations.iter().map(|p| p.n).sum();
    assert!(
        (total as f64 / 50_598.0 - 1.0).abs() <= 0.1,
        "{total} neurons"
    );
    assert!(model.populations.iter().all(|p| p.represents > 0.0));
    let net = build(&model).unwrap();
    assert_eq!(net.n_total(), total);
}

// ---------- slow scenarios on the POC model ----------

/// Spontaneous model time before a flash, as in `examples/report.rs`.
const SPONT_MS: u32 = 3000;

fn pathway(seed: u64) -> Session {
    let mut model = load_model(&repo("models/visual_pathway.toml")).unwrap();
    model.seed = seed;
    let net = build(&model).unwrap();
    let opts = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::All,
            probes: vec![],
        },
        ..Default::default()
    };
    Session::new(model, net, opts).unwrap()
}

fn steps_per_ms(s: &Session) -> u32 {
    (1.0 / s.net.dt_ms).round() as u32
}

/// The report's bar: 4° wide, as tall as the 10° patch, 200 ms.
fn bar(az: f32) -> Bar {
    Bar {
        az_deg: az,
        el_deg: 0.0,
        width_deg: 4.0,
        length_deg: 10.0,
        orientation_deg: 0.0,
        contrast: 1.0,
        duration_ms: 200.0,
    }
}

/// Mean and sd of population `p`'s rate (Hz) over consecutive windows of `w` steps in [from, to).
fn window_stats(r: &BatchResult, net: &Network, p: u16, from: u32, to: u32, w: u32) -> (f64, f64) {
    let rates: Vec<f64> = (from..to)
        .step_by(w as usize)
        .map(|a| pop_rate(r, net, p, a, a + w))
        .collect();
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    let var = rates.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (rates.len() - 1) as f64;
    (mean, var.sqrt())
}

fn cortical(p: &PopInfo) -> bool {
    ["V1", "V2", "MT", "IT", "SPL"].contains(&p.region.as_str())
}

/// The tuning acceptance's spontaneous-rate range (the same table as `examples/report.rs`).
fn rate_range(p: &PopInfo) -> Option<(f64, f64)> {
    match () {
        _ if cortical(p) && p.name.ends_with('e') => Some((0.5, 8.0)),
        _ if cortical(p) => Some((2.0, 30.0)),
        _ if p.name == "lgn_relay" => Some((5.0, 25.0)),
        _ if p.name == "trn" => Some((5.0, 30.0)),
        _ => None,
    }
}

#[test]
#[ignore = "slow: layer 5"]
fn bar_right_field_drives_left_pathway_left_field_does_not() {
    for (az, right) in [(5.0, true), (-5.0, false)] {
        let mut s = pathway(1);
        let k = steps_per_ms(&s);
        let spont = s.run(SPONT_MS * k).unwrap();
        s.flash(bar(az));
        let evoked = s.run(200 * k).unwrap();
        for (p, info) in s.net.pops.iter().enumerate() {
            let (mean, sd) =
                window_stats(&spont, &s.net, p as u16, 1000 * k, SPONT_MS * k, 100 * k);
            let resp = pop_rate(&evoked, &s.net, p as u16, 50 * k, 150 * k);
            if right && ["lgn_relay", "v1_l4e"].contains(&info.name.as_str()) {
                assert!(
                    resp >= 1.5 * mean,
                    "az {az}: {} {resp:.2} Hz vs baseline {mean:.2} Hz",
                    info.name
                );
            }
            if !right {
                assert!(
                    (resp - mean).abs() <= 3.0 * sd,
                    "az {az}: {} {resp:.2} Hz vs baseline {mean:.2} ± {sd:.2} Hz",
                    info.name
                );
            }
        }
    }
}

#[test]
#[ignore = "slow: layer 5"]
fn latencies_ordered_and_in_published_ranges() {
    const ORDER: [(&str, &str); 6] = [
        ("ret_on_contra", "lgn_relay"),
        ("lgn_relay", "v1_l4e"),
        ("v1_l4e", "v1_l23e"),
        ("v1_l23e", "v2_e"),
        ("v1_l23e", "mt_e"),
        ("v2_e", "it_e"),
    ];
    for seed in 1..=3 {
        let mut s = pathway(seed);
        let k = steps_per_ms(&s);
        s.run(SPONT_MS * k).unwrap();
        s.flash(bar(5.0));
        s.run(500 * k).unwrap();
        let lat = s.latencies();
        assert_eq!(s.model.latency_windows.len(), 7);
        for w in &s.model.latency_windows {
            let l = lat[w.pop as usize];
            assert!(
                l.is_some_and(|l| (w.lo_ms..=w.hi_ms).contains(&(l as f64))),
                "seed {seed}: {} latency {l:?} ms outside {}–{} ms",
                s.net.pops[w.pop as usize].name,
                w.lo_ms,
                w.hi_ms
            );
        }
        let at = |n: &str| lat[s.net.pop_index(n).unwrap() as usize].unwrap();
        for (a, b) in ORDER {
            assert!(
                at(a) < at(b),
                "seed {seed}: {a} {} ms not before {b} {} ms",
                at(a),
                at(b)
            );
        }
    }
}

#[test]
#[ignore = "slow: layer 5"]
fn v1_patch_follows_bar() {
    let mut centres = Vec::new();
    for az in [3.0f32, 8.0] {
        let mut s = pathway(1);
        let k = steps_per_ms(&s);
        let spont = s.run(SPONT_MS * k).unwrap();
        s.flash(bar(az));
        let evoked = s.run(200 * k).unwrap();
        let p = s.net.pop_index("v1_l4e").unwrap();
        let pos = s.net.pops[p as usize].positions.as_ref().unwrap();
        // weight = spikes in 50–150 ms minus the spontaneous expectation, which is uniform over the patch
        let expected = pop_rate(&spont, &s.net, p, 1000 * k, SPONT_MS * k) * 0.1;
        let (lo, hi) = (
            evoked.first_step + 50 * k as u64,
            evoked.first_step + 150 * k as u64,
        );
        let mut counts = vec![0u32; pos.len()];
        for sp in evoked
            .spikes
            .iter()
            .filter(|sp| sp.id.population == p && (lo..hi).contains(&sp.step))
        {
            counts[sp.id.index as usize] += 1;
        }
        let (num, den) = counts.iter().zip(pos).fold((0.0, 0.0), |(n, d), (&c, xy)| {
            let w = c as f64 - expected;
            (n + w * xy[0] as f64, d + w)
        });
        let centre = num / den;
        assert!(
            (centre - az as f64).abs() <= 1.5,
            "bar at {az}°: v1_l4e response centred at {centre:.2}°"
        );
        centres.push(centre);
    }
    assert!(centres[1] - centres[0] >= 3.0, "{centres:?}");
}

#[test]
#[ignore = "slow: layer 5"]
fn spontaneous_stable_10s() {
    let mut s = pathway(1);
    let k = steps_per_ms(&s);
    // 0.5 s to settle from the initial state (the tuning window also starts at 0.5 s), then ten 1 s windows
    let r = s.run(10_500 * k).unwrap();
    for w in 0..10 {
        let (from, to) = ((500 + w * 1000) * k, (1500 + w * 1000) * k);
        for (p, info) in s.net.pops.iter().enumerate() {
            let rate = pop_rate(&r, &s.net, p as u16, from, to);
            assert!(rate <= 50.0, "window {w}: {} {rate:.2} Hz", info.name);
            if let Some((lo, hi)) = rate_range(info) {
                assert!(
                    (lo..=hi).contains(&rate),
                    "window {w}: {} {rate:.2} Hz outside {lo}–{hi}",
                    info.name
                );
            }
        }
    }
    // the CV needs several intervals per neuron, so it is judged over the whole 10 s
    let stats = readout::spike_stats(&r, &s.net, 500 * k, 10_500 * k);
    for (p, info) in s.net.pops.iter().enumerate() {
        if cortical(info) && info.name.ends_with('e') {
            assert!(
                stats[p].1.is_some_and(|cv| cv >= 0.5),
                "{} CV {:?}",
                info.name,
                stats[p].1
            );
        }
    }
}
