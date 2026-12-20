//! Tuning report for a scenario model: `cargo run --release -p brain_engine --example report -- <model.toml> [--seed N]`.
//!
//! Spontaneous activity over 0.5–2.5 s (rate and CV of the ISI per population), then a bar at azimuth 5°
//! flashed at 3.0 s: onset latency, its published window, and the peak rate in 10 ms bins.

use brain_engine::session::Session;
use brain_engine::stim::Bar;
use brain_engine::{RecordSpec, SimOptions, SpikeRecord, build, load_model, readout};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() == 2 || (args.len() == 4 && args[2] == "--seed"),
        "usage: report <model.toml> [--seed N]"
    );
    let mut model = load_model(Path::new(&args[1]))?;
    if args.len() == 4 {
        model.seed = args[3].parse()?;
    }
    let net = build(&model)?;
    let opts = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::All,
            probes: vec![],
        },
        ..Default::default()
    };
    let mut s = Session::new(model, net, opts)?;
    let spont = s.run(30_000)?;
    let stats = readout::spike_stats(&spont, &s.net, 5_000, 25_000);
    s.flash(Bar {
        az_deg: 5.0,
        el_deg: 0.0,
        width_deg: 4.0,
        length_deg: 10.0,
        orientation_deg: 0.0,
        contrast: 1.0,
        duration_ms: 200.0,
    });
    let evoked = s.run(5_000)?;
    let latencies = s.latencies();

    println!(
        "{} (seed {}) on {}",
        s.model.name,
        s.model.seed,
        s.adapter_name()
    );
    println!(
        "{:15} {:7} {:>8} {:>6} {:>9} {:>13} {:>9}",
        "population", "region", "rate Hz", "CV", "latency", "window", "peak Hz"
    );
    let mut problems = Vec::new();
    for (i, p) in s.net.pops.iter().enumerate() {
        let (rate, cv) = stats[i];
        let peak = (0..30)
            .map(|b| {
                (b * 100..(b + 1) * 100)
                    .map(|st| evoked.count(st, i as u16) as f64)
                    .sum::<f64>()
                    / (p.n as f64 * 0.01)
            })
            .fold(0.0, f64::max);
        let window = s.model.latency_windows.iter().find(|w| w.pop as usize == i);
        let lat = latencies[i].map_or("-".into(), |l| format!("{l:.0} ms"));
        let win = window.map_or(String::new(), |w| {
            format!("{:.0}–{:.0} ms", w.lo_ms, w.hi_ms)
        });
        let cv_txt = cv.map_or("-".into(), |c| format!("{c:.2}"));
        println!(
            "{:15} {:7} {rate:8.2} {cv_txt:>6} {lat:>9} {win:>13} {peak:9.1}",
            p.name, p.region
        );

        let cortical = ["V1", "V2", "MT", "IT", "SPL"].contains(&p.region.as_str());
        let exc = p.name.ends_with('e') && p.region != "retina";
        let range = match () {
            _ if cortical && exc => Some((0.5, 8.0)),
            _ if cortical => Some((2.0, 30.0)),
            _ if p.name == "lgn_relay" => Some((5.0, 25.0)),
            _ if p.name == "trn" => Some((5.0, 30.0)),
            _ => None,
        };
        if let Some((lo, hi)) = range
            && !(lo..=hi).contains(&rate)
        {
            problems.push(format!("{} rate {rate:.2} Hz outside {lo}–{hi}", p.name));
        }
        if rate > 50.0 {
            problems.push(format!("{} above 50 Hz", p.name));
        }
        if cortical && exc && cv.is_none_or(|c| c < 0.5) {
            problems.push(format!("{} CV {cv_txt} below 0.5", p.name));
        }
        if let Some(w) = window {
            match latencies[i] {
                Some(l) if (w.lo_ms..=w.hi_ms).contains(&(l as f64)) => {}
                _ => problems.push(format!("{} latency {lat} outside {win}", p.name)),
            }
        }
    }
    let at = |n: &str| {
        s.net
            .pop_index(n)
            .and_then(|i| latencies[i as usize])
            .unwrap_or(f32::NAN)
    };
    let order = [
        ("ret_on_contra", "lgn_relay"),
        ("lgn_relay", "v1_l4e"),
        ("v1_l4e", "v1_l23e"),
        ("v1_l23e", "v2_e"),
        ("v1_l23e", "mt_e"),
        ("v2_e", "it_e"),
    ];
    for (a, b) in order {
        if at(a).partial_cmp(&at(b)) != Some(std::cmp::Ordering::Less) {
            problems.push(format!(
                "latency order: {a} ({}) not before {b} ({})",
                at(a),
                at(b)
            ));
        }
    }
    if problems.is_empty() {
        println!("tuning acceptance: PASS");
    } else {
        println!("tuning acceptance: {} problem(s)", problems.len());
        problems.iter().for_each(|p| println!("  - {p}"));
    }
    Ok(())
}
