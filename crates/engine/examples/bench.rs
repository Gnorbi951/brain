//! Speed benchmark: `cargo run --release -p brain_engine --example bench -- <model.toml> <sim_ms>`.
//!
//! Prints the adapter, network size, build time (network construction plus GPU upload), wall time and
//! real-time factor (simulated ms ÷ wall ms; above 1 is faster than real time). Appends a row to
//! bench/results.csv and compares it with the previous row for the same model and adapter.

use brain_engine::{Sim, SimOptions, build, load_model};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

const CSV: &str = "bench/results.csv";
const HEADER: &str = "date,commit,adapter,model,neurons,synapses,build_s,sim_ms,wall_s,rtf";

// shortcut: date and commit come from the `date` and `git` commands, fine on Linux/macOS; replace for Windows.
fn shell(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: bench <model.toml> <sim_ms>");
    let sim_ms: f64 = args[2].parse()?;
    anyhow::ensure!(sim_ms > 0.0, "sim_ms must be positive");

    let t = Instant::now();
    let model = load_model(Path::new(&args[1]))?;
    let net = build(&model)?;
    let mut sim = Sim::new(&net, SimOptions::default())?;
    let build_s = t.elapsed().as_secs_f64();

    let steps = (sim_ms / net.dt_ms).round() as u32;
    let t = Instant::now();
    sim.run(steps)?;
    let wall_s = t.elapsed().as_secs_f64();
    let rtf = sim_ms / (wall_s * 1000.0);

    let adapter = sim.adapter_name().replace(',', ";");
    println!("adapter   {adapter}");
    println!(
        "model     {} ({} neurons, {} synapses)",
        model.name,
        net.n_total(),
        net.n_synapses()
    );
    println!("build     {build_s:.2} s");
    println!("simulate  {sim_ms} ms in {wall_s:.2} s  →  real-time factor {rtf:.3}");

    let row = format!(
        "{},{},{adapter},{},{},{},{build_s:.3},{sim_ms},{wall_s:.3},{rtf:.4}",
        shell("date", &["-u", "+%F"]),
        shell("git", &["rev-parse", "--short", "HEAD"]),
        model.name,
        net.n_total(),
        net.n_synapses()
    );
    let old = std::fs::read_to_string(CSV).unwrap_or_default();
    let prev = old.lines().rev().find(|l| {
        let f: Vec<&str> = l.split(',').collect();
        f.len() == 10 && f[2] == adapter && f[3] == model.name
    });
    if let Some(rtf_old) = prev.and_then(|l| l.rsplit(',').next()?.parse::<f64>().ok()) {
        println!(
            "previous  real-time factor {rtf_old:.3}  ({:+.1}%)",
            (rtf / rtf_old - 1.0) * 100.0
        );
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(CSV)?;
    if old.is_empty() {
        writeln!(f, "{HEADER}")?;
    }
    writeln!(f, "{row}")?;
    Ok(())
}
