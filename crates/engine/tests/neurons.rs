//! AdEx kernel against Brian2 reference traces (validation/adex_traces.py).

use brain_engine::testing::{adex, mg_block_gpu, model, poisson, proj};
use brain_engine::{
    BatchResult, Network, NeuronId, RecordSpec, Sim, SimOptions, SpikeRecord, build, parse_model,
};
use serde_json::Value;

fn net(text: &str) -> Network {
    build(&parse_model(text).unwrap()).unwrap()
}

fn id(net: &Network, pop: &str) -> NeuronId {
    NeuronId {
        partition: 0,
        population: net.pop_index(pop).unwrap(),
        index: 0,
    }
}

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn concat(batches: &[BatchResult], probe: usize, var: &str) -> Vec<f32> {
    batches.iter().flat_map(|b| b.probe(probe, var)).collect()
}

#[test]
fn adex_step_matches_brian2() {
    let fx = fixture("adex_step.json");
    let n = net(&model(1, &[adex("A", 1, ", I_e = 800.0")]));
    let o = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::All,
            probes: vec![id(&n, "A")],
        },
        ..Default::default()
    };
    let r = Sim::new(&n, o).unwrap().run(5000).unwrap();
    let want: Vec<i64> = fx["spike_steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    let got: Vec<i64> = r.spikes.iter().map(|s| s.step as i64).collect();
    assert_eq!(
        got.len(),
        want.len(),
        "spike steps: engine {got:?}, Brian2 {want:?}"
    );
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 2, "spike at step {g}, Brian2 {w}");
    }
    let v = r.probe(0, "V_m");
    let ref_v = floats(&fx["V"]);
    let near_spike = |s: i64| got.iter().chain(&want).any(|&t| s >= t && s <= t + 10);
    let (mut sq, mut k) = (0.0, 0);
    for s in (0..5000).filter(|&s| !near_spike(s as i64)) {
        sq += (v[s] as f64 - ref_v[s]).powi(2);
        k += 1;
    }
    let rmse = (sq / k as f64).sqrt();
    assert!(rmse < 1.0, "V RMSE {rmse} mV");
}

#[test]
fn receptor_traces_match_brian2() {
    let fx = fixture("adex_receptors.json");
    let names = ["ampa", "nmda", "gaba_a", "gaba_b"];
    let mut parts = vec![poisson("P", 1, "")];
    for r in names {
        let t = format!("T_{r}");
        parts.push(
            adex(&t, 1, "")
                .replace("E_L = -70.6", "E_L = -60.0")
                .replace("a = 4.0", "a = 0.0")
                .replace("b = 80.5", "b = 0.0"),
        );
        parts.push(proj(
            "P",
            &t,
            r,
            "{ kind = \"fixed_indegree\", k = 1 }",
            "{ mean = 1.0, sd = 0.0 }",
            "{ mean = 1.0, sd = 0.0 }",
        ));
    }
    let n = net(&model(2, &parts));
    let probes: Vec<NeuronId> = names.iter().map(|r| id(&n, &format!("T_{r}"))).collect();
    let o = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::None,
            probes,
        },
        ..Default::default()
    };
    let mut sim = Sim::new(&n, o).unwrap();
    let p = n.pop_index("P").unwrap();
    // The source fires in step 91; with a 1.0 ms (10-step) delay the input arrives in step 101.
    let a = sim.run(91).unwrap();
    sim.set_rates(p, &[f32::INFINITY]).unwrap();
    let b = sim.run(1).unwrap();
    sim.set_rates(p, &[0.0]).unwrap();
    let c = sim.run(2908).unwrap();
    let batches = [a, b, c];
    for (j, r) in names.iter().enumerate() {
        let g = concat(&batches, j, &format!("g_{r}"));
        let v = concat(&batches, j, "V_m");
        let ref_g = floats(&fx["receptors"][r]["g"]);
        let ref_v = floats(&fx["receptors"][r]["V"]);
        assert!(g[..101].iter().all(|&x| x == 0.0), "{r}: g before step 101");
        assert!(g[101] > 0.0, "{r}: g at step 101");
        let peak = ref_g.iter().cloned().fold(0.0, f64::max);
        let g_err = g
            .iter()
            .zip(&ref_g)
            .map(|(a, b)| (*a as f64 - b).abs())
            .fold(0.0, f64::max);
        let v_err = v
            .iter()
            .zip(&ref_v)
            .map(|(a, b)| (*a as f64 - b).abs())
            .fold(0.0, f64::max);
        assert!(
            g_err <= 1e-3 * peak,
            "{r}: g max error {g_err} nS (peak {peak})"
        );
        assert!(v_err <= 0.05, "{r}: V max error {v_err} mV");
        for o in names.iter().filter(|o| *o != r) {
            assert!(
                concat(&batches, j, &format!("g_{o}"))
                    .iter()
                    .all(|&x| x == 0.0),
                "{r} target: g_{o} moved"
            );
        }
    }
}

#[test]
fn nmda_block_matches_jahr_stevens() {
    let v: Vec<f32> = (-100..=60).map(|x| x as f32).collect();
    for mg in [1.0f32, 2.0] {
        let got = mg_block_gpu(&v, mg).unwrap();
        for (x, b) in v.iter().zip(got) {
            let want = 1.0 / (1.0 + (-0.062 * *x as f64).exp() * mg as f64 / 3.57);
            let rel = (b as f64 - want).abs() / want;
            assert!(
                rel <= 1e-5,
                "V {x} mV, Mg {mg} mM: {b} vs {want} (rel {rel})"
            );
        }
    }
}

#[test]
fn adex_huge_input_stays_finite() {
    let n = net(&model(
        3,
        &[
            poisson("P", 1, ""),
            adex("T", 1, ""),
            proj(
                "P",
                "T",
                "ampa",
                "{ kind = \"fixed_indegree\", k = 1 }",
                "{ mean = 1e4, sd = 0.0 }",
                "{ mean = 0.1, sd = 0.0 }",
            ),
        ],
    ));
    let t = id(&n, "T");
    let o = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::Neurons(vec![t]),
            probes: vec![t],
        },
        ..Default::default()
    };
    let mut sim = Sim::new(&n, o).unwrap();
    sim.set_rates(n.pop_index("P").unwrap(), &[f32::INFINITY])
        .unwrap();
    let r = sim.run(1000).unwrap();
    for var in [
        "V_m", "w", "g_ampa", "g_nmda", "h_nmda", "g_gaba_a", "g_gaba_b", "h_gaba_b", "refr",
    ] {
        assert!(
            r.probe(0, var).iter().all(|x| x.is_finite()),
            "{var} not finite"
        );
    }
    assert!(!r.spikes.is_empty());
}
