//! Layer 3: GPU kernel tests on small networks, using the real kernels.

use brain_engine::philox::philox4x32_10;
use brain_engine::testing::philox_gpu;

#[test]
fn philox_gpu_matches_cpu() {
    let mut ctrs: Vec<[u32; 4]> = (0..4096u32)
        .map(|i| [i, i.wrapping_mul(0x9E37_79B9), !i, i.rotate_left(13)])
        .collect();
    ctrs.push([u32::MAX; 4]);
    ctrs.push([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344]);
    for key in [[0, 0], [u32::MAX, u32::MAX], [0xa4093822, 0x299f31d0]] {
        let gpu = philox_gpu(&ctrs, key).unwrap();
        for (c, g) in ctrs.iter().zip(&gpu) {
            assert_eq!(*g, philox4x32_10(*c, key), "counter {c:x?} key {key:x?}");
        }
    }
}

use brain_engine::fixed::to_fixed;
use brain_engine::testing::{adex, lif, model, proj};
use brain_engine::{
    BatchResult, Network, NeuronId, RecordSpec, Sim, SimOptions, SpikeRecord, build, parse_model,
};

const D10: &str = "{ mean = 1.0, sd = 0.0 }";

fn net(text: &str) -> Network {
    build(&parse_model(text).unwrap()).unwrap()
}

fn id(net: &Network, pop: &str, index: u32) -> NeuronId {
    NeuronId {
        partition: 0,
        population: net.pop_index(pop).unwrap(),
        index,
    }
}

fn opts(spikes: SpikeRecord, probes: Vec<NeuronId>) -> SimOptions {
    SimOptions {
        record: RecordSpec { spikes, probes },
        ..Default::default()
    }
}

fn first_spike_step(r: &BatchResult, net: &Network, pop: &str) -> u64 {
    r.spikes
        .iter()
        .find(|s| s.id.population == net.pop_index(pop).unwrap())
        .expect("no spike")
        .step
}

#[test]
fn lif_constant_current_matches_analytic_rate() {
    let n = net(&model(1, &[lif("A", 1, ", I_e = 500.0", "")]));
    let mut sim = Sim::new(&n, opts(SpikeRecord::All, vec![])).unwrap();
    let r = sim.run(10_000).unwrap();
    assert!(r.spikes.len() > 50, "{} spikes", r.spikes.len());
    let expected = 2.0 + 10.0 * 4f64.ln(); // t_ref + τm·ln(RI / (RI − (V_th − V_reset))), RI = 20 mV
    for w in r.spikes.windows(2) {
        let isi = (w[1].step - w[0].step) as f64 * 0.1;
        assert!(
            (isi - expected).abs() <= 0.1,
            "ISI {isi} ms, analytic {expected} ms"
        );
    }
}

#[test]
fn two_neuron_chain_delivers_at_delay() {
    let n = net(&model(
        2,
        &[
            lif("A", 1, ", I_e = 500.0", ""),
            lif("B", 1, "", "").replace("V_th = -50.0", "V_th = 50.0"),
            proj(
                "A",
                "B",
                "exc",
                "{ kind = \"fixed_indegree\", k = 1 }",
                "{ mean = 100.0, sd = 0.0 }",
                "{ mean = 1.5, sd = 0.0 }",
            ),
        ],
    ));
    let b = id(&n, "B", 0);
    let mut sim = Sim::new(
        &n,
        opts(SpikeRecord::Neurons(vec![id(&n, "A", 0)]), vec![b]),
    )
    .unwrap();
    let r = sim.run(400).unwrap();
    let s_a = first_spike_step(&r, &n, "A") as usize;
    let i_ex = r.probe(0, "I_ex");
    assert!(
        i_ex[..s_a + 15].iter().all(|&x| x == 0.0),
        "input before the delay"
    );
    assert_eq!(i_ex[s_a + 15], 100.0);
}

#[test]
fn all_to_all_sums_exactly() {
    let n = net(&model(
        3,
        &[
            lif("S", 8, ", I_e = 500.0", ""),
            lif("T", 4, "", "").replace("V_th = -50.0", "V_th = 50.0"),
            proj(
                "S",
                "T",
                "exc",
                "{ kind = \"pairwise\", p = 1.0 }",
                "{ mean = 50.0, sd = 20.0 }",
                D10,
            ),
        ],
    ));
    let targets: Vec<NeuronId> = (0..4).map(|i| id(&n, "T", i)).collect();
    let mut sim = Sim::new(&n, opts(SpikeRecord::All, targets)).unwrap();
    let r = sim.run(400).unwrap();
    let s0 = first_spike_step(&r, &n, "S") as usize;
    let fired = r.spikes.iter().filter(|s| s.step == s0 as u64).count();
    assert_eq!(fired, 8, "all sources spike in the same step");
    let t0 = n.pops[1].start;
    for t in 0..4u32 {
        let mut sum = 0i32;
        for pre in 0..8usize {
            for k in n.row_ptr[pre]..n.row_ptr[pre + 1] {
                let (target, w, _, _) = brain_engine::build::unpack_syn(n.syn[k as usize]);
                if target == t0 + t {
                    sum += to_fixed(w, n.scale_exp[0]);
                }
            }
        }
        let expected = sum as f32 * (1.0 / (1u32 << n.scale_exp[0]) as f32);
        assert_eq!(r.probe(t as usize, "I_ex")[s0 + 10], expected, "target {t}");
    }
}

#[test]
fn max_fanin_does_not_overflow() {
    let n = net(&model(
        4,
        &[
            lif("S", 10_000, ", I_e = 500.0", ""),
            lif("T", 1, "", "").replace("V_th = -50.0", "V_th = 50.0"),
            proj(
                "S",
                "T",
                "exc",
                "{ kind = \"fixed_indegree\", k = 10000 }",
                "{ mean = 1000.0, sd = 0.0 }",
                D10,
            ),
        ],
    ));
    let mut sim = Sim::new(
        &n,
        opts(
            SpikeRecord::Neurons(vec![id(&n, "S", 0)]),
            vec![id(&n, "T", 0)],
        ),
    )
    .unwrap();
    let r = sim.run(400).unwrap();
    let s0 = first_spike_step(&r, &n, "S") as usize;
    let jump = r.probe(0, "I_ex")[s0 + 10];
    assert!(((jump - 1e7) / 1e7).abs() < 1e-6, "{jump}");
}

fn brunelish(seed: u64) -> Network {
    let bg = "background = { k = 1000, rate_hz = 10.0, weight = 87.8, receptor = \"ex\" }";
    net(&model(
        seed,
        &[
            lif("E", 1000, "", bg),
            lif("I", 250, "", bg),
            proj(
                "E",
                "E",
                "exc",
                "{ kind = \"pairwise\", p = 0.1 }",
                "{ mean = 87.8, sd = 8.8 }",
                "{ mean = 1.5, sd = 0.75 }",
            ),
            proj(
                "E",
                "I",
                "exc",
                "{ kind = \"pairwise\", p = 0.1 }",
                "{ mean = 87.8, sd = 8.8 }",
                "{ mean = 1.5, sd = 0.75 }",
            ),
            proj(
                "I",
                "E",
                "inh",
                "{ kind = \"pairwise\", p = 0.1 }",
                "{ mean = -351.2, sd = 35.1 }",
                "{ mean = 0.8, sd = 0.4 }",
            ),
            proj(
                "I",
                "I",
                "inh",
                "{ kind = \"pairwise\", p = 0.1 }",
                "{ mean = -351.2, sd = 35.1 }",
                "{ mean = 0.8, sd = 0.4 }",
            ),
        ],
    ))
}

#[test]
fn same_seed_identical_spike_trains() {
    let n = brunelish(5);
    let a = Sim::new(&n, opts(SpikeRecord::All, vec![]))
        .unwrap()
        .run(3000)
        .unwrap();
    let b = Sim::new(&n, opts(SpikeRecord::All, vec![]))
        .unwrap()
        .run(3000)
        .unwrap();
    assert!(a.spikes.len() >= 1000, "{} spikes", a.spikes.len());
    assert_eq!(a.spikes, b.spikes);
    assert_eq!(a.pop_counts, b.pop_counts);
    assert_eq!(a.dropped_spikes, 0);
}

#[test]
fn chunked_delivery_matches_unchunked() {
    let n = brunelish(5);
    let a = Sim::new(&n, opts(SpikeRecord::All, vec![]))
        .unwrap()
        .run(2000)
        .unwrap();
    let small = SimOptions {
        max_chunk_bytes: Some(4096),
        ..opts(SpikeRecord::All, vec![])
    };
    let b = Sim::new(&n, small).unwrap().run(2000).unwrap();
    assert_eq!(a.spikes, b.spikes);
}

#[test]
fn background_poisson_input_mean() {
    let bg = "background = { k = 100, rate_hz = 10.0, weight = 10.0, receptor = \"ex\" }";
    let n = net(&model(
        6,
        &[lif("T", 100, "", bg).replace("V_th = -50.0", "V_th = 50.0")],
    ));
    let probes: Vec<NeuronId> = (0..100).map(|i| id(&n, "T", i)).collect();
    let r = Sim::new(&n, opts(SpikeRecord::None, probes))
        .unwrap()
        .run(10_000)
        .unwrap();
    // discrete-time mean of I ← I·P11 + w·Poisson(λ): w·λ / (1 − P11), λ = k·rate·dt
    let (lambda, p11) = (100.0 * 10.0 * 1e-4, (-0.1f64 / 0.5).exp());
    let expected = 10.0 * lambda / (1.0 - p11);
    let mean = (0..100)
        .map(|p| {
            r.probe(p, "I_ex")[1000..]
                .iter()
                .map(|&x| x as f64)
                .sum::<f64>()
                / 9000.0
        })
        .sum::<f64>()
        / 100.0;
    assert!(
        (mean / expected - 1.0).abs() < 0.05,
        "mean {mean} pA, expected {expected} pA"
    );
}

#[test]
fn reset_matches_fresh_run() {
    let n = brunelish(9);
    let mut sim = Sim::new(&n, opts(SpikeRecord::All, vec![])).unwrap();
    sim.run(500).unwrap();
    sim.reset().unwrap();
    assert_eq!(sim.step(), 0);
    let after = sim.run(1000).unwrap();
    let fresh = Sim::new(&n, opts(SpikeRecord::All, vec![]))
        .unwrap()
        .run(1000)
        .unwrap();
    assert_eq!(after.spikes, fresh.spikes);
    assert_eq!(after.pop_counts, fresh.pop_counts);
}

#[test]
fn recorder_overflow_reported() {
    let n = net(&model(
        7,
        &[lif(
            "A",
            100,
            "",
            "init = { V_m = { mean = -40.0, sd = 0.0 } }",
        )],
    ));
    let o = SimOptions {
        max_rec_spikes_per_step: 1,
        ..opts(SpikeRecord::All, vec![])
    };
    let r = Sim::new(&n, o).unwrap().run(1).unwrap();
    assert_eq!(r.count(0, 0), 100);
    assert_eq!(r.spikes.len(), 1);
    assert_eq!(r.dropped_spikes, 99);
}

#[test]
fn reports_buffer_limit() {
    let n = net(&model(
        8,
        &[
            lif("A", 10_000, "", ""),
            proj(
                "A",
                "A",
                "exc",
                "{ kind = \"fixed_indegree\", k = 1 }",
                "{ mean = 1.0, sd = 0.0 }",
                D10,
            ),
        ],
    ));
    let o = SimOptions {
        max_buffer_bytes: Some(65_536),
        ..Default::default()
    };
    let e = Sim::new(&n, o).err().expect("should not fit").to_string();
    assert!(e.contains("max_storage_buffer_binding_size"), "{e}");
}

#[test]
fn model_without_kernel_is_rejected() {
    let n = net(&model(9, &[adex("A", 3, "")]));
    let e = Sim::new(&n, SimOptions::default())
        .err()
        .expect("adex has no kernel yet")
        .to_string();
    assert!(e.contains("no GPU kernel"), "{e}");
}

use brain_engine::testing::poisson;

#[test]
fn poisson_source_rate_statistics() {
    let n = net(&model(10, &[poisson("P", 1000, "rate_hz = 20.0")]));
    let r = Sim::new(&n, SimOptions::default())
        .unwrap()
        .run(10_000)
        .unwrap();
    let total: u64 = r.pop_counts.iter().map(|&c| c as u64).sum();
    assert!((total as i64 - 20_000).abs() < 566, "{total}");
}

#[test]
fn forced_spike_reaches_target_on_time() {
    let n = net(&model(
        11,
        &[
            poisson("P", 1, ""),
            lif("T", 1, "", "").replace("V_th = -50.0", "V_th = 50.0"),
            proj(
                "P",
                "T",
                "exc",
                "{ kind = \"fixed_indegree\", k = 1 }",
                "{ mean = 100.0, sd = 0.0 }",
                D10,
            ),
        ],
    ));
    let p = n.pop_index("P").unwrap();
    let mut sim = Sim::new(&n, opts(SpikeRecord::All, vec![id(&n, "T", 0)])).unwrap();
    sim.set_rates(p, &[f32::INFINITY]).unwrap();
    let first = sim.run(1).unwrap();
    sim.set_rates(p, &[0.0]).unwrap();
    let rest = sim.run(30).unwrap();
    assert_eq!(first.spikes.len(), 1);
    assert_eq!(first.spikes[0].step, 0);
    assert!(rest.spikes.is_empty());
    let i_ex = rest.probe(0, "I_ex"); // rest starts at step 1
    assert_eq!(i_ex[8], 0.0);
    assert_eq!(i_ex[9], 100.0, "arrives at step 10 = delay");
}

#[test]
fn set_rates_rejects_bad_input() {
    let n = net(&model(12, &[poisson("P", 3, ""), lif("L", 2, "", "")]));
    let mut sim = Sim::new(&n, SimOptions::default()).unwrap();
    assert!(sim.set_rates(0, &[1.0, 2.0]).is_err(), "wrong length");
    assert!(sim.set_rates(0, &[1.0, f32::NAN, 2.0]).is_err(), "NaN");
    assert!(sim.set_rates(0, &[1.0, -1.0, 2.0]).is_err(), "negative");
    assert!(
        sim.set_rates(1, &[1.0, 2.0]).is_err(),
        "not a Poisson source"
    );
    assert!(sim.set_rates(0, &[0.0, 5.0, f32::INFINITY]).is_ok());
}
