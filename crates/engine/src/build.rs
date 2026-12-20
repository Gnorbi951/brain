//! Network builder: turns a [`Model`] into neuron arrays and a compressed-row synapse table.
//!
//! Every random draw comes from a Philox [`Stream`] keyed by (seed, tag, projection, row), so the same
//! model and seed always give the same network, and any row can be regenerated on its own later
//! (procedural connectivity, Phase 2).

use crate::fixed::{scale_exponent, to_fixed};
use crate::model::{Background, Model, Patch, Rule};
use crate::neuron::NeuronModel;
use crate::philox::{Stream, tag};
use std::collections::BTreeMap;

/// A neuron's address. Phase 1 has one partition (0); the address stays valid when a later version splits
/// populations across several GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NeuronId {
    pub partition: u16,
    /// Index of the population in the model file.
    pub population: u16,
    pub index: u32,
}

/// A population as laid out on the GPU.
#[derive(Clone)]
pub struct PopInfo {
    pub name: String,
    pub model: &'static dyn NeuronModel,
    pub region: String,
    /// First flat index in partition 0.
    pub start: u32,
    pub n: u32,
    pub represents: f64,
    pub params: BTreeMap<String, f64>,
    pub background: Option<Background>,
    pub patch: Option<Patch>,
    /// Visual-field position (azimuth, elevation in degrees) of each neuron, when the population has a patch.
    pub positions: Option<Vec<[f32; 2]>>,
}

/// All neurons of one model: one contiguous flat range, one GPU dispatch.
#[derive(Clone)]
pub struct Group {
    pub model: &'static dyn NeuronModel,
    pub start: u32,
    pub len: u32,
    /// Structure of arrays: `init_state[var * len + local]`.
    pub init_state: Vec<f32>,
}

/// A built network, ready to upload.
#[derive(Clone)]
pub struct Network {
    pub dt_ms: f64,
    pub seed: u64,
    /// In model-file order.
    pub pops: Vec<PopInfo>,
    /// One per neuron model, in order of first appearance; populations of one model are contiguous.
    pub groups: Vec<Group>,
    /// Compressed rows by presynaptic flat index; `len = n_total + 1`.
    pub row_ptr: Vec<u64>,
    /// Synapses in [`pack_syn`] layout.
    pub syn: Vec<[u32; 2]>,
    /// Per receptor mix: the factor for each ring channel.
    pub mixes: Vec<[f32; 4]>,
    /// Ring channels in use: the most receptors any model present has.
    pub n_channels: u32,
    /// Fixed-point exponent per ring channel.
    pub scale_exp: [u32; 4],
    pub max_delay_steps: u32,
}

impl Network {
    pub fn n_total(&self) -> u32 {
        self.pops.iter().map(|p| p.n).sum()
    }

    pub fn flat(&self, id: NeuronId) -> u32 {
        self.pops[id.population as usize].start + id.index
    }

    pub fn id_of(&self, flat: u32) -> NeuronId {
        let (population, p) = self
            .pops
            .iter()
            .enumerate()
            .find(|(_, p)| (p.start..p.start + p.n).contains(&flat))
            .expect("flat index outside the network");
        NeuronId {
            partition: 0,
            population: population as u16,
            index: flat - p.start,
        }
    }

    pub fn pop_index(&self, name: &str) -> Option<u16> {
        self.pops
            .iter()
            .position(|p| p.name == name)
            .map(|i| i as u16)
    }

    pub fn n_synapses(&self) -> u64 {
        self.syn.len() as u64
    }
}

/// Builds the network a model describes.
pub fn build(model: &Model) -> anyhow::Result<Network> {
    let dt = model.dt_ms;

    // Flat layout: populations grouped by neuron model, in order of first appearance.
    let mut models: Vec<&'static dyn NeuronModel> = Vec::new();
    for p in &model.populations {
        if !models.iter().any(|m| m.name() == p.model.name()) {
            models.push(p.model);
        }
    }
    let mut starts = vec![0u32; model.populations.len()];
    let mut groups = Vec::new();
    let mut next = 0u32;
    for m in &models {
        let group_start = next;
        for (i, p) in model
            .populations
            .iter()
            .enumerate()
            .filter(|(_, p)| p.model.name() == m.name())
        {
            starts[i] = next;
            next = next
                .checked_add(p.n)
                .ok_or_else(|| anyhow::anyhow!("more than 2^32 neurons in one partition"))?;
        }
        groups.push(Group {
            model: *m,
            start: group_start,
            len: next - group_start,
            init_state: Vec::new(),
        });
    }
    let n_total = next;

    // Initial state: model defaults, then `init` normals (one stream per neuron).
    for g in &mut groups {
        let vars = g.model.state_vars();
        g.init_state = vec![0.0; vars.len() * g.len as usize];
        for (pi, p) in model
            .populations
            .iter()
            .enumerate()
            .filter(|(_, p)| p.model.name() == g.model.name())
        {
            let defaults = p.model.default_state(&p.params);
            for local in 0..p.n {
                let flat = starts[pi] + local;
                let mut rng = Stream::new(model.seed, tag::INIT, flat, 0);
                let at = (flat - g.start) as usize;
                for (v, name) in vars.iter().enumerate() {
                    let x = match p.init.get(*name) {
                        Some(d) => d.mean + d.sd * rng.normal(),
                        None => defaults[v],
                    };
                    g.init_state[v * g.len as usize + at] = x as f32;
                }
            }
        }
    }

    let positions: Vec<Option<Vec<[f32; 2]>>> = model
        .populations
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.retinotopy
                .map(|patch| grid_positions(&patch, p.n, model.seed, i as u32))
        })
        .collect();

    // Ring channel of each receptor: its position in the model that has it (receptor names are model-specific).
    let channel = |r: &str| {
        models
            .iter()
            .find_map(|m| m.receptors().iter().position(|x| *x == r))
    };
    let mut mixes = Vec::new();
    for m in &model.mixes {
        let mut f = [0f32; 4];
        for (r, frac) in &m.fractions {
            if let Some(ch) = channel(r) {
                f[ch] = *frac as f32;
            }
        }
        mixes.push(f);
    }
    let n_channels = models
        .iter()
        .map(|m| m.receptors().len())
        .max()
        .unwrap_or(0) as u32;

    // Emit synapses, then counting-sort them by presynaptic neuron.
    let mut pres: Vec<u32> = Vec::new();
    let mut packed: Vec<[u32; 2]> = Vec::new();
    let mut worst = vec![[0f64; 4]; n_total as usize];
    let mut n_in = vec![0u32; n_total as usize];
    let mut min_w = vec![[f64::INFINITY; 4]; model.projections.len()];
    let mut max_delay = 1u32;

    for (pj, pr) in model.projections.iter().enumerate() {
        let (src, dst) = (&model.populations[pr.from], &model.populations[pr.to]);
        let name = format!("projection {}->{}", src.name, dst.name);
        let same = pr.from == pr.to;
        let w = pr.weight;
        if w.mean.abs() + 5.0 * w.sd >= 65504.0 {
            anyhow::bail!(
                "{name}: weights up to |mean| + 5 sd = {} do not fit f16 storage",
                w.mean.abs() + 5.0 * w.sd
            );
        }
        if same && !pr.allow_self && src.n < 2 && !matches!(pr.rule, Rule::Pairwise { .. }) {
            anyhow::bail!(
                "{name}: a population of one neuron cannot connect to itself without self-connections"
            );
        }
        let mix = mixes[pr.mix];
        let pj32 = pj as u32;
        let mut emit =
            |pre: u32, post: u32, wr: &mut Stream, dr: &mut Stream| -> anyhow::Result<()> {
                let mut weight = w.mean;
                if w.sd > 0.0 {
                    let mut tries = 0;
                    loop {
                        weight = w.mean + w.sd * wr.normal();
                        if w.mean == 0.0 || weight.signum() == w.mean.signum() {
                            break;
                        }
                        tries += 1;
                        if tries == 100 {
                            anyhow::bail!(
                                "{name}: no weight with the sign of the mean after 100 draws"
                            );
                        }
                    }
                }
                let d = pr.delay_ms.mean
                    + if pr.delay_ms.sd > 0.0 {
                        pr.delay_ms.sd * dr.normal()
                    } else {
                        0.0
                    };
                let steps = ((d.max(dt) / dt).round() as u32).max(1);
                let s = pack_syn(starts[pr.to] + post, weight as f32, steps, pr.mix as u32)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                let stored = unpack_syn(s).1 as f64;
                let t = (starts[pr.to] + post) as usize;
                for ch in 0..4 {
                    let x = (stored * mix[ch] as f64).abs();
                    if x > 0.0 {
                        worst[t][ch] += x;
                        min_w[pj][ch] = min_w[pj][ch].min(x);
                    }
                }
                n_in[t] += 1;
                max_delay = max_delay.max(steps);
                pres.push(starts[pr.from] + pre);
                packed.push(s);
                Ok(())
            };
        // Retinotopic sampling: a Gaussian offset from the target's position picks the source whose grid cell
        // contains the point; points outside the source patch or in an empty cell are redrawn.
        let retino = pr.retinotopic_sigma_deg.map(|sigma| {
            let patch = src
                .retinotopy
                .expect("validated: retinotopic needs both patches");
            (
                sigma,
                patch,
                grid(&patch, src.n),
                positions[pr.to].as_ref().expect("target has positions"),
            )
        });
        match pr.rule {
            Rule::FixedIndegree { k } => {
                for post in 0..dst.n {
                    let mut c = Stream::new(model.seed, tag::CONNECT, pj32, post);
                    let (mut wr, mut dr) = (
                        Stream::new(model.seed, tag::WEIGHT, pj32, post),
                        Stream::new(model.seed, tag::DELAY, pj32, post),
                    );
                    for _ in 0..k {
                        let pre = match &retino {
                            None => loop {
                                let pre = c.below(src.n);
                                if !(same && !pr.allow_self && pre == post) {
                                    break pre;
                                }
                            },
                            Some((sigma, patch, (cols, rows, cw, ch), post_pos)) => {
                                let q = post_pos[post as usize];
                                let mut tries = 0;
                                loop {
                                    let x =
                                        (q[0] as f64 + sigma * c.normal() - patch.az_deg[0]) / cw;
                                    let y =
                                        (q[1] as f64 + sigma * c.normal() - patch.el_deg[0]) / ch;
                                    if x >= 0.0
                                        && y >= 0.0
                                        && (x as u32) < *cols
                                        && (y as u32) < *rows
                                        && let Some(pre) = neuron_in_cell(
                                            y as u32 * cols + x as u32,
                                            *cols * *rows,
                                            src.n,
                                        )
                                        && !(same && !pr.allow_self && pre == post)
                                    {
                                        break pre;
                                    }
                                    tries += 1;
                                    if tries == 100 {
                                        anyhow::bail!(
                                            "{name}: 100 retinotopic draws for target {post} fell outside the source \
                                             patch; widen the source patch or shrink sigma_deg"
                                        );
                                    }
                                }
                            }
                        };
                        emit(pre, post, &mut wr, &mut dr)?;
                    }
                }
            }
            Rule::Pairwise { p } => {
                if p > 0.0 {
                    for pre in 0..src.n {
                        let mut c = Stream::new(model.seed, tag::CONNECT, pj32, pre);
                        let (mut wr, mut dr) = (
                            Stream::new(model.seed, tag::WEIGHT, pj32, pre),
                            Stream::new(model.seed, tag::DELAY, pj32, pre),
                        );
                        let mut post = -1i64;
                        loop {
                            // geometric skip to the next connected target
                            post += 1 + if p >= 1.0 {
                                0
                            } else {
                                (c.next_f64().ln() / (-p).ln_1p()).floor() as i64
                            };
                            if post >= dst.n as i64 {
                                break;
                            }
                            if !(same && !pr.allow_self && post as u32 == pre) {
                                emit(pre, post as u32, &mut wr, &mut dr)?;
                            }
                        }
                    }
                }
            }
            Rule::FixedTotal { p } => {
                let pairs = src.n as f64 * dst.n as f64;
                let k = ((-p).ln_1p() / (-1.0 / pairs).ln_1p()).round() as u64;
                let mut c = Stream::new(model.seed, tag::CONNECT, pj32, 0);
                let (mut wr, mut dr) = (
                    Stream::new(model.seed, tag::WEIGHT, pj32, 0),
                    Stream::new(model.seed, tag::DELAY, pj32, 0),
                );
                for _ in 0..k {
                    let (pre, post) = loop {
                        let (pre, post) = (c.below(src.n), c.below(dst.n));
                        if !(same && !pr.allow_self && pre == post) {
                            break (pre, post);
                        }
                    };
                    emit(pre, post, &mut wr, &mut dr)?;
                }
            }
        }
    }

    let mut row_ptr = vec![0u64; n_total as usize + 1];
    for &pre in &pres {
        row_ptr[pre as usize + 1] += 1;
    }
    for i in 0..n_total as usize {
        row_ptr[i + 1] += row_ptr[i];
    }
    let mut fill: Vec<u64> = row_ptr[..n_total as usize].to_vec();
    let mut syn = vec![[0u32; 2]; packed.len()];
    for (pre, s) in pres.iter().zip(packed) {
        syn[fill[*pre as usize] as usize] = s;
        fill[*pre as usize] += 1;
    }

    // Fixed point: each quantised term is at most |x|·2^k + 1/2, so (S + n/2)·2^k bounds a channel's sum.
    let n_in_max = n_in.iter().copied().max().unwrap_or(0) as f64;
    let mut scale_exp = [24u32; 4];
    for (ch, k) in scale_exp.iter_mut().enumerate() {
        let s = worst.iter().map(|w| w[ch]).fold(0.0, f64::max);
        *k = scale_exponent(s + 0.5 * n_in_max)?;
    }
    for (pj, mins) in min_w.iter().enumerate() {
        for ch in 0..4 {
            if mins[ch].is_finite() && to_fixed(mins[ch] as f32, scale_exp[ch]).abs() < 1024 {
                let pr = &model.projections[pj];
                anyhow::bail!(
                    "projection {}->{}: weights as small as {} are too fine for the fixed-point input of channel {ch}, \
                     whose scale 2^{} is set by the largest total fan-in; raise them or lower the largest fan-in",
                    model.populations[pr.from].name,
                    model.populations[pr.to].name,
                    mins[ch],
                    scale_exp[ch]
                );
            }
        }
    }

    let pops = model
        .populations
        .iter()
        .zip(&starts)
        .zip(positions)
        .map(|((p, &start), positions)| PopInfo {
            name: p.name.clone(),
            model: p.model,
            region: p.region.clone(),
            start,
            n: p.n,
            represents: p.represents,
            params: p.params.clone(),
            background: p.background,
            patch: p.retinotopy,
            positions,
        })
        .collect();
    Ok(Network {
        dt_ms: dt,
        seed: model.seed,
        pops,
        groups,
        row_ptr,
        syn,
        mixes,
        n_channels,
        scale_exp,
        max_delay_steps: max_delay,
    })
}

/// The position grid over a patch: (columns, rows, cell width, cell height), with columns = round(√(n·w/h))
/// and rows = ⌈n/columns⌉. Neuron i sits in cell ⌊i·cells/n⌋, so the few empty cells are spread evenly
/// instead of forming a block at the end of the last row.
fn grid(p: &Patch, n: u32) -> (u32, u32, f64, f64) {
    let (w, h) = (p.az_deg[1] - p.az_deg[0], p.el_deg[1] - p.el_deg[0]);
    let cols = ((n as f64 * w / h).sqrt().round() as u32).clamp(1, n);
    let rows = n.div_ceil(cols);
    (cols, rows, w / cols as f64, h / rows as f64)
}

/// One neuron per grid cell, at a uniform random point inside it.
fn grid_positions(p: &Patch, n: u32, seed: u64, pop: u32) -> Vec<[f32; 2]> {
    let (cols, rows, cw, ch) = grid(p, n);
    let cells = cols as u64 * rows as u64;
    (0..n)
        .map(|i| {
            let c = (i as u64 * cells / n as u64) as u32;
            let mut r = Stream::new(seed, tag::POSITION, pop, i);
            let (u, v) = (r.next_f64(), r.next_f64());
            [
                (p.az_deg[0] + ((c % cols) as f64 + u) * cw) as f32,
                (p.el_deg[0] + ((c / cols) as f64 + v) * ch) as f32,
            ]
        })
        .collect()
}

/// The neuron in grid cell `c` (inverse of i → ⌊i·cells/n⌋), or `None` for an empty cell.
fn neuron_in_cell(c: u32, cells: u32, n: u32) -> Option<u32> {
    let i = (c as u64 * n as u64).div_ceil(cells as u64) as u32;
    (i < n && (i as u64 * cells as u64 / n as u64) as u32 == c).then_some(i)
}

/// Packs one synapse into 8 bytes: word 0 = target; word 1 = f16 weight (bits 0–15) | delay in steps
/// (bits 16–27, 1–4095) | receptor mix (bits 28–31).
pub fn pack_syn(target: u32, weight: f32, delay_steps: u32, mix: u32) -> anyhow::Result<[u32; 2]> {
    anyhow::ensure!(
        (1..=4095).contains(&delay_steps),
        "delay of {delay_steps} steps is outside 1–4095"
    );
    anyhow::ensure!(mix < 16, "receptor mix {mix} is outside 0–15");
    let w = half::f16::from_f32(weight);
    anyhow::ensure!(w.is_finite(), "weight {weight} does not fit f16");
    Ok([target, w.to_bits() as u32 | delay_steps << 16 | mix << 28])
}

/// Inverse of [`pack_syn`]: (target, weight, delay in steps, mix).
pub fn unpack_syn(s: [u32; 2]) -> (u32, f32, u32, u32) {
    (
        s[0],
        half::f16::from_bits(s[1] as u16).to_f32(),
        (s[1] >> 16) & 0xfff,
        s[1] >> 28,
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::parse_model;
    use crate::testing::{adex, model, proj};

    fn lif_pop(name: &str, n: u32, extra: &str) -> String {
        crate::testing::lif(name, n, "", extra)
    }

    pub(crate) fn build_text(text: &str) -> anyhow::Result<Network> {
        build(&parse_model(text)?)
    }

    const W: &str = "{ mean = 10.0, sd = 0.0 }";
    const D: &str = "{ mean = 1.0, sd = 0.0 }";

    fn synapses(net: &Network) -> Vec<(u32, u32, f32, u32, u32)> {
        let mut out = Vec::new();
        for pre in 0..net.n_total() {
            for i in net.row_ptr[pre as usize]..net.row_ptr[pre as usize + 1] {
                let (t, w, d, m) = unpack_syn(net.syn[i as usize]);
                out.push((pre, t, w, d, m));
            }
        }
        out
    }

    #[test]
    fn fixed_indegree_gives_exact_k() {
        let net = build_text(&model(
            1,
            &[
                lif_pop("E", 200, ""),
                lif_pop("I", 50, ""),
                proj(
                    "E",
                    "I",
                    "exc",
                    "{ kind = \"fixed_indegree\", k = 30 }",
                    W,
                    D,
                ),
            ],
        ))
        .unwrap();
        let mut indeg = vec![0; net.n_total() as usize];
        for (pre, t, ..) in synapses(&net) {
            assert!(pre < 200 && t >= 200);
            indeg[t as usize] += 1;
        }
        assert!(indeg[200..].iter().all(|&k| k == 30));
    }

    #[test]
    fn pairwise_count_within_4_sigma() {
        let net = build_text(&model(
            2,
            &[
                lif_pop("A", 1000, ""),
                lif_pop("B", 1000, ""),
                proj("A", "B", "exc", "{ kind = \"pairwise\", p = 0.1 }", W, D),
            ],
        ))
        .unwrap();
        let n = net.n_synapses() as i64;
        assert!((n - 100_000).abs() < 1200, "{n}");
    }

    #[test]
    fn fixed_total_count_matches_pd_formula() {
        let net = build_text(&model(
            3,
            &[
                lif_pop("A", 100, ""),
                lif_pop("B", 100, ""),
                proj("A", "B", "exc", "{ kind = \"fixed_total\", p = 0.1 }", W, D),
            ],
        ))
        .unwrap();
        assert_eq!(net.n_synapses(), 1054);
    }

    #[test]
    fn no_self_connections_when_disallowed() {
        let net = build_text(&model(
            4,
            &[
                lif_pop("E", 50, ""),
                proj(
                    "E",
                    "E",
                    "exc",
                    "{ kind = \"fixed_indegree\", k = 40 }",
                    W,
                    D,
                ),
            ],
        ))
        .unwrap();
        assert!(synapses(&net).iter().all(|&(pre, t, ..)| pre != t));
        let net = build_text(&model(
            4,
            &[
                lif_pop("E", 50, ""),
                proj("E", "E", "exc", "{ kind = \"pairwise\", p = 1.0 }", W, D),
            ],
        ))
        .unwrap();
        assert_eq!(net.n_synapses(), 50 * 49);
    }

    #[test]
    fn delays_mean_sd_and_clip() {
        let net = build_text(&model(
            5,
            &[
                lif_pop("A", 1000, ""),
                lif_pop("B", 100, ""),
                proj(
                    "A",
                    "B",
                    "exc",
                    "{ kind = \"fixed_indegree\", k = 1000 }",
                    W,
                    "{ mean = 1.5, sd = 0.75 }",
                ),
            ],
        ))
        .unwrap();
        let d: Vec<f64> = synapses(&net).iter().map(|s| s.3 as f64 * 0.1).collect();
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        assert!((mean - 1.5).abs() < 0.03, "mean {mean}");
        assert!(synapses(&net).iter().all(|s| s.3 >= 1));
        assert_eq!(
            net.max_delay_steps,
            synapses(&net).iter().map(|s| s.3).max().unwrap()
        );
    }

    #[test]
    fn weights_keep_sign() {
        let net = build_text(&model(
            6,
            &[
                lif_pop("A", 300, ""),
                lif_pop("B", 100, ""),
                proj(
                    "A",
                    "B",
                    "inh",
                    "{ kind = \"fixed_indegree\", k = 100 }",
                    "{ mean = -351.2, sd = 35.1 }",
                    D,
                ),
            ],
        ))
        .unwrap();
        assert!(synapses(&net).iter().all(|s| s.2 < 0.0));
    }

    fn brunelish(seed: u64) -> String {
        model(
            seed,
            &[
                lif_pop("E", 400, "init = { V_m = { mean = -58.0, sd = 10.0 } }"),
                lif_pop("I", 100, ""),
                proj(
                    "E",
                    "I",
                    "exc",
                    "{ kind = \"fixed_indegree\", k = 40 }",
                    "{ mean = 87.8, sd = 8.8 }",
                    "{ mean = 1.5, sd = 0.75 }",
                ),
                proj(
                    "I",
                    "E",
                    "inh",
                    "{ kind = \"pairwise\", p = 0.1 }",
                    "{ mean = -351.2, sd = 35.1 }",
                    D,
                ),
            ],
        )
    }

    #[test]
    fn same_seed_bitwise_identical() {
        let (a, b) = (
            build_text(&brunelish(7)).unwrap(),
            build_text(&brunelish(7)).unwrap(),
        );
        assert_eq!(a.syn, b.syn);
        assert_eq!(a.row_ptr, b.row_ptr);
        assert_eq!(a.groups[0].init_state, b.groups[0].init_state);
    }

    #[test]
    fn different_seed_differs() {
        let (a, b) = (
            build_text(&brunelish(7)).unwrap(),
            build_text(&brunelish(8)).unwrap(),
        );
        assert_ne!(a.syn, b.syn);
        assert_ne!(a.groups[0].init_state, b.groups[0].init_state);
    }

    #[test]
    fn init_state_uses_defaults_and_init_normals() {
        let net = build_text(&brunelish(7)).unwrap();
        let g = &net.groups[0];
        let v = &g.init_state[..400];
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / 400.0;
        assert!((mean - (-58.0)).abs() < 1.5, "{mean}");
        assert!(
            g.init_state[400..500].iter().all(|&x| x == -65.0),
            "I starts at E_L"
        );
        assert!(
            g.init_state[g.len as usize..2 * g.len as usize]
                .iter()
                .all(|&x| x == 0.0),
            "I_ex starts at 0"
        );
    }

    #[test]
    fn pack_unpack_roundtrip() {
        let (t, w, d, m) = unpack_syn(pack_syn(7, 87.8, 15, 3).unwrap());
        assert_eq!((t, d, m), (7, 15, 3));
        assert!((w - 87.8).abs() < 0.05, "{w}");
    }

    #[test]
    fn pack_rejects_delay_over_4095() {
        assert!(pack_syn(0, 1.0, 4096, 0).is_err());
        assert!(pack_syn(0, 1.0, 0, 0).is_err());
        assert!(pack_syn(0, 1.0, 4095, 15).is_ok());
        assert!(pack_syn(0, 1.0, 1, 16).is_err());
    }

    fn fanin(extra: &[String]) -> String {
        let mut parts = vec![
            lif_pop("S", 10_000, ""),
            lif_pop("T", 1, ""),
            proj(
                "S",
                "T",
                "exc",
                "{ kind = \"fixed_indegree\", k = 10000 }",
                "{ mean = 1000.0, sd = 0.0 }",
                D,
            ),
        ];
        parts.extend_from_slice(extra);
        model(9, &parts)
    }

    #[test]
    fn scale_fits_max_fanin() {
        let net = build_text(&fanin(&[])).unwrap();
        assert_eq!(net.scale_exp[0], 7);
        assert!(10_000.0 * 1000.0 * 2f64.powi(7) <= i32::MAX as f64);
    }

    #[test]
    fn rejects_weights_too_fine_for_fixed_point() {
        let tiny = proj(
            "S",
            "T",
            "exc",
            "{ kind = \"fixed_indegree\", k = 1 }",
            "{ mean = 0.0001, sd = 0.0 }",
            D,
        );
        let e = build_text(&fanin(&[tiny]))
            .err()
            .expect("should fail")
            .to_string();
        assert!(e.contains("S->T"), "{e}");
    }

    #[test]
    fn populations_of_one_model_are_contiguous() {
        let net = build_text(&model(
            10,
            &[lif_pop("A", 10, ""), adex("B", 5, ""), lif_pop("C", 7, "")],
        ))
        .unwrap();
        let start = |n: &str| net.pops[net.pop_index(n).unwrap() as usize].start;
        assert_eq!((start("A"), start("C"), start("B")), (0, 10, 17));
        assert_eq!(net.groups.len(), 2);
        assert_eq!((net.groups[0].start, net.groups[0].len), (0, 17));
        assert_eq!((net.groups[1].start, net.groups[1].len), (17, 5));
        assert_eq!(
            net.id_of(18),
            NeuronId {
                partition: 0,
                population: 1,
                index: 1
            }
        );
        assert_eq!(
            net.flat(NeuronId {
                partition: 0,
                population: 2,
                index: 3
            }),
            13
        );
        assert_eq!(net.n_channels, 4);
    }
}

#[cfg(test)]
mod retinotopy_tests {
    use super::*;
    use crate::model::parse_model;
    use crate::testing::{lif, model, proj};

    const PATCH: &str = "retinotopy = { az_deg = [0.5, 10.5], el_deg = [-5.0, 5.0] }";
    const BIG: &str = "retinotopy = { az_deg = [0.0, 20.0], el_deg = [0.0, 20.0] }";

    fn net(parts: &[String]) -> Network {
        build(&parse_model(&model(1, parts)).unwrap()).unwrap()
    }

    #[test]
    fn positions_inside_patch_and_cover_it() {
        let n = net(&[lif("A", 10_000, "", PATCH)]);
        let pos = n.pops[0].positions.as_ref().expect("positions");
        assert_eq!(pos.len(), 10_000);
        let mut quad = [0u32; 4];
        for p in pos {
            assert!(
                (0.5..=10.5).contains(&p[0]) && (-5.0..=5.0).contains(&p[1]),
                "{p:?}"
            );
            quad[(p[0] >= 5.5) as usize * 2 + (p[1] >= 0.0) as usize] += 1;
        }
        for q in quad {
            assert!((q as f64 / 10_000.0 - 0.25).abs() <= 0.03, "{quad:?}");
        }
        assert!(n.pops[0].patch.is_some());
    }

    #[test]
    fn retinotopic_offsets_have_sigma() {
        let sigma = 1.0;
        let p = proj(
            "A",
            "B",
            "exc",
            "{ kind = \"fixed_indegree\", k = 10 }",
            "{ mean = 10.0, sd = 0.0 }",
            "{ mean = 1.0, sd = 0.0 }",
        ) + &format!("retinotopic = {{ sigma_deg = {sigma} }}\n");
        let n = net(&[lif("A", 10_000, "", BIG), lif("B", 10_000, "", BIG), p]);
        let (a, b) = (&n.pops[0], &n.pops[1]);
        let (pa, pb) = (a.positions.as_ref().unwrap(), b.positions.as_ref().unwrap());
        let (mut sum, mut count) = (0.0, 0);
        for pre in 0..a.n as usize {
            for k in n.row_ptr[a.start as usize + pre]..n.row_ptr[a.start as usize + pre + 1] {
                let post = (unpack_syn(n.syn[k as usize]).0 - b.start) as usize;
                let q = pb[post];
                if q.iter().all(|&x| (4.0..=16.0).contains(&x)) {
                    let d = [(pa[pre][0] - q[0]) as f64, (pa[pre][1] - q[1]) as f64];
                    sum += d[0] * d[0] + d[1] * d[1];
                    count += 1;
                }
            }
        }
        let msd = sum / count as f64;
        assert!(
            (msd / (2.0 * sigma * sigma) - 1.0).abs() <= 0.1,
            "mean squared distance {msd} over {count} pairs"
        );
    }

    #[test]
    fn empty_cells_are_spread_and_cells_map_back() {
        // 414 neurons on a 20 x 21 grid: 6 empty cells, none adjacent, and every neuron found from its cell
        let (cols, rows, _, _) = grid(
            &Patch {
                az_deg: [0.5, 10.5],
                el_deg: [-5.0, 5.0],
            },
            414,
        );
        let cells = cols * rows;
        let empty: Vec<u32> = (0..cells)
            .filter(|&c| neuron_in_cell(c, cells, 414).is_none())
            .collect();
        assert_eq!(empty.len() as u32, cells - 414);
        assert!(empty.windows(2).all(|w| w[1] - w[0] > 1), "{empty:?}");
        for i in 0..414u32 {
            assert_eq!(
                neuron_in_cell((i as u64 * cells as u64 / 414) as u32, cells, 414),
                Some(i)
            );
        }
    }

    #[test]
    fn distance_delay_mean() {
        let p = proj(
            "A",
            "B",
            "exc",
            "{ kind = \"fixed_indegree\", k = 20 }",
            "{ mean = 10.0, sd = 0.0 }",
            "{ path_mm = 75.0, velocity_m_per_s = 5.0, sd_rel = 0.1 }",
        );
        let n = net(&[lif("A", 100, "", ""), lif("B", 1000, "", ""), p]);
        let mean = n
            .syn
            .iter()
            .map(|s| unpack_syn(*s).2 as f64 * n.dt_ms)
            .sum::<f64>()
            / n.syn.len() as f64;
        assert!((mean / 15.0 - 1.0).abs() <= 0.01, "mean delay {mean} ms");
    }
}
