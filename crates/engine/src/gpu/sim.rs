//! The GPU stepper.
//!
//! # Step semantics
//!
//! The ring buffer holds `D = max_delay_steps + 1` slots of fixed-point input per channel and neuron, laid out
//! as `ring[(slot · n_channels + channel) · n_total + neuron]`. In each step `n`:
//!
//! 1. Each neuron model's `update` kernel runs over its group (workgroup size 64). It reads and clears slot
//!    `n mod D`, integrates, and on a spike appends the neuron to the spike list, counts it for its population,
//!    records it if flagged, and writes probe values.
//! 2. `size` turns the spike count into indirect dispatch arguments, so the CPU is never asked.
//! 3. `deliver` runs once per synapse chunk with one workgroup per spike, adding each synapse's weight to slot
//!    `(n + delay) mod D` of its target with an integer atomic add.
//! 4. `end_step` advances the step counter and empties the spike list.
//!
//! Up to 1000 steps go into one GPU submission; the recorded data is then read back, which blocks the calling
//! thread. (A choice left to the builder: workgroup size 64 everywhere, one dispatch per model group, synapse
//! arrays split by presynaptic rows so each chunk fits one buffer binding.)

use crate::build::{Network, NeuronId};
use crate::gpu::{Gpu, chunk_rows};
use crate::neuron::NeuronModel;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const MAX_VARS: usize = 10;
const MAX_BATCH: u32 = 1000;
const NO_PROBE: u32 = 0x7fff_ffff;
const RECORD_SPIKES: u32 = 0x8000_0000;
const PHILOX: &str = include_str!("../shaders/philox.wgsl");
const COMMON: &str = include_str!("../shaders/common.wgsl");

/// Which neurons' spikes to record.
#[derive(Clone, Debug, Default)]
pub enum SpikeRecord {
    #[default]
    None,
    All,
    Neurons(Vec<NeuronId>),
}

/// What to record besides per-population spike counts.
#[derive(Clone, Debug, Default)]
pub struct RecordSpec {
    pub spikes: SpikeRecord,
    /// Neurons whose state variables are written every step.
    pub probes: Vec<NeuronId>,
}

#[derive(Clone, Debug)]
pub struct SimOptions {
    pub record: RecordSpec,
    /// Caps every GPU buffer below the adapter's limit (tests use it to emulate a small GPU).
    pub max_buffer_bytes: Option<u64>,
    /// Caps one synapse chunk (tests use it to force chunked delivery).
    pub max_chunk_bytes: Option<u64>,
    /// Recorded-spike capacity per step; a batch holds this many times its steps.
    pub max_rec_spikes_per_step: u32,
}

impl Default for SimOptions {
    fn default() -> Self {
        SimOptions {
            record: RecordSpec::default(),
            max_buffer_bytes: None,
            max_chunk_bytes: None,
            max_rec_spikes_per_step: 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Spike {
    pub step: u64,
    pub id: NeuronId,
}

/// What one call to [`Sim::run`] recorded.
#[derive(Clone, Debug, Default)]
pub struct BatchResult {
    pub first_step: u64,
    pub steps: u32,
    pub n_pops: u16,
    /// `[step_in_batch * n_pops + pop]`.
    pub pop_counts: Vec<u32>,
    /// Sorted by (step, flat index). GPU append order is not deterministic, this order is.
    pub spikes: Vec<Spike>,
    pub dropped_spikes: u64,
    probes: Vec<f32>,
    probe_vars: Vec<&'static [&'static str]>,
}

impl BatchResult {
    pub fn count(&self, step_in_batch: u32, pop: u16) -> u32 {
        self.pop_counts[step_in_batch as usize * self.n_pops as usize + pop as usize]
    }

    /// One value per step: the probe's variable at the end of each step.
    pub fn probe(&self, probe: usize, var: &str) -> Vec<f32> {
        let vars = self.probe_vars[probe];
        let v = vars
            .iter()
            .position(|x| *x == var)
            .unwrap_or_else(|| panic!("no state variable {var} in {vars:?}"));
        let n = self.probe_vars.len();
        (0..self.steps as usize)
            .map(|s| self.probes[(s * n + probe) * MAX_VARS + v])
            .collect()
    }

    pub(crate) fn append(&mut self, other: BatchResult) {
        self.steps += other.steps;
        self.pop_counts.extend(other.pop_counts);
        self.spikes.extend(other.spikes);
        self.dropped_spikes += other.dropped_spikes;
        self.probes.extend(other.probes);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SimState {
    step_lo: u32,
    step_hi: u32,
    batch_lo: u32,
    batch_hi: u32,
    spike_count: u32,
    rec_count: u32,
    dropped: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    n_total: u32,
    n_pops: u32,
    ring_depth: u32,
    n_channels: u32,
    seed_lo: u32,
    seed_hi: u32,
    max_rec: u32,
    n_probes: u32,
    scale: [f32; 4],
    inv_scale: [f32; 4],
    dt_ms: f32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Quad([u32; 4]);

struct GroupGpu {
    start: u32,
    len: u32,
    rates: wgpu::Buffer,
    init_rates: Vec<f32>,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    state: wgpu::Buffer,
    init: Vec<f32>,
}

/// A network running on the GPU.
pub struct Sim {
    gpu: Gpu,
    step: u64,
    n_pops: u16,
    pop_ranges: Vec<(u32, u32)>,
    pops: Vec<(String, &'static dyn NeuronModel, usize)>, // name, model, group index
    dt_ms: f64,
    globals: Globals,
    max_rec_per_step: u32,
    probe_vars: Vec<&'static [&'static str]>,
    groups: Vec<GroupGpu>,
    bind0: wgpu::BindGroup,
    size: (wgpu::ComputePipeline, wgpu::BindGroup),
    deliver: (wgpu::ComputePipeline, Vec<wgpu::BindGroup>),
    end_step: wgpu::ComputePipeline,
    sim_buf: wgpu::Buffer,
    globals_buf: wgpu::Buffer,
    ring: wgpu::Buffer,
    pop_counts: wgpu::Buffer,
    rec_spikes: wgpu::Buffer,
    probe_out: wgpu::Buffer,
    indirect: wgpu::Buffer,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const RW: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: false };
const RO: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: true };
const UNIFORM: wgpu::BufferBindingType = wgpu::BufferBindingType::Uniform;

impl Sim {
    /// Uploads a network. Fails before allocating if a buffer would exceed this GPU's limits.
    pub fn new(net: &Network, opts: SimOptions) -> anyhow::Result<Sim> {
        for g in &net.groups {
            anyhow::ensure!(
                g.model.wgsl().is_some(),
                "model `{}` has no GPU kernel yet",
                g.model.name()
            );
        }
        let gpu = Gpu::new()?;
        let limit = (gpu.limits.max_storage_buffer_binding_size)
            .min(gpu.limits.max_buffer_size)
            .min(opts.max_buffer_bytes.unwrap_or(u64::MAX));
        let fits = |what: &str, bytes: u64| -> anyhow::Result<u64> {
            anyhow::ensure!(
                bytes <= limit,
                "{what} needs {bytes} bytes but this GPU allows {limit} per buffer (max_storage_buffer_binding_size)"
            );
            Ok(bytes.max(16))
        };

        let n = net.n_total();
        let n_pops = net.pops.len() as u16;
        let channels = net.n_channels.max(1);
        let depth = net.max_delay_steps + 1;
        let ring_len = depth as u64 * channels as u64 * n as u64;
        anyhow::ensure!(
            ring_len <= u32::MAX as u64,
            "the ring buffer has more than 2^32 entries"
        );
        let ring_bytes = fits("ring buffer", ring_len * 4)?;
        let rec_bytes = fits(
            "spike recorder",
            MAX_BATCH as u64 * opts.max_rec_spikes_per_step as u64 * 8,
        )?;
        let probes = &opts.record.probes;
        let probe_bytes = fits(
            "probe output",
            (MAX_BATCH as usize * probes.len() * MAX_VARS * 4) as u64,
        )?;
        let count_bytes = fits("population counts", MAX_BATCH as u64 * n_pops as u64 * 4)?;

        let mut pop_of = vec![0u32; n as usize];
        for (i, p) in net.pops.iter().enumerate() {
            pop_of[p.start as usize..(p.start + p.n) as usize].fill(i as u32);
        }
        let mut flags = vec![NO_PROBE; n as usize];
        match &opts.record.spikes {
            SpikeRecord::None => {}
            SpikeRecord::All => flags.iter_mut().for_each(|f| *f |= RECORD_SPIKES),
            SpikeRecord::Neurons(ids) => ids
                .iter()
                .for_each(|id| flags[net.flat(*id) as usize] |= RECORD_SPIKES),
        }
        let mut probe_vars = Vec::new();
        for (slot, id) in probes.iter().enumerate() {
            let f = &mut flags[net.flat(*id) as usize];
            anyhow::ensure!(*f & NO_PROBE == NO_PROBE, "neuron {id:?} is probed twice");
            *f = (*f & RECORD_SPIKES) | slot as u32;
            probe_vars.push(net.pops[id.population as usize].model.state_vars());
        }

        let scale = net.scale_exp.map(|k| (1u64 << k) as f32);
        let globals = Globals {
            n_total: n,
            n_pops: n_pops as u32,
            ring_depth: depth,
            n_channels: channels,
            seed_lo: net.seed as u32,
            seed_hi: (net.seed >> 32) as u32,
            max_rec: 0,
            n_probes: probes.len() as u32,
            scale,
            inv_scale: scale.map(|s| 1.0 / s),
            dt_ms: net.dt_ms as f32,
            pad: [0; 3],
        };

        let d = &gpu.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let empty = |size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let init = |bytes: &[u8], usage| {
            let mut v = bytes.to_vec();
            v.resize(v.len().max(16), 0);
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &v,
                usage,
            })
        };

        let sim_buf = empty(32, storage);
        let globals_buf = init(
            bytemuck::bytes_of(&globals),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ring = empty(ring_bytes, storage);
        let spikes = empty(fits("spike list", n as u64 * 4)?, storage);
        let pop_of_buf = init(bytemuck::cast_slice(&pop_of), storage);
        let flags_buf = init(bytemuck::cast_slice(&flags), storage);
        let pop_counts = empty(count_bytes, storage);
        let rec_spikes = empty(rec_bytes, storage);
        let probe_out = empty(probe_bytes, storage);
        let indirect = empty(
            16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        );

        let layout0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shared"),
            entries: &[
                entry(0, RW),
                entry(1, RW),
                entry(2, RW),
                entry(3, RO),
                entry(4, RO),
                entry(5, RW),
                entry(6, RW),
                entry(7, RW),
                entry(8, UNIFORM),
            ],
        });
        let bind = |layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<_> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            })
        };
        let bind0 = bind(
            &layout0,
            &[
                &sim_buf,
                &ring,
                &spikes,
                &pop_of_buf,
                &flags_buf,
                &pop_counts,
                &rec_spikes,
                &probe_out,
                &globals_buf,
            ],
        );
        let pipeline = |src: &str, entry_point: &str, layout1: &wgpu::BindGroupLayout| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry_point),
                source: wgpu::ShaderSource::Wgsl(format!("{PHILOX}\n{COMMON}\n{src}").into()),
            });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout0), Some(layout1)],
                immediate_size: 0,
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        // Neuron-model groups: params (4 engine floats for background + the model's block per population).
        let model_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model"),
            entries: &[entry(0, RO), entry(1, RW), entry(2, RO), entry(3, UNIFORM)],
        });
        let mut groups = Vec::new();
        for g in &net.groups {
            let stride = 4 + g.model.block_len();
            let mut params = vec![0f32; net.pops.len() * stride];
            for (pi, p) in net
                .pops
                .iter()
                .enumerate()
                .filter(|(_, p)| p.model.name() == g.model.name())
            {
                let block = &mut params[pi * stride..(pi + 1) * stride];
                if let Some(b) = p.background {
                    block[0] = (b.k * b.rate_hz * net.dt_ms / 1000.0) as f32;
                    block[1] = b.weight as f32;
                    block[2] = b.receptor as f32;
                }
                block[4..].copy_from_slice(&g.model.param_block(&p.params, net.dt_ms));
            }
            fits(
                &format!("state of the {} neurons", g.model.name()),
                g.init_state.len() as u64 * 4,
            )?;
            let state = init(bytemuck::cast_slice(&g.init_state), storage);
            // Spike probability per step for rate-driven sources (initial `rate_hz`), zeros otherwise.
            let mut init_rates = vec![0f32; g.len as usize];
            for p in net
                .pops
                .iter()
                .filter(|p| p.model.rate_driven() && p.model.name() == g.model.name())
            {
                let prob =
                    spike_probability(p.params.get("rate_hz").copied().unwrap_or(0.0), net.dt_ms);
                init_rates[(p.start - g.start) as usize..(p.start - g.start + p.n) as usize]
                    .fill(prob);
            }
            let rates = init(bytemuck::cast_slice(&init_rates), storage);
            let params_buf = init(bytemuck::cast_slice(&params), storage);
            let quad = Quad([g.start, g.len, stride as u32, 0]);
            let uniform = init(bytemuck::bytes_of(&quad), wgpu::BufferUsages::UNIFORM);
            groups.push(GroupGpu {
                start: g.start,
                len: g.len,
                init_rates,
                pipeline: pipeline(g.model.wgsl().unwrap_or_default(), "update", &model_layout),
                bind: bind(&model_layout, &[&params_buf, &state, &rates, &uniform]),
                rates,
                state,
                init: g.init_state.clone(),
            });
        }

        let size_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("size"),
            entries: &[entry(0, RW)],
        });
        let size = (
            pipeline(include_str!("../shaders/size.wgsl"), "main", &size_layout),
            bind(&size_layout, &[&indirect]),
        );
        let end_step = pipeline(
            include_str!("../shaders/end_step.wgsl"),
            "main",
            &size_layout,
        );

        let deliver_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("deliver"),
            entries: &[entry(0, RO), entry(1, RO), entry(2, RO), entry(3, UNIFORM)],
        });
        let max_syn = limit.min(opts.max_chunk_bytes.unwrap_or(u64::MAX)) / 8;
        let mixes: Vec<f32> = net.mixes.iter().flatten().copied().collect();
        let mixes_buf = init(bytemuck::cast_slice(&mixes), storage);
        let mut deliver_binds = Vec::new();
        for (start, end) in chunk_rows(&net.row_ptr, max_syn)? {
            let base = net.row_ptr[start as usize];
            let rows: Vec<u32> = (start..=end)
                .map(|i| (net.row_ptr[i as usize] - base) as u32)
                .collect();
            fits("a chunk's row offsets", rows.len() as u64 * 4)?;
            let syn = &net.syn[base as usize..net.row_ptr[end as usize] as usize];
            let rows_buf = init(bytemuck::cast_slice(&rows), storage);
            let syn_buf = init(bytemuck::cast_slice(syn), storage);
            let uniform = init(
                bytemuck::bytes_of(&Quad([start, end, 0, 0])),
                wgpu::BufferUsages::UNIFORM,
            );
            deliver_binds.push(bind(
                &deliver_layout,
                &[&rows_buf, &syn_buf, &mixes_buf, &uniform],
            ));
        }
        let deliver = (
            pipeline(
                include_str!("../shaders/deliver.wgsl"),
                "main",
                &deliver_layout,
            ),
            deliver_binds,
        );

        Ok(Sim {
            step: 0,
            n_pops,
            pop_ranges: net.pops.iter().map(|p| (p.start, p.n)).collect(),
            pops: net
                .pops
                .iter()
                .map(|p| {
                    (
                        p.name.clone(),
                        p.model,
                        net.groups
                            .iter()
                            .position(|g| g.model.name() == p.model.name())
                            .unwrap_or(0),
                    )
                })
                .collect(),
            dt_ms: net.dt_ms,
            globals,
            max_rec_per_step: opts.max_rec_spikes_per_step,
            probe_vars,
            groups,
            bind0,
            size,
            deliver,
            end_step,
            sim_buf,
            globals_buf,
            ring,
            pop_counts,
            rec_spikes,
            probe_out,
            indirect,
            gpu,
        })
    }

    /// Advances the simulation by `steps` steps.
    pub fn run(&mut self, steps: u32) -> anyhow::Result<BatchResult> {
        let mut out = BatchResult {
            first_step: self.step,
            n_pops: self.n_pops,
            probe_vars: self.probe_vars.clone(),
            ..Default::default()
        };
        let mut left = steps;
        while left > 0 {
            let n = left.min(MAX_BATCH);
            let part = self.run_batch(n)?;
            out.append(part);
            left -= n;
        }
        Ok(out)
    }

    fn run_batch(&mut self, n: u32) -> anyhow::Result<BatchResult> {
        let q = &self.gpu.queue;
        let state = SimState {
            step_lo: self.step as u32,
            step_hi: (self.step >> 32) as u32,
            batch_lo: self.step as u32,
            batch_hi: (self.step >> 32) as u32,
            ..Zeroable::zeroed()
        };
        q.write_buffer(&self.sim_buf, 0, bytemuck::bytes_of(&state));
        self.globals.max_rec = n * self.max_rec_per_step;
        q.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&self.globals));

        let counts_bytes = n as u64 * self.n_pops as u64 * 4;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.pop_counts, 0, Some(counts_bytes));
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind0, &[]);
            for _ in 0..n {
                for g in &self.groups {
                    pass.set_pipeline(&g.pipeline);
                    pass.set_bind_group(1, &g.bind, &[]);
                    pass.dispatch_workgroups(g.len.div_ceil(64), 1, 1);
                }
                pass.set_pipeline(&self.size.0);
                pass.set_bind_group(1, &self.size.1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.deliver.0);
                for b in &self.deliver.1 {
                    pass.set_bind_group(1, b, &[]);
                    pass.dispatch_workgroups_indirect(&self.indirect, 0);
                }
                pass.set_pipeline(&self.end_step);
                pass.set_bind_group(1, &self.size.1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        let n_probes = self.probe_vars.len() as u64;
        let rec_cap = n as u64 * self.max_rec_per_step as u64;
        let probe_bytes = n as u64 * n_probes * MAX_VARS as u64 * 4;
        let mut reads = vec![
            (&self.sim_buf, 32),
            (&self.pop_counts, counts_bytes),
            (&self.rec_spikes, rec_cap * 8),
        ];
        if probe_bytes > 0 {
            reads.push((&self.probe_out, probe_bytes));
        }
        let data = self.gpu.read_after(enc, &reads)?;

        let st: SimState = bytemuck::pod_read_unaligned(&data[0]);
        let words: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(&data[2]);
        let kept = (st.rec_count as u64).min(rec_cap) as usize;
        let mut spikes: Vec<(u64, u32)> = words[..kept]
            .iter()
            .map(|w| (self.step + w[0] as u64, w[1]))
            .collect();
        spikes.sort_unstable();
        let id_of = |flat: u32| {
            let (pop, (start, _)) = self
                .pop_ranges
                .iter()
                .enumerate()
                .find(|(_, (s, len))| (*s..s + len).contains(&flat))
                .expect("flat index");
            NeuronId {
                partition: 0,
                population: pop as u16,
                index: flat - start,
            }
        };
        let result = BatchResult {
            first_step: self.step,
            steps: n,
            n_pops: self.n_pops,
            pop_counts: bytemuck::pod_collect_to_vec(&data[1]),
            spikes: spikes
                .into_iter()
                .map(|(step, flat)| Spike {
                    step,
                    id: id_of(flat),
                })
                .collect(),
            dropped_spikes: st.dropped as u64,
            probes: if probe_bytes > 0 {
                bytemuck::pod_collect_to_vec(&data[3])
            } else {
                Vec::new()
            },
            probe_vars: self.probe_vars.clone(),
        };
        self.step += n as u64;
        Ok(result)
    }

    /// Back to the initial state: step 0, initial neuron state, empty ring buffers.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        for g in &self.groups {
            self.gpu
                .queue
                .write_buffer(&g.state, 0, bytemuck::cast_slice(&g.init));
            self.gpu
                .queue
                .write_buffer(&g.rates, 0, bytemuck::cast_slice(&g.init_rates));
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.ring, 0, None);
        self.gpu.queue.submit([enc.finish()]);
        self.step = 0;
        Ok(())
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    /// Sets the firing rates (Hz) of a Poisson source population from the next step on. `+inf` means a
    /// spike every step.
    pub fn set_rates(&mut self, pop: u16, rates_hz: &[f32]) -> anyhow::Result<()> {
        let (name, model, gi) = self
            .pops
            .get(pop as usize)
            .ok_or_else(|| anyhow::anyhow!("no population {pop}"))?;
        anyhow::ensure!(
            model.rate_driven(),
            "population {name} is not a Poisson source"
        );
        let (start, n) = self.pop_ranges[pop as usize];
        anyhow::ensure!(
            rates_hz.len() == n as usize,
            "population {name} has {n} neurons, got {} rates",
            rates_hz.len()
        );
        anyhow::ensure!(
            rates_hz.iter().all(|r| *r >= 0.0),
            "rates for {name} must be ≥ 0 (no NaN)"
        );
        let probs: Vec<f32> = rates_hz
            .iter()
            .map(|&r| spike_probability(r as f64, self.dt_ms))
            .collect();
        let g = &self.groups[*gi];
        self.gpu.queue.write_buffer(
            &g.rates,
            (start - g.start) as u64 * 4,
            bytemuck::cast_slice(&probs),
        );
        Ok(())
    }

    pub fn adapter_name(&self) -> &str {
        &self.gpu.adapter_name
    }
}

/// Probability of at least one spike in a step of `dt_ms` at `rate_hz` (1 for an infinite rate).
fn spike_probability(rate_hz: f64, dt_ms: f64) -> f32 {
    (1.0 - (-rate_hz * dt_ms / 1000.0).exp()) as f32
}
