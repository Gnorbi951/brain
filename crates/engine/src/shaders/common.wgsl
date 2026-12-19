// Bindings and helpers shared by every kernel (group 0). Prepended after philox.wgsl.

struct SimState {
    step_lo: u32,
    step_hi: u32,
    batch_lo: u32,
    batch_hi: u32,
    spike_count: atomic<u32>,
    rec_count: atomic<u32>,
    dropped: atomic<u32>,
    pad: u32,
}

struct Globals {
    n_total: u32,
    n_pops: u32,
    ring_depth: u32,
    n_channels: u32,
    seed_lo: u32,
    seed_hi: u32,
    max_rec: u32,
    n_probes: u32,
    scale: vec4<f32>,      // 2^k per channel: float → fixed point
    inv_scale: vec4<f32>,  // 2^-k per channel: fixed point → float
    dt_ms: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const MAX_VARS: u32 = 10u;
const NO_PROBE: u32 = 0x7fffffffu;
const RECORD_SPIKES: u32 = 0x80000000u;
const TAG_BACKGROUND: u32 = 0u;
const TAG_POISSON_SOURCE: u32 = 1u;

@group(0) @binding(0) var<storage, read_write> sim: SimState;
@group(0) @binding(1) var<storage, read_write> ring: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> spikes: array<u32>;
@group(0) @binding(3) var<storage, read> pop_of: array<u32>;
@group(0) @binding(4) var<storage, read> rec_flags: array<u32>;  // bit 31: record spikes; bits 0–30: probe slot
@group(0) @binding(5) var<storage, read_write> pop_counts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> rec_spikes: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> probe_out: array<f32>;
@group(0) @binding(8) var<uniform> g: Globals;

fn step_in_batch() -> u32 {
    return sim.step_lo - sim.batch_lo;
}

// The 64-bit step modulo the ring depth (≤ 4096, so every product stays below 2^24).
fn step_slot() -> u32 {
    let d = g.ring_depth;
    let two32 = (0xffffffffu % d + 1u) % d;
    return ((sim.step_hi % d) * two32 + sim.step_lo % d) % d;
}

fn ring_index(slot: u32, ch: u32, i: u32) -> u32 {
    return (slot * g.n_channels + ch) * g.n_total + i;
}

// Reads and clears this step's input to neuron i on channel ch.
fn take_input(i: u32, ch: u32) -> f32 {
    return f32(atomicExchange(&ring[ring_index(step_slot(), ch, i)], 0)) * g.inv_scale[ch];
}

fn rng(i: u32, tag: u32, draw: u32) -> vec4<u32> {
    let ctr = vec4<u32>(i, sim.step_lo, (sim.step_hi & 0xffffu) | (draw << 16u), tag);
    return philox(ctr, vec2<u32>(g.seed_lo, g.seed_hi));
}

// Uniform in (0, 1] from the top 24 bits.
fn uniform01(x: u32) -> f32 {
    return (f32(x >> 8u) + 1.0) * (1.0 / 16777216.0);
}

// Poisson sample by Knuth's multiplication method (λ ≤ 50, enforced when the model is loaded).
fn poisson_small(lambda: f32, i: u32, tag: u32) -> u32 {
    let limit = exp(-lambda);
    var p = 1.0;
    var k = 0u;
    var r = rng(i, tag, 0u);
    loop {
        let j = k % 4u;
        if (j == 0u && k > 0u) {
            r = rng(i, tag, k / 4u);
        }
        p = p * uniform01(r[j]);
        if (p <= limit || k >= 1000u) {
            break;
        }
        k = k + 1u;
    }
    return k;
}

fn emit_spike(i: u32) {
    let n = atomicAdd(&sim.spike_count, 1u);
    spikes[n] = i;
    let s = step_in_batch();
    atomicAdd(&pop_counts[s * g.n_pops + pop_of[i]], 1u);
    if ((rec_flags[i] & RECORD_SPIKES) != 0u) {
        let r = atomicAdd(&sim.rec_count, 1u);
        if (r < g.max_rec) {
            rec_spikes[r] = vec2<u32>(s, i);
        } else {
            atomicAdd(&sim.dropped, 1u);
        }
    }
}

// Index of neuron i's first probe value for this step, or NO_PROBE.
fn probe_base(i: u32) -> u32 {
    let slot = rec_flags[i] & NO_PROBE;
    if (slot == NO_PROBE) {
        return NO_PROBE;
    }
    return (step_in_batch() * g.n_probes + slot) * MAX_VARS;
}

// Group 1 of every neuron-model kernel.
struct Group {
    start: u32,
    len: u32,
    stride: u32,  // floats per population block: 4 engine values (background) + the model's block
    pad: u32,
}
