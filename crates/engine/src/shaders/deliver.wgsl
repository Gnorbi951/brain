// Spike delivery for one chunk of presynaptic rows: one workgroup per spike, threads stride over its row.
// Inputs are added as fixed-point integers, so the result does not depend on thread order.

struct Chunk {
    pre_start: u32,
    pre_end: u32,
    pad0: u32,
    pad1: u32,
}

@group(1) @binding(0) var<storage, read> row_ptr: array<u32>;   // relative to this chunk
@group(1) @binding(1) var<storage, read> syn: array<vec2<u32>>;
@group(1) @binding(2) var<storage, read> mixes: array<vec4<f32>>;
@group(1) @binding(3) var<uniform> chunk: Chunk;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let s = wid.y * 65535u + wid.x;
    if (s >= atomicLoad(&sim.spike_count)) {
        return;
    }
    let pre = spikes[s];
    if (pre < chunk.pre_start || pre >= chunk.pre_end) {
        return;
    }
    let r = pre - chunk.pre_start;
    let end = row_ptr[r + 1u];
    let now = step_slot();
    for (var k = row_ptr[r] + lid; k < end; k = k + 64u) {
        let sy = syn[k];
        let w = unpack2x16float(sy.y).x;
        let slot = (now + ((sy.y >> 16u) & 0xfffu)) % g.ring_depth;
        let f = mixes[sy.y >> 28u];
        for (var ch = 0u; ch < g.n_channels; ch = ch + 1u) {
            if (f[ch] != 0.0) {
                atomicAdd(&ring[ring_index(slot, ch, sy.x)], i32(round(w * f[ch] * g.scale[ch])));
            }
        }
    }
}
