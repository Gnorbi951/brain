// Poisson spike source. `rates` holds each neuron's spike probability per step, 1 − exp(−rate·dt),
// computed on the CPU (so an infinite rate is exactly 1 and no infinities reach the GPU).

@group(1) @binding(2) var<storage, read> rates: array<f32>;
@group(1) @binding(3) var<uniform> grp: Group;

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local = gid.x;
    if (local >= grp.len) {
        return;
    }
    let i = grp.start + local;
    if (uniform01(rng(i, TAG_POISSON_SOURCE, 0u).x) <= rates[local]) {
        emit_spike(i);
    }
}
