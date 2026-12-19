// Leaky integrate-and-fire with exponential synaptic currents, integrated exactly
// (Rotter & Diesmann 1999; same order as NEST iaf_psc_exp).

@group(1) @binding(0) var<storage, read> params: array<f32>;
@group(1) @binding(1) var<storage, read_write> state: array<f32>;
@group(1) @binding(3) var<uniform> grp: Group;

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local = gid.x;
    if (local >= grp.len) {
        return;
    }
    let i = grp.start + local;
    let n = grp.len;
    let b = pop_of[i] * grp.stride;
    let m = b + 4u;
    // block: P22 P11ex P11in P21ex P21in P20 E_L V_th V_reset refr_steps I_e
    let p22 = params[m];
    let e_l = params[m + 6u];

    var v = state[local];
    var i_ex = state[n + local];
    var i_in = state[2u * n + local];
    var refr = state[3u * n + local];

    var in_ex = take_input(i, 0u);
    var in_in = take_input(i, 1u);
    let lambda = params[b];
    if (lambda > 0.0) {
        let w = params[b + 1u] * f32(poisson_small(lambda, i, TAG_BACKGROUND));
        if (params[b + 2u] == 0.0) {
            in_ex = in_ex + w;
        } else {
            in_in = in_in + w;
        }
    }

    if (refr > 0.0) {
        refr = refr - 1.0;
        v = params[m + 8u];
    } else {
        v = e_l + (v - e_l) * p22 + i_ex * params[m + 3u] + i_in * params[m + 4u] + params[m + 10u] * params[m + 5u];
    }
    i_ex = i_ex * params[m + 1u] + in_ex;
    i_in = i_in * params[m + 2u] + in_in;
    if (v >= params[m + 7u]) {
        emit_spike(i);
        v = params[m + 8u];
        refr = params[m + 9u];
    }

    state[local] = v;
    state[n + local] = i_ex;
    state[2u * n + local] = i_in;
    state[3u * n + local] = refr;
    let pb = probe_base(i);
    if (pb != NO_PROBE) {
        probe_out[pb] = v;
        probe_out[pb + 1u] = i_ex;
        probe_out[pb + 2u] = i_in;
        probe_out[pb + 3u] = refr;
    }
}
