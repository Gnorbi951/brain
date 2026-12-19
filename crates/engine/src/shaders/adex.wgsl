// Adaptive exponential integrate-and-fire (Brette & Gerstner 2005) with AMPA, NMDA, GABA-A and GABA-B
// conductances. Forward Euler, every derivative from the state at the start of the step (Brian2 'euler').

// Fraction of NMDA channels not blocked by Mg²⁺ (Jahr & Stevens 1990); v in mV, mg in mM.
fn mg_block(v: f32, mg: f32) -> f32 {
    return 1.0 / (1.0 + exp(-0.062 * v) * mg / 3.57);
}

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
    // block: dt/C g_L E_L V_T Delta_T V_reset V_peak refr_steps a b dt/tau_w I_e
    //        E_ampa dt/tau_ampa E_nmda dt/tau_nmda_rise dt/tau_nmda_decay mg f_nmda
    //        E_gaba_a dt/tau_gaba_a E_gaba_b dt/tau_gaba_b_rise dt/tau_gaba_b_decay f_gaba_b

    var s: array<f32, 9>;
    for (var k = 0u; k < 9u; k = k + 1u) {
        s[k] = state[k * n + local];
    }
    var inp = vec4<f32>(take_input(i, 0u), take_input(i, 1u), take_input(i, 2u), take_input(i, 3u));
    let lambda = params[b];
    if (lambda > 0.0) {
        inp[u32(params[b + 2u])] += params[b + 1u] * f32(poisson_small(lambda, i, TAG_BACKGROUND));
    }

    // 1. inputs
    s[2] += inp[0];
    s[4] += params[m + 18u] * inp[1];
    s[5] += inp[2];
    s[7] += params[m + 24u] * inp[3];

    // 2. Euler step from the start-of-step state
    let v = s[0];
    let w = s[1];
    let e_l = params[m + 2u];
    let g_l = params[m + 1u];
    let delta_t = params[m + 4u];
    let i_syn = s[2] * (v - params[m + 12u]) + s[3] * mg_block(v, params[m + 17u]) * (v - params[m + 14u])
        + s[5] * (v - params[m + 19u]) + s[6] * (v - params[m + 21u]);
    let spike_current = g_l * delta_t * exp(min((v - params[m + 3u]) / delta_t, 20.0));
    let dv = params[m] * (-g_l * (v - e_l) + spike_current - w - i_syn + params[m + 11u]);
    s[1] = w + params[m + 10u] * (params[m + 8u] * (v - e_l) - w);
    s[2] = s[2] - s[2] * params[m + 13u];
    let g_nmda = s[3];
    s[3] = g_nmda + (s[4] - g_nmda) * params[m + 16u];
    s[4] = s[4] - s[4] * params[m + 15u];
    s[5] = s[5] - s[5] * params[m + 20u];
    let g_gaba_b = s[6];
    s[6] = g_gaba_b + (s[7] - g_gaba_b) * params[m + 23u];
    s[7] = s[7] - s[7] * params[m + 22u];

    // 3. refractoriness, threshold, reset
    if (s[8] > 0.0) {
        s[8] = s[8] - 1.0;
        s[0] = params[m + 5u];
    } else {
        s[0] = v + dv;
        if (s[0] >= params[m + 6u]) {
            emit_spike(i);
            s[0] = params[m + 5u];
            s[1] = s[1] + params[m + 9u];
            s[8] = params[m + 7u];
        }
    }

    // 4. store and probe
    let pb = probe_base(i);
    for (var k = 0u; k < 9u; k = k + 1u) {
        state[k * n + local] = s[k];
        if (pb != NO_PROBE) {
            probe_out[pb + k] = s[k];
        }
    }
}
