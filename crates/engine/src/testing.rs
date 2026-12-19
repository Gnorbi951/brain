//! Helpers for the engine's own tests: inline model builders and GPU probes. Not part of the public API.

use crate::gpu::Gpu;
use wgpu::util::DeviceExt;

/// Runs a one-off kernel `main` (workgroup size 64, one thread per output element of `out_words` u32s).
/// Binding 0 is `uniform_words` as a uniform, bindings 1.. are `inputs` (read-only storage), and the last
/// binding is the read-write output.
fn run_kernel(
    src: &str,
    uniform_words: &[u32],
    inputs: &[&[u32]],
    out_words: usize,
    threads: u32,
) -> anyhow::Result<Vec<u32>> {
    let gpu = Gpu::new()?;
    let d = &gpu.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("test kernel"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("test kernel"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let init = |words: &[u32], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage,
        })
    };
    let uniform = init(uniform_words, wgpu::BufferUsages::UNIFORM);
    let ins: Vec<_> = inputs
        .iter()
        .map(|w| init(w, wgpu::BufferUsages::STORAGE))
        .collect();
    let out = init(
        &vec![0u32; out_words],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: uniform.as_entire_binding(),
    }];
    for (i, b) in ins.iter().chain(std::iter::once(&out)).enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: i as u32 + 1,
            resource: b.as_entire_binding(),
        });
    }
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(threads.div_ceil(64), 1, 1);
    }
    gpu.queue.submit([enc.finish()]);
    Ok(bytemuck::cast_slice(&gpu.read(&out, out_words as u64 * 4)?).to_vec())
}

/// Runs the WGSL `philox` function on the GPU for each counter.
pub fn philox_gpu(ctrs: &[[u32; 4]], key: [u32; 2]) -> anyhow::Result<Vec<[u32; 4]>> {
    let src = format!(
        "{}\n{}",
        include_str!("shaders/philox.wgsl"),
        r#"
@group(0) @binding(0) var<uniform> key: vec4<u32>;
@group(0) @binding(1) var<storage, read> ctrs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&out)) {
        out[id.x] = philox(ctrs[id.x], key.xy);
    }
}
"#
    );
    let flat: Vec<u32> = ctrs.iter().flatten().copied().collect();
    let out = run_kernel(
        &src,
        &[key[0], key[1], 0, 0],
        &[&flat],
        flat.len(),
        ctrs.len() as u32,
    )?;
    Ok(out.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
}

// ---------- inline model text for tests ----------

/// A LIF population (Potjans–Diesmann neuron). `params_extra` is appended inside the params table, e.g. `", I_e = 500.0"`.
pub fn lif(name: &str, n: u32, params_extra: &str, extra: &str) -> String {
    format!(
        r#"
[[population]]
name = "{name}"
model = "lif"
source = "test"
status = "assumption"
n = {n}
represents = {n}
params = {{ tau_m = 10.0, C_m = 250.0, E_L = -65.0, V_th = -50.0, V_reset = -65.0, t_ref = 2.0, tau_syn_ex = 0.5, tau_syn_in = 0.5{params_extra} }}
{extra}
"#
    )
}

pub fn adex(name: &str, n: u32, params_extra: &str) -> String {
    format!(
        r#"
[[population]]
name = "{name}"
model = "adex"
source = "test"
status = "assumption"
n = {n}
represents = {n}
params = {{ C_m = 281.0, g_L = 30.0, E_L = -70.6, V_T = -50.4, Delta_T = 2.0, V_reset = -70.6, V_peak = -40.4, t_ref = 0.0, a = 4.0, b = 80.5, tau_w = 144.0, E_ampa = 0.0, tau_ampa = 2.0, E_nmda = 0.0, tau_nmda_rise = 2.0, tau_nmda_decay = 100.0, E_gaba_a = -70.0, tau_gaba_a = 5.0, E_gaba_b = -95.0, tau_gaba_b_rise = 50.0, tau_gaba_b_decay = 200.0{params_extra} }}
"#
    )
}

pub fn proj(from: &str, to: &str, mix: &str, rule: &str, weight: &str, delay: &str) -> String {
    format!(
        r#"
[[projection]]
from = "{from}"
to = "{to}"
mix = "{mix}"
source = "test"
status = "assumption"
rule = {rule}
weight = {weight}
delay_ms = {delay}
"#
    )
}

pub fn model(seed: u64, parts: &[String]) -> String {
    let mut s = format!(
        r#"
[model]
name = "t"
dt_ms = 0.1
seed = {seed}

[receptor_mix.exc]
transmitter = "glutamate"
source = "test"
status = "assumption"
ex = 1.0

[receptor_mix.inh]
transmitter = "gaba"
source = "test"
status = "assumption"
in = 1.0

[receptor_mix.ampa]
transmitter = "glutamate"
source = "test"
status = "assumption"
ampa = 1.0

[receptor_mix.nmda]
transmitter = "glutamate"
source = "test"
status = "assumption"
nmda = 1.0

[receptor_mix.gaba_a]
transmitter = "gaba"
source = "test"
status = "assumption"
gaba_a = 1.0

[receptor_mix.gaba_b]
transmitter = "gaba"
source = "test"
status = "assumption"
gaba_b = 1.0
"#
    );
    for p in parts {
        s.push_str(p);
    }
    s
}

/// A Poisson source population; `params` goes inside the params table, e.g. `"rate_hz = 20.0"`.
pub fn poisson(name: &str, n: u32, params: &str) -> String {
    format!(
        r#"
[[population]]
name = "{name}"
model = "poisson"
source = "test"
status = "assumption"
n = {n}
represents = {n}
params = {{ {params} }}
"#
    )
}

/// Evaluates the AdEx kernel's own `mg_block` WGSL function on the GPU for each voltage (mV).
pub fn mg_block_gpu(v_mv: &[f32], mg_mm: f32) -> anyhow::Result<Vec<f32>> {
    let adex = include_str!("shaders/adex.wgsl");
    let start = adex
        .find("fn mg_block")
        .expect("adex.wgsl defines mg_block");
    let end = start
        + adex[start..]
            .find("\n}\n")
            .expect("mg_block ends with a closing brace")
        + 3;
    let src = format!(
        "{}\n{}",
        &adex[start..end],
        r#"
@group(0) @binding(0) var<uniform> u: vec4<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&v)) {
        out[id.x] = mg_block(v[id.x], u.x);
    }
}
"#
    );
    let u = [mg_mm.to_bits(), 0, 0, 0];
    let v: Vec<u32> = v_mv.iter().map(|x| x.to_bits()).collect();
    let out = run_kernel(&src, &u, &[&v], v_mv.len(), v_mv.len() as u32)?;
    Ok(out.into_iter().map(f32::from_bits).collect())
}
