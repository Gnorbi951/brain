//! GPU probes for the integration tests. Not part of the public API.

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
