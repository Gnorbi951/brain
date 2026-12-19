//! GPU access through wgpu, and splitting synapse rows into buffer-sized chunks.

pub mod sim;

/// A GPU device with the adapter's own limits.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub limits: wgpu::Limits,
    pub adapter_name: String,
}

impl Gpu {
    /// Opens the high-performance adapter. `WGPU_BACKEND` (for example `vulkan`) restricts the backends tried.
    pub fn new() -> anyhow::Result<Gpu> {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        let backends = desc.backends;
        let instance = wgpu::Instance::new(desc);
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter = pollster::block_on(instance.request_adapter(&options)).map_err(|e| {
            anyhow::anyhow!("no GPU adapter found ({e}); backends tried: {backends:?}")
        })?;
        let limits = adapter.limits();
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("brain engine"),
                required_limits: limits.clone(),
                ..Default::default()
            }))?;
        Ok(Gpu {
            device,
            queue,
            limits,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
        })
    }

    /// Copies `size` bytes of `buffer` (which needs `COPY_SRC`) back to the CPU, waiting for the GPU.
    pub fn read(&self, buffer: &wgpu::Buffer, size: u64) -> anyhow::Result<Vec<u8>> {
        let enc = self.device.create_command_encoder(&Default::default());
        Ok(self.read_after(enc, &[(buffer, size)])?.remove(0))
    }

    /// Submits `enc` followed by copies of the given buffer prefixes, then waits once and returns their bytes.
    pub fn read_after(
        &self,
        mut enc: wgpu::CommandEncoder,
        bufs: &[(&wgpu::Buffer, u64)],
    ) -> anyhow::Result<Vec<Vec<u8>>> {
        let staging: Vec<wgpu::Buffer> = bufs
            .iter()
            .map(|(b, size)| {
                let s = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback"),
                    size: (*size).max(4),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if *size > 0 {
                    enc.copy_buffer_to_buffer(b, 0, &s, 0, *size);
                }
                s
            })
            .collect();
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        for s in &staging {
            let tx = tx.clone();
            s.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        }
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        for _ in &staging {
            rx.recv()??;
        }
        let mut out = Vec::new();
        for (s, (_, size)) in staging.iter().zip(bufs) {
            out.push(s.slice(..).get_mapped_range()?[..*size as usize].to_vec());
            s.unmap();
        }
        Ok(out)
    }
}

/// Presynaptic ranges `[start, end)`, each with at most `max_syn` synapses, split only between rows.
pub fn chunk_rows(row_ptr: &[u64], max_syn: u64) -> anyhow::Result<Vec<(u32, u32)>> {
    let n = row_ptr.len().saturating_sub(1) as u32;
    let mut chunks = Vec::new();
    let mut start = 0u32;
    for pre in 0..n {
        let len = row_ptr[pre as usize + 1] - row_ptr[pre as usize];
        anyhow::ensure!(
            len <= max_syn,
            "neuron {pre} has {len} synapses, more than fit one buffer ({max_syn})"
        );
        if row_ptr[pre as usize + 1] - row_ptr[start as usize] > max_syn {
            chunks.push((start, pre));
            start = pre;
        }
    }
    chunks.push((start, n));
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_rows_splits_at_row_boundaries() {
        assert_eq!(
            chunk_rows(&[0, 3, 6, 9, 12], 7).unwrap(),
            vec![(0, 2), (2, 4)]
        );
        assert_eq!(chunk_rows(&[0, 3, 6, 9, 12], 100).unwrap(), vec![(0, 4)]);
        assert_eq!(chunk_rows(&[0, 0, 0], 7).unwrap(), vec![(0, 2)]);
    }

    #[test]
    fn chunk_rows_rejects_oversized_row() {
        let e = chunk_rows(&[0, 9], 7).unwrap_err().to_string();
        assert!(e.contains("neuron 0"), "{e}");
    }
}
