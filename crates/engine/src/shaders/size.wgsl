// Turns this step's spike count into indirect dispatch arguments for delivery (no CPU round trip).

@group(1) @binding(0) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let c = atomicLoad(&sim.spike_count);
    args[0] = min(c, 65535u);
    args[1] = (c + 65534u) / 65535u;
    args[2] = 1u;
}
