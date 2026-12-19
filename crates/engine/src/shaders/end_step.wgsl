// Advances the step counter and empties the spike list.

@compute @workgroup_size(1)
fn main() {
    sim.step_lo = sim.step_lo + 1u;
    if (sim.step_lo == 0u) {
        sim.step_hi = sim.step_hi + 1u;
    }
    atomicStore(&sim.spike_count, 0u);
}
