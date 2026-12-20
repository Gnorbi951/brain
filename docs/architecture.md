# Architecture

The design and its reasons are in the [spec](superpowers/specs/2026-12-19-neuron-simulation-engine-design.md).
This page describes what was built. The code's own documentation is the rustdoc: `cargo doc --open`.

```
models/*.toml ──► brain_engine (crates/engine, Rust library)
                    ├─ model     loader + validation; keeps every number's source and status
                    ├─ build     network builder on the CPU (Philox RNG): positions, synapses, delays
                    ├─ gpu       stepper: WGSL kernels through wgpu, ring buffers, recorder
                    ├─ stim      retina: turns a bar on screen into firing rates of the retina cells
                    ├─ readout   onset latencies, rates and ISI statistics
                    └─ session   simulator + retina + latency read-out on one clock
brain (crates/server, binary)
  ├─ engine thread   runs the Session in paced batches; applies controls; broadcasts frames
  └─ axum            serves viewer/ and /ws (token-protected in LAN mode)
viewer/index.html (browser, three.js) ◄── hello, frames: rates, sampled spikes, latencies ── /ws
                                       ──► controls: play, pause, speed, flash, reset
anatomy/ ──► viewer/data/brain.json + brain.bin: 3D anatomy, regions for placing neurons
```

## The step loop

All per-step work runs on the GPU as WGSL compute, once per time step (dt = 0.1 ms):

1. **Neurons.** One dispatch per neuron model, covering every population of that model. Each neuron reads
   and clears its input for this step from a ring buffer and integrates. If it spikes, it appends itself to
   the spike list, counts itself for its population and, if recorded, writes its spike to the recorder.
   Probed neurons write their voltages. LIF uses exact exponential integration; AdEx uses forward Euler with conductance
   receptors (AMPA, NMDA with the Jahr–Stevens Mg²⁺ block, GABA-A and GABA-B). Poisson cells fire with
   probability 1 − exp(−rate·dt).
2. **Size the delivery.** One thread turns the spike count into the size of the next dispatch, so it stays
   on the GPU (indirect dispatch).
3. **Deliver.** Each spike's synapse row (compressed, 8 bytes a synapse) adds its weight to the target's
   ring-buffer slot at (now + delay).
4. **End of step.** The step counter advances and the spike list is emptied.

Up to 1,000 steps go into one GPU submission, and the results are read back once at the end. The readback
blocks the engine thread, a deliberate shortcut (spec §8 says asynchronous). A model with a retina is
stepped in 1 ms chunks, because the retina's rates are updated every millisecond of model time.

## Determinism

- Synaptic input is summed as fixed-point `i32` with integer atomics, so the order in which GPU threads add
  it does not matter.
- Every random number comes from Philox4x32-10 keyed by the model seed, a stream tag, the neuron and the
  step. That covers connectivity, positions, initial states, Poisson spikes and background input.
- The same model, seed and inputs give bit-identical spikes on the same machine. Other GPUs give
  statistically equivalent runs.

## Model files

TOML. The rustdoc of `brain_engine::model` has the full schema. In short:

- `[model]` has `name`, `dt_ms` (must be 0.1), `seed` and an optional `description`.
- `[receptor_mix.<name>]` gives a transmitter and each receptor's share of a weight.
- `[[population]]` has a neuron model, region, size `n` and the real count it `represents`. It can also
  carry parameters, initial-state distributions, Poisson background, a visual-field patch (`retinotopy`)
  and a `retina` stimulus table.
- `[[projection]]` has a connection rule (`pairwise`, `fixed_indegree` or `fixed_total`), an optional
  retinotopic Gaussian, a weight and a delay. The delay is either a distribution or a path length and
  conduction velocity.
- `[[latency_window]]` gives the published onset-latency range for a population.

**Provenance.** Every number outside `[model]` has a `source` and a `status`: `data`, `simplified` or
`assumption`. It is written on the number or inherited from the nearest enclosing table. A file that
leaves one out does not load. Tuned values are `assumption`s whose `note` reads "tuned: <criterion>". The
model pages are generated from these entries:

- [Brunel 2000](model/brunel2000.md);
- [Potjans–Diesmann 2014](model/potjans_diesmann2014.md);
- [the visual pathway](model/visual_pathway.md).

## The viewer protocol

JSON text messages over one WebSocket, `/ws`. With a token set, `/ws` and every file need `?k=<token>`.
The rustdoc of `brain_server::protocol` has the details.

- **`hello`**, once on connect, carries:
  - the model and its populations (region, size, the real count each represents);
  - the sampled neurons (at most 3,000, with visual-field positions);
  - every provenance entry;
  - the scenarios and conditions, with unbuilt ones marked unavailable;
  - the latency definition, and the windows with their sources, statuses and notes.
- **`frame`**, once per batch (about 20 a second), carries:
  - model time, and whether the engine is playing;
  - the rate of every population over the batch;
  - sampled spikes as `[sample id, t_ms]`;
  - requested and achieved speed;
  - latencies since the latest flash, and that flash.

  A frame without spikes also follows `hello` and every control. So a viewer that connects while the
  engine is paused, or another viewer's pause, still shows the right time and state.
- **`error`**: a rejected control, or the engine failing.

**Controls:** `play`, `pause`, `speed` (1e-4 to 1), `reset` and `flash` (a bar's position, size,
orientation, contrast and duration). Each is validated before it reaches the engine. A message over 4 KiB
closes the socket.

**Pacing and slow clients.** The engine paces itself so that wall time = model time ÷ speed, and reports
the speed it actually reaches. A viewer that falls behind skips to the newest frame, so a phone on weak
Wi-Fi never slows the engine or other viewers.
