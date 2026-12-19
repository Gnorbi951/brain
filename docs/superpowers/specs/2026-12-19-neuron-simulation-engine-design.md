# Brain simulator: spiking engine, visual-pathway proof of concept, and the road to scale

Date: 2026-12-19. Status: draft, awaiting the owner's approval.

## 1. Why this exists

This is an open-source simulator of the human brain. It is grounded in real anatomy, and its neurons fire the
way real neurons do. The viewer should be catchy for anyone and still scientific.

You look at a real brain, zoom in, and trigger a scenario: a flash of light, a painful stimulus, a movement,
dreaming, or a disease such as Parkinson's. Then you watch where activity flows and where it fades.

- **The simulation decides what lights up.** Nothing is a pre-made animation.
- **The app is open about its limits.** It says what is measured data, what is simplified, and what is
  assumed.

It runs on the owner's PC (Ryzen 7 5700X, 32 GB RAM, RTX 3060 with 12 GB, Linux). It can be viewed from a
desktop or phone browser on the home network.

## 2. Decided in conversation

- **Accuracy level.** Synapses, neurotransmitters and other core parts behave accurately, but are abstracted
  above the molecular level. The focus is on neuron firing.
- **Engine.** Our own engine, written in Rust and running on the graphics card, with the viewer in the browser
  (approach A, §5).
- **First proof of concept (POC).** The visual pathway, with about 45,000–50,000 neurons. Playback runs at
  1/100 speed by default.
- **Phase 2.** The full count of ~86 billion neurons is out of reach on this PC (§10). Simulating what makes
  brains intelligent is being considered instead; the target is still open.
- **Look.** Realistic anatomy, as in the approved mockup (`prototype/brain-explorer/`).
- **Project.** Open source with a licence, documented throughout, and tested.

## 3. Goals

**Phase 1 POC (the build target of this design)**

1. A GPU spiking engine in Rust that simulates ~50k neurons of the left visual pathway, at 1/100 of real time
   or faster, on the RTX 3060.
2. A bar flashed in the right visual field produces activity that travels from the retina to the LGN, then V1
   (by layer), then V2/V3, then MT and IT. The latencies *emerge* from the model.
3. The viewer, evolved from the mockup, shows the live simulation on the 3D brain:
   - spiking neurons;
   - activity per region;
   - a spike raster;
   - measured latencies;
   - where each parameter comes from.

   Scenarios and conditions that aren't built yet are shown as "coming later". They are never faked.
4. Tests prove the engine correct against analytic results, reference simulators and published benchmarks
   (§9).

**Phase 1 after the POC (designed for now, built later)**

- Cell types modelled in the Hodgkin–Huxley style, for example thalamic T-type Ca²⁺ bursts.
- Short-term synaptic plasticity.
- Neuromodulators: dopamine, acetylcholine, noradrenaline and serotonin.
- Learning rules: STDP and dopamine-gated STDP.
- The remaining scenarios: pain, movement, dreaming and Parkinson's.

**Phase 2:** scale up; the target is still open (§10).

## 4. Non-goals and anti-goals

**Non-goals for Phase 1:**

- molecular detail;
- dendritic compartments;
- glia and blood flow;
- the whole brain in the POC (only the visual pathway is simulated; the rest is shown as static anatomy);
- more than one GPU;
- running the simulation on a phone (the phone is only a viewer);
- packaged releases for Windows or macOS (wgpu should work there, but only Linux is tested).

**Anti-goals.** Any of these would make the project a failure, even if it technically works:

- anything that looks simulated but is animated by hand;
- a parameter with no stated source or status;
- hiding the scale (the viewer always shows how many real neurons one simulated neuron stands for);
- core features that work on only one GPU vendor.

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked by the owner)** | Our own engine: Rust plus GPU compute shaders through wgpu, with a browser viewer | Full control over live interaction, learning and model features. Runs on any modern GPU. It is the biggest build, because no mature Rust simulator exists, so tests must prove it correct. |
| B | GeNN (a GPU code generator) driven from Python, plus our viewer | The least simulator code and proven speed. But it centres on NVIDIA's CUDA, has a heavy toolchain, and is built for batch runs, so live control would have to be bolted on. |
| C | Brian2 (Python) | The most readable model definitions. But it is the slowest option and isn't built for live interaction. Used here only as a test reference. |

Two other options were dropped: C++/CUDA (NVIDIA-only and harder to get right) and Julia (little support for
live GPU apps).

## 6. Architecture

```
models/*.toml ──► engine (Rust library)
                    ├─ model loader + validation (keeps every parameter's source)
                    ├─ network builder (CPU, seeded RNG) ──► GPU buffers
                    └─ stepper (WGSL kernels via wgpu) ──► recorder
server (Rust binary): runs the engine, serves viewer/ and a WebSocket
viewer/ (browser, three.js) ◄── frames: activity, latencies ── server
                            ──► controls: play, speed, stimulus, reset
anatomy/ (the mockup's data pipeline) ──► brain model for the viewer, regions for placing neurons
```

**Server access.** The server listens on localhost by default. A `--lan` flag exposes it on the home network,
with a random access token in the URL. The firewall needs an opening on that port, and only with the
owner's approval.

**Repository layout (my call).** A Cargo workspace with:

- `crates/engine` (the library);
- `crates/server` (the binary);
- `viewer/` (starts as the mockup page);
- `models/`;
- `anatomy/` (the mockup's `tools/`, moved and reused);
- `validation/` (Python scripts that regenerate reference data);
- `docs/`.

`prototype/` stays frozen as it is.

## 7. What is simulated (Phase 1)

### 7.1 Neurons (my call)

- **Point neurons** with a fixed time step of dt = 0.1 ms.
- **Default model:** AdEx (Brette & Gerstner 2005) with conductance-based synapses. Parameters are set per
  cell type and come from the literature.
- **Also from day one:** a current-based leaky integrate-and-fire (LIF) model with exponential synaptic
  currents, integrated exactly, as in Potjans & Diesmann 2014. It is needed for validation (§9) and is the
  workhorse of Phase 2.
- **Swappable models.** Each neuron model is a separate GPU kernel behind one interface. That way
  Hodgkin–Huxley-style models can be added without touching the rest of the engine.

### 7.2 Synapses and transmitters (my call)

- **Receptors:** AMPA, NMDA (with voltage-dependent Mg²⁺ block, Jahr & Stevens 1990), GABA-A and GABA-B.
  - Each projection names its transmitter and its receptor mix.
  - Glycine arrives with the brainstem and spinal scenarios.
- **Kinetics:** AMPA and GABA-A decay single-exponentially. NMDA and GABA-B have a rise and a decay.
- **Delays:** each synapse gets an axonal delay from distance and conduction velocity, using data where it
  exists.
- **Later in Phase 1:**
  - **Tsodyks–Markram short-term plasticity.** The state is stored per presynaptic neuron and projection,
    not per synapse. That is exact when the projection's synapses share parameters, and it saves memory.
  - **STDP and dopamine-gated STDP.** Weights already live in writable GPU memory, so no redesign is needed.
  - **Neuromodulators.** Each is a per-region concentration released by its real source nuclei. It scales
    channel and receptor parameters and learning rates.

### 7.3 Inputs and outputs (my call)

Populations get a general input/output interface:

- **Stimulus generators** drive input populations. For now that is the retina.
- **Read-outs** report population activity. For now that is rates and first-spike latencies; later it could
  be motor output.
- Inputs can be changed live from the viewer.

### 7.4 The POC network: the left visual pathway

The budget below is approximate; the builder refines it with sources. Each population records how many real
neurons it stands for.

| Region | Populations | Neurons |
|---|---|---|
| Retina: nasal retina of the right eye + temporal retina of the left eye (the right visual field) | ON / OFF ganglion cells | ~4,000 |
| LGN (left) | relay (E), interneurons (I) | ~3,000 |
| Thalamic reticular nucleus (TRN) | (I) | ~600 |
| V1 (left) | L2/3, L4, L5, L6 × E/I, in Potjans–Diesmann proportions | ~30,000 |
| V2/V3 | E/I | ~6,000 |
| MT | E/I | ~3,000 |
| IT (ventral stream), superior parietal lobule (dorsal stream) | E/I | ~3,000 |
| Superior colliculus | E/I | ~1,000 |

**Wiring:**

- retina → LGN, and retina → superior colliculus;
- LGN → V1 L4 and L6;
- feedback: V1 L6 → LGN and TRN, and TRN → LGN;
- inside V1: layers wired as in Potjans–Diesmann;
- forward: V1 → V2 → MT and IT, plus V1 → MT directly, and MT → superior parietal.

Inputs from regions we don't model arrive as Poisson background. This is an assumption and is labelled as one.

**Retina (simplified).** Ganglion cells are Poisson generators. Their rate follows a centre–surround,
temporally filtered version of the stimulus. The phototransduction delay is a fixed number with a source.

**Retinotopy (simplified).** Every LGN, V1 and V2 neuron has a position in the visual field, and connections
respect it. So the bar lights up the matching patch of V1 on the 3D brain. The right visual field projects to
the left hemisphere.

**Not simulated in the POC:** the right hemisphere and the rest of the brain. They are shown as anatomy only.

### 7.5 Model files and provenance (my call)

- Models live in TOML files under `models/`.
- Any number can carry a `source` (citation or DOI) and a `status` of `data`, `simplified` or `assumption`.
  The viewer shows both.
- Connectivity is described by rules, not explicit lists. Rules include pairwise probability, fixed in-degree,
  and dependence on distance or retinotopy.

## 8. Engine internals (my call)

**GPU via wgpu (Vulkan on Linux).** All per-step work runs as WGSL compute kernels. The CPU only builds the
network, batches steps and reads back results.

**Data layout.** Structure of arrays. Each population's neurons sit next to each other in memory.
Populations that use the same neuron model share one kernel dispatch, with a per-population parameter table.

**Synapses.**

- Stored as compressed rows, one row per presynaptic neuron: target, weight, delay and receptor. That is
  about 10 bytes per synapse or less.
- Generated on the CPU from the model's rules with a seeded RNG, then uploaded.
- Large arrays are split so they stay within the GPU's buffer limits.
- Each neuron's input buffer is a ring sized by the model's longest delay.

**Step loop (once per dt):**

1. **Update neurons.** Read and clear this step's input, integrate, and write any spikes to a spike list.
2. **Size the delivery** from the spike count, which stays on the GPU. This uses indirect dispatch, so there
   is no round trip to the CPU.
3. **Deliver spikes.** Add each synapse's weight to its target's ring buffer at (now + delay).
4. **Record:**
   - spike counts per population;
   - spikes of the neurons shown in the viewer;
   - voltages of probed neurons.

Many steps are batched into one GPU submission, and results are read back asynchronously.

**Determinism.**

- Inputs are summed as fixed-point integers with integer atomics. That makes the order in which GPU threads
  add them irrelevant.
- Random numbers come from a counter-based generator (Philox; Salmon et al. 2011), keyed by seed, neuron and
  step.
- Result: the same model, seed and inputs give a bit-identical run on the same machine.
- Different GPUs give statistically equivalent results, but not bit-identical ones, because their maths
  functions differ slightly.

**Speed control.** The engine paces itself to the requested playback speed, 1/100 by default. If the GPU
can't keep up, the viewer shows the speed actually reached.

**Expected performance.**

- Published result: the cortical microcircuit (77,000 neurons, 0.3 billion synapses) runs near real time on
  an RTX 2080 Ti (Golosio et al. 2021).
- The RTX 3060 has about 60% of that card's memory bandwidth, which is the bottleneck.
- So the POC (~50k neurons) should run comfortably faster than 1/100 speed. This is to be measured (§9.6).

## 9. Testing (requested explicitly by the owner)

Development is test-first. There are seven layers.

1. **Unit tests (`cargo test`).**
   - Parsing and validating model files: missing sources are flagged; units and ranges are checked.
   - Statistics of the connectivity generator: in-degree and probability, delays, and no unwanted
     self-connections. These are seeded, so the expected results are deterministic.
   - Fixed-point conversion and its overflow bounds.
   - Philox known-answer test vectors.
2. **Single neurons and synapses against ground truth.**
   - LIF with a constant current against the analytic firing rate.
   - AdEx step responses, and synaptic conductance and PSP shapes, against reference traces from Brian2. The
     reference uses the same integration scheme; fixtures are committed and tolerances stated.
   - NMDA Mg²⁺ block against the Jahr–Stevens formula.
3. **GPU kernel tests** on small networks using the real kernels.
   - Spikes reach the right targets with the right delays and receptors.
   - A two-neuron chain and a small all-to-all network, whose outcomes can be worked out by hand.
   - Two identical runs give identical spike trains (determinism).
   - Accumulators don't overflow at the maximum fan-in.
4. **Network validation.** This is a slow suite, run locally and nightly.
   - The Brunel (2000) network reaches its known asynchronous-irregular regime, within known ranges of firing
     rate and inter-spike-interval variability.
   - The full-scale Potjans–Diesmann microcircuit, using LIF, reproduces the published per-population firing
     rates within a stated tolerance.
5. **Scenario tests (POC).**
   - A bar in the right visual field activates the left hemisphere only.
   - Response latencies come out in order: retina < LGN < V1 L4 < V1 L2/3 < V2 < MT and IT. Each is within
     published macaque ranges (e.g. Schmolesky et al. 1998), with a documented tolerance.
   - Latency is defined as the onset of a significant rise above the baseline firing rate, and the definition
     is documented.
   - The active patch of V1 matches the bar's position.
6. **Performance benchmark.** Tracked, not pass/fail. It measures Potjans–Diesmann and the POC network
   against real time on the 3060, and reports regressions.
7. **Server and viewer.**
   - Protocol round-trip tests using a Rust WebSocket client.
   - A headless-browser smoke test that the viewer loads, connects and renders activity.

**Continuous integration (GitHub Actions).**

- Runs formatting checks, lints, and layers 1–3 and 7 on Linux.
- The GPU kernels run on Mesa's software Vulkan driver (lavapipe), so CI needs no GPU.
- Layers 4–6 run on the owner's PC.
- Reference fixtures are regenerated by scripts in `validation/` with pinned versions. The tests themselves
  never need Python.

## 10. Phase 2: scaling up

**Facts.**

- The human brain has about 86 billion neurons (Azevedo et al. 2009).
- About 80% are cerebellar granule cells, and about 19% are in the cerebral cortex.

**The hard limit on this PC.**

- Even at 1 byte per neuron, 86 billion neurons need 86 GB. That is more than the 32 GB of RAM and 12 GB of
  graphics memory combined, so no amount of simplification fits the full count here.
- Streaming neuron state from the SSD would write about 170 TB per simulated second, even at 2 bytes per
  neuron and 1 ms steps. Consumer SSDs are rated for a few hundred TB written over their whole life.
- The only published full-count simulation is the Digital Twin Brain (Lu et al. 2024): 86 billion neurons
  and 47.8 trillion synapses. It used 14,012 GPUs and ran 65–119× slower than real time.

**What this PC can hold** (estimates, to be measured; derivation and sources in
`docs/research/2026-12-19-intelligence-and-capacity.md`):

- The cost is in spike deliveries, not in neurons. Assume basic neurons with ~1,000 connections each, firing
  ~3 times per second. The RTX 3060 should then manage:
  - ~150k–300k neurons in real time;
  - ~15–30 million at 1/100;
  - ~150–300 million at 1/1,000.

  Cortex-like wiring (5,000–10,000 connections) divides these by 5–10.
- Graphics memory caps the count at ~1 billion basic neurons. With 1,000 connections each, a simulated second
  would take 1–2 hours.
- Synapses that learn must be stored. That caps learning networks at ~2 million neurons with 1,000
  connections each.
- An earlier version of this section estimated 1–2 billion neurons at ~1/1,000. For cortex-like wiring, that
  was over 100× too optimistic.

**Phase 2 target: undecided (the owner's call).** Two candidates:

1. **A human-shaped circuit in miniature, with learning.**
   - About 1 million neurons covering prefrontal and association cortex, hippocampus, thalamus, basal ganglia
     and dopamine neurons.
   - Phase 1's visual pathway is the input, plus a simple motor output.
   - These are the ingredients that intelligent birds and mammals share (see the research note).
   - Each simulated neuron stands for thousands of real ones.
2. **The biggest network at a watchable speed.** Tens to hundreds of millions of basic neurons, with
   regenerated synapses that cannot learn.

Either way, the region and population structure is kept. The engine is organised so that a later version can
split populations across several GPUs or machines; support for multiple machines is not designed here.

**How:**

- **Simple neurons.** The LIF model with compact state: a 16-bit voltage, a refractory counter and an input
  accumulator, about 6–8 bytes per neuron.
- **Procedural connectivity.** Synapses are not stored. When a neuron spikes, the GPU regenerates its
  targets and weights from the seed. Knight & Nowotny (2021) ran a model with 4.1 million neurons and
  24 billion synapses this way on one desktop GPU.
  - The catch: procedural synapses can't learn. Learning stays in the detailed regions.
- **Delays** are set per projection instead of using a ring buffer per neuron, to save memory.
- **Mixed fidelity.** The detailed Phase 1 regions, where you zoom in and where learning happens, are embedded
  in a large background of simple neurons.
- **The viewer** shows activity aggregated per region or voxel, plus a sample of neurons. It never shows every
  spike.
- **Where the count can come closest to reality.** Cerebellar granule cells are ~80% of all neurons. Each has
  only ~4 inputs, on the order of 100 outputs, and a low firing rate. So each costs 20–50× less delivery work
  than a cortical neuron, and about 1 billion could run at roughly 1/100–1/500 (rough estimate).

**Phase 1 rules that keep Phase 2 possible (binding for the builder):**

1. Use populations with contiguous arrays, never one object per neuron.
2. Describe connectivity as rules, with a counter-based RNG, so it can be regenerated procedurally.
3. Include the LIF kernel from day one, and keep neuron models swappable.
4. No API may assume that all neurons fit in one buffer or on one GPU. Address a neuron as (partition,
   population, index).
5. The viewer protocol carries aggregates and samples, never all spikes.

## 11. Documentation and licence

**Documentation:**

- a README covering what the project is, how to run it, and phone access;
- `docs/` for the architecture and the model, generated from the model files' sources where possible;
- rustdoc for the code.

**Licence (my call).** MIT OR Apache-2.0, the standard for Rust projects. It is permissive, so labs and
companies can reuse the code. If the owner wants derivatives to stay open, use GPL-3.0 instead.

**Third-party data.** Scripts download it; it isn't committed until each licence is checked. AOMIC is CC0;
the Allen terms haven't been checked yet.

## 12. Left to the builder

- the exact model-file schema;
- kernel organisation and workgroup sizes;
- how buffers are split into chunks;
- message encoding (JSON or binary);
- population sizes and parameters, with sources;
- integration details, within the limits of §7.1;
- how neurons are placed on the anatomy;
- viewer layout changes beyond the mockup;
- which crates the server uses.

Each choice is documented where it is made.

## References

- Azevedo et al. 2009, *J Comp Neurol* 513:532 (neuron counts).
- Brette & Gerstner 2005, *J Neurophysiol* 94:3637 (AdEx).
- Brunel 2000, *J Comput Neurosci* 8:183 (benchmark network).
- Golosio et al. 2021, *Front Comput Neurosci*, arXiv:2007.14236 (NEST GPU, microcircuit on an RTX 2080 Ti).
- Jahr & Stevens 1990, *J Neurosci* 10:3178 (NMDA Mg²⁺ block).
- Knight & Nowotny 2021, *Nature Computational Science* (procedural connectivity).
- Lu et al. 2024, arXiv:2211.15963 (Digital Twin Brain, 86 billion neurons).
- Potjans & Diesmann 2014, *Cereb Cortex* 24:785 (cortical microcircuit).
- Salmon et al. 2011, SC11 (Philox counter-based RNG).
- Schmolesky et al. 1998, *J Neurophysiol* 79:3272 (visual latencies in the macaque).
- Tsodyks & Markram 1997, *PNAS* 94:719 (short-term plasticity).
