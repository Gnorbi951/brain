# Honeybee olfactory-learning brain — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simulate the honeybee's smell-learning circuit, from the antenna through the antennal lobe and mushroom body to a proboscis-extension output. Show that it learns "this odour means sugar" the way real bees do in the classic conditioning experiment.

**Architecture:**
- The bee is a set of model files for the Phase 1 engine (`brain_engine`).
- This plan adds three engine features:
  - grouped connectivity, for glomeruli;
  - reward-modulated plasticity: octopamine from the VUMmx1 neuron acts as the reward signal;
  - an odour stimulus generator.
- Conditioning trials run through a bee session, mirroring Plan B's `Session`.

**Tech Stack:** As in Plan A: Rust stable, wgpu/WGSL, serde + toml, Philox RNG, fixed-point atomics.

**Spec:**
- The bee sketch agreed with the owner on 2026-12-19, which this plan replaces.
- `docs/superpowers/specs/2026-12-19-neuron-simulation-engine-design.md` §7–§9.
- Phase 1 plans A and B, whose interfaces this plan consumes.

**Starts after:** Plan A Tasks 1–6 (model files, builder, `Sim`, LIF, Poisson sources) are merged.

**Assumptions** (the owner has not confirmed them yet):
- The bee is a side model next to the human brain.
- Smell comes first. Vision and the central complex get their own plans later.

## Global Constraints

- Everything in Plan A's Global Constraints applies, including:
  - fixed dt = 0.1 ms;
  - Philox randomness and fixed-point delivery, for bit-identical runs;
  - a source and a status on every model number;
  - tests that never need Python;
  - slow tests marked `#[ignore = "slow: …"]`;
  - plain `cargo test` passing on lavapipe.
- Bee model files live in `models/bee/`. Human model files are not touched.
- Weights of plastic projections are kept in their own `f32` buffer. Packed `f16` weights stay read-only.
- Literature values are entered with their citation. Any value not checked against its paper gets `status = "assumption"` and a `note = "check"`.

## Review Focus

- **A second odour starting while one is still on** replaces the first. It must not add to it. → Task 3 `new_odour_replaces_running_one`.
- **Sugar given with no odour in the last few seconds** must leave every weight unchanged. → Task 2 `no_change_without_pre_activity`.
- **Hundreds of trials** must keep weights inside [w_min, w_max], with nothing NaN. → Task 2 `weights_clamped_after_many_rewards`.
- **A bad concentration from a caller** (negative, NaN or infinite) is an error, not a silent zero. → Task 3 `present_rejects_bad_concentration`.
- **`reset()` in the middle of a protocol** restores the initial weights, not the learned ones. → Task 2 `reset_restores_initial_weights`.

---

## File structure

```
crates/engine/src/model.rs          + PopulationSpec.groups, ProjectionSpec.same_group, ProjectionSpec.plasticity
crates/engine/src/build.rs          + grouped rule, plastic-projection index
crates/engine/src/gpu/sim.rs        + plastic weight/eligibility buffers, Sim::weights
crates/engine/src/shaders/plasticity.wgsl
crates/engine/src/odour.rs          Odour, Antenna
crates/engine/src/bee.rs            Trial, TrialResult, BeeSession
crates/engine/tests/plasticity.rs   layer 3
crates/engine/tests/bee.rs          tiny-model tests + slow scenario tests
crates/engine/tests/fixtures/tiny_bee.toml
models/bee/honeybee_olfactory.toml
docs/bee.md
```

---

### Task 1: Grouped connectivity (glomeruli)

**Files:** Modify `model.rs`, `build.rs`. Tests go in `build.rs`.

**Interfaces:**
- Produces `PopulationSpec.groups: Option<u32>`: the neurons are split into equal, contiguous groups, so neuron i is in group `i / (n / groups)`. Validation requires `n % groups == 0`.
- Produces `ProjectionSpec.same_group: bool` (default false). Sources are drawn only from the target's own group index. Both populations must declare the same `groups`. The rule must be `fixed_indegree` or `pairwise`.

- [ ] **Step 1: Write failing tests:**
  - `same_group_connects_only_matching_groups`: 8 groups × 10 to 8 × 10, k = 5. Every synapse has `src_group == dst_group`.
  - `fixed_indegree_same_group_exact_k`
  - `rejects_mismatched_group_counts`: the error names the projection.
  - `rejects_n_not_divisible_by_groups`: the error names the population.
  - `same_group_bitwise_reproducible`
- [ ] **Step 2: Run** `cargo test -p brain_engine build::`. Expected: FAIL.
- [ ] **Step 3: Implement** both parts:
  - the schema fields, with validation;
  - in the builder, offset the source range to the target's group before drawing, using the projection's Philox stream as now.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `engine: grouped connectivity for glomeruli`.

### Task 2: Reward-modulated plasticity

**Files:** Modify `model.rs`, `build.rs`, `gpu/sim.rs`. Create `shaders/plasticity.wgsl` and `tests/plasticity.rs`.

**Interfaces:**
- Produces the schema `plasticity = { kind = "reward_modulated", modulator = "<population>", tau_elig_ms, lr, w_min, w_max }`, placed on a `[[projection]]`.
- Produces `Sim::weights(&self, projection: usize) -> anyhow::Result<Vec<f32>>`, in CSR order.
- **Rule** (decides the kernel):
  - Each plastic synapse has an eligibility `e`. `e += 1` when the presynaptic neuron spikes, and `e` decays with `tau_elig_ms`.
  - On each step in which the modulator population spikes `m` times: `w = clamp(w + lr·m·e, w_min, w_max)`.
  - One thread owns each synapse, so no atomics are needed and runs stay deterministic.
  - `reset()` restores the built weights and sets `e = 0`.
- **Validation errors:**
  - the modulator doesn't exist;
  - `tau_elig_ms ≤ 0`;
  - `w_min > w_max`;
  - the built weights fall outside [w_min, w_max];
  - the plastic buffers exceed `max_storage_buffer_binding_size`. This error names the projection.

- [ ] **Step 1: Write failing tests** in `tests/plasticity.rs`. Each uses one forced pre spike (`set_rates(inf)` for one step) and one forced modulator spike.
  - `no_change_without_reward`
  - `no_change_without_pre_activity`
  - `pre_then_reward_potentiates_by_analytic_amount`: Δw = lr·exp(−Δt/τ) for Δt = 500 ms, within 1e-5 relative error.
  - `reward_before_pre_no_change`
  - `weights_clamped_after_many_rewards`: 500 pairings. All weights equal w_max and are finite.
  - `same_seed_identical_weights`
  - `reset_restores_initial_weights`
  - `non_plastic_projection_untouched`
  - `rejects_plastic_buffer_over_limit`
- [ ] **Step 2: Run** `cargo test -p brain_engine --test plasticity`. Expected: FAIL.
- [ ] **Step 3: Implement** the plasticity pass:
  - Dispatch one pass per step after delivery, sized to the plastic synapses only.
  - Delivery reads plastic weights from the `f32` buffer.
- [ ] **Step 4: Run** the tests. Expected: PASS. The full `cargo test` still passes.
- [ ] **Step 5: Commit** `engine: reward-modulated plasticity on chosen projections`.

### Task 3: Odour stimulus generator

**Files:** Create `odour.rs`, with its tests in the same file.

**Interfaces:**
- Consumes `Sim::set_rates` and the `groups` field from Task 1.
- Produces:
  - `pub struct Odour { pub id: u32, pub conc: f32 }`;
  - `pub struct Antenna`, with:
    - `new(model: &Model, net: &Network) -> Option<Antenna>`: drives every `poisson` population whose name starts with `orn`;
    - `present(&mut self, o: Odour, t_on_ms: f64, dur_ms: f64) -> anyhow::Result<()>`;
    - `rates(&mut self, t_ms: f64) -> Vec<(u16, Vec<f32>)>`;
    - `reset()`.
- **Pattern** (`status = "assumption"`):
  - Each glomerulus responds to an odour with probability 0.2, drawn from Philox keyed by (seed, odour id, glomerulus).
  - Active receptor neurons fire at baseline + (80 − baseline)·conc/(conc + 1) Hz. Baseline is 10 Hz.

- [ ] **Step 1: Write failing tests:**
  - `same_odour_same_pattern`
  - `different_odours_overlap_near_p_squared`: over 1,000 odour pairs, the mean overlap fraction is 0.04 ± 0.01.
  - `zero_conc_gives_baseline`
  - `onset_and_offset_exact`
  - `rate_rises_with_conc`
  - `new_odour_replaces_running_one`
  - `present_rejects_bad_concentration`: rejects −1, NaN and +inf.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** `odour.rs`.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `engine: odour stimulus generator`.

### Task 4: Bee session and conditioning trials

**Files:** Create `bee.rs`, `tests/bee.rs` and `fixtures/tiny_bee.toml`. The fixture has 8 glomeruli, ~2,000 neurons, and the pinned population names from Task 5.

**Interfaces:**
- Consumes `Sim`, `Antenna` and `Sim::weights`.
- Produces:
  - `pub struct Trial { pub odour: Option<Odour>, pub sugar: bool, pub cs_dur_ms: f64, pub us_delay_ms: f64, pub us_dur_ms: f64, pub iti_ms: f64 }`;
  - `pub struct TrialResult { pub cs_response: bool, pub per_rate_hz: f32 }`;
  - `BeeSession::new(model, net, opts)`, `run_trial(&mut self, t: &Trial) -> anyhow::Result<TrialResult>` and `reset()`.
- **Trial structure:**
  - Sugar drives the `sugar` source population, which excites `vummx1` and `per_motor`.
  - `cs_response` is decided in the window from odour onset to sugar onset: `per_motor` must exceed 2× its pre-odour rate.
- **Default timings** (check against the proboscis-extension conditioning literature, e.g. Matsumoto et al. 2012):
  - odour 4 s;
  - sugar starts 3 s after odour onset and lasts 3 s.
- **Inter-trial interval:** 60 s, shortened from about 10 minutes in real experiments to save compute. Status `simplified`.

- [ ] **Step 1: Write failing tests** on the tiny model:
  - `paired_trials_raise_cs_response`: 3 paired trials. The `per_rate_hz` on a test trial is greater than 2× the naive response.
  - `unpaired_control_does_not`: odour and sugar 30 s apart. The test-trial response is within 20% of naive.
  - `differential_cs_plus_beats_cs_minus`
  - `trial_runs_are_deterministic`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** `bee.rs`. Tune only `tiny_bee.toml` until the tests pass, and write down the reason for each change.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `bee: session and conditioning trials`.

### Task 5: The full honeybee olfactory model, with scenario tests

**Files:** Create `models/bee/honeybee_olfactory.toml` and `docs/bee.md`. Modify `tests/bee.rs`.

**Pinned population names:** `orn`, `al_ln`, `pn`, `kc`, `pct`, `mbon`, `vummx1`, `sugar`, `per_motor`.

**Counts, with citations checked in this task:**
- ~160 glomeruli;
- ~800–900 uniglomerular projection neurons;
- ~368,000 Kenyon cells (Groh & Rössler 2020);
- a few hundred mushroom-body output neurons;
- a single VUMmx1 neuron (Hammer 1993, *Nature*);
- receptor neurons scaled down, with `represents` set.

**Wiring:**
- `orn → pn` uses `same_group`.
- `pn → kc` uses `fixed_indegree`. The number of inputs per Kenyon cell comes from the literature; until it is checked, k = 10 with status `assumption`.
- `pct` gives feedback inhibition onto `kc`.
- `kc → mbon` is plastic, with `vummx1` as the modulator.

- [ ] **Step 1: Write the model.** A fast test, `bee_model_parses_and_builds`, asserts the population counts and that the synapse count is under 1.5 billion.
- [ ] **Step 2: Write slow tests:**
  - `kc_responses_are_sparse`: 5–15% of Kenyon cells respond per odour (check against Szyszka et al. 2005).
  - `pn_patterns_discriminate_odours`
  - `acquisition_curve_matches_bees`: 10 seeds act as 10 bees, each given 3 paired trials. The responding fraction rises from ≤ 20% to ≥ 50%; check against published curves.
  - `unpaired_control_stays_low`
- [ ] **Step 3: Run** `cargo test --release --test bee -- --ignored`. Expected: PASS. Widen a tolerance only with a written reason.
- [ ] **Step 4: Benchmark** with `cargo run --release --example bench -- models/bee/honeybee_olfactory.toml 1000`, and put the real-time factor in `docs/bee.md`.
- [ ] **Step 5: Write `docs/bee.md`:** what is modelled, the sources, the simplifications, and the measured speed.
- [ ] **Step 6: Commit** `bee: honeybee olfactory model, scenario tests, docs`.

### Later plans, not in this one

- Bee viewer: Honeybee Standard Brain mesh, after checking its licence and after Plan C's viewer exists.
- Optic lobes, with simplified non-spiking neurons.
- Central complex, for orientation.
