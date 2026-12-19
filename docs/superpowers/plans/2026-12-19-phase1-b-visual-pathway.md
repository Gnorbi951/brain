# Phase 1 · Plan B: Visual-pathway proof of concept — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The ~50,000-neuron left visual pathway as a model file with sourced parameters, plus the pieces that make it a scenario: a retina stimulus generator, read-outs, and a `Session` API. A flashed bar must produce latencies that emerge from the model, in order and within published ranges, proven by scenario tests (layer 5). Also included: the benchmark (layer 6) and model documentation generated from the model files.

**Architecture:** The builder learns visual-field positions, retinotopic sampling and distance-based delays. `stim::Retina` turns a bar into per-cell Poisson rates. `readout` turns population counts into onset latencies. `session::Session` combines `Sim`, the retina and the latency tracking so that the scenario tests (here) and the server (Plan C) share one code path.

**Tech Stack:** As Plan A. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-19-neuron-simulation-engine-design.md` (§3 goal 2, §7.3, §7.4, §9 layers 5–6, §11 docs).

**Depends on:** Plan A finished (`Model`, `build`, `Network`, `Sim`, `set_rates`, `BatchResult`, `RecordSpec`, the `bench` example).

## Global Constraints

Plan A's Global Constraints apply. In addition:

- **Population budget** (spec §7.4, ±10%): retina ~4,000; LGN ~3,000; TRN ~600; V1 ~30,000 in Potjans–Diesmann layer proportions; V2/V3 ~6,000; MT ~3,000; IT + superior parietal ~3,000; superior colliculus ~1,000.
- **Wiring** follows spec §7.4 exactly:
  - retina→LGN and retina→SC;
  - LGN→V1 L4 and L6;
  - V1 L6→LGN and TRN, and TRN→LGN;
  - V1 internal wiring as in Potjans–Diesmann;
  - V1→V2→MT and IT, plus V1→MT and MT→SPL.
- Inputs from unmodelled regions are Poisson background with `status = "assumption"`.
- The right visual field drives the left hemisphere. The retina comprises the nasal retina of the right eye plus the temporal retina of the left eye.
- **Pinned names** (Plan C relies on them):
  - Population names: `ret_on_contra ret_off_contra ret_on_ipsi ret_off_ipsi lgn_relay lgn_inter trn v1_l23e v1_l23i v1_l4e v1_l4i v1_l5e v1_l5i v1_l6e v1_l6i v2_e v2_i mt_e mt_i it_e it_i spl_e spl_i sc_e sc_i`.
  - `region` strings: `retina`, `LGN`, `TRN`, `V1`, `V2`, `MT`, `IT`, `SPL`, `SC`.
- **Spec correction, to be confirmed by the owner.** Spec §9.5 asks for "… < V2 < MT and IT". Schmolesky et al. 1998 report MT at 72 ± 10 ms, *earlier* than V2 at 86 ± 13 ms, because of the fast direct route. The test therefore asserts retina < LGN < V1 L4 < V1 L2/3 < {V2, MT} and V2 < IT, with no V2–MT order. Task 5 edits spec §9.5 to match.

## Review Focus

- **A bar outside the simulated patch** (azimuth 30°, or anywhere in the left field) causes no crash and no drive, and is flagged `outside_field`. → Task 2 `left_field_bar_gives_no_drive_and_is_flagged`.
- **No stimulus, or zero contrast**: the onset detector returns `None`, never a spurious latency from noise. → Task 3 `no_latency_on_baseline_noise`.
- **A different seed** must not break the latency order, so the tuning is not overfitted to one seed. → Task 5 runs three seeds.
- **A long spontaneous run** (10 s) neither runs away nor falls silent. → Task 5 `spontaneous_stable_10s`.
- **A new flash during a running one** replaces it, and latencies are measured from the latest onset. → Task 4 `new_flash_restarts_latency_tracking`.

---

## File structure

```
crates/engine/src/model.rs        + retinotopy, retina, retinotopic rule option, distance delays, [[latency_window]]
crates/engine/src/build.rs        + positions, retinotopic sampling, distance delays
crates/engine/src/stim.rs         Bar, FlashInfo, Retina
crates/engine/src/readout.rs      onset_latency, LATENCY_DEFINITION, LatencyTracker, rate helpers
crates/engine/src/session.rs      Session
crates/engine/examples/report.rs  tuning report
crates/engine/examples/model_doc.rs
crates/engine/tests/fixtures/tiny_pathway.toml   small pathway for fast tests (also used by Plan C)
crates/engine/tests/visual_pathway.rs
models/visual_pathway.toml
docs/model/{brunel2000,potjans_diesmann2014,visual_pathway}.md   generated
```

---

### Task 1: Retinotopic positions, retinotopic connectivity, distance-based delays

**Files:**
- Modify: `crates/engine/src/model.rs`, `crates/engine/src/build.rs`

**Interfaces:**
- Consumes: Plan A `Model`, `build`, `Stream` (tag `POSITION`).
- Produces:
  - `PopulationSpec.retinotopy: Option<Patch>`, with `pub struct Patch { pub az_deg: [f64; 2], pub el_deg: [f64; 2] }` (also `PopInfo.patch: Option<Patch>`)
  - `ProjectionSpec.retinotopic_sigma_deg: Option<f64>`
  - `PopInfo.positions: Option<Vec<[f32; 2]>>` (azimuth and elevation in degrees, positive azimuth = right field)
  - `delay_ms` also accepts `{ path_mm, velocity_m_per_s, sd_rel }`: mean = path_mm / velocity (ms), sd = sd_rel·mean, then the same clipping as before.

```toml
[[population]]
retinotopy = { az_deg = [0.5, 10.5], el_deg = [-5.0, 5.0] }
[[projection]]
retinotopic = { sigma_deg = 0.5 }                                    # only with fixed_indegree; both populations need retinotopy
delay_ms = { path_mm = 75.0, velocity_m_per_s = 5.0, sd_rel = 0.1 }
```

**Algorithms:**

- **Positions.** A jittered grid, with columns = round(√(n·w/h)) and rows = ⌈n/columns⌉, filled row by row, one neuron per cell at a uniform position inside the cell.
- **Retinotopic sampling.** For each post neuron, draw a 2D Gaussian offset (σ) from its position. The pre neuron is the one whose grid cell contains that point. If the point is outside the pre patch or in an empty cell, redraw; after 100 failed tries, return an error naming the projection.

- [ ] **Step 1: Write the failing tests** in `build.rs` and `model.rs`:

```rust
#[test] fn positions_inside_patch_and_cover_it()         // all inside; each quadrant holds 25% ± 3%
#[test] fn retinotopic_offsets_have_sigma()              // 20°×20° patches, σ 1°, posts farther than 4° from the edge:
                                                        // mean squared distance of connected pairs = 2σ² ± 10%
#[test] fn retinotopic_requires_fixed_indegree_and_positions()   // validation errors that name the projection
#[test] fn distance_delay_mean()                         // 75 mm at 5 m/s, sd_rel 0.1 → mean 15 ms ± 1%
```

- [ ] **Step 2: Run** `cargo test -p brain_engine`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `cargo test -p brain_engine`. Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "engine: retinotopy, retinotopic connectivity, distance delays"`.

---

### Task 2: Retina stimulus generator

**Files:**
- Create: `crates/engine/src/stim.rs`
- Modify: `crates/engine/src/model.rs` (the `retina` table → `PopulationSpec.retina: Option<RetinaSpec>`, with the fields of the TOML below plus `polarity: Polarity { On, Off }` and `eye: Eye { Left, Right }`)

**Interfaces:**
- Consumes: `Network` (`positions`), `Model`.
- Produces:

```rust
pub struct Bar { pub az_deg: f32, pub el_deg: f32, pub width_deg: f32, pub length_deg: f32,
                 pub orientation_deg: f32 /* 0 = vertical */, pub contrast: f32 /* 0..=1 */, pub duration_ms: f32 }
pub struct FlashInfo { pub outside_field: bool }
pub struct Retina;
impl Retina {
    pub fn new(model: &Model, net: &Network) -> Option<Retina>;   // None when the model has no `retina` populations
    pub fn flash(&mut self, bar: Bar, t_ms: f64) -> FlashInfo;  // replaces any running bar
    pub fn rates(&mut self, t_ms: f64) -> Vec<(u16, Vec<f32>)>; // advances the filters in 1 ms ticks up to t_ms
    pub fn reset(&mut self);
}
```

```toml
retina = { polarity = "on", eye = "right", sigma_center_deg = 0.03, sigma_surround_deg = 0.2, surround_weight = 0.8,
           tau_fast_ms = 8.0, tau_slow_ms = 30.0, transient_weight = 0.7, gain_hz = 120.0, baseline_hz = 15.0,
           delay_ms = 20.0, source = "...", status = "simplified" }   # numbers are placeholders until Task 5 sources them
```

**Model** (a §12 choice; document it in the rustdoc):

- **Spatial drive.** D_i = contrast × ∫ bar(x)·[G_σc(x − x_i) − w_s·G_σs(x − x_i)] dx. Each isotropic Gaussian is integrated exactly over the rotated rectangle by rotating the cell's position into the bar's frame, which gives a product of erf differences.
- **Temporal filter.** Each 1 ms tick updates two first-order low-pass filters (exact exponential update) on D(t − delay). The rate is r = max(0, baseline + gain·polarity·(LP_fast − transient_weight·LP_slow)), with polarity +1 for ON cells and −1 for OFF cells.
- **Outside field.** `outside_field` is true when the bar, grown by 3·σ_surround, overlaps no retina population's patch.

- [ ] **Step 1: Write the failing tests** in `stim.rs`, on a small hand-built `Network` with 2 retina populations:

```rust
#[test] fn on_cells_under_bar_increase_off_decrease()   // at onset + delay + 20 ms: mean ON rate under the bar > baseline + 20 Hz; OFF < baseline
#[test] fn no_response_before_delay()                   // all rates == baseline_hz exactly for t < onset + delay
#[test] fn left_field_bar_gives_no_drive_and_is_flagged()   // az −5: outside_field; all rates == baseline at every tick
#[test] fn rates_return_to_baseline_after_bar()         // within 1 Hz by 300 ms after offset
#[test] fn rotated_bar_drive_matches_numeric_integration()  // 30° bar: erf drive vs a 0.002° grid sum, within 1%
```

- [ ] **Step 2: Run** `cargo test -p brain_engine stim`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `cargo test -p brain_engine`. Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "engine: retina stimulus generator"`.

---

### Task 3: Read-outs and published latency windows

**Files:**
- Create: `crates/engine/src/readout.rs`
- Modify: `crates/engine/src/model.rs` (`[[latency_window]]`)

**Interfaces:**
- Consumes: `BatchResult`.
- Produces:

```rust
pub const LATENCY_DEFINITION: &str;     // the text below; shown in the viewer and the docs
pub fn onset_latency(bins: &[f32], baseline_bins: usize) -> Option<f32>;   // bins: spikes per 1 ms; returns ms after onset
pub struct LatencyTracker;
impl LatencyTracker {
    pub fn new(n_pops: u16, steps_per_ms: u32) -> Self;
    pub fn push(&mut self, batch: &BatchResult);
    pub fn on_flash(&mut self, step: u64);
    pub fn latencies(&self) -> Vec<Option<f32>>;          // per population, since the latest flash
    pub fn rates_hz(&self, pop: u16, n: u32, last_ms: u32) -> f32;
}
pub struct LatencyWindow { pub pop: u16, pub lo_ms: f64, pub hi_ms: f64 }   // Model.latency_windows: Vec<LatencyWindow>
```

```toml
[[latency_window]]
population = "lgn_relay"
lo_ms = 25.0
hi_ms = 67.0
source = "Schmolesky et al. 1998, J Neurophysiol 79:3272: LGN-M 33±3.8, LGN-P 50±8.7 ms (±2 sd)"
status = "data"
```

**Definition** (pinned; this is `LATENCY_DEFINITION`). Population spikes in 1 ms bins. The baseline is the 200 bins before onset. The threshold is mean + 3·max(sd, √max(mean, 1)). The latency is the start of the first run of 3 consecutive bins above threshold, within 0–300 ms after onset; otherwise there is none.

- [ ] **Step 1: Write the failing tests** in `readout.rs`:

```rust
#[test] fn detects_step_rise_at_right_bin()       // baseline ≈ 5/bin (Philox Poisson), 30/bin from bin 40 → Some(40.0)
#[test] fn no_latency_on_baseline_noise()         // 1000 noise-only trials → ≤ 10 return Some
#[test] fn silent_baseline_handled()              // zeros, then 5/bin from bin 12 → Some(12.0); a single stray spike → None
#[test] fn tracker_bins_across_batch_boundaries() // the same data in 7-step batches or one batch → identical latencies
#[test] fn latency_window_parses_with_provenance()
```

- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `cargo test -p brain_engine`. Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "engine: onset-latency read-out and published windows"`.

---

### Task 4: Session

**Files:**
- Create: `crates/engine/src/session.rs`, `crates/engine/tests/fixtures/tiny_pathway.toml`
- Test: `crates/engine/tests/visual_pathway.rs`

**Interfaces:**
- Consumes: `Sim`, `Retina`, `LatencyTracker`.
- Produces (Plan C relies on these):

```rust
pub struct Session { pub model: Model, pub net: Network /* sim, retina, tracker private */ }
impl Session {
    pub fn new(model: Model, net: Network, opts: SimOptions) -> anyhow::Result<Session>;   // caller builds net, so it can choose what to record
    pub fn run(&mut self, steps: u32) -> anyhow::Result<BatchResult>;   // refreshes retina rates every 1 ms of model time; merged result
    pub fn flash(&mut self, bar: Bar) -> FlashInfo;                      // onset = current step
    pub fn latencies(&self) -> Vec<Option<f32>>;
    pub fn reset(&mut self) -> anyhow::Result<()>;                       // sim, retina, tracker
    pub fn t_ms(&self) -> f64;
}
```

The tiny fixture model has AdEx populations: `ret_on_contra` and `ret_off_contra` (100 each) → `lgn_relay` (100) → `v1_l4e` (200). It has the same retinotopy patch as the POC, and runs under 1 s on lavapipe.

- [ ] **Step 1: Write the failing fast tests** in `visual_pathway.rs`:

```rust
#[test] fn session_runs_tiny_pathway()              // flash at 200 ms → lgn_relay rate 20–80 ms after onset > 2× baseline
#[test] fn new_flash_restarts_latency_tracking()    // flash, 30 ms, flash again → latencies measured from the 2nd onset
#[test] fn reset_restores_fresh_state()             // 300 steps, reset, 300 steps == a fresh session's 300 steps
```

- [ ] **Step 2: Run** `cargo test -p brain_engine --test visual_pathway`. Expected: FAIL.
- [ ] **Step 3: Implement** `Session`.
- [ ] **Step 4: Run** `cargo test -p brain_engine`. Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "engine: Session combining sim, retina and read-outs"`.

---

### Task 5: The visual-pathway model, tuned, with scenario tests

**Files:**
- Create: `models/visual_pathway.toml`, `crates/engine/examples/report.rs`
- Modify: `crates/engine/tests/visual_pathway.rs`, spec §9.5 (latency order, as in Global Constraints)

**Interfaces:**
- Consumes: `Session`, `Bar`, `Model.latency_windows`, `onset_latency`.
- Produces: `models/visual_pathway.toml` with the pinned names, and `cargo run --release --example report -- <model> [--seed N]`. The report prints, per population, the spontaneous rate and CV of the ISI (0.5–2.5 s) and, for a bar at az 5° shown at 3.0 s, the latency, its window, and the peak rate.

**Model content.** The implementer looks up and cites each source; anything tuned is `status = "assumption"` with `note = "tuned: <criterion>"`.

- **Cell types.** AdEx parameter sets from Destexhe 2009 (*J Comput Neurosci* 27:493):
  - RS for cortical E;
  - FS for cortical I;
  - TC for `lgn_relay`;
  - RE for `trn`;
  - FS-like for `lgn_inter` (`simplified`).
- **Receptors.** AMPA τ 5 ms and GABA-A τ 10 ms, as Destexhe 2009 uses (`simplified`). NMDA rise 2 ms / decay 100 ms with Mg 1 mM (Jahr & Stevens 1990; the kinetics source is cited). GABA-B only on TRN→LGN, with a cited rise/decay.
- **Sizes.**

  | Group | Neurons |
  |---|---|
  | Retina: 4 populations | 1,000 each |
  | `lgn_relay` / `lgn_inter` | 2,400 / 600 |
  | `trn` | 600 |
  | V1, Potjans–Diesmann fractions of 30,000 | L2/3e 8,040, L2/3i 2,268, L4e 8,520, L4i 2,130, L5e 1,884, L5i 414, L6e 5,596, L6i 1,146 |
  | V2 (e/i) | 4,800 / 1,200 |
  | MT (e/i) | 2,400 / 600 |
  | IT (e/i) | 1,200 / 300 |
  | SPL (e/i) | 1,200 / 300 |
  | SC (e/i) | 800 / 200 |

  The total is 50,598. Each population's `represents` is its real count, with a source.
- **Retinotopy.** az 0.5–10.5°, el −5–5° for retina, LGN, TRN, V1 and V2. MT, IT, SPL and SC are not retinotopic.
- **V1 internal connections.** Potjans–Diesmann in-degrees (K_total/N_post at full scale) × κ_V1 (`assumption`, start at 0.1), retinotopic σ 0.25°.
- **Weights.** Start from Destexhe's g_e = 6 nS and g_i = 67 nS, scaled by 40/K_in so each neuron's mean input matches that network's regime.
- **Delays.** Distance-based, with path lengths and conduction velocities cited.
- **Background.** Every non-retina population gets Poisson background (`assumption`).
- **Latency windows** (`[[latency_window]]`, ±2 sd of the cited mean):

  | Population | Window | Source |
  |---|---|---|
  | `ret_on_contra` | 15–35 ms | `assumption`: fixed delay plus filter |
  | `lgn_relay` | 25–67 ms | |
  | `v1_l4e` | 44–88 ms | V1 66 ± 10.7 |
  | `v1_l23e` | 44–88 ms | V1 66 ± 10.7 |
  | `v2_e` | 60–112 ms | |
  | `mt_e` | 52–92 ms | |
  | `it_e` | 80–160 ms | cite a macaque IT onset source |

  Fix a window to its paper if the paper's numbers differ from these.

**Tuning acceptance** (spontaneous activity, 0.5–2.5 s):

- cortical E 0.5–8 Hz;
- cortical I 2–30 Hz;
- `lgn_relay` 5–25 Hz;
- `trn` 5–30 Hz;
- no population above 50 Hz;
- mean CV of the ISI ≥ 0.5 for cortical E.

Only `assumption` values may move during tuning.

- [ ] **Step 1: Write** `models/visual_pathway.toml` and the fast test `visual_pathway_model_builds` (not ignored). It asserts that the model loads (so every number is sourced), the 25 pinned names, the region strings, a total of 50,598 ± 10%, and every population with `represents` > 0.
- [ ] **Step 2: Write `report.rs` and tune.** Run `cargo run --release -p brain_engine --example report -- models/visual_pathway.toml` until the tuning acceptance holds for seeds 1, 2 and 3. Record the final report output in the commit message.
- [ ] **Step 3: Write the slow scenario tests** (`#[ignore = "slow: layer 5"]`):

```rust
fn bar_right_field_drives_left_pathway_left_field_does_not()
    // right-field bar (az 5): lgn_relay and v1_l4e rates in 50–150 ms ≥ 1.5× baseline;
    // left-field bar (az −5): every population within baseline ± 3 sd. This guards the crossing at the chiasm.
fn latencies_ordered_and_in_published_ranges()      // seeds 1, 2, 3:
    // retina < lgn_relay < v1_l4e < v1_l23e < v2_e and mt_e; v2_e < it_e; each inside its latency_window
fn v1_patch_follows_bar()
    // bars at az 3 and 8: the response-weighted mean azimuth of v1_l4e is within 1.5° of each bar; the two differ by ≥ 3°
fn spontaneous_stable_10s()
    // every 1 s window of a 10 s run satisfies the tuning acceptance ranges
```

- [ ] **Step 4: Run** `cargo test --release -p brain_engine --test visual_pathway -- --ignored`. Expected: PASS. On failure, re-tune `assumption` values only, or report the gap to the owner. Never widen a published window.
- [ ] **Step 5: Edit spec §9.5** so the latency order reads "retina < LGN < V1 L4 < V1 L2/3 < V2 and MT; V2 < IT", with the Schmolesky MT/V2 reason.
- [ ] **Step 6: Commit** with `git commit -m "model: left visual pathway POC, tuned, with scenario tests"`.

---

### Task 6: Benchmark and generated model docs

**Files:**
- Create: `crates/engine/examples/model_doc.rs`, `docs/model/brunel2000.md`, `docs/model/potjans_diesmann2014.md`, `docs/model/visual_pathway.md`
- Modify: `bench/results.csv`

**Interfaces:**
- Consumes: `load_model`, `build`, the `bench` example.
- Produces: `cargo run --example model_doc -- <model.toml> <out.md>`. The output is a "generated, do not edit" header, then:
  - a populations table (name, region, model, n, represents, scale "1 : N");
  - a projections table (rule, mix, weight, delay);
  - one row per provenance entry (path, value, unit, status, source, note);
  - the latency definition and windows.

- [ ] **Step 1: Write the failing test** `model_doc_lists_every_provenance_entry`: the number of rows in the provenance table equals `model.provenance.len()`.
- [ ] **Step 2: Implement** `model_doc.rs` and run the test. Expected: PASS.
- [ ] **Step 3: Generate** the three docs files.
- [ ] **Step 4: Run** `cargo run --release -p brain_engine --example bench -- models/visual_pathway.toml 1000`. Expected: a row in `bench/results.csv`. If the real-time factor is below 0.01 (slower than 1/100 speed, spec goal 1), report it to the owner as a finding. Don't hide it.
- [ ] **Step 5: Commit** with `git commit -m "docs: generated model pages; bench: POC baseline"`.
