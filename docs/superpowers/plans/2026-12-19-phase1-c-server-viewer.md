# Phase 1 · Plan C: Live server and viewer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two parts:

- **The server:** a Rust program that runs the proof of concept live, with pacing, controls, WebSocket frames of aggregates and samples, and a LAN mode protected by a token.
- **The viewer:** a browser page evolved from the mockup. On the real 3D brain it shows spiking neurons, activity per region, a spike raster, measured latencies, parameter sources and scale.

Also included: protocol and headless-browser tests, the README and the architecture docs.

**Architecture:** `crates/server` (library + `brain` binary) owns one engine thread. That thread runs `Session` in paced batches, applies controls from a channel, and broadcasts JSON frames to every WebSocket client. axum serves `viewer/` and `/ws`. The viewer places sampled neurons on the anatomy built by `anatomy/` (a copy of the mockup's pipeline) and lights only what frames report.

**Tech Stack:** axum (with WebSocket), tokio, tower-http (static files), serde_json, getrandom. Dev-only: tokio-tungstenite and futures-util. Viewer: three.js 0.170.0 from a CDN, as in the mockup.

**Spec:** `docs/superpowers/specs/2026-12-19-neuron-simulation-engine-design.md` (§3 goal 3, §6 server access and layout, §8 speed control, §9 layer 7, §10 rule 5, §11).

**Depends on:** Plans A and B finished (`Session`, `Bar`, `FlashInfo`, `LATENCY_DEFINITION`, `Model.provenance`, `Model.latency_windows`, `Network.pops` with `positions`, `RecordSpec`, `tests/fixtures/tiny_pathway.toml`).

## Global Constraints

Plan A's Global Constraints apply. In addition:

- **Network access.** The server binds `127.0.0.1` by default. `--lan` binds `0.0.0.0` and requires a random 128-bit token `k` (hex, in the query string) for the page, its files and `/ws`. It prints `http://<lan-ip>:<port>/?k=<token>`. The server never touches the firewall; opening a port is the owner's decision.
- **Frames.** JSON, aggregates and samples only, with at most 3,000 sampled neurons (§10 rule 5).
- **No hand animation in the viewer.** Everything that lights up comes from frames.
  - Scenarios and conditions that aren't built (pain, movement, dreaming, Parkinson's) are shown as "coming later".
  - The scale "1 simulated : N real" is always visible for each population.
  - The latency definition and the published window sit next to each measured latency.
- **Anatomy.** `anatomy/` is a *copy* of `prototype/brain-explorer/tools/`, because the prototype stays frozen. Its outputs go to `viewer/data/`, and its downloads to `anatomy/downloads/`; both are gitignored. Third-party data is downloaded by the script, never committed.
- **The phone is only a viewer.** The layout must work at 380 px width with touch, as the mockup's media query does.

## Review Focus

- **Invalid or hostile control messages** (bad JSON, `NaN` or huge speed, a bar far outside, a message over 4 KiB) get an error reply or a closed socket, and the engine is unaffected. → Task 2 `rejects_invalid_controls`.
- **A slow client** (a phone on weak Wi-Fi) never stalls the engine or other clients, and memory stays bounded: it skips frames. → Task 2 `slow_client_does_not_stall_others`.
- **Anatomy not built** (no `viewer/data/`): the viewer still connects and shows the raster and latencies, with a message saying how to build the anatomy. → Task 4's smoke test runs without `viewer/data/`.
- **The server restarts while a viewer is open**: the viewer reconnects by itself and reads `hello` again. → Task 4 `viewer_reconnects_after_restart`.
- **The engine fails** (an unbuildable model, no GPU): the process exits non-zero with the reason; it doesn't hang. → Task 2 `startup_failure_exits_nonzero`.

---

## File structure

```
anatomy/build_brain.py, anatomy/allen_volume.py, anatomy/fetch_and_build.sh   copied; paths changed
crates/server/Cargo.toml         package brain_server, bin "brain"
crates/server/src/lib.rs         Config, serve(), router, token check
crates/server/src/main.rs        argument parsing → serve()
crates/server/src/protocol.rs    message types (serde)
crates/server/src/engine.rs      engine thread: pacing, sampling, controls, frames
crates/server/tests/protocol.rs
crates/server/tests/viewer_smoke.rs
viewer/index.html                from the mockup, made live
README.md, docs/architecture.md
.gitignore                       + anatomy/downloads/, viewer/data/
```

---

### Task 1: Protocol and engine thread

**Files:**
- Create: `crates/server/Cargo.toml`, `crates/server/src/lib.rs`, `crates/server/src/protocol.rs`, `crates/server/src/engine.rs`

**Interfaces:**
- Consumes: `Session`, `Bar`, `LATENCY_DEFINITION`, `Model`, `Network`, `RecordSpec`, `SpikeRecord::Neurons`.
- Produces:

```rust
pub enum Control { Play, Pause, Speed(f64), Flash(Bar), Reset }      // validated before it reaches the engine
pub fn parse_control(text: &str) -> Result<Control, String>;         // the trust boundary
pub struct EngineHandle { pub controls: std::sync::mpsc::Sender<Control>,
                          pub frames: tokio::sync::broadcast::Sender<Arc<str>>,   // capacity 32
                          pub hello: Arc<str> }
pub fn spawn_engine(session: Session, sample: Vec<NeuronId>) -> anyhow::Result<EngineHandle>;  // sample = what the Session records
// startup: load_model → build → sample_neurons(&net, 3000) → Session::new(model, net, SimOptions{ record: Neurons(sample) }) → spawn_engine
pub fn sample_neurons(net: &Network, max: u32) -> Vec<NeuronId>;    // deterministic, evenly strided
```

**Protocol** (JSON — a §12 choice; document it in the `protocol.rs` rustdoc). Server to client:

```json
{"type":"hello","model":"visual_pathway","dt_ms":0.1,"neurons":50598,
 "populations":[{"id":0,"name":"lgn_relay","region":"LGN","model":"adex","n":2400,"represents":440.0}],
 "sample":[{"pop":4,"az":5.2,"el":-1.0}],
 "provenance":[{"path":"population.lgn_relay.params.C_m","value":200.0,"unit":"pF","source":"…","status":"data","note":null}],
 "scenarios":[{"id":"vision","name":"Visual stimulus","available":true},{"id":"pain","name":"Pain","available":false},
              {"id":"movement","name":"Movement","available":false},{"id":"dreaming","name":"Dreaming","available":false}],
 "conditions":[{"id":"healthy","name":"Healthy","available":true},{"id":"parkinsons","name":"Parkinson's disease","available":false}],
 "latency_definition":"…","latency_windows":[{"pop":4,"lo_ms":25,"hi_ms":67,"source":"…"}],
 "field":{"az":[0.5,10.5],"el":[-5,5]},"speed":0.01,"playing":true}
{"type":"frame","t_ms":1234.5,"rates_hz":[…one per population…],"spikes":[[sample_id,t_ms],…],"dropped":0,
 "speed":{"requested":0.01,"achieved":0.0099},"latencies_ms":[null,31.2,…],"flash":{"t_ms":1200.0,"outside_field":false}}
{"type":"error","message":"…"}
```

In `hello`, `sample` entries are indexed by sample id; `az` and `el` are `null` when a population isn't retinotopic. In `frame`, `flash` is `null` until the first flash.

Client to server: `{"type":"play"}`, `{"type":"pause"}`, `{"type":"speed","value":0.01}`, `{"type":"reset"}`, and `{"type":"flash","az_deg":5,"el_deg":0,"width_deg":1,"length_deg":10,"orientation_deg":0,"contrast":1,"duration_ms":100}`.

**Validation.** Every value must be finite.

- speed ∈ [1e-4, 1];
- width and length ∈ (0, 40] degrees;
- az and el ∈ [−90, 90];
- contrast ∈ [0, 1];
- duration ∈ (0, 2000] ms;
- an unknown type is an error.

**Engine loop.**

- **Batch size.** steps per frame = clamp(round(speed·10,000/20), 1, 1000), which aims at 20 frames per second of wall time.
- **Pacing.** The thread sleeps so that wall time = model time / speed.
- **Achieved speed.** Model ms ÷ wall ms over the last second.
- **Sampling.** Up to 3,000 neurons. Each population gets min(n, max(20, round(3000·n/N))) of them, recorded with `SpikeRecord::Neurons`.
- **Controls** are applied between frames. While paused, the thread waits on `recv_timeout(100 ms)`.
- **Sending.** A send error with no receivers is ignored.
- **Failure.** An engine error is broadcast as `error`, then the thread exits and `serve` returns `Err`.

- [ ] **Step 1: Write the failing unit tests** in `protocol.rs` and `engine.rs`:

```rust
#[test] fn parse_control_accepts_valid_messages()      // each of the 5 types
#[test] fn parse_control_rejects_out_of_range()        // speed 0, NaN, 2.0; contrast 1.5; width 0; unknown type; non-JSON
#[test] fn sample_is_deterministic_and_bounded()       // POC net: ≤ 3000 samples, every population ≥ min(n, 20), same on repeat
#[test] fn steps_per_frame_targets_20_fps()            // speed 0.01 → 5; speed 1 → 500; speed 1e-4 → 1
```

- [ ] **Step 2: Run** `cargo test -p brain_server`. Expected: FAIL.
- [ ] **Step 3: Implement** `protocol.rs` and `engine.rs`.
- [ ] **Step 4: Run** `cargo test -p brain_server`. Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "server: protocol and paced engine thread"`.

---

### Task 2: HTTP and WebSocket server, LAN mode, protocol round-trip tests

**Files:**
- Create: `crates/server/src/main.rs`, `crates/server/tests/protocol.rs`
- Modify: `crates/server/src/lib.rs`

**Interfaces:**
- Consumes: `spawn_engine`, `parse_control`.
- Produces:
  - `pub struct Config { pub model: PathBuf, pub viewer_dir: PathBuf, pub lan: bool, pub token: Option<String> }`
  - `pub async fn serve(cfg: Config, listener: tokio::net::TcpListener) -> anyhow::Result<()>`
  - The CLI: `brain [--model models/visual_pathway.toml] [--port 8650] [--lan] [--viewer viewer]`. It parses arguments by hand (four flags) and prints the URL. In LAN mode it prints the LAN address, found from the local address of a UDP socket "connected" to 10.255.255.255:1; no packet is sent.

**Routes.**

- `/ws` upgrades to a WebSocket, sends `hello`, then forwards frames. When a client lags, it skips the missed frames.
- Incoming text goes through `parse_control`. An error gets an `error` reply. Messages over 4 KiB close the socket.
- Everything else is `ServeDir(viewer_dir)`.
- With a token set, every route needs `?k=` equal to it (constant-time comparison); otherwise it returns 401. The page passes `k` on to `/ws`.

- [ ] **Step 1: Write the failing tests** in `tests/protocol.rs`. Each starts `serve` on `127.0.0.1:0` with `tiny_pathway.toml` and connects with tokio-tungstenite.

```rust
#[tokio::test] async fn hello_then_frames()                    // hello has 4 populations and provenance; then ≥ 3 frames with rising t_ms
#[tokio::test] async fn flash_produces_latency()               // speed 1, flash az 5 → within 300 model ms lgn_relay latency is not null
#[tokio::test] async fn pause_stops_time_play_resumes()
#[tokio::test] async fn reset_restarts_time()                  // t_ms < 50 after reset
#[tokio::test] async fn rejects_invalid_controls()             // bad JSON, NaN speed, contrast 7 → error replies; a 5 KiB message → closed;
                                                              // frames keep coming to a second client the whole time
#[tokio::test] async fn slow_client_does_not_stall_others()    // A doesn't read for 3 s; B gets frames at a steady rate (no gap > 500 ms);
                                                              // A then gets fresh frames (t_ms within 1 s of B's)
#[tokio::test] async fn lan_requires_token()                   // token set: GET / and /ws without k → 401; with k → 200 / upgrade
#[test] fn startup_failure_exits_nonzero()                     // CARGO_BIN_EXE_brain --model missing.toml → exit ≠ 0; stderr names the path
```

- [ ] **Step 2: Run** `cargo test -p brain_server --test protocol`. Expected: FAIL.
- [ ] **Step 3: Implement** `serve`, the router, the token check and `main.rs`.
- [ ] **Step 4: Run** `cargo test -p brain_server`. Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "server: HTTP + WebSocket, LAN token, protocol tests"`.

---

### Task 3: The live viewer

**Files:**
- Create: `anatomy/build_brain.py`, `anatomy/allen_volume.py` (copies), `anatomy/fetch_and_build.sh` (copy, writing to `anatomy/downloads/` and `viewer/data/`), `viewer/index.html` (copied from `prototype/brain-explorer/index.html`, then changed)
- Modify: `.gitignore`

**Interfaces:**
- Consumes: the protocol from Task 1; `meta.anchors` and the region meshes from `brain.json`.
- Produces: `window.__brain = { connected, frames, spikesDrawn, anatomy }`, updated live, for Task 4.

**Changes from the mockup.**

- **Removed placeholders:** `SPOTS`, `EVENTS`, the particle animation, the placeholder raster, the fixed metric times, and the header's "animated, not simulated" tag. The new tag reads "live simulation · {neurons} neurons · left visual pathway".
- **Neurons:** a `THREE.Points` cloud with one point per sample.
  - Placement uses `REGION_PLACE`, which maps each region string (Plan B's pinned list) to mesh keys or an anchor plus a radius:
    - `V1` → `pericalcarine_L`, placed retinotopically: eccentricity runs posterior→anterior along the mesh's main axis; the upper field goes to the lower bank;
    - `V2` → `cuneus_L`, `lingual_L` and `lateraloccipital_L`;
    - `MT` → anchor `mtL`; `IT` → `inferiortemporal_L`; `SPL` → `superiorparietal_L`;
    - `LGN` and `TRN` → anchor `lgnL`; `SC` → anchor `sc`;
    - retina → the eyeballs: `contra` on the nasal half of the right eye, `ipsi` on the temporal half of the left eye.
  - The placement is labelled "approximate" in the sources panel.
  - A point brightens on a spike and decays with τ = 30 ms of model time.
- **Region activity.** The emissive glow on each region mesh = clamp((rate − baseline) / max(baseline, 5 Hz), 0, 1), where the baseline is an exponential moving average while no flash has happened in the last 500 ms.
- **Pathway tubes** are static anatomy. Each glows with the rate of its source population:
  - optic nerves → retina;
  - optic tract → retina; tectal branch → retina;
  - optic radiation → `lgn_relay`;
  - V1→V2 → `v1_l23e`; dorsal → `mt_e`; ventral → `v2_e`.
- **Raster.** A canvas showing the last 250 ms of model time, one row per sampled neuron, grouped and labelled by population.
- **Latency panel.** One row per latency window: population, measured value (or "—"), the published range with its source, and scale "1 : N". The `latency_definition` goes in a hint.
- **Sources panel.** Counts by status, using the mockup's chips (`data` / `simplified` / `assumption`). Tapping a region filters the provenance list to the populations placed there; otherwise the list is grouped by population.
- **Stimulus.** The SVG shows the simulated field patch. A tap sets the bar's azimuth and elevation, including in the left field, which honestly gives no response. A "Flash" button sends `flash`, with width 1°, length 10° and duration 100 ms.
- **Speed.** Cycles through 1/1000, 1/100, 1/25, 1/10 and 1×. The label shows the requested speed, plus "(reached 1/N)" when the achieved speed is below 95% of it.
- **Coming later.** The unavailable scenarios and conditions from `hello` get a "coming later" badge and do nothing.
- **Connection.** The WebSocket URL is the page's host plus `/ws?k=<k>`. The page auto-reconnects with backoff from 1 to 10 s and re-reads `hello`.
- **Missing anatomy.** If `data/brain.json` is missing, the stage shows "3D anatomy not built: run anatomy/fetch_and_build.sh", sets `anatomy = false`, and every panel keeps working.

- [ ] **Step 1: Copy the anatomy tools and point them at the new paths.** Run `anatomy/fetch_and_build.sh`. Expected: `viewer/data/brain.json` and `brain.bin` exist.
- [ ] **Step 2: Make the viewer changes.**
- [ ] **Step 3: Check by hand.** Run `cargo run --release -p brain_server -- --model models/visual_pathway.toml`. Take a Chromium headless screenshot of `http://127.0.0.1:8650/` before and after a flash, at 1280×800 and 390×844. Expected: neurons and V1 light up after a flash at az 5, and the latency rows fill in.
- [ ] **Step 4: Commit** with `git commit -m "viewer: live simulation on the 3D brain"`.

---

### Task 4: Headless-browser smoke test

**Files:**
- Create: `crates/server/tests/viewer_smoke.rs`

**Interfaces:**
- Consumes: `serve`, `window.__brain`.
- Produces: the layer 7 browser test, which runs in CI (Ubuntu runners have Chrome).

The test finds a browser from `$CHROME`, then `chromium`, `google-chrome` or `google-chrome-stable` on `PATH`. If none is found it prints "skipped: no Chrome" and returns.

1. Start `serve` with `tiny_pathway.toml` on port 0, with `viewer_dir` pointing at the repo's `viewer/` and no `data/`.
2. Launch the browser with `--headless=new --remote-debugging-port=0 --user-data-dir=<tmp> --use-angle=swiftshader --enable-unsafe-swiftshader`.
3. Read `DevToolsActivePort`, connect over CDP with tokio-tungstenite, and `Page.navigate` to the server.
4. Every 250 ms, poll `Runtime.evaluate("JSON.stringify(window.__brain)")`.

- [ ] **Step 1: Write the tests:**

```rust
#[tokio::test] async fn viewer_loads_connects_and_renders_activity()
    // within 30 s: connected && frames ≥ 5 && spikesDrawn ≥ 1; anatomy == false; no "Could not load" text in the DOM
#[tokio::test] async fn viewer_reconnects_after_restart()
    // after the above: stop serve, start it again on the same port; frames rise again within 15 s
```

- [ ] **Step 2: Run** `cargo test -p brain_server --test viewer_smoke`. Expected: PASS. On failure, fix the viewer and don't loosen the test.
- [ ] **Step 3: Commit** with `git commit -m "test: headless-browser smoke test for the viewer"`.

---

### Task 5: README, architecture docs, live check on a phone

**Files:**
- Create: `README.md`, `docs/architecture.md`

**Interfaces:**
- Consumes: everything. Produces: the documentation spec §11 asks for.

**`README.md`** contains:

- what the project is, with the honest limits up front: the simulated part, the neuron scale, and what is simplified;
- a quick start: rustup, `anatomy/fetch_and_build.sh`, `cargo run --release -p brain_server`;
- phone access: `--lan`, a generic `ufw allow from <your LAN>/24 to any port 8650 proto tcp` example, and the token;
- how to run the tests (`cargo test`, plus the slow suites with `-- --ignored`, and `validation/` for regenerating fixtures);
- the project layout;
- the licence (MIT OR Apache-2.0);
- third-party data: AOMIC is CC0; the Allen terms are unchecked, so derived data is not redistributed;
- how to cite the models used (the spec's reference list).

**`docs/architecture.md`** describes:

- the spec's diagram, updated;
- the step loop and determinism;
- the model-file schema with provenance;
- the protocol;
- links to `docs/model/*.md` and to rustdoc (`cargo doc --open`).

- [ ] **Step 1: Write both files.** Check every command in them by running it.
- [ ] **Step 2: Run the full fast suite and the slow suites:**
  - `cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test --all`
  - `cargo test --release --all -- --ignored`

  Expected: all pass.
- [ ] **Step 3: Run the server in LAN mode for the owner** and give them the printed phone link. Opening a firewall port needs the owner's explicit approval first.
- [ ] **Step 4: Commit** with `git commit -m "docs: README and architecture"`.
