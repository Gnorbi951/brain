# Brain simulator

An open-source spiking neural network engine for the GPU (Rust, WGSL compute through wgpu), and a live
browser viewer that shows it running on a real 3D human brain. The first scenario is the **left visual
pathway**: flash a bar in the right half of what the eyes see and watch the response travel from the retina
through the thalamus to the visual cortex, with each area's measured latency beside the published one.

## What it is, and what it is not

Be clear about the limits before reading anything into the pictures:

- **Only the left visual pathway is simulated**: retina, LGN, the thalamic reticular nucleus, V1 (with
  Potjans–Diesmann layers), V2, MT, IT, the superior parietal lobule and the superior colliculus. The rest
  of the 3D brain is anatomy only.
- **It is heavily scaled down.** 50,598 simulated neurons stand for about 353 million real ones. One simulated
  neuron stands for between 83 real ones (TRN) and 33,333 (IT, SPL). The viewer shows the scale of every
  population.
- **It is simplified.**
  - Point neurons: adaptive exponential (AdEx) and leaky integrate-and-fire models.
  - Conductance synapses with AMPA, NMDA, GABA-A and GABA-B receptors.
  - No plasticity and no neuromodulators.
  - The retina is a filter model that drives spiking cells, not photoreceptors and circuits.
  - The LGN relays only ON-centre cells.
- **Many numbers are tuned.** Every number in a model file has a source and a status: `data`,
  `simplified` or `assumption`. Tuned values are `assumption`s with the criterion they were tuned for. Some
  values were written from memory and are marked "not yet checked against the paper" until someone checks
  them.
- **Where neurons are drawn is approximate.** V1 follows the visual field; the other areas are placed in
  their region.

The generated model pages list every number: [Brunel 2000](docs/model/brunel2000.md),
[Potjans–Diesmann 2014](docs/model/potjans_diesmann2014.md) and
[the visual pathway](docs/model/visual_pathway.md).

## Quick start

You need Rust (<https://rustup.rs>; `rust-toolchain.toml` pins the version), Python 3 and `curl` for the
anatomy, and a GPU that wgpu supports (Vulkan on Linux). It was developed on an RTX 3060 under Linux.

```sh
anatomy/fetch_and_build.sh            # once: downloads ~85 MB, builds viewer/data/ (about 20 s)
cargo run --release -p brain_server   # then open http://127.0.0.1:8650/
```

Without the anatomy the viewer still runs: it shows the raster, latencies and sources, and says how to
build the 3D view. The server's options:

```
brain [--model models/visual_pathway.toml] [--port 8650] [--lan] [--viewer viewer]
```

## Watching on a phone

```sh
cargo run --release -p brain_server -- --lan
```

The server then listens on every network interface and prints a link such as
`http://192.168.1.20:8650/?k=3f9c…`. The `k` token is random for each start, and every request needs it.
The server never touches the firewall: opening the port is up to you. For example, with ufw, and your own
network instead of this one:

```sh
sudo ufw allow from 192.168.1.0/24 to any port 8650 proto tcp
```

## Tests

```sh
cargo test                         # fast suites
cargo test --release -- --ignored  # slow suites: network validation, pathway scenarios, 3D viewer
```

- The CI workflow runs the fast suites on a software GPU (Mesa lavapipe). It has not run yet: lavapipe
  is untested.
- The viewer's smoke tests drive headless Chrome or Chromium (`$CHROME`, or one on `PATH`). Without one they
  print "skipped: no Chrome". The 3D one also needs the built anatomy and internet access (three.js comes
  from a CDN).
- The reference fixtures come from independent simulators (Brian2). `validation/` regenerates them; see
  [validation/README.md](validation/README.md).
- Tools:
  - `cargo run --release -p brain_engine --example report -- models/visual_pathway.toml [--seed N]` prints
    spontaneous rates and bar-response latencies against their windows.
  - `cargo run --release -p brain_engine --example bench -- <model.toml> <ms>` measures speed and appends
    to `bench/results.csv`.
  - `cargo run -p brain_engine --example model_doc -- <model.toml> <out.md>` writes a model page.
- `models/visual_pathway.toml` is generated: change `models/gen_visual_pathway.py` and regenerate.

## Layout

| Path | What |
|---|---|
| `crates/engine` | the engine library: model files, network builder, GPU stepper, retina, read-outs |
| `crates/server` | the `brain` binary: paced engine thread, HTTP and WebSocket server |
| `viewer/` | the browser viewer (three.js) |
| `models/` | model files, and the visual pathway's generator |
| `anatomy/` | downloads and builds the 3D brain for the viewer |
| `validation/` | Python scripts that regenerate the reference fixtures |
| `docs/` | [architecture](docs/architecture.md), model pages, design spec and plans |
| `bench/` | speed results |
| `prototype/` | the original look-and-feel mockup, kept frozen |

## Licence

MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

## Third-party data

Nothing third-party is committed. `anatomy/fetch_and_build.sh` downloads it:

- the cortex of one person from AOMIC-PIOP1 (OpenNeuro ds002785, sub-0001, FreeSurfer output), released
  under CC0;
- deep structures from the Allen Human Reference Atlas 3D (Ding et al. 2016), packaged by BrainGlobe. Its
  terms of use have not been checked yet, so nothing derived from it is redistributed.

The viewer loads three.js (MIT) from the jsDelivr CDN.

## Citing the models

- Brette & Gerstner 2005, *J Neurophysiol* 94:3637 (AdEx neuron).
- Brunel 2000, *J Comput Neurosci* 8:183 (validation network).
- Destexhe 2009, *J Comput Neurosci* 27:493 (AdEx cell types and synaptic strengths).
- Jahr & Stevens 1990, *J Neurosci* 10:3178 (NMDA Mg²⁺ block).
- Potjans & Diesmann 2014, *Cereb Cortex* 24:785 (cortical microcircuit; V1's layers).
- Salmon et al. 2011, SC11 (Philox counter-based random numbers).
- Schmolesky et al. 1998, *J Neurophysiol* 79:3272 (visual latencies in the macaque).
- Nowak & Bullier 1997, in *Cerebral Cortex* vol. 12 (IT latencies).
- Ding et al. 2016, *J Comp Neurol* 524:3127 (Allen Human Reference Atlas).
- Snoek et al. 2021, *Sci Data* 8:85 (AOMIC).
