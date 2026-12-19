# What makes a brain intelligent, and how many neurons this PC can simulate

Date: 2026-12-19. Research note for Phase 2 of the design
(`docs/superpowers/specs/2026-12-19-neuron-simulation-engine-design.md`, §10).

Numbers with a source come from the list at the end. Numbers marked *estimate* are our own and have not been
measured yet. A few facts are from memory and have not been re-checked; they are marked.

## 1. What predicts intelligence across species

No single brain part makes an animal intelligent, and the question is still debated. The strongest single
predictor proposed so far is the **absolute number of neurons in the cerebral cortex** (in birds, the
pallium). Brain mass and total neuron count predict less well (Herculano-Houzel et al. 2014).

| Animal | Finding | Source |
|---|---|---|
| Human | 86.1 billion neurons in total, ~16.3 billion of them in the cerebral cortex | Azevedo et al. 2009 |
| Human prefrontal cortex | ~8% of cortical neurons, as in other primates: ~1.3 billion (our arithmetic) | Gabi et al. 2016 |
| African elephant | 257 billion neurons, 3× the human total. But 250.7 billion (97.5%) are in the cerebellum, and only 5.6 billion in the cerebral cortex | Herculano-Houzel et al. 2014 |
| Raven, kea | ~1.2 billion pallial neurons, more than a capuchin monkey's pallium, in brains of ~14 g | Olkowicz et al. 2016 |
| Blue-and-yellow macaw | ~1.9 billion pallial neurons, more than a rhesus monkey's pallium, in a 20.7 g brain | Olkowicz et al. 2016 |
| Long-finned pilot whale (a large oceanic dolphin) | ~37.2 billion neocortical neurons, about twice the human count, at lower density | Mortensen et al. 2014 |

What the comparisons show:

- **Birds.** Parrot and songbird brains hold about twice as many neurons as primate brains of the same mass.
  Their neurons are small and densely packed. So large parrots and corvids reach monkey-level pallial counts
  in brains of 14–21 g, and they show primate-like cognition.
- **Elephants.** The total neuron count does not track intelligence; the cortical count fits better.
- **Dolphins.** The pilot whale is the main exception to the cortical-count rule. Packing density, wiring and
  signalling speed probably matter as well.

**Ingredients that intelligent birds and mammals share.** The two groups evolved these separately:

1. a large association cortex (in birds, the pallium);
2. a prefrontal-like hub for planning and working memory (birds have their own functional equivalent);
3. loops through the thalamus and basal ganglia, with dopamine driving learning;
4. a long period of development. Much of what an intelligent animal can do is learned, and stored in synapse
   strengths. Those strengths cannot yet be measured across a whole human brain. So a simulation built from
   anatomy alone starts out knowing nothing and has to learn.

## 2. How many neurons learning and cognition take

There is no known threshold.

| Brain | Neurons | Demonstrated ability | Source |
|---|---|---|---|
| Fruit fly, whole brain | 139,255 | learns which odour predicts food | Dorkenwald et al. 2024 |
| Honeybee, whole brain | ~1 million | learns abstract "same vs different" rules | Menzel & Giurfa 2001; Giurfa et al. 2001 (from memory) |
| Mouse cerebral cortex | ~14 million | learns mazes and tasks | Herculano-Houzel et al. 2006 (from memory) |
| Corvid or parrot pallium, monkey cortex | ~1–2 billion | tool use, planning | Olkowicz et al. 2016 |
| Human cerebral cortex | ~16 billion | language | Azevedo et al. 2009 |

## 3. How many basic neurons this PC can simulate

**Hardware.** Ryzen 7 5700X (8 cores), 32 GB of RAM, and an RTX 3060 with 12 GB and 360 GB/s of memory
bandwidth.

**Assumptions.**

- A *basic neuron* is a leaky integrate-and-fire neuron with ~8 bytes of state, updated every 1 ms.
- *Basic wiring* means each neuron connects to ~1,000 others and fires ~3 times per second on average. Real
  cortical neurons have 5,000–10,000 synapses each.

**Cost model.** Neurons are cheap; connections are expensive. Every spike has to be delivered to every
target, so the work per simulated second is

    deliveries = neurons × connections per neuron × mean firing rate

With basic wiring, that is ~3,000 deliveries per neuron per simulated second. The RTX 3060 should manage
roughly 0.5–1 billion deliveries per second (*estimate*). Updating the neurons themselves is limited by memory
bandwidth, at ~20 billion neuron updates per second. That only matters near the memory ceiling.

**Anchors from published runs.**

- NEST GPU ran the Potjans–Diesmann cortical microcircuit (77,000 neurons, 0.3 billion synapses) near real
  time on an RTX 2080 Ti (Golosio et al. 2021). That is about 1 billion deliveries per second (our
  arithmetic), on a card with 1.7× the 3060's memory bandwidth.
- GeNN ran a macaque visual-cortex model with 4.13 million neurons and 24.2 billion synapses on one Titan RTX
  (24 GB, 672 GB/s). It regenerated synapses on the fly instead of storing them (Knight & Nowotny 2021).
  - Each biological second took 7.7 minutes in the ground state and 8.4 minutes in the resting state.
  - The run needed a little over 12 GB of memory, 8.5 GB of it for delay buffers.
  - At an assumed mean rate of 2–3 Hz, that is 0.1–0.2 billion deliveries per second (our arithmetic).

**Capacity on the RTX 3060** (*estimates*):

| Speed | Basic neurons (~1,000 connections each) | Learning possible? |
|---|---|---|
| Real time | ~150,000–300,000 | yes |
| 1/10 | ~2 million (graphics memory full of synapses) | yes |
| 1/100 | ~15–30 million | no: synapses must be regenerated |
| 1/1,000 | ~150–300 million | no |
| Memory ceiling | ~1 billion, at 1–2 hours per simulated second | no |

Notes:

- **Wiring matters more than the neuron model.** With cortex-like wiring (5,000–10,000 connections), divide
  the counts by 5–10.
- **Cerebellar granule cells are much cheaper.** Each has ~4 inputs, on the order of 100 outputs, and a low
  firing rate, so it costs 20–50× less delivery work than a basic neuron. About 1 billion of them could run
  at roughly 1/100–1/500. This is a rough figure: their output counts and firing rates are from memory.
- **Regenerated synapses may be slower.** If our engine is no faster per delivery than the GeNN run, divide
  the regenerated-synapse rows by up to 10.
- **Learning needs stored synapses.**
  - At ~5 bytes per synapse, 12 GB holds ~2 billion synapses. That is ~2 million neurons with 1,000
    connections each.
  - Keeping synapses in system RAM could raise that to ~6 million neurons, at a speed cost.
  - Switching learning on costs a further 2–5× in speed (*estimate*).
- **CPU only** (Rust on 8 cores): about 5× slower than the graphics card, but 32 GB of RAM holds ~3 billion
  basic neurons.
- **The whole human brain.** 86 billion neurons need 86 GB even at 1 byte each. Only 1-bit on/off units would
  fit, in system RAM, at 10.75 GB per copy. With long-range wiring, one simulated second would take weeks,
  even at 10 connections per unit.
- **Language.** Rust is as fast as C++ here; the limits are memory and delivery bandwidth. Running the GPU
  kernels through wgpu rather than NVIDIA's CUDA may cost some speed. This has not been measured.
- **Visualisation costs almost nothing.** The viewer shows aggregates and a sample of neurons, and it can run
  on another device.

## 4. Consequences for Phase 2

- The design's first Phase 2 estimate (1–2 billion neurons at ~1/1,000) was over 100× too optimistic for
  cortex-like wiring. Delivery bandwidth, not memory, is the limit. §10 of the design now says so.
- Two Phase 2 targets are under discussion, with no decision yet:
  1. **A human-shaped circuit in miniature, with learning.**
     - About 1 million neurons covering prefrontal and association cortex, hippocampus, thalamus, basal
       ganglia and dopamine neurons.
     - Phase 1's visual pathway is the input, plus a simple motor output.
     - It contains the shared ingredients from §1, and would run at roughly 1/10–1/50 with learning on.
  2. **The biggest network at a watchable speed.** Tens to hundreds of millions of basic neurons, with
     regenerated synapses that cannot learn.
- The numbers in §3 should be measured on this PC before choosing.

## Sources

- Azevedo et al. 2009, *J Comp Neurol* 513:532. https://pubmed.ncbi.nlm.nih.gov/19226510/
- Dorkenwald et al. 2024, *Nature*, "Neuronal wiring diagram of an adult brain" (FlyWire).
  https://doi.org/10.1038/s41586-024-07558-y
- Gabi et al. 2016, *PNAS* 113:9617. https://pubmed.ncbi.nlm.nih.gov/27503881/
- Giurfa et al. 2001, *Nature* 410:930 (from memory, not re-checked).
- Golosio et al. 2021, *Front Comput Neurosci*. https://arxiv.org/abs/2007.14236
- Herculano-Houzel et al. 2006, *PNAS*, rodent brain scaling (from memory, not re-checked).
- Herculano-Houzel et al. 2014, *Front Neuroanat* 8:46. https://pmc.ncbi.nlm.nih.gov/articles/PMC4053853/
- Knight & Nowotny 2021, *Nature Computational Science*. https://doi.org/10.1038/s43588-020-00022-7
  (preprint read: https://www.biorxiv.org/content/10.1101/2020.04.27.063693v2.full)
- Menzel & Giurfa 2001, *Trends Cogn Sci* (from memory, not re-checked).
- Mortensen et al. 2014, *Front Neuroanat* 8:132. https://pubmed.ncbi.nlm.nih.gov/25505387/
- Olkowicz et al. 2016, *PNAS*. https://pmc.ncbi.nlm.nih.gov/articles/PMC4932926/
