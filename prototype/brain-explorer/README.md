# Brain explorer: visual mockup (throwaway)

A look-and-feel prototype for the simulator's viewer. It has real 3D anatomy, tap-to-name regions, and a
*placeholder* animation of a visual stimulus travelling from the retina to the LGN, V1 and higher visual areas.

**Nothing here is simulated.** The activity, timings and spike raster are hand-made placeholders.
The simulator and the real viewer will be designed separately. This folder only records what the viewer
should look and feel like.

## View it

```sh
tools/fetch_and_build.sh        # once: downloads the source data (~85 MB), builds data/brain.json + data/brain.bin
python3 -m http.server 8000     # then open http://localhost:8000
```

Drag to rotate, pinch or scroll to zoom, and tap a region to see its name. The buttons switch between the
whole brain, an x-ray view, a cut through the midline, and natural vs. region colours.

## What is real data and what isn't

| Part | Source | Status |
|---|---|---|
| Cortex shape and regions | One adult's MRI scan: FreeSurfer pial surface with Desikan–Killiany regions, from AOMIC-PIOP1 (OpenNeuro ds002785, sub-0001) | real data |
| Deep structures, brainstem, cerebellum | Allen Human Reference Atlas 3D (Ding et al. 2016), via BrainGlobe `allen_human_500um` | real data, from a different brain, so the fit against the cortex is approximate |
| Surface vessels, cerebellar folds | drawn by the shader | illustrative |
| Eye, chiasm and LGN positions | estimated from the atlas | approximate |
| Activity, timings, spikes | hand-made | placeholder |

The cortex is mapped to MNI305 space with the subject's `talairach.xfm`, then fitted to the atlas frame by
bounding box. The cerebellum is rebuilt as a solid from the atlas label volume, because the atlas meshes are
a hollow shell of cerebellar cortex.

## Data and licences

This repository does not redistribute the source data: `tools/fetch_and_build.sh` downloads it.

- AOMIC-PIOP1 is released under CC0 (doi:10.18112/openneuro.ds002785.v2.0.0).
- Allen Human Reference Atlas: Ding et al. 2016, *J Comp Neurol*, doi:10.1002/cne.24080. Check the Allen
  Institute's terms of use before redistributing anything derived from it.
- three.js (MIT) is loaded from a CDN. The 3D simplex noise in the shaders is from webgl-noise (MIT, Ian McEwan
  and Stefan Gustavson).
