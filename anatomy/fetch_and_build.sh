#!/bin/sh
# Downloads the source data (~85 MB) into anatomy/downloads/ and builds viewer/data/brain.json + brain.bin.
# Needs curl, tar and python3 (standard library only). Safe to re-run: finished downloads are kept.
set -eu
cd "$(dirname "$0")"
mkdir -p downloads/aomic-sub-0001 ../viewer/data

# Allen Human Reference Atlas 3D (Ding et al. 2016), packaged by BrainGlobe
if [ ! -d downloads/allen/allen_human_500um_v1.0 ]; then
  curl -fL -o downloads/allen.tar.gz https://gin.g-node.org/BrainGlobe/atlases/raw/master/allen_human_500um_v1.0.tar.gz
  rm -rf downloads/allen.tmp && mkdir -p downloads/allen.tmp downloads/allen
  tar -xzf downloads/allen.tar.gz -C downloads/allen.tmp
  mv downloads/allen.tmp/allen_human_500um_v1.0 downloads/allen/
  rm -rf downloads/allen.tmp downloads/allen.tar.gz
fi

# One person's FreeSurfer output from AOMIC-PIOP1 (OpenNeuro ds002785, CC0)
B=https://s3.amazonaws.com/openneuro.org/ds002785/derivatives/freesurfer/sub-0001
for f in surf/lh.pial surf/rh.pial surf/lh.sulc surf/rh.sulc surf/lh.curv surf/rh.curv \
         label/lh.aparc.annot label/rh.aparc.annot mri/transforms/talairach.xfm; do
  out=downloads/aomic-sub-0001/$(basename "$f")
  [ -s "$out" ] || { curl -fL -o "$out.part" "$B/$f" && mv "$out.part" "$out"; }
done

python3 -I build_brain.py downloads/allen/allen_human_500um_v1.0 downloads/aomic-sub-0001 ../viewer/data
