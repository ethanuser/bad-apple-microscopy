# Bad Apple!! but every frame is under a microscope

![Frame 1922: the figure matched to a U-251MG cell in Human Protein Atlas immunofluorescence (nucleus blue, microtubules red, ER yellow, the protein green), shown in a slide-analysis workstation](docs/frame.jpg)

Every frame of Bad Apple!! is matched to the closest field of view in a bank of about 20,000 public microscope images:

- **3,562 whole-slide images** from 57 collections of the NCI Imaging Data Commons: normal human tissue from 38 GTEx sites, tumours, lymphomas, childhood cancers, antibody stains, in situ hybridisation and bone marrow.
- **16,515 micrographs**: Human Protein Atlas antibody stains of tissue and cells (including their four-colour immunofluorescence), multiplexed immunofluorescence of whole human tissue sections (HTAN), JUMP Cell Painting, blood cells, bacteria, fungi, and volume electron microscopy of cells and tissues from OpenOrganelle.

Everything is de-identified and licensed for public, monetised use with attribution (CC BY 4.0, CC BY 3.0 or CC0). The search avoids pen marks and out-of-focus patches on the glass, and leans slightly toward the most colourful images.

The video is laid out like a slide-analysis workstation:
- **Viewport.** The matched field in its real colours: stained tissue on bright glass, or fluorescence on black. Each frame gets one global brightness, contrast and saturation setting (smoothed over time) so the figure reads clearly; nothing is thresholded, masked or recoloured.
- **Image table.** The image's name, tissue or specimen, image type, pixel size, dimensions, field size, rotation, brightness gain and source, and for H&E slides their own hematoxylin and eosin stain vectors.
- **Overview.** The whole slide or micrograph with the field's footprint.
- **Reference.** The original Bad Apple!! frame.
- **Atlas.** For tissue slides, a plain body silhouette from the Human Reference Atlas with the sampled organ lit and the tissue block where GTEx registered that sample, beside the organ on its own. Cells, blood, bacteria and fungi get a specimen card instead.
- **Project.** The bank's image groups, with the current one outlined and the similarity as a small trace.

There is also a 1080x1920 layout for phone feeds (`--layout vertical`), and two layouts after other slide viewers: a clinical slide tray (`--layout clinical`) and a full-screen scanner view (`--layout scanner`). See [the options](docs/previews/options.jpg).

## Quick start

The quick start matches against the 111 GTEx H&E slides in `sources.json` only. It needs Python 3.11 to 3.13, FFmpeg and about 10 GB of disk: 5 GB of slides and anatomy, plus 4 GB of matching planes prepared on first use. The excerpt took under 5 minutes on an M-series Mac.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# PATHAPPLE_MICROGRAPHS=none: slides only, since the micrographs are built separately
PATHAPPLE_MICROGRAPHS=none .venv/bin/python -m pathapple fetch   # downloads and verifies slides, anatomy, media
PATHAPPLE_MICROGRAPHS=none .venv/bin/python -m pathapple run     # matches and renders a 7-second excerpt
```

The full bank, as in the video, is 3,562 slides (`sources-diverse.json`) and 16,515 micrographs (`data/micrographs.json`, built by `scripts/build_micrographs.py`). It is set up and matched on a CUDA server by `scripts/icrn-setup.sh` and `scripts/icrn-match.sh`, then rendered locally in about an hour per layout:

```sh
scripts/icrn-setup.sh sources-diverse.json     # on the GPU server: inputs, micrographs, planes
scripts/icrn-match.sh                          # full song; results in ~/pa-out/full-song-colour
# copy matches.json back, then on your machine:
export PATHAPPLE_SOURCES=$PWD/sources-diverse.json PATHAPPLE_PLANES=overview
.venv/bin/python -m pathapple fetch
.venv/bin/python scripts/build_micrographs.py --em-slices 6
.venv/bin/python -m pathapple render --output output/full-song-colour
.venv/bin/python -m pathapple render --output output/full-song-colour --layout vertical
```

See the [technical notes](docs/TECHNICAL.md) for the details.

Over the full song at 30 fps (6,960 frames) against the full bank, mean similarity is 0.691, against 0.676 for the [MRI and CT edition](https://github.com/ethanuser/bad-apple-medical-scan) on the same frames. In the metrics ikuto32's Earth and Moon edition reports, NCC at 32 × 24 has median 0.863 and 10th percentile 0.665 (Moon 0.896 and 0.790; MRI/CT 0.853 and 0.681), and mean foreground and background IoU is 0.794 (Earth about 0.80 to 0.83; MRI/CT 0.793). Favouring colourful images and banning pen marks cost 0.007 of similarity (0.698 in the previous run, on a slightly smaller bank without them); in exchange about 2,000 frames are multicolour fluorescence (Protein Atlas cells and CyCIF tissue), and none sits on a mark. The GPU search took 1.8 h on an H200 slice and refinement 1.1 h on 12 cores.

## More

- [Technical notes](docs/TECHNICAL.md): the image bank, matching plane, pen-mark filter, search, scoring, per-frame tone, anatomy, content rules, GPU runs and tests
- [Credits and licences](CREDITS.md)
