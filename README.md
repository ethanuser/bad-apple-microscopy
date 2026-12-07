# Bad Apple!! but every frame is a histology slide

![Frame 330: the figure matched to the muscle wall of a slide of human sigmoid colon, shown in a slide-analysis workstation](docs/frame.jpg)

Every frame of Bad Apple!! is matched to the closest field of view in a bank of about 20,000 public microscope images:

- **3,562 whole-slide images** from 57 collections of the NCI Imaging Data Commons: normal human tissue from 38 GTEx sites, tumours, lymphomas, childhood cancers, antibody stains, in situ hybridisation and bone marrow.
- **16,515 micrographs**: Human Protein Atlas antibody stains of tissue and cells (including their four-colour immunofluorescence), multiplexed immunofluorescence of whole human tissue sections (HTAN), JUMP Cell Painting, blood cells, bacteria, fungi, and volume electron microscopy of cells and tissues from OpenOrganelle.

Everything is de-identified and licensed for public, monetised use with attribution (CC BY 4.0, CC BY 3.0 or CC0). The search avoids pen marks and out-of-focus patches on the glass, and leans slightly toward the most colourful images.

The video is laid out like a slide-analysis workstation:
- **Viewport.** The matched field in its real colours, with one brightness, contrast and saturation setting per frame (smoothed over time) to sharpen the figure. H&E slides show as brightfield when the figure is dark and virtual fluorescence (hematoxylin blue, eosin magenta, on black) when it is light.
- **Image table.** The slide's pixel size and dimensions, the field size, rotation, stain channel and threshold, and the slide's own hematoxylin and eosin stain vectors.
- **Overview.** The whole slide with the field's footprint.
- **Reference.** The original Bad Apple!! frame.
- **Atlas.** A plain body silhouette from the Human Reference Atlas with the sampled organ lit and the tissue block where GTEx registered that sample, beside the organ on its own.
- **Project.** The bank's image groups, with the current one outlined and the similarity as a small trace.

There is also a 1080x1920 layout for phone feeds (`--layout vertical`), and two layouts after other slide viewers: a clinical slide tray (`--layout clinical`) and a full-screen scanner view (`--layout scanner`). See [the options](docs/previews/options.jpg).

## Quick start

Needs Python 3.11 to 3.13, FFmpeg and about 17 GB of disk: 5 GB of slides and anatomy, plus 12 GB of stain planes prepared on first use.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pathapple fetch     # downloads and verifies the slides, anatomy and media
.venv/bin/python -m pathapple run       # matches and renders a 7-second excerpt
```

The full song at 30 fps takes about 5 hours of matching on an M-series Mac (2.3 h of GPU search, 2.7 h of refinement on 10 cores), or runs on a CUDA GPU, then renders locally in about 20 minutes per layout:

```sh
scripts/setup-env.sh && scripts/gpu-run.sh 30     # on the GPU machine
.venv/bin/python -m pathapple render --output output/full-song
.venv/bin/python -m pathapple render --output output/full-song --layout vertical
```

The quick start uses the 111 GTEx slides in `sources.json`. The full bank (`PATHAPPLE_SOURCES=sources-diverse.json PATHAPPLE_PLANES=overview`, plus `scripts/build_micrographs.py` for the micrographs) is set up and matched on a GPU server by `scripts/icrn-setup.sh` and `scripts/icrn-match.sh`; see the [technical notes](docs/TECHNICAL.md).

Over the full song at 30 fps (6,960 frames) against the full bank, mean similarity is 0.691, against 0.676 for the [MRI and CT edition](https://github.com/ethanuser/bad-apple-medical-scan) on the same frames. In the metrics ikuto32's Earth and Moon edition reports, NCC at 32 × 24 has median 0.863 and 10th percentile 0.665 (Moon 0.896 and 0.790; MRI/CT 0.853 and 0.681), and mean foreground and background IoU is 0.794 (Earth about 0.80 to 0.83; MRI/CT 0.793). Favouring colourful images and banning pen marks cost 0.007 of similarity (0.698 in the previous run, on a slightly smaller bank without them); in exchange about 2,000 frames are multicolour fluorescence (Protein Atlas cells and CyCIF tissue), and none sits on a mark. The GPU search took 1.8 h on an H200 slice and refinement 1.1 h on 12 cores.

## More

- [Technical notes](docs/TECHNICAL.md): stain separation, search, scoring, display, anatomy, content rules, GPU runs and tests
- [Credits and licences](CREDITS.md)
