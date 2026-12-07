# Technical notes

## Inputs

`sources.json` pins every slide as two pyramid levels of a GTEx DICOM whole-slide image in the NCI Imaging Data Commons public bucket: the ~2 µm level (scanned at 20x, 0.494 µm per pixel, then reduced 4x by the scanner) for matching and display, and the ~8 µm level as the overview. Each file is fetched once over HTTPS and checked against its SHA-256. `scripts/select_slides.py` built the list: for each of GTEx's 40 coded anatomic sites it draws six candidate slides with a fixed seed and keeps the three with the most tissue on the glass. Testis and vagina are left out (see Content), leaving 111 slides from 38 sites; a few sites had fewer usable candidates. Only the public specimen ID, the SNOMED-coded site and image geometry are recorded; donor age, sex and the free-text pathology notes in the DICOM headers are never read into the run.

`sources-diverse.json` is the full bank: 3,562 slides from 57 IDC collections (listed with their DOIs in [collections.md](collections.md)), pinned the same way. `scripts/build_micrographs.py` downloads, verifies and converts the single-image datasets into `data/micrographs.json` (16,515 images), each with its pixel size, source, licence and a SHA-256 of the converted image; rendering checks that list's digest, and `scripts/sync_micrograph_hashes.py` carries the reference hashes onto a list built on another CPU, where a few area-resampled electron-microscopy slices round one grey level differently. Each dataset has one fixed display mapping (8-bit colour kept as is, one intensity window per 16-bit dataset, fluorescence channels in their dye's conventional colour). Multiplexed immunofluorescence (CyCIF, HTAN HMS) is the exception: `scripts/select_mxif.py` reads each slide's channel names from its DICOM optical paths and picks up to six markers by role (DNA blue, epithelium green, stroma red, immune cells yellow, vessels magenta, proliferation cyan), and because channel brightness differs by orders of magnitude between slides, each channel gets one linear window per slide (30th to 99.7th percentile within tissue).

`data/hra/` holds the Human Reference Atlas scene (organ placements and GTEx tissue blocks) as returned by the CCF API, kept in the repository because that API is not versioned, and `data/hra/meshes.json` pins the 3D organ meshes by hash. The Material Symbols font is pinned in `sources.json`.

## Matching plane

Each image gives one matching plane: the luminance of the image exactly as displayed, its own colour times one brightness gain for the whole image, so a match is judged on what the viewer sees, with no stain separation, inversion or tone curve. For a slide it is built at about 4 µm (the ~2 µm level halved) or, with `PATHAPPLE_PLANES=overview` as for the full bank, from the ~8 µm overview alone, which is all the coarse search samples and a tenth of the download. Micrographs are already display-ready and are used as built. A seven-level pyramid of the plane is cached beside each image as memory-mapped `.npy` files, so 20,000 images need little RAM.

Each slide's glass colour is estimated from the brightest tenth of pixels, and its tissue mask from optical density: tissue must be both dense and coloured, so grey dust and debris on bare glass are not tissue. Hematoxylin and eosin stain vectors are estimated per slide (Macenko et al. 2009) for the Image table only.

**Pen marks and blur.** Ink circles, arrows, marker dots and out-of-focus patches are as dark as tissue on the ~8 µm overview but flat: they lack the texture cells give at that scale. Pixels more than 25 grey levels below the glass whose local texture is under 2 levels are flagged, opened by 3 × 3, kept if the patch is larger than 0.04 mm², grown by 120 µm and removed from the tissue mask. Across the 3,562 slides this caught all thirteen artefact frames found by eye in an earlier run. Each image's *colourfulness* is measured once too (Hasler and Süsstrunk's metric on stained pixels, or on clearly lit pixels for fluorescence): H&E scores about 40, Cell Painting about 55, the Protein Atlas four-colour images and CyCIF about 100 to 150. Both are cached beside the image as `extras-v2.npz`.

## Matching

1. **Coarse retrieval (GPU).** For every image and magnification band (four for slides, 0.7–1.5, 1.5–3.2, 3.2–6.8 and 6.8–14 mm wide; one to four for a micrograph, from its whole width down to the field that shows it at twice its pixel size, so cells are never blown up into blur), the search proposes fields centred on or near tissue with random width, angle and mirror, rejecting any whose footprint leaves the image or touches a pen mark. Each band samples the pyramid level at about half its thumbnail pitch, so magnification never aliases. Fields are scored as 32 × 24 thumbnails against every target frame, mirrored but never inverted: grayscale NCC (the baseline) and a contour score combining soft-thresholded correlation, gradient agreement and regional NCC in a 4 × 3 grid at a random level. Each pose earns a small bonus, up to 0.04, for colourful images (scaled from colourfulness 50 to 100), so a rainbow cell or CyCIF field wins a near tie. The best 48 poses per target are kept for each score. Retrieval is saved, so an interrupted refinement resumes without it.
2. **Refinement (CPU).** Six progressively finer rounds (128, 128, 96, 64, 48 and 32 neighbours per seed, keeping 32, 24, 16, 10, 8 and 7 seeds) of joint perturbation of position, zoom and angle, scored at 48 × 36 by balanced IoU, gradient agreement, regional NCC and thin detail. On the excerpt, six rounds instead of the first version's three raised mean similarity from 0.738 to 0.760 for four times the refinement time, as the MRI/CT edition found. Each frame is also seeded with its predecessor's pose and that pose moved by the change in silhouette centroid and area.
3. **Selection.** Thresholds are fitted from class histograms, and the four neighbouring levels are tried on the full score. The threshold only measures the shape; it never changes the displayed image. The figure's white must also land on visibly brighter parts of the field: a field whose mean brightness under the figure's white exceeds that under its black by less than 30% of full scale (after the video's contrast stretch) pays 0.6 times the shortfall. A dynamic program chooses the sequence with the highest total score less a small cost (up to 0.038) for changing image or mirror, or for jumps in position, zoom and angle. A selection-only cost of up to 0.08 applies to fields with less than 30% stained tissue, so empty glass with a speck of dust cannot stand in for a silhouette, a cost of up to 1 for fields where pen marks cover more than 2% (in effect a ban), and the same colour bonus as retrieval.

**Similarity** is measured on the black and white silhouette at 96 × 72: 28% balanced IoU, 27% boundary F1 with a two-pixel tolerance, 20% thin detail, 12.5% positive grayscale NCC and 12.5% positive regional NCC. These are the same metrics as the MRI and CT project, so the numbers compare directly. For comparison with ikuto32's Earth and Moon edition, the report also gives their metrics: NCC at 32 × 24 (median and 10th percentile) and the mean of foreground and background IoU at threshold 128.

## Display

The viewport shows the matched field in its real colours (the `natural` style, the only one): for slides, from the ~2 µm level (or its area-reduced halvings for wide fields), for micrographs, the image as built, in both cases times the image's one brightness gain. Nothing is thresholded or recoloured. The silhouette decides only where the field is: on a brightfield slide the figure's black lands on stain and its white on glass; in fluorescence its white lands on lit cells and its black on the dark background.

**Per-frame tone.** Before encoding, each frame gets one global brightness and contrast map (out = a × in + b, the same for every pixel and channel) and one saturation factor. Contrast is chosen so the median brightness of the field under the figure's white and black parts lands near the display's light and dark targets, from 1 to 1.6 (`PATHAPPLE_STRETCH`). Brightness stays within 30 grey levels of a plain stretch about the slide's background, so glass stays glass. Dull fields have their median chroma (measured against the background colour, after the contrast change) raised toward 28, by at most 1.4x. All three are smoothed with a Gaussian of 6 frames within each run on the same image, so nothing flickers, and written to `output/…/tone.json`; `PATHAPPLE_TONE=0` turns it off. Nothing is local: no masks, curves or per-region changes. The viewport cache stores fields before tone, so retuning tone does not re-read slides.

## Layouts

`--layout workstation` (default, 1440 × 1080) follows QuPath: menu and icon toolbar with the magnification readout, an Image table with the image's name, tissue or specimen, image type, pixel size, dimensions, field, rotation, brightness gain and source (and, for H&E slides, their own stain vectors), the overview inset with the field's box, scale bar and a cursor readout of the field centre in micrometres and its colour. The left pane carries the source frame and the anatomy; under the viewer, the bank's image groups with the current one outlined and the similarity as a small trace. `vertical` is the same workstation at 1080 × 1920 for Shorts, TikTok and Reels: the viewer centred, clear of the apps' top tabs and bottom captions, with the reference, a shorter Image table and the atlas above and the image groups below. `clinical` follows Aperio WebViewer DX (slide tray, label, thumbnail heat map of where the video has looked, colour-coded zoom, rotation dial, magnifier) and `scanner` follows Hamamatsu NDP.view2 (full-bleed field with floating tool windows).

## Anatomy

The atlas renders the HRA 3D reference organs with OpenGL (moderngl): a flat, pale body silhouette (with the groin cut covered by a convex hull of the removed region, so the outline stays smooth), context organs, the sampled organ or named sub-structure (for example the cerebellum, transverse colon or left ventricle) in the accent colour, and the sampling site as a 3D block. Seventeen GTEx tissues have blocks that GTEx registered into these organs, which are drawn at their registered size, position and orientation. Others use the named HRA structure. Tissues from organs the HRA does not model (stomach, oesophagus, adrenal gland, thyroid gland, testis, pituitary, and the lower-leg muscle, nerve, artery and fat sampled beside the lower-leg skin) are placed from neighbouring structures and drawn with a dashed ring.

GTEx's two colon registrations carry swapped names: the block registered as *Colon_Sigmoid* lies in, and is annotated as, the transverse colon (UBERON:0001157), and vice versa. Colon blocks are therefore chosen by their anatomical annotation. The body's sex follows the tissue (male for prostate, testis and, where only a male block exists, sigmoid colon; otherwise female), not the donor. Rendered views are cached on disk so the forked frame renderers never need an OpenGL context.

## Content

No identifiable people and no genital imagery, matching the MRI/CT edition's rules. Histology has no faces. Testis, epididymis, vagina, vulva, penis and scrotum are excluded from every collection, including the multiplexed immunofluorescence, and the 3D body's skin shell has the groin removed (faces within 70 mm of the midline, from 120 mm below to 80 mm above the lowest point of the hip bones). The body is a flat silhouette with no shading or skin detail, and mammary glands are never drawn as context or in close-up: for a breast slide the whole-body view lights the gland inside the silhouette, and the close-up shows only the sampling block among neighbouring structures. Internal reproductive organs (prostate, uterus, ovary, fallopian tube, cervix) remain, drawn as plain organs inside the silhouette. All data allow public, monetised use with attribution: histology, micrographs and HRA organs under CC BY 4.0 (TCGA and NLST under CC BY 3.0, JUMP Cell Painting under CC0), GTEx registrations under MIT and Material Symbols under Apache 2.0. `test_privacy` checks the exclusions and the crop.

## GPU runs

The full song at 30 fps (6,960 frames) runs on a CUDA machine you can type into, such as an ICRN notebook terminal on an H200:

```sh
git clone https://github.com/ethanuser/bad-apple-microscopy && cd bad-apple-microscopy
scripts/setup-env.sh          # venv, requirements, verified inputs (5.5 GB from public buckets)
scripts/gpu-run.sh 30         # background match; follow output/full-song/run.log
```

The first match prepares the matching planes. Retrieval is saved to `output/full-song/retrieval.json.gz`, so rerunning after an interruption repeats only the CPU refinement, which forks one process per CPU on Linux (from `CPU_LIMIT` on a notebook server). Copy `output/full-song/matches.json` back and render locally, since the anatomy needs OpenGL.

For the full bank, `scripts/icrn-setup.sh` fetches the overviews to the server's scratch disk, builds the micrographs, checks the list against the Mac's with `sync_micrograph_hashes.py`, and prepares planes, pen marks and colourfulness for all 20,077 images (about 45 minutes on 16 cores). `scripts/icrn-match.sh` then matches into the persistent home folder: 1.8 h of GPU search over 164 million fields on an H200 MIG slice and 1.1 h of refinement on 12 cores. FFmpeg is optional on the server; frames are decoded by OpenCV.

On a Mac, `match` and `run` do the coarse search on the Apple GPU in a child process and refine in forked processes: Metal cannot be forked, and a process that has used it can only refine on threads, which share one interpreter and reached 1.7 cores. The full song took 8,100 s of search and 9,600 s of refinement on a 10-core M-series Mac.

## Commands

```sh
.venv/bin/python -m pathapple fetch
.venv/bin/python -m pathapple run                       # 7-second excerpt: match and render
.venv/bin/python -m pathapple match --start 0 --seconds 232 --output output/full-song
.venv/bin/python -m pathapple render --output output/full-song --layout workstation
```

`run` and `match` accept `--start`, `--seconds`, `--fps`, `--seed`, `--samples`, `--coarse-width`, `--workers` and `--device`. `render` accepts `--layout`, `--style` and `--to`. Rendering runs in a fresh process because Metal, used by the search on a Mac, cannot be forked.

## Verification

`.venv/bin/python -m unittest discover -s tests -v`

- `test_geometry`: the silhouette field and the displayed colour crop sample the same tissue (an early version assumed 4.0 µm planes where the slides give 3.95 µm, shifting the colour image by up to a quarter of a field), and the logged footprint is the mapped field corners.
- `test_anatomy`: every GTEx tissue has a site inside the body, registered tissues use GTEx's blocks, and the colon blocks sit in the colon segment they are annotated as.
- `test_privacy`: no donor fields or free text in the pinned sources or a saved run, no excluded tissues, and no skin faces left in the groin.
- `test_rendered_provenance`: decodes the video and re-renders sampled viewports from `matches.json` and the pinned slides, within a lossy-codec tolerance. It checks `output/` by default; set `PATHAPPLE_OUTPUT` to check another run, such as `output/full-song`.
