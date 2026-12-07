"""Crops are similarities in the physical plane of a slide, in micrometres.

Each slide gives one matching plane: the luminance of the image exactly as displayed
(its own colour times one brightness gain for the whole slide), so a match is judged on
what the viewer sees, with no stain separation or tone curve. The plane is built at twice
the fine pitch (about 4 µm), or with PATHAPPLE_PLANES=overview from the ~8 µm overview
level alone, which is all the search samples and a tenth of the download."""
from dataclasses import dataclass, asdict
from functools import lru_cache

import cv2
import numpy as np

from .inputs import ASSETS, MICROGRAPHS, PLANES, SOURCES
from .slides import colourfulness, decode_level, glass_colour, macenko, optical_density, pen_marks

CHANNELS = ('luminance',)
WHITE = 245.          # displayed brightness of each slide's empty glass
LUMA = np.array([.299, .587, .114], np.float32)
ASPECT = 4 / 3
PANEL_SIZE = (1040, 780)
BASE_UM = 4.0          # nominal; each slide uses exactly twice its fine level's pitch
LEVELS = 7             # 4, 8, ... 256 µm
PREP = 'slide-prep-v5' + ('-ov' if PLANES == 'overview' else '')


def prep_name(spec):
    """Micrographs have one image, so their planes are the same in either mode."""
    return 'slide-prep-v5' if spec.get('kind', 'wsi') == 'image' else PREP
PREPS = ('slide-prep-v5', 'slide-prep-v5-ov')     # current caches; older ones are removed
MAX_ENLARGE = 2.   # a micrograph is shown at most twice its pixel size: more looks soft
# Width bands (µm) for whole slides. Each band samples a pyramid level matched to its
# thumbnail pitch; micrographs split their own, narrower range the same way.
# Slides from other collections may carry a 1 µm level and a 4 µm overview. Those are
# halved once on reading, so every slide is displayed from about 2 µm and searched from
# about 8 µm, as GTEx is: same memory per slide, same plane sizes.
FINE_HALVE_BELOW, OVERVIEW_HALVE_BELOW = 1.4, 6.
EXTRAS = 'extras-v2'   # pen marks and colourfulness, kept apart from the planes
MARK_CLEARANCE_UM = 120.   # fields keep this far from pen marks


def fine_factor(spec):
    um = spec['levels']['fine']['um_per_px']
    return 2 if spec.get('kind', 'wsi') == 'wsi' and um < FINE_HALVE_BELOW else 1


def overview_factor(spec):
    return 2 if spec['levels'].get('overview', {}).get('um_per_px', 99) < OVERVIEW_HALVE_BELOW else 1


WSI_BANDS = ((700., 1500.), (1500., 3200.), (3200., 6800.), (6800., 14000.))


@dataclass(frozen=True)
class Pose:
    slide: int
    channel: int
    x_um: float
    y_um: float
    width_um: float
    angle_deg: float
    mirror: bool
    invert: bool
    smooth: float = 0.       # kept for old records; matching no longer smooths the field

    def record(self):
        return asdict(self)


def stamp_of(meta):
    with np.load(meta) as saved:
        return str(saved['stamp'])


@lru_cache(maxsize=384)
def level_array(path):
    return np.load(path, mmap_mode='r')


class Levels:
    """A slide's plane pyramid, each level memory-mapped when first sampled."""
    def __init__(self, folder, prep):
        self.folder, self.prep = folder, prep

    def __getitem__(self, k):
        return level_array(str(self.folder / f'{self.prep}-L{k}.npy'))[0]

    def __len__(self):
        return LEVELS


class Slide:
    """One image's matching planes, memory-mapped from a per-image cache so a bank of
    thousands needs little RAM: each pyramid level is a (1, H, W) uint8 .npy file
    beside the image, read on demand by the operating system.

    kind 'wsi' is a whole-slide image (DICOM levels); kind 'image' is a single
    micrograph stored as a display-ready PNG (bacteria, fungi, cultured cells), whose
    whole frame is usable and which is never enlarged more than MAX_ENLARGE times."""
    def __init__(self, spec):
        self.spec = spec
        self.kind = spec.get('kind', 'wsi')
        # A few IDC slides carry no coded site; say so plainly rather than 'Unspecified'.
        self.key, self.tissue = spec['key'], ('Site not recorded' if spec['tissue'] == 'Unspecified' else spec['tissue'])
        self.folder = ASSETS / self.key
        self.from_overview = PLANES == 'overview' and self.kind == 'wsi'
        self.fine_factor = fine_factor(spec)
        self.prep = prep = prep_name(spec)
        stamp = f"{prep}:{spec['levels']['overview' if self.from_overview else 'fine']['sha256']}"
        meta = self.folder / f'{prep}.npz'
        if not (meta.exists() and stamp_of(meta) == stamp
                and all((self.folder / f'{prep}-L{k}.npy').exists() for k in range(LEVELS))):
            self._build(meta, stamp)
        with np.load(meta) as saved:
            self.glass, self.tissue_mask, self.stains = saved['glass'], saved['tissue'], saved['stains']
            self.gain = float(saved['gain'])
        self.marks, self.vivid = self._extras()
        self.tissue_mask = self.tissue_mask & ~self.marks
        # Levels are opened on demand through a shared cache: a bank of thousands of
        # images would otherwise hold seven open files each.
        self.pyramid = [Levels(self.folder, prep)]
        self.plane_shape = level_array(str(self.folder / f'{prep}-L0.npy')).shape   # (1, H, W) at base_um
        self.fine_um = spec['levels']['fine']['um_per_px'] * self.fine_factor
        self.base_um = (spec['levels']['overview']['um_per_px'] * overview_factor(spec) if self.from_overview
                        else 2*self.fine_um)
        self.size_um = (self.plane_shape[2]*self.base_um, self.plane_shape[1]*self.base_um)
        if self.kind == 'image':
            top = .98*min(self.size_um[0], self.size_um[1]*ASPECT)
            low = min(PANEL_SIZE[0]/MAX_ENLARGE*self.fine_um, .6*top)
            self.widths = self.width_clip = (low, top)
            steps = max(1, min(4, int(np.ceil(np.log(top/low)/np.log(2.15)))))
            edges = np.exp(np.linspace(np.log(low), np.log(top), steps+1))
            self.bands = tuple(zip(edges[:-1].tolist(), edges[1:].tolist()))
        else:
            self.widths = (700., 14000.)
            self.width_clip = (600., min(16000., .98*self.size_um[1]*ASPECT))
            self.bands = WSI_BANDS

    def _build(self, meta, stamp):
        for old in self.folder.glob('slide-prep-*'):
            if old.name.split('-L')[0].removesuffix('.npz') not in PREPS:
                old.unlink()                       # caches from earlier preparation versions
        planes, glass, tissue = self._prepare()
        np.savez(meta, glass=glass, tissue=tissue, stains=self.stains, gain=self.gain, stamp=stamp)
        level = planes
        for k in range(LEVELS):
            np.save(self.folder / f'{self.prep}-L{k}.npy', np.ascontiguousarray(level))
            level = np.stack([cv2.resize(c, (max(1, c.shape[1]//2), max(1, c.shape[0]//2)),
                                         interpolation=cv2.INTER_AREA) for c in level])

    def _prepare(self):
        if self.from_overview:
            half = self.overview()
            if overview_factor(self.spec) == 2:
                half = cv2.resize(half, (half.shape[1]//2, half.shape[0]//2), interpolation=cv2.INTER_AREA)
        else:
            rgb = self.fine()
            half = cv2.resize(rgb, (rgb.shape[1]//2, rgb.shape[0]//2), interpolation=cv2.INTER_AREA)
        if self.kind == 'image':
            # Already display-ready: the dataset's one fixed mapping, no per-image change.
            self.stains, self.gain = np.zeros((3, 3), np.float32), 1.
            with np.errstate(all='ignore'):
                luminance = np.clip(half.astype(np.float32) @ LUMA, 0, 255)
            usable = np.ones((max(1, half.shape[0]//4), max(1, half.shape[1]//4)), bool)
            return (np.rint(luminance).astype(np.uint8)[None], np.asarray(self.spec['background'], np.float32),
                    usable)
        glass = glass_colour(half)
        od = optical_density(half, glass)
        self.stains = macenko(od)
        density = od.sum(axis=2)
        # Stained tissue is both dense and coloured; dust, pen and debris are grey.
        sat = cv2.cvtColor(half, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
        tissue = (cv2.GaussianBlur(density, (0, 0), 3) > .15) & (cv2.GaussianBlur(sat, (0, 0), 3) > 22)
        self.gain = WHITE / max(float(glass @ LUMA), 1.)
        with np.errstate(all="ignore"):   # Accelerate can raise spurious flags here
            luminance = np.clip((half.astype(np.float32) @ LUMA) * self.gain, 0, 255)
        planes = [np.rint(luminance).astype(np.uint8)]
        small = cv2.resize(tissue.astype(np.uint8), (tissue.shape[1]//4, tissue.shape[0]//4),
                           interpolation=cv2.INTER_AREA) > 0     # 16 µm
        return np.stack(planes), glass.astype(np.float32), small

    def _extras(self):
        """Pen marks (grown by the clearance, on the 16 µm tissue grid) and colourfulness,
        both from the image a viewer is shown: the overview of a whole slide, or the
        micrograph itself."""
        path = self.folder / f'{EXTRAS}.npz'
        level = 'overview' if self.kind == 'wsi' else 'fine'
        stamp = f"{EXTRAS}:{self.spec['levels'][level]['sha256']}:{self.tissue_mask.shape}"
        if path.exists():
            with np.load(path) as saved:
                if str(saved['stamp']) == stamp:
                    return saved['marks'], float(saved['vivid'])
        rgb = self.overview()
        if self.kind == 'wsi':
            um = self.spec['levels']['overview']['um_per_px']
            glass = glass_colour(rgb)
            marks = pen_marks(rgb, glass, um)
            grow = int(round(MARK_CLEARANCE_UM / um))
            marks = cv2.dilate(marks.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*grow+1,)*2))
            h, w = self.tissue_mask.shape
            marks = cv2.resize(marks, (w, h), interpolation=cv2.INTER_AREA) > 0
            vivid = colourfulness(rgb, False)
        else:
            marks = np.zeros(self.tissue_mask.shape, bool)
            vivid = colourfulness(rgb, float(np.mean(self.spec['background'])) < 128)
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, marks=marks, vivid=vivid, stamp=stamp)
        tmp.replace(path)
        return marks, vivid

    def fine(self):
        return fine_pyramid(self.key, self.fine_factor)[0]

    def overview(self):
        if self.kind == 'image':
            # Read directly: going through fine_pyramid would evict the two large slides
            # it keeps for the viewport.
            png, jpg = ASSETS / self.key / 'fine.png', ASSETS / self.key / 'fine.jpg'
            return cv2.cvtColor(cv2.imread(str(png if png.exists() else jpg), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return decode_level((ASSETS / self.key / 'overview.dcm').read_bytes())

    def level_for(self, out_pitch):
        """Coarsest pyramid level no coarser than the output pixel."""
        k = int(np.clip(np.floor(np.log2(max(out_pitch, self.base_um)/self.base_um)), 0, LEVELS-1))
        return k, self.base_um * 2**k


@lru_cache(maxsize=2)
def fine_pyramid(key, factor=1):
    """The decoded 2 µm level and its area-reduced halvings, for display crops. Two
    slides are kept, since consecutive frames mostly stay on one slide."""
    png, jpg = ASSETS / key / 'fine.png', ASSETS / key / 'fine.jpg'
    if png.exists() or jpg.exists():
        rgb = cv2.cvtColor(cv2.imread(str(png if png.exists() else jpg), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        rgb = decode_level((ASSETS / key / 'fine.dcm').read_bytes())
        if factor == 2:
            rgb = cv2.resize(rgb, (rgb.shape[1]//2, rgb.shape[0]//2), interpolation=cv2.INTER_AREA)
    out = [rgb]
    while min(out[-1].shape[:2]) > 128:
        r = out[-1]
        out.append(cv2.resize(r, (r.shape[1]//2, r.shape[0]//2), interpolation=cv2.INTER_AREA))
    return out


def _prepare_one(spec):
    Slide(spec)
    fine_pyramid.cache_clear()


def prepare(specs, workers=None):
    """Build missing plane caches in parallel: a whole slide takes about 20 s and
    1.5 GB of memory, so a fresh bank of hundreds would otherwise take hours."""
    import multiprocessing
    import os

    def ready(spec):
        folder = ASSETS / spec['key']
        prep = prep_name(spec)
        meta = folder / f'{prep}.npz'
        level = 'overview' if PLANES == 'overview' and spec.get('kind', 'wsi') == 'wsi' else 'fine'
        return (meta.exists() and stamp_of(meta) == f"{prep}:{spec['levels'][level]['sha256']}"
                and (folder / f'{prep}-L{LEVELS-1}.npy').exists() and (folder / f'{EXTRAS}.npz').exists())
    todo = [s for s in specs if not ready(s)]
    if not todo:
        return
    heavy = sum(s.get('kind', 'wsi') == 'wsi' for s in todo)
    workers = workers or max(1, min(os.cpu_count() or 1, 6 if heavy else 10))
    print(f'Preparing planes for {len(todo)} images on {workers} processes', flush=True)
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=8) as pool:
        for i, _ in enumerate(pool.imap_unordered(_prepare_one, todo, chunksize=1)):
            if (i+1) % 200 == 0 or i+1 == len(todo):
                print(f'Prepared {i+1}/{len(todo)}', flush=True)


@lru_cache(maxsize=None)
def load_slides():
    specs = SOURCES['slides'] + MICROGRAPHS
    prepare(specs)
    return [Slide(s) for s in specs]


@lru_cache(maxsize=24)
def unit_grid(w, h):
    x = ((np.arange(w, dtype=np.float32) + .5) / w - .5)[None, None, :]
    y = ((np.arange(h, dtype=np.float32) + .5) / h - .5)[None, :, None] / ASPECT
    return x, y


def maps(params, pitch, w, h, corners=False, origin=0.):
    """Output pixel centres to pixel coordinates of a plane with the given pitch (µm).
    Rows are x_um, y_um, width_um, angle_deg, mirror, measured from the top left edge
    of the slide."""
    p = np.asarray(params, dtype=np.float32)
    x, y, width, angle, mirror = (col[:, None, None] for col in p[:, :5].T)
    if corners:
        gx = np.array([[[-.5, .5, .5, -.5]]], dtype=np.float32)
        gy = np.array([[[-.5, -.5, .5, .5]]], dtype=np.float32) / ASPECT
    else:
        gx, gy = unit_grid(w, h)
    a = np.deg2rad(angle)
    c, s = width * np.cos(a), width * np.sin(a)
    u = gx * (1 - 2 * mirror)
    return (x + c*u - s*gy) / pitch - .5, (y + s*u + c*gy) / pitch - .5


def inside(params, size_um):
    x, y = maps(params, 1., 0, 0, corners=True)
    return ((x >= 0) & (x <= size_um[0]) & (y >= 0) & (y <= size_um[1])).all(axis=(1, 2))


def values(p):
    return [p.x_um, p.y_um, p.width_um, p.angle_deg, float(p.mirror)]


REMAP_LIMIT = 32767


def sample(plane, pitch, params, w, h, interp=cv2.INTER_LINEAR, border=255):
    x, y = maps(params, pitch, w, h)
    if max(plane.shape[:2]) >= REMAP_LIMIT:
        # cv2.remap takes images under 32767 px a side; some slides' 2 µm levels are wider,
        # so resample from the bounding box of the requested pixels (with an interpolation margin).
        y0, x0 = (max(0, int(np.floor(v.min())) - 4) for v in (y, x))
        y1, x1 = (min(n, int(np.ceil(v.max())) + 5) for v, n in ((y, plane.shape[0]), (x, plane.shape[1])))
        if x1 <= x0 or y1 <= y0:   # wholly off the image: let remap fill the border as usual
            x0 = y0 = 0
            x1 = y1 = 1
        plane, x, y = plane[y0:y1, x0:x1], x - x0, y - y0
    out = cv2.remap(plane, x.reshape(-1, w), y.reshape(-1, w), interp,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return out.reshape(-1, h, w, plane.shape[2]) if plane.ndim == 3 else out.reshape(-1, h, w)


def field(slide, p, w, h):
    """The silhouette field: the channel sampled at the output scale and smoothed by
    a fixed fraction of the crop width, so the shape does not depend on magnification."""
    k, pitch = slide.level_for(p.width_um / w)
    img = sample(slide.pyramid[p.channel][k], pitch, [values(p)], w, h)[0].astype(np.float32)
    sigma = p.smooth * w
    return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > .3 else img


def fields(slide, poses, w, h):
    return np.stack([field(slide, p, w, h) for p in poses])


def silhouette(slide, p, level, w, h, supersample=2):
    f = field(slide, p, w*supersample, h*supersample)
    white = ((f >= level) != p.invert).astype(np.float32) * 255
    return np.rint(cv2.resize(white, (w, h), interpolation=cv2.INTER_AREA)).astype(np.uint8)


def colour_crop(slide, p, w, h):
    """True-colour crop from the 2 µm level, or the area-reduced plane pyramid when
    the output pixel is coarser than 4 µm."""
    levels = fine_pyramid(slide.key, slide.fine_factor)
    k = 0
    while k + 1 < len(levels) and p.width_um / w >= 2*slide.fine_um*2**k:
        k += 1
    rgb, pitch = levels[k], slide.fine_um*2**k
    g = tuple(float(v) for v in slide.glass)
    return sample(rgb, pitch, [values(p)], w, h, cv2.INTER_CUBIC, border=g)[0]


def footprint(slide, p, pitch):
    x, y = maps([values(p)], pitch, 0, 0, corners=True)
    return np.stack([x.ravel()+.5, y.ravel()+.5], axis=1).tolist()
