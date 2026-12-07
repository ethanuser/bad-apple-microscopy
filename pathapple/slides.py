"""Whole-slide images: tiled DICOM decoding, stain separation and the matching planes."""
from concurrent.futures import ThreadPoolExecutor
import io

import cv2
import numpy as np
import pydicom
from PIL import Image
from pydicom.encaps import generate_frames


cv2.setLogLevel(1)   # fatal only: J2K tiles log colour-space notices, and declined ones fall back to Pillow


def _j2k_tile(frame):
    bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:   # a codestream OpenCV declines: Pillow reads it, more slowly
        return np.asarray(Image.open(io.BytesIO(frame)).convert('RGB'))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_level(data):
    """Assemble one TILED_FULL pyramid level into an RGB array."""
    d = pydicom.dcmread(io.BytesIO(data))
    if d.get('DimensionOrganizationType', 'TILED_FULL') != 'TILED_FULL':
        raise ValueError('Only TILED_FULL slides are supported')
    R, C = d.Rows, d.Columns
    W, H = d.TotalPixelMatrixColumns, d.TotalPixelMatrixRows
    nx = -(-W // C)
    out = np.full((-(-H // R) * R, nx * C, 3), 255, np.uint8)
    if d.file_meta.TransferSyntaxUID.is_compressed:
        # JPEG 2000 tiles (several IDC collections) decode through OpenCV, which gives the
        # same pixels as Pillow, runs in parallel threads, and is ~20x faster on 40,000 px levels.
        j2k = '2000' in d.file_meta.TransferSyntaxUID.name
        pool = ThreadPoolExecutor(8) if j2k else None
        frames = generate_frames(d.PixelData, number_of_frames=d.NumberOfFrames)
        tiles = (pool.map(_j2k_tile, frames) if j2k else
                 (np.asarray(Image.open(io.BytesIO(f)).convert('RGB')) for f in frames))
    else:
        pool, tiles = None, iter(d.pixel_array.reshape(-1, R, C, 3))
    for i, tile in enumerate(tiles):
        y, x = divmod(i, nx)
        out[y*R:(y+1)*R, x*C:(x+1)*C] = tile
    if pool:
        pool.shutdown()
    return out[:H, :W]


def optical_density(rgb, background=None):
    bg = np.asarray(background if background is not None else (245, 245, 245), np.float32)
    return -np.log(np.clip(rgb.astype(np.float32) / bg, 1/255, 1))


# Ruifrok and Johnston H&E vectors in optical density, third vector their cross product.
HE = np.array([[.650, .704, .286], [.072, .990, .105]], np.float32)
HE /= np.linalg.norm(HE, axis=1, keepdims=True)
STAINS = np.vstack([HE, np.cross(HE[0], HE[1]) / np.linalg.norm(np.cross(HE[0], HE[1]))])


def glass_colour(rgb):
    """Brightest common colour: the slide's empty glass."""
    small = rgb[::8, ::8].reshape(-1, 3).astype(np.float32)
    bright = small[small.sum(1) >= np.percentile(small.sum(1), 90)]
    return np.median(bright, axis=0)


def pen_marks(rgb, glass, um):
    """Pen ink, marker and other marks that lie off the focal plane: on a slide overview
    (um µm per pixel) they are as dark as tissue but flat, with none of the texture that
    cells give at about 8 µm. This also flags tissue scanned out of focus. Returns marks
    larger than 0.04 mm²."""
    rgb = np.clip(rgb.astype(np.float32) * (245 / np.maximum(np.asarray(glass, np.float32), 1)), 0, 255)
    lum = rgb @ np.float32([.299, .587, .114])
    r = 8 / um
    k = int(8*r) | 1
    texture = cv2.blur(np.abs(lum - cv2.GaussianBlur(lum, (0, 0), r)), (k, k))
    depth = cv2.blur(245 - lum, (k, k))
    flat = ((depth > 25) & (texture < 2.)).astype(np.uint8)
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] * um * um > 40000
    return keep[labels]


def colourfulness(rgb, dark_field):
    """Hasler and Suesstrunk's colourfulness of an image's stained or lit parts. Fluorescence
    is judged on its clearly lit pixels, at a size that keeps single cells apart, so a dim
    background or averaging neighbouring channels does not hide the colour."""
    width = min(1024, rgb.shape[1])
    small = cv2.resize(rgb, (width, max(1, round(width * rgb.shape[0] / rgb.shape[1]))), interpolation=cv2.INTER_AREA)
    lum = small.astype(np.float32).mean(axis=2)
    px = small[(lum > 60) if dark_field else (lum < 215)].astype(np.float32)
    if len(px) < 50:
        return 0.
    rg, yb = px[:, 0] - px[:, 1], .5*(px[:, 0] + px[:, 1]) - px[:, 2]
    return float(np.hypot(rg.std(), yb.std()) + .3*np.hypot(rg.mean(), yb.mean()))


def tissue_mask(rgb, background=None):
    od = optical_density(rgb, glass_colour(rgb) if background is None else background)
    small = cv2.GaussianBlur(od.sum(axis=2), (0, 0), 2)
    return small > .18


def separate(rgb, background=None):
    """Hematoxylin and eosin concentrations (optical density units)."""
    od = optical_density(rgb, background)
    conc = od.reshape(-1, 3) @ np.linalg.inv(STAINS)
    return conc[:, 0].reshape(rgb.shape[:2]), conc[:, 1].reshape(rgb.shape[:2]), od.sum(axis=2)


def macenko(od, beta=.15, alpha=1.):
    """Per-slide stain vectors (Macenko et al. 2009): the two extreme angles of tissue
    optical density in its principal plane. Hematoxylin is the one absorbing more red."""
    px = od.reshape(-1, 3)[::7]
    px = px[(px > beta).all(axis=1)]
    with np.errstate(all='ignore'):
        _, vecs = np.linalg.eigh(np.cov(px.T))
    plane = vecs[:, 1:3]
    proj = px @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100-alpha)
    v = [plane @ np.array([np.cos(a), np.sin(a)]) for a in (lo, hi)]
    v = [x if x[0] >= 0 else -x for x in v]
    h, e = (v[0], v[1]) if v[0][0] > v[1][0] else (v[1], v[0])
    third = np.cross(h, e)
    m = np.vstack([h, e, third/np.linalg.norm(third)]).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)
