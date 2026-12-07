"""Per-frame global tone: one brightness and contrast map (out = a*in + b, the same for every
pixel and channel) and one saturation factor, chosen so the field's light and dark parts
sit where the frame's silhouette puts them, then smoothed over time within a shot.

The map is bounded: contrast at most STRETCH (PATHAPPLE_STRETCH), brightness at most
BRIGHTNESS_MAX grey levels away from a plain stretch about the slide's background, and
saturation from 1 (unchanged) up to SATURATION_MAX for dull images. Saturation is
measured and raised relative to the slide's own background colour, so empty glass keeps
its colour. Nothing is local: no masks, curves or per-region changes."""
import numpy as np

from .inputs import STRETCH

LUMA = np.array([.299, .587, .114], np.float32)
BRIGHTNESS_MAX = 30.
SATURATION_MAX, CHROMA_TARGET = 1.4, 28.
SMOOTH_FRAMES = 6.          # Gaussian sigma, frames, within one shot
NEUTRAL = (1., 0., 1.)      # a, b, saturation


def params(rgb, back_rgb, white, invert):
    """Tone for one frame. rgb: the field as displayed (uint8), back_rgb: its background
    colour after the slide's gain, white: the target silhouette's white (bool, same
    size), invert: the match's polarity."""
    lum = rgb.astype(np.float32) @ LUMA
    back = float(np.asarray(back_rgb, np.float32) @ LUMA)
    bright = white != bool(invert)
    if bright.all() or not bright.any():
        return NEUTRAL
    hi, lo = float(np.median(lum[bright])), float(np.median(lum[~bright]))
    dark_field = back < 128
    t_hi, t_lo = (220., back) if dark_field else (min(back, 242.), 28.)
    a = (t_hi - t_lo)/(hi - lo) if hi - lo > 1 else STRETCH
    a = float(np.clip(a, 1., STRETCH))
    b = (t_lo - a*lo) if dark_field else (t_hi - a*hi)
    plain = back*(1 - a)                          # a stretch about the background
    b = plain + float(np.clip(b - plain, -BRIGHTNESS_MAX, BRIGHTNESS_MAX))
    # Saturation is judged on the field after its contrast change, which already deepens colour.
    toned = np.clip(rgb.astype(np.float32)*a + b, 0, 255)
    back_t = np.asarray(back_rgb, np.float32)*a + b
    return a, b, saturation(toned, back_t, toned @ LUMA, float(back_t @ LUMA), dark_field)


def saturation(rgb, back_rgb, lum, back, dark_field):
    """Factor that lifts a dull field's median chroma toward CHROMA_TARGET."""
    sample = (lum > back + 20) if dark_field else (lum < .88*back)
    if sample.sum() < 100:
        return 1.
    wb = rgb[sample].astype(np.float32) * (245/np.maximum(np.asarray(back_rgb, np.float32), 1)) if not dark_field \
        else rgb[sample].astype(np.float32)
    chroma = np.median(np.linalg.norm(wb - (wb @ LUMA)[:, None], axis=1))
    return float(np.clip(CHROMA_TARGET/max(chroma, 1.), 1., SATURATION_MAX))


def smooth(rows, shots):
    """rows: per-frame (a, b, s); shots: per-frame shot id. Gaussian smoothing of log a,
    b and log s within each shot, so a field's tone does not flicker."""
    from scipy.ndimage import gaussian_filter1d
    v = np.array([(np.log(a), b, np.log(s)) for a, b, s in rows], np.float64)
    out = v.copy()
    shots = np.asarray(shots)
    edges = np.flatnonzero(np.diff(shots)) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(v)]):
        if hi - lo > 1:
            out[lo:hi] = gaussian_filter1d(v[lo:hi], SMOOTH_FRAMES, axis=0, mode='nearest')
    return [(float(np.exp(a)), float(b), float(np.exp(s))) for a, b, s in out]


def apply(rgb, back_rgb, tone):
    if tone is None or tuple(tone) == NEUTRAL:
        return rgb
    a, b, s = tone
    x = rgb.astype(np.float32)*a + b
    if s != 1.:
        back = np.asarray(back_rgb, np.float32)*a + b
        ref = np.clip(back, 1, None) if float(back @ LUMA) >= 128 else np.full(3, 245., np.float32)
        wb = x * (245/ref)
        grey = (wb @ LUMA)[..., None]
        x = (grey + s*(wb - grey)) * (ref/245)
    return np.clip(x, 0, 255).round().astype(np.uint8)
