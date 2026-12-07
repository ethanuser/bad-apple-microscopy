"""Display of a matched field: the slide's own colour, cropped, rotated, optionally
mirrored and scaled, with one brightness gain for the whole slide. This is the cached base;
the per-frame global tone (brightness, contrast, saturation; see tone.py) is applied on top.
No threshold, tone curve, masking or re-colouring: every pixel gets the same linear map."""
import numpy as np

from .geometry import colour_crop



def brightness(slide):
    """One gain per slide, set when its planes were prepared, that brings its empty
    glass to the same light grey. Matching uses the same gain."""
    return slide.gain


def natural(slide, p, level, w, h):
    rgb = colour_crop(slide, p, w, h).astype(np.float32) * brightness(slide)
    return np.clip(rgb, 0, 255).round().astype(np.uint8)


def background(slide):
    """The slide's empty background (glass, or a dark field) as displayed."""
    return np.asarray(slide.glass, np.float32) * brightness(slide)


STYLES = dict(natural=natural)
