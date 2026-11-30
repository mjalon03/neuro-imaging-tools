"""Render a measured grayscale plane with a display LUT and a calibrated bar."""

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


DEFAULT_PERCENTILES = (1.0, 99.8)


def auto_bounds(frame, lower=DEFAULT_PERCENTILES[0], upper=DEFAULT_PERCENTILES[1]):
    if not 0 <= lower < upper <= 100:
        raise ValueError("Use percentiles from 0 to 100 with black below white.")
    pixels = frame.ravel()[::max(1, math.ceil(frame.size / 65536))]
    finite = np.sort(pixels[np.isfinite(pixels)])
    if not finite.size:
        return 0., 1.
    black = float(finite[math.floor((lower / 100) * (finite.size - 1))])
    white = float(finite[math.ceil((upper / 100) * (finite.size - 1))])
    return usable_bounds(black, white)


def usable_bounds(black, white):
    """Keep the viewer's display interval nonzero on constant images."""
    if black == white:
        delta = max(1., abs(black) * 1e-6)
        if math.isfinite(black + delta):
            white += delta
        else:
            black -= delta
    return black, white


def fiji_bounds(frame, previous_divisor=0):
    """ImageJ 1.54p Brightness/Contrast Auto for a full grayscale plane."""
    byte = frame.dtype.kind == "u" and frame.itemsize == 1
    short = frame.dtype.kind in "iu" and frame.itemsize == 2
    if byte:
        minimum, maximum = float(frame.min()), float(frame.max())
        origin, width = 0., 1.
        histogram = np.bincount(frame.ravel(), minlength=256)
    else:
        # ImageJ uses float processors for real-valued planes.
        values = frame.ravel() if short else frame.astype(np.float32, copy=False).ravel()
        if not short:
            values = values[np.isfinite(values)]
        if not values.size:
            return (0., 1.), 0
        minimum, maximum = float(values.min()), float(values.max())
        if minimum == maximum:
            return usable_bounds(minimum, maximum), 0
        origin = minimum
        width = (maximum - minimum + int(short)) / 256
        bins = ((values.astype(np.float64) - origin) * (1. / width)).astype(np.intp)
        histogram = np.bincount(np.minimum(bins, 255), minlength=256)

    count = int(histogram.sum())
    divisor = 5000 if previous_divisor < 10 else previous_divisor // 2
    eligible = np.flatnonzero((histogram > count // divisor) & (histogram <= count // 10))
    if not eligible.size:
        bounds = (0., 255.) if byte else usable_bounds(minimum, maximum)
        return bounds, 0
    if eligible.size == 1:
        return usable_bounds(minimum, maximum), divisor
    lower, upper = origin + eligible[[0, -1]] * width
    if short:
        lower, upper = math.floor(lower + .5), math.floor(upper + .5)
    elif not byte:
        lower, upper = np.float32(lower), np.float32(upper)
    return usable_bounds(float(lower), float(upper)), divisor


@lru_cache(maxsize=32)
def label_font(size, weight):
    avenir = Path("/System/Library/Fonts/Avenir Next.ttc")
    if avenir.exists():
        index = {"Regular": 7, "Medium": 5, "Semibold": 2, "Bold": 0}[weight]
        return ImageFont.truetype(str(avenir), size, index=index)
    names = {
        "Regular": ("segoeui.ttf", "DejaVuSans.ttf"),
        "Medium": ("segoeui.ttf", "DejaVuSans.ttf"),
        "Semibold": ("seguisb.ttf", "DejaVuSans-Bold.ttf"),
        "Bold": ("segoeuib.ttf", "DejaVuSans-Bold.ttf"),
    }
    for name in names[weight]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_frame(frame, display):
    low, high, gamma = (display[k] for k in ("black", "white", "gamma"))
    if not math.isfinite(high - low) or high <= low:
        raise ValueError("White point must be greater than black point.")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("Enter a positive gamma.")
    levels = np.array(frame, dtype=np.float64, copy=True)
    levels[~np.isfinite(levels)] = low
    levels -= low
    levels /= high - low
    np.clip(levels, 0, 1, out=levels)
    levels **= 1 / gamma
    color = ImageColor.getrgb(display["color"])
    rgb = np.stack([np.rint(levels * channel).astype(np.uint8) for channel in color], axis=-1)
    return Image.fromarray(rgb)


def draw_scale(image, bar):
    if not bar["visible"]:
        return
    spacing, length = bar["pixelSizeUm"], bar["lengthUm"]
    if not spacing or not length or min(spacing, length) <= 0:
        raise ValueError("Enter a positive pixel size and scale-bar length.")
    width, height = image.size
    size, thickness = bar["labelSizePx"], bar["thicknessPx"]
    if not (1 <= size <= height and 1 <= thickness <= height):
        raise ValueError("Check the label size and bar thickness in image pixels.")
    exact = length / spacing
    if not 1 <= exact <= width:
        raise ValueError("The bar length must fit within the image and span at least one pixel.")
    pixels = round(exact)
    font = label_font(size, bar["weight"])
    label = f"{length:g} µm"
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = draw.textbbox((0, 0), label, font=font)
    block_width = max(pixels, x1 - x0)
    block_height = y1 - y0 + max(2, round(size / 4)) + thickness
    margin = max(4, round(width * .035))
    if block_width + margin * 2 > width or block_height + margin * 2 > height:
        raise ValueError("The scale bar or label is too large for this image.")
    corner = bar["position"]
    left = width - margin - block_width if corner.endswith("right") else margin
    top = height - margin - block_height if corner.startswith("bottom") else margin
    color = bar["color"]
    draw.text((left + (block_width - (x1 - x0)) // 2 - x0, top - y0), label, font=font, fill=color)
    x = left + (block_width - pixels) // 2
    y = top + block_height - thickness
    draw.rectangle((x, y, x + pixels - 1, y + thickness - 1), fill=color)
