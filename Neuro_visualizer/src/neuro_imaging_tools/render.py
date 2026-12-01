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


def mask_missing_pixels(image, planes):
    """Show a pixel if at least one displayed channel has a measured value."""
    if any(plane.dtype.kind != "f" for plane in planes):
        return image
    visible = np.isfinite(planes[0])
    for plane in planes[1:]:
        visible |= np.isfinite(plane)
    if not visible.all():
        image.putalpha(Image.fromarray(visible).convert("L"))
    return image


@lru_cache(maxsize=16)
def label_mask(label, size, weight, width, height):
    # Rasterize just the glyphs at higher resolution, then filter their edges.
    font = label_font(size * 4, weight)
    left, top, right, bottom = font.getbbox(label)
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), label, font=font, fill=255)
    return mask.resize((width, height), Image.Resampling.LANCZOS)


def scale_geometry(width, height, bar):
    spacing, length = bar["pixelSizeUm"], bar["lengthUm"]
    if not spacing or not length or min(spacing, length) <= 0:
        raise ValueError("Enter a positive pixel size and scale-bar length.")
    size, thickness = bar["labelSizePx"], bar["thicknessPx"]
    if not (1 <= size <= height and 1 <= thickness <= height):
        raise ValueError("Check the label size and bar thickness in image pixels.")
    exact = length / spacing
    if not 1 <= exact <= width:
        raise ValueError("The bar length must fit within the image and span at least one pixel.")
    pixels = round(exact)
    font = label_font(size, bar["weight"])
    label = f"{length:g} µm"
    x0, y0, x1, y1 = font.getbbox(label)
    block_width = max(pixels, x1 - x0)
    block_height = y1 - y0 + max(2, round(size / 4)) + thickness
    margin = max(1, round(min(width, height) * .035))
    if block_width + margin * 2 > width or block_height + margin * 2 > height:
        raise ValueError("The scale bar or label is too large for this image.")
    corner = bar["position"]
    left = width - margin - block_width if corner.endswith("right") else margin
    top = margin
    if corner.startswith("bottom"):
        bottom_margin = max(margin, math.ceil(size / 2) + thickness)
        bottom_margin = min(bottom_margin, (height - block_height) // 2)
        top = height - bottom_margin - block_height
    label_left = left + (block_width - (x1 - x0)) // 2
    line_left = left + (block_width - pixels) // 2
    return (label_left, top, x1 - x0, y1 - y0), (line_left, top + block_height - thickness, pixels, thickness)


def scale_defaults(image, spacing):
    """Choose a readable 1/2/5 length and high-contrast corner on the initial display."""
    width, height = image.size
    short = min(width, height)
    bar = {"pixelSizeUm": spacing, "lengthUm": 100., "labelSizePx": max(6, round(short * 15 / 512)),
           "thicknessPx": max(1, round(short / 256)), "position": "bottom-right",
           "color": "#ffffff", "weight": "Semibold", "visible": False}
    if spacing is None:
        return bar
    target = max(1, min(.18 * width, .5 * height)) * spacing
    if not math.isfinite(target):
        return bar
    decade = 10. ** math.floor(math.log10(target))
    lengths = [n * decade for n in (1, 2, 5, 10) if spacing <= n * decade <= width * spacing]
    bar["lengthUm"] = min(lengths, key=lambda n: abs(math.log(n / target))) if lengths else spacing
    try:
        scale_geometry(width, height, bar)
    except ValueError:
        # Keep tiny images viewable when a legible annotation cannot fit.
        return bar
    best = -1.
    for corner in ("bottom-right", "bottom-left", "top-right", "top-left"):
        text, line = scale_geometry(width, height, {**bar, "position": corner})
        area = (min(text[0], line[0]), text[1], max(text[0] + text[2], line[0] + line[2]), line[1] + line[3])
        dark, light = np.percentile(np.asarray(image.crop(area).convert("L")), (10, 90))
        for color, contrast in (("#ffffff", 255 - light), ("#000000", dark)):
            if contrast > best:
                best = contrast
                bar.update(position=corner, color=color)
    bar["visible"] = True
    return bar


def draw_scale(image, bar, source_size=None):
    if not bar["visible"]:
        return
    width, height = source_size or image.size
    (left, top, tw, th), (x, y, pixels, thickness) = scale_geometry(width, height, bar)
    sx, sy = image.width / width, image.height / height
    mask = label_mask(f"{bar['lengthUm']:g} µm", max(1, round(bar["labelSizePx"] * sy)), bar["weight"],
                      max(1, round(tw * sx)), max(1, round(th * sy)))
    color = bar["color"]
    position = (round(left * sx), round(top * sy))
    if image.mode == "RGBA":
        label = Image.new("RGBA", mask.size, color)
        label.putalpha(mask)
        image.alpha_composite(label, position)
    else:
        image.paste(color, position, mask)
    x0, y0 = round(x * sx), round(y * sy)
    image.paste(color, (x0, y0, max(x0 + 1, round((x + pixels) * sx)),
                        max(y0 + 1, round((y + thickness) * sy))))
