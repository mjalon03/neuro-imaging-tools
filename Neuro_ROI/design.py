"""Render and display the static Neuro ROI desktop design with a local example image."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1220, 760
# Match the Neuro Visualizer workspace and its neuro-gray theme.
PAPER, RAIL, SELECTED = "#dedede", "#d2d2d2", "#b8b8b8"
INK, MUTED, LINE = "#242424", "#505050", "#a8a8a8"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")


@lru_cache(maxsize=24)
def font(size, bold):
    names = ["Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else ["Arial.ttf", "DejaVuSans.ttf"]
    for filename in [FONT_DIR / names[0], *names]:
        try:
            return ImageFont.truetype(str(filename), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def design(mean_path):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=14, fill=INK, bold=False, anchor="lm"):
        draw.text((x, y), value, font=font(size, bold), fill=fill, anchor=anchor)

    def box(x, y, right, bottom, fill, border=None, radius=0):
        draw.rounded_rectangle((x, y, right, bottom), radius=radius, fill=fill, outline=border)

    def tab(x, y, width, text, selected=False):
        box(x, y, x+width-1, y+29, SELECTED if selected else RAIL)
        label(x+width/2, y+15, text, 14, anchor="mm")

    def field(y, title, value):
        label(923, y, title, 13)
        box(1033, y-13, 1204, y+13, "#ededed", LINE)
        label(1041, y, value, 13)
        draw.polygon([(1188, y-2), (1196, y-2), (1192, y+2)], fill=MUTED)

    # Library and mode bar follow the visualizer's Edit layout.
    box(0, 0, 235, HEIGHT, RAIL)
    box(236, 0, 239, HEIGHT, "#b2b2b2")
    label(16, 25, "Library", 15, bold=True)
    draw.line([(213, 19), (207, 25), (213, 31)], fill=MUTED, width=2)
    label(18, 59, "+  Add recordings…")
    label(10, 105, "Edit channel", 14, MUTED, True)
    for y, name, role, color in [(139, "Ch1", "Neuronal", "#ffffff"), (174, "Ch2", "Astrocyte", "#00ff00")]:
        if name == "Ch1":
            box(10, y-16, 225, y+16, SELECTED)
        draw.ellipse((17, y-5, 27, y+5), fill=color, outline="#888888")
        label(40, y, name)
        label(89, y, role, 12, MUTED)

    label(10, 233, "Recordings", 14, MUTED, True)
    draw.polygon([(19, 263), (27, 263), (23, 268)], fill=INK)
    label(36, 265, "007 and 008 raw means")
    box(18, 284, 225, 315, SELECTED)
    label(30, 300, "Recording 007")
    label(30, 335, "Recording 008")

    tab(250, 6, 61, "View")
    tab(311, 6, 57, "Edit", True)
    tab(1073, 6, 135, "Compare ROI sets")
    label(254, 61, "Recording 007", 15, bold=True)
    box(252, 82, 899, 579, INK)

    if mean_path is not None:
        with Image.open(mean_path) as tif:
            values = np.asarray(tif, dtype=float)
        finite = np.isfinite(values)
        if values.ndim != 2 or not finite.any():
            raise ValueError("Expected a quantitative 2D mean image with finite pixels.")
        black, white = np.percentile(values[finite], [1, 99.8])
        pixels = np.zeros(values.shape, dtype=np.uint8)
        if white > black:
            pixels[finite] = (255*np.clip((values[finite]-black)/(white-black), 0, 1)).round().astype(np.uint8)
        preview = Image.fromarray(pixels)
        preview.thumbnail((646, 496), Image.Resampling.LANCZOS)
        image.paste(preview, (576-preview.width//2, 331-preview.height//2))
    else:
        label(576, 331, "Image preview", 14, "#b7b7b7", anchor="mm")
    label(264, 97, "Edit  ·  Ch1", 12, "#e4e4e4")

    label(253, 606, "Projection")
    tab(329, 591, 63, "Mean", True)
    tab(392, 591, 42, "SD")
    tab(434, 591, 127, "Local correlation")
    tab(561, 591, 62, "Movie")
    label(253, 647, "ROI trace", 14, bold=True)
    box(252, 664, 899, 717, "#ededed", LINE)
    label(576, 691, "No ROI selected", 13, MUTED, anchor="mm")
    label(252, 742, "007_Ch1_raw_mean.tif" if mean_path is not None else "Image preview", 12, MUTED)
    label(1204, 742, "Neuro ROI  ·  Design preview", 12, MUTED, anchor="rm")

    # Compact label-and-field rows mirror the visualizer's Edit inspector.
    label(923, 61, "ROI inspector", 15, bold=True)
    tab(923, 82, 75, "Detect", True)
    tab(998, 82, 100, "Compare")
    tab(1098, 82, 80, "Review")
    label(923, 145, "Detection", 14, bold=True)
    field(179, "Imaging type", "Neuronal calcium")
    field(212, "Channel", "Ch1")
    field(245, "Method", "Suite2p")
    label(923, 304, "ROI sets", 14, bold=True)
    label(923, 332, "No ROI sets yet", 13, MUTED)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parents[2]
    example = project_root / "H Lab Research/Attachments/007 and 008 Raw Mean Images/007_Ch1_raw_mean.tif"
    parser.add_argument("--mean", type=Path, default=example if example.is_file() else None,
                        help="Local 007 Ch1 raw mean TIFF for this design")
    parser.add_argument("--png", type=Path, help="Write the static design as a PNG")
    args = parser.parse_args()
    preview = design(args.mean)
    if args.png:
        preview.save(args.png)
        return

    import tkinter as tk
    from PIL import ImageTk
    root = tk.Tk()
    root.title("Neuro ROI — Design preview")
    scale = min(1, (root.winfo_screenwidth()-80)/WIDTH, (root.winfo_screenheight()-130)/HEIGHT)
    if scale < 1:
        preview = preview.resize((int(WIDTH*scale), int(HEIGHT*scale)), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(preview)
    tk.Label(root, image=photo, borderwidth=0, highlightthickness=0).pack()
    root.resizable(False, False)
    root.mainloop()


if __name__ == "__main__":
    main()
