"""TIFF inspection and calibration for microscopy displays."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import tifffile


MICROMETERS_PER_UNIT = {
    "um": 1,
    "µm": 1,
    "micron": 1,
    "microns": 1,
    "micrometer": 1,
    "micrometers": 1,
    "nm": 0.001,
    "mm": 1000,
}


def positive_number(value):
    """Parse a finite, positive measurement, with None for missing metadata."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def unit_factor(unit):
    # ImageJ may save the micro symbol as a literal Unicode escape.
    normalized = unit.strip().lower().replace("\\u00b5", "µ").replace("μ", "µ")
    return MICROMETERS_PER_UNIT.get(normalized)


def read_calibration(tiff, page):
    """Return x spacing in micrometers and its source when unambiguous."""
    description = page.description or ""
    if description.lstrip().startswith("<"):
        try:
            root = ET.fromstring(description)
            pixels = root.findall("./{*}Image/{*}Pixels")
            if root.tag.rsplit("}", 1)[-1] == "OME" and len(pixels) == 1:
                pixel = pixels[0]
                spacing = positive_number(pixel.get("PhysicalSizeX"))
                factor = unit_factor(pixel.get("PhysicalSizeXUnit", "µm"))
                if spacing is not None and factor is not None:
                    return spacing * factor, "Embedded OME metadata"
        except ET.ParseError:
            pass

    metadata = tiff.imagej_metadata or {}
    unit = unit_factor(str(metadata.get("unit", "")))
    tag = page.tags.get("XResolution")
    if unit is not None and tag is not None:
        numerator, denominator = tag.value
        if numerator > 0 and denominator > 0:
            return unit * denominator / numerator, "ImageJ calibration"
    return None, None


def prairie_frames(xml):
    """Yield each frame with its scan, sequence and frame settings resolved."""
    parents = []
    scan = {}
    sequence = {}
    cycle = None
    for event, node in ET.iterparse(xml, events=("start", "end")):
        if event == "start":
            if not parents and node.tag != "PVScan":
                return
            parents.append(node)
            if node.tag == "Sequence":
                cycle = int(node.get("cycle", "0"))
                sequence = scan.copy()
            continue

        parents.pop()
        parent = parents[-1] if parents else None
        if node.tag == "PVStateShard" and parent is not None:
            if parent.tag in ("PVScan", "Sequence"):
                settings = scan if parent.tag == "PVScan" else sequence
                settings.update(prairie_geometry(node))
        elif node.tag == "Frame" and parent is not None and parent.tag == "Sequence":
            shard = node.find("PVStateShard")
            geometry = sequence if shard is None else sequence | prairie_geometry(shard)
            yield cycle, node, geometry
            parent.remove(node)
        elif node.tag == "Sequence":
            node.clear()


def prairie_geometry(shard):
    geometry = {}
    for state in shard.findall("PVStateValue"):
        key = state.get("key")
        if key in ("pixelsPerLine", "linesPerFrame"):
            geometry[key] = positive_number(state.get("value"))
        elif key == "micronsPerPixel":
            x = state.find("IndexedValue[@index='XAxis']")
            if x is not None:
                geometry["spacing"] = positive_number(x.get("value"))
    return geometry


def consolidated_spacing(source):
    """Match a consolidated ImageJ movie to its original PrairieView acquisition."""
    xml = source.path.with_suffix(".xml")
    if not xml.is_file():
        return None
    labels = (source.tiff.imagej_metadata or {}).get("Labels")
    if not isinstance(labels, list) or not labels or len(labels) != source.page_count:
        return None
    if len(set(labels)) != len(labels):
        return None
    height, width = source.shape
    channel = spacing = None
    count = 0
    try:
        for _, frame, geometry in prairie_frames(xml):
            if (count >= len(labels) or geometry.get("pixelsPerLine") != width
                    or geometry.get("linesPerFrame") != height):
                return None
            value = geometry.get("spacing")
            if value is None or (spacing is not None and not math.isclose(value, spacing, rel_tol=1e-5)):
                return None
            spacing = value if spacing is None else spacing
            matches = [f for f in frame.findall("File")
                       if f.get("filename") == labels[count] and f.get("page", "1") == "1"]
            if len(matches) != 1 or not matches[0].get("channel"):
                return None
            if channel is None:
                channel = matches[0].get("channel")
            if matches[0].get("channel") != channel:
                return None
            count += 1
    except (ET.ParseError, OSError, ValueError):
        return None
    return spacing if count == len(labels) else None


class TiffSource:
    """An open TIFF for reading one physical image page at a time."""

    def __init__(self, source):
        self.path = Path(source)
        self._page_count = None
        # Read physical TIFF pages. Vendor OME companion files are optional for display.
        self.tiff = tifffile.TiffFile(source, is_ome=False)
        try:
            first = self.tiff.pages[0]
            self.validate_page(first)
            self.shape = first.shape
            self.dtype = str(first.dtype)
            self.spacing, self.calibration = read_calibration(self.tiff, first)
            if self.spacing is None:
                self.spacing = consolidated_spacing(self)
                if self.spacing is not None:
                    self.calibration = f"PrairieView XML (matched stack): {self.path.with_suffix('.xml').name}"
        except Exception:
            self.close()
            raise

    @staticmethod
    def validate_page(page):
        if (len(page.shape) != 2 or page.samplesperpixel != 1
                or page.photometric not in (0, 1)
                or page.dtype is None or page.dtype.kind not in "buif"):
            raise ValueError("Select a two-dimensional grayscale TIFF page.")

    @property
    def page_count(self):
        if self._page_count is None:
            count = len(self.tiff.pages)
            metadata = self.tiff.imagej_metadata or {}
            if int(metadata.get("images", 0)) > count:
                raise ValueError("Export this ImageJ stack as a TIFF with physical pages to browse it.")
            self._page_count = count
        return self._page_count

    def read(self, index):
        if index < 0 or (self._page_count is not None and index >= self._page_count):
            raise IndexError(index)
        page = self.tiff.pages[index]
        self.validate_page(page)
        if page.shape != self.shape or str(page.dtype) != self.dtype:
            raise ValueError("This page has a different size or pixel type than the first page.")
        return page.asarray()

    def close(self):
        self.tiff.close()
