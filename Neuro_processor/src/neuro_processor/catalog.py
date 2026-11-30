"""Map physical TIFF pages to single-plane, single-channel recording timelines."""

from collections import OrderedDict, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
import math
import os
import re
import statistics
import xml.etree.ElementTree as ET

import numpy as np
import tifffile

TIFF = {".tif", ".tiff", ".btf", ".tf8"}
CHANNEL = re.compile(r"(?:^|[_. -])ch(?:annel)?[ _-]*(\d+)(?=$|[_. -])", re.I)
PART = re.compile(r"(?:^|[_. -])(?:chunk|part|block)[ _-]*(\d+)$", re.I)


def file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


class PageCache:
    """Reuse indexed read-only TIFF handles across sequential scan and export workers."""
    def __init__(self, capacity=8):
        self.capacity = capacity
        self.handles = OrderedDict()

    def open(self, path):
        signature = file_signature(path)
        cached = self.handles.pop(path, None)
        if cached is not None and cached[0] != signature:
            cached[1].close()
            cached = None
        if cached is None:
            if len(self.handles) >= self.capacity:
                self.handles.popitem(last=False)[1][1].close()
            cached = signature, tifffile.TiffFile(path, is_ome=False)
        self.handles[path] = cached
        return cached[1]

    def close(self):
        for _, handle in self.handles.values():
            handle.close()
        self.handles.clear()


@dataclass(frozen=True, slots=True)
class Frame:
    path: Path
    page: int  # one-based physical directory
    time: float | None
    index: int  # one-based acquisition frame


@dataclass
class Track:
    name: str
    channel: str
    folder: Path
    frames: list[Frame]
    shape: tuple
    dtype: np.dtype
    spacing: tuple  # X, Y in micrometers, independently optional
    order_source: str
    warnings: list[str]
    acquisition_count: int | None = None
    chunk_count: int = field(init=False)
    source_signatures: dict = field(init=False, repr=False)

    def __post_init__(self):
        paths = {f.path for f in self.frames}
        self.chunk_count = len(paths)
        if Path(self.order_source).is_absolute():
            paths.add(Path(self.order_source))
        self.source_signatures = {p: file_signature(p) for p in paths}

    def check_sources(self):
        for path, signature in self.source_signatures.items():
            if file_signature(path) != signature:
                raise ValueError(f"{path.name} has changed since the scan. Scan the folder again.")

    @property
    def fps(self):
        steps = [b.time - a.time for a, b in zip(self.frames, self.frames[1:])
                 if a.time is not None and b.time is not None]
        return 1 / statistics.median(steps) if steps else None


def number(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite metadata value")
    return value


def physical(value, unit):
    units = {"µm": 1, "um": 1, "micron": 1, "microns": 1, "micrometer": 1,
             "nm": 0.001, "mm": 1000, "cm": 10000, "m": 1000000}
    scale = units.get(str(unit).lower().replace("μ", "µ").replace(r"\u00b5", "µ"))
    amount = number(value)
    return amount * scale if amount is not None and scale and amount > 0 else None


def check_page(page):
    if (len(page.shape) != 2 or page.samplesperpixel != 1 or page.photometric not in (0, 1)
            or page.dtype is None or page.dtype.kind not in "uif"):
        raise ValueError("Expected a physical grayscale integer or float TIFF page")


def header(path, *, generic=False, manual=False, progress=None, cache=None):
    context = nullcontext(cache.open(path)) if cache is not None else tifffile.TiffFile(path, is_ome=False)
    with context as tif:
        first = tif.pages[0]
        check_page(first)
        # Index a bounded number of IFDs between progress/cancellation checks.
        if progress is not None:
            page_index = 511
            while True:
                progress(f"Checking pages in {path.name} · {page_index - 511:,} indexed")
                try:
                    tif.pages[page_index]
                except IndexError:
                    break
                page_index += 512
        count = len(tif.pages)
        ij = tif.imagej_metadata or {}
        if int(ij.get("images", 0)) > count:
            raise ValueError(f"{path.name}: export a TIFF with one physical page per frame")
        if generic and (int(ij.get("channels", 1)) > 1 or
                        (not manual and int(ij.get("slices", 1)) > 1)):
            raise ValueError(f"{path.name}: verify the time axis and separate channels/planes first")
        if generic and tif.shaped_metadata:
            shape_info = tif.shaped_metadata
            if len(shape_info) > 1:
                raise ValueError(f"{path.name}: select one TIFF series before import")
            info = shape_info[0] or {}
            for axis, extent in zip(info.get("axes", ""), info.get("shape", ())):
                if extent > 1 and axis in "ZCS":
                    raise ValueError(f"{path.name}: separate non-time axis {axis} before import")
        spacing = [None, None]
        for i, tag in enumerate(("XResolution", "YResolution")):
            if tag in first.tags:
                n, d = first.tags[tag].value
                unit = ij.get("unit")
                if not unit and "ResolutionUnit" in first.tags:
                    unit = {3: "cm"}.get(first.tags["ResolutionUnit"].value)
                spacing[i] = physical(d / n, unit) if n else None
        plane_times = None
        interval = None
        if ij.get("finterval") and str(ij.get("tunit", "sec")).lower() in {"s", "sec", "second", "seconds"}:
            interval = number(ij["finterval"])
        desc = first.description or ""
        if generic and desc.lstrip().startswith("<"):
            root = ET.fromstring(desc)
            if root.tag.split("}")[-1] == "OME":
                pixels = root.findall("./{*}Image/{*}Pixels")
                if len(pixels) != 1:
                    raise ValueError(f"{path.name}: expected one self-contained OME image")
                p = pixels[0]
                if any(int(p.get(k, 1)) != 1 for k in ("SizeC", "SizeZ")) or int(p.get("SizeT", 1)) != count:
                    raise ValueError(f"{path.name}: expected a single-channel, single-plane time series")
                for data in p.findall("{*}TiffData"):
                    uuid = data.find("{*}UUID")
                    if (uuid is not None and uuid.get("FileName", path.name) != path.name) or (
                            int(data.get("FirstT", 0)) != int(data.get("IFD", 0))):
                        raise ValueError(f"{path.name}: external or reordered OME pages require acquisition mapping")
                for i, axis in enumerate("XY"):
                    spacing[i] = physical(p.get("PhysicalSize" + axis), p.get("PhysicalSize" + axis + "Unit", "µm"))
                units = {"s": 1, "ms": 0.001, "µs": 1e-6, "ns": 1e-9, "min": 60}
                def seconds(value, unit):
                    if value is None or unit not in units:
                        return None
                    return number(value) * units[unit]
                interval = seconds(p.get("TimeIncrement"), p.get("TimeIncrementUnit", "s"))
                timed = [node for node in p.findall("{*}Plane") if "DeltaT" in node.attrib]
                if timed:
                    plane_times = [None] * count
                    seen = set()
                    for node in timed:
                        i = int(node.attrib["TheT"])
                        if i in seen or not 0 <= i < count:
                            raise ValueError(f"{path.name}: invalid OME timestamp index {i}")
                        seen.add(i)
                        plane_times[i] = seconds(node.get("DeltaT"), node.get("DeltaTUnit", "s"))
        return count, first.shape, first.dtype, tuple(spacing), interval, plane_times


def match_geometry(values, description):
    if any((a is None) != (b is None) for a, b in values):
        raise ValueError(f"Inconsistent {description}")
    if any(not math.isclose(a, b, rel_tol=1e-5) for a, b in values if a is not None and b is not None):
        raise ValueError(f"Inconsistent {description}")


def geometry(node):
    fields = {}
    for v in node.findall("./PVStateShard/PVStateValue"):
        if v.get("key") in ("linesPerFrame", "pixelsPerLine"):
            fields[v.get("key")] = int(v.get("value"))
        if v.get("key") == "micronsPerPixel":
            for axis in v.findall("IndexedValue"):
                fields[axis.get("index")] = number(axis.get("value"))
    return fields


def interval_warnings(times):
    steps = [(index, b-a) for index, (a, b) in enumerate(zip(times, times[1:]), 2)
             if a is not None and b is not None]
    if not steps:
        return []
    typical = statistics.median(value for _, value in steps)
    irregular = [index for index, value in steps if value > 1.5*typical or value < 0.5*typical]
    if irregular:
        return [f"Irregular frame intervals ({len(irregular)}), first at frame {irregular[0]}"]
    return []


def prairie(xml, progress, cache=None, selected=None):
    """Resolve XML file/page/time references, including verified ImageJ consolidations."""
    root = ET.parse(xml).getroot()
    if root.tag != "PVScan":
        return [], None
    sequences = root.findall("Sequence")
    if not sequences:
        raise ValueError("No acquisition sequences")
    candidates = xml.parent.iterdir() if selected is None else selected
    stack = next((p for p in candidates if p.stem == xml.stem and p.suffix.lower() in TIFF), None)
    labels = None
    if stack and len(sequences) == 1:
        with tifffile.TiffFile(stack, is_ome=False) as tif:
            labels = (tif.imagej_metadata or {}).get("Labels")
    tracks, used = [], set()
    headers = {}
    cycles = set()
    for seq in sequences:
        if "tseries" not in seq.get("type", "").lower():
            raise ValueError(f"Unsupported acquisition type {seq.get('type')!r}; select a single time series")
        cycle = int(seq.attrib['cycle'])
        if cycle in cycles:
            raise ValueError(f"Duplicate acquisition cycle {cycle}")
        cycles.add(cycle)
        base = geometry(root) | geometry(seq)
        per_channel = defaultdict(list)
        seq_frames = seq.findall("Frame")
        if not seq_frames:
            raise ValueError("Empty sequence")
        consolidated = False
        if labels is not None:
            ref = seq_frames[0].find("File")
            stack_selected = selected is not None and not any(
                p.name.startswith(xml.stem + "_Cycle") for p in selected)
            consolidated = ref is not None and (stack_selected or not (xml.parent / ref.attrib["filename"]).is_file())
            if consolidated and (len(labels) != len(seq_frames) or len(set(labels)) != len(labels)):
                raise ValueError("Consolidated stack has missing or duplicate frame labels")
        expected_channels = None
        times = []
        initial = None
        for pos, node in enumerate(seq_frames, 1):
            if pos % 512 == 1:
                progress(f"Indexing {xml.stem} · frame {pos:,}")
            if int(node.get("index", 0)) != pos:
                raise ValueError(f"Missing or reordered acquisition index at frame {pos}")
            g = base | geometry(node)
            geo = tuple(g.get(k) for k in ("XAxis", "YAxis", "linesPerFrame", "pixelsPerLine"))
            if initial is None:
                initial = geo
            match_geometry(list(zip(initial, geo)), f"geometry at frame {pos}")
            time = number(node.get("relativeTime"))
            if time is not None and times and times[-1] is not None and time <= times[-1]:
                raise ValueError(f"Duplicate or reversed timestamp at frame {pos}")
            times.append(time)
            refs = node.findall("File")
            channels = [ref.attrib["channel"] for ref in refs]
            if not channels or len(set(channels)) != len(channels):
                raise ValueError(f"Missing or duplicate channel at frame {pos}")
            if expected_channels is not None and set(channels) != expected_channels:
                raise ValueError(f"Channel mismatch at frame {pos}")
            expected_channels = set(channels)
            for ch, ref in zip(channels, refs):
                if not re.fullmatch(r"[0-9]+", ch):
                    raise ValueError(f"Invalid detector channel at frame {pos}")
                filename = ref.attrib["filename"]
                if Path(filename).name != filename:
                    raise ValueError(f"Unsupported XML TIFF path {filename!r}")
                path = xml.parent / filename
                page = int(ref.get("page", 1))
                if consolidated:
                    if len(channels) != 1 or labels[pos-1] != filename or page != 1:
                        raise ValueError(f"ImageJ label mismatch at frame {pos}")
                    path, page = stack, pos
                if selected is not None and path not in selected:
                    continue
                if path not in headers:
                    headers[path] = header(path, progress=progress, cache=cache)
                count, shape, dtype, *_ = headers[path]
                if not 1 <= page <= count or any(v is not None and v != actual for v, actual in zip(geo[2:], shape)):
                    raise ValueError(f"Invalid page or dimensions at {filename}, frame {pos}")
                per_channel[ch].append(Frame(path, page, time, pos))
        warnings = []
        if any(t is None for t in times):
            warnings.append("Missing acquisition timestamps")
        warnings.extend(interval_warnings(times))
        for ch, frames in per_channel.items():
            if any(b.index != a.index + 1 for a, b in zip(frames, frames[1:])):
                raise ValueError(f"Ch{ch}: selection skips acquisition frames. Select contiguous chunks.")
            seen = defaultdict(set)
            shape, dtype = headers[frames[0].path][1:3]
            for f in frames:
                if f.page in seen[f.path] or headers[f.path][1:3] != (shape, dtype):
                    raise ValueError(f"Duplicate page or incompatible chunk at frame {f.index} ({f.path.name})")
                seen[f.path].add(f.page)
            for path, pages in seen.items():
                if len(pages) != headers[path][0] or path in used:
                    raise ValueError(f"Unmapped or shared pages in {path.name}")
                used.add(path)
            tracks.append(Track(f"{xml.stem}_Cycle{cycle:05}", f"Ch{ch}", xml.parent,
                                frames, shape, dtype, initial[:2], str(xml), warnings.copy(), len(seq_frames)))
    return tracks, used


def generic_track(name, channel, paths, manual=False, progress=None, cache=None):
    frames = []
    first = None
    interval = None
    has_timestamps = False
    for path in paths:
        count, shape, dtype, spacing, dt, times = header(path, generic=True, manual=manual, progress=progress, cache=cache)
        if first is None:
            first = shape, dtype, spacing
            interval = dt
        if (shape, dtype) != first[:2]:
            raise ValueError(f"Different dimensions or data type in {path.name}")
        match_geometry(list(zip(first[2], spacing)), f"pixel spacing in {path.name}")
        if interval != dt:
            interval = None
        offset = len(frames)
        has_timestamps |= times is not None
        frames.extend(Frame(path, p, times[p-1] if times else None, offset+p) for p in range(1, count+1))
    if has_timestamps:
        known = [f for f in frames if f.time is not None]
        for a, b in zip(known, known[1:]):
            if b.time <= a.time:
                raise ValueError(f"Overlapping or reversed OME timestamps at frame {b.index}")
        warnings = [] if len(known) == len(frames) else ["Some acquisition timestamps unknown"]
        warnings.extend(interval_warnings([f.time for f in frames]))
    elif interval and interval > 0:
        frames = [Frame(f.path, f.page, (f.index-1)*interval, f.index) for f in frames]
        warnings = ["Time inferred from TIFF interval"]
    else:
        warnings = ["Acquisition timestamps unknown"]
    source = "Manual file order" if manual else "Numeric filename order"
    folder = paths[0].parent
    folder_channel = CHANNEL.fullmatch(folder.name)
    if folder_channel and channel == f"Ch{int(folder_channel[1])}":
        folder = folder.parent
    return Track(name, channel, folder, frames, *first, source, warnings)


def grouping(path):
    stem = re.sub(r"\.ome$", "", path.stem, flags=re.I)
    folder, ch, chunk = path.parent, "Image", None
    match = CHANNEL.search(stem)
    if match:
        ch = f"Ch{int(match[1])}"
        folder_channel = CHANNEL.fullmatch(folder.name)
        if folder_channel and int(folder_channel[1]) == int(match[1]):
            folder = folder.parent
        before, after = stem[:match.start()], stem[match.end():].strip("_ .-")
        if after.isdigit():
            chunk, after = int(after), ""
        stem = "_".join(filter(None, (before, after)))
    elif (match := CHANNEL.fullmatch(folder.name)):
        folder, ch = folder.parent, f"Ch{int(match[1])}"
        seq = re.fullmatch(r"(?:(.+?)[_ .-])?(\d+)", stem)
        if seq and not PART.search(stem):
            stem, chunk = seq[1] or "", int(seq[2])
    if match := PART.search(stem):
        stem, chunk = stem[:match.start()], int(match[1])
    return (folder, stem or folder.name, ch), chunk


def discover_inputs(paths, progress=lambda message: None, cache=None, previous=()):
    """Catalog one import batch. A directory scan takes precedence over individual TIFFs in it."""
    errors = []
    roots = set()
    selected = set()
    for path in map(Path, paths):
        path = path.resolve()
        if path.is_dir():
            roots.add(path)
        elif path.suffix.lower() in TIFF and path.is_file():
            selected.add(path)
        else:
            errors.append(f"{path}: select an existing folder or TIFF file")

    # Extend previously imported channels when adding more individual chunks.
    keys = {grouping(path)[0] for path in selected}
    if keys:
        for track in previous:
            sources = {p for p in track.source_signatures if p.suffix.lower() in TIFF}
            if any(grouping(p)[0] in keys for p in sources):
                selected.update(sources)

    by_folder = defaultdict(set)
    for path in selected:
        by_folder[path.parent].add(path)

    def directories():
        visited = set()
        for folder in sorted(roots):
            if folder in visited:
                continue
            progress(f"Scanning {folder}")
            for dirname, dirs, files in os.walk(folder, onerror=lambda exc: errors.append(str(exc))):
                root = Path(dirname)
                if "neuro_processor_run.json" in files:
                    dirs.clear()
                    continue
                visited.add(root)
                dirs[:] = [d for d in sorted(dirs) if not d.startswith(".") and d.lower() != "references"]
                paths = [root / f for f in sorted(files) if not f.startswith(".")]
                tiffs = {p for p in paths if p.suffix.lower() in TIFF}
                tiffs.update(by_folder.pop(root, ()))
                yield root, tiffs, paths, False
        for root, files in sorted(by_folder.items()):
            try:
                xmls = [p for p in root.iterdir() if p.suffix.lower() == ".xml"]
            except OSError as exc:
                errors.append(str(exc))
                continue
            yield root, files, xmls, True

    return catalog(directories(), errors, progress, cache), roots


def discover(folder, progress=lambda message: None, cache=None):
    result, _ = discover_inputs([folder], progress, cache)
    return result


def discover_files(paths, progress=lambda message: None, cache=None):
    result, _ = discover_inputs(paths, progress, cache)
    return result


def catalog(directories, errors, progress, cache):
    tracks, groups = [], defaultdict(list)
    for root, tiffs, paths, selected_only in directories:
        if not tiffs:
            continue
        progress(f"Inspecting {root.name}")
        xmls = [p for p in paths if p.suffix.lower() == ".xml" and
                any(t.name.startswith(p.stem + "_Cycle") or t.stem == p.stem for t in tiffs)]
        for xml in xmls:
            try:
                found, used = prairie(xml, progress, cache, tiffs if selected_only else None)
                tracks.extend(found)
                if used is None:
                    continue
                tiffs -= used
                if found or selected_only:
                    extra = [p for p in tiffs if p.name.startswith(xml.stem + "_Cycle")]
                    if extra:
                        errors.append(f"{xml.name}: {len(extra)} TIFF(s) unreferenced by XML, excluded")
                        tiffs.difference_update(extra)
            except (ValueError, OSError, KeyError, ET.ParseError) as exc:
                errors.append(f"{xml.name}: {exc}")
                tiffs = {p for p in tiffs if p.stem != xml.stem and not p.name.startswith(xml.stem + "_Cycle")}
        for path in tiffs:
            key, chunk = grouping(path)
            groups[key].append((chunk, path))
    for (root, name, ch), items in sorted(groups.items()):
        try:
            ids = sorted(n for n, _ in items if n is not None)
            if len(items) > 1 and (len(ids) != len(items) or any(b != a+1 for a, b in zip(ids, ids[1:]))):
                raise ValueError("Missing or duplicate chunk number. Review the files in Manual order.")
            track = generic_track(name, ch, [p for _, p in sorted(items)], progress=progress, cache=cache)
            track.folder = root
            tracks.append(track)
        except (ValueError, OSError, KeyError, ET.ParseError) as exc:
            errors.append(f"{name} {ch}: {exc}")
    siblings = defaultdict(list)
    for track in tracks:
        siblings[track.folder, track.name].append(track)
    for peers in siblings.values():
        if len({(t.frames[0].index, t.frames[-1].index) for t in peers}) > 1:
            for track in peers:
                track.warnings.append("Selected frame ranges differ between channels")
        if len({(len(t.frames), t.shape) for t in peers}) > 1:
            for track in peers:
                track.warnings.append("Channel dimensions or frame counts differ; verify channel pairing")
    return tracks, errors
