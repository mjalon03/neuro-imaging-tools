"""Discover channel-separated TIFF recordings and address their physical pages."""

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .tiff_source import TiffSource, positive_number

TIFF_SUFFIXES = {".tif", ".tiff", ".btf", ".tf8"}
CHANNEL = re.compile(r"(?:^|[_ .-])ch(?:annel)?[ _-]*(\d+)(?=$|[_ .-])", re.I)
CHUNK = re.compile(r"(?:^|[_ .-])(?:chunk|part|block)[ _-]*(\d+)$", re.I)
CYCLE = re.compile(r"(.+)_Cycle(\d+)$", re.I)


def natural(value):
    return tuple(int(v) if i % 2 else v.casefold()
                 for i, v in enumerate(re.split(r"(\d+)", str(value))))


@dataclass
class Recording:
    folder: Path
    name: str
    channels: dict  # channel label -> list of (numeric chunk id, path)
    xml: Path | None = None
    cycle: int | None = None


def identify(path):
    stem = re.sub(r"\.ome$", "", path.stem, flags=re.I)
    folder = path.parent
    channel = "Image"
    chunk = 0
    match = CHANNEL.search(stem)
    if match:
        channel = f"Ch{int(match[1])}"
        prefix, tail = stem[:match.start()], stem[match.end():].strip(" _.-")
        if tail.isdigit():
            chunk, tail = int(tail), ""
        stem = "_".join(part for part in (prefix, tail) if part)
    elif (match := CHANNEL.fullmatch(folder.name)):
        channel = f"Ch{int(match[1])}"
        folder = folder.parent
        # In channel folders a numeric basename, or basename suffix, is a chunk id.
        sequence = re.fullmatch(r"(?:(.+?)[_ .-])?(\d+)", stem)
        if sequence and not CHUNK.search(stem):
            chunk, stem = int(sequence[2]), sequence[1] or ""
    part = CHUNK.search(stem)
    if part:
        chunk, stem = int(part[1]), stem[:part.start()]
    return folder, stem or folder.name, channel, chunk


def discover(folder):
    recordings = {}
    def raise_error(error):
        raise error
    for directory, subdirs, files in os.walk(folder, onerror=raise_error):
        subdirs[:] = sorted(d for d in subdirs if not d.startswith(".") and d.casefold() != "references")
        for filename in files:
            path = Path(directory) / filename
            if filename.startswith(".") or path.suffix.lower() not in TIFF_SUFFIXES:
                continue
            parent, name, channel, chunk = identify(path)
            key = parent, name
            if key not in recordings:
                cycle = CYCLE.fullmatch(name)
                xml = parent / (cycle[1] + ".xml") if cycle else None
                recordings[key] = Recording(parent, name, {},
                    xml if xml and xml.is_file() else None, int(cycle[2]) if cycle else None)
            recordings[key].channels.setdefault(channel, []).append((chunk, path))
    for rec in recordings.values():
        for chunks in rec.channels.values():
            chunks.sort()
    return sorted(recordings.values(), key=lambda r: (natural(r.folder), natural(r.name)))


class RecordingSource:
    """One recording and a chosen set of channels, with bounded open TIFF handles."""

    def __init__(self, recording, channels):
        self.recording = recording
        self.channels = channels
        self.handles = OrderedDict()
        self.timeline = None
        self.ends = []
        self.spacing = self.calibration = self.shape = None
        self.types = {}
        chunks = [recording.channels[ch] for ch in channels]
        numbers = [n for n, _ in chunks[0]]
        for series in chunks:
            identifiers = [n for n, _ in series]
            if len(set(identifiers)) != len(identifiers):
                raise ValueError("Ambiguous chunk numbers. Give each chunk a unique number.")
            if identifiers != numbers and not recording.xml:
                raise ValueError("The selected channels have different chunk numbers.")
            if any(b != a + 1 for a, b in zip(identifiers, identifiers[1:])):
                raise ValueError("Missing chunk in the selected sequence.")

    def source(self, path):
        if path not in self.handles:
            if len(self.handles) == 8:
                self.handles.popitem(last=False)[1].close()
            self.handles[path] = TiffSource(path)
        self.handles.move_to_end(path)
        return self.handles[path]

    def load_metadata(self):
        rec = self.recording
        if not rec.xml:
            return
        available = {ch: {p.name: p for _, p in rec.channels[ch]} for ch in self.channels}
        timeline = []
        active = False
        for event, node in ET.iterparse(rec.xml, events=("start", "end")):
            if node.tag == "Sequence":
                active = event == "start" and int(node.get("cycle", "0")) == rec.cycle
            elif event == "end" and node.tag == "Frame":
                if active:
                    refs = {}
                    for file in node.findall("File"):
                        ch = "Ch" + file.get("channel", "")
                        if ch not in available:
                            continue
                        path = available[ch].get(file.get("filename"))
                        page = int(file.get("page", "1"))
                        if ch in refs or path is None or page < 1:
                            raise ValueError(f"Invalid or missing {ch} TIFF reference in {rec.xml.name}.")
                        refs[ch] = (path, page)
                    if any(ch not in refs for ch in self.channels):
                        raise ValueError(f"Missing channel in acquisition frame {node.get('index')}.")
                    timeline.append(refs)
                node.clear()
            elif event == "end" and node.tag == "PVStateValue" and node.get("key") == "micronsPerPixel":
                x = node.find("IndexedValue[@index='XAxis']")
                spacing = positive_number(x.get("value")) if x is not None else None
                if spacing:
                    if self.spacing and not math.isclose(self.spacing, spacing, rel_tol=1e-5):
                        raise ValueError("Horizontal pixel spacing changes within the recording.")
                    self.spacing, self.calibration = spacing, "PrairieView XML"
        if not timeline:
            raise ValueError(f"No frames for cycle {rec.cycle} in {rec.xml.name}.")
        self.timeline = timeline

    def index(self, cancelled):
        if self.timeline is not None:
            return len(self.timeline)
        total = 0
        for chunks in zip(*(self.recording.channels[ch] for ch in self.channels)):
            if cancelled.is_set():
                return 0
            counts = [self.source(path).page_count for _, path in chunks]
            if len(set(counts)) != 1:
                raise ValueError("Channel chunks have unequal page counts. Open channels separately.")
            total += counts[0]
            self.ends.append(total)
        return total

    def read(self, page):
        if self.timeline is not None:
            refs = self.timeline[page - 1]
        else:
            index = bisect_right(self.ends, page - 1)
            offset = self.ends[index - 1] if index else 0
            refs = {ch: (self.recording.channels[ch][index][1], page - offset) for ch in self.channels}
        planes = {}
        for ch, (path, local) in refs.items():
            source = self.source(path)
            if self.shape is None:
                self.shape = source.shape
                if self.spacing is None:
                    self.spacing, self.calibration = source.spacing, source.calibration
            if source.shape != self.shape or self.types.setdefault(ch, source.dtype) != source.dtype:
                raise ValueError(f"Incompatible dimensions or pixel type in {path.name}.")
            if source.spacing is not None and self.spacing is not None and not math.isclose(
                    source.spacing, self.spacing, rel_tol=1e-5):
                raise ValueError(f"Incompatible horizontal calibration in {path.name}.")
            planes[ch] = source.read(local - 1)
        return planes, refs

    def close(self):
        for source in self.handles.values():
            source.close()
