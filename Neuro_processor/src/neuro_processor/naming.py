"""Keep the acquired movie's identity when naming quantitative derivatives."""

import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re

from .catalog import CHANNEL


def tiff_stem(path):
    return re.sub(r"\.ome$", "", Path(path).stem, flags=re.I)


def component(value):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .") or "recording"


@dataclass(frozen=True)
class SourceName:
    original: str
    channel: str
    steps: tuple
    stage: str

    def append(self, *steps, stage=None):
        return replace(self, steps=(*self.steps, *steps), stage=stage or self.stage)

    def filename(self, suffix):
        parts = [self.original]
        channels = {f"ch{int(match[1])}" for match in CHANNEL.finditer(self.original)}
        if self.channel != "Image" and self.channel.casefold() not in channels:
            parts.append(self.channel)
        parts.extend(self.steps)
        stem = "_".join(component(p) for p in parts)
        # Leave room for the extension and preserve both ends of unusually long recipes.
        data = stem.encode()
        if len(data) > 225:
            stem = (data[:125].decode(errors="ignore") + "_" + sha256(data).hexdigest()[:12]
                    + "_" + data[-75:].decode(errors="ignore"))
        return stem + suffix


def from_manifest(path, *, check_processor=True):
    motion = path.parent / "motion.json"
    if motion.is_file():
        data = json.loads(motion.read_text(encoding="utf-8"))
        if data.get("format") == "neuro-imaging-tools.motion":
            for entry in data["channels"]:
                if entry["movie"] != path.name:
                    continue
                if "output_lineage" in entry:
                    return load_lineage(entry["output_lineage"])
                # Older registered movies were named only by channel. Their frame
                # maps identify the original file even when the raw drive is offline.
                original = data["recording"]
                mapping = path.parent / entry["frame_map"]
                if mapping.is_file():
                    with mapping.open(encoding="utf-8", newline="") as stream:
                        sources = {row["source_tiff"] for row in csv.DictReader(stream)}
                    if len(sources) == 1:
                        original = tiff_stem(sources.pop().replace("\\", "/"))
                stages = data["stage_settings"] if "stage_settings" in data else [data["settings"]]
                return SourceName(original, entry["channel"], ("registered", *(s["method"] for s in stages)), "registered")

    processor = path.parent.parent / "neuro_processor_run.json"
    if check_processor and processor.is_file():
        data = json.loads(processor.read_text(encoding="utf-8"))
        for entry in data.get("channels", []):
            if entry["directory"] != path.parent.name or path.name not in entry["outputs"]:
                continue
            if path.name in entry.get("output_lineage", {}):
                return load_lineage(entry["output_lineage"][path.name])
            # Legacy processor manifests sometimes say raw for a registered input.
            # Match that input against its own motion manifest before trusting the label.
            mapping = path.parent / entry["frame_table"]
            if mapping.is_file():
                with mapping.open(encoding="utf-8", newline="") as stream:
                    inputs = {row["source_tiff"] for row in csv.DictReader(stream)}
                if len(inputs) == 1:
                    source = from_manifest(Path(inputs.pop()), check_processor=False)
                    if source is not None:
                        return source.append(path.stem.rsplit("_", 1)[-1])
            # Preserve the existing product name for an older export with no
            # recoverable upstream manifest. Its history cannot be verified.
            return SourceName(tiff_stem(path), entry["channel"], (), "processed")
    return None


def load_lineage(data):
    return SourceName(data["original"], data["channel"], tuple(data["steps"]), data["stage"])


def source_name(track, fallback="auto"):
    paths = {frame.path for frame in track.frames}
    if len(paths) == 1:
        path = next(iter(paths))
        known = from_manifest(path)
        if known is not None:
            return known
        original = tiff_stem(path)
    else:
        original = track.name
    # A moved derivative may have lost its sidecar. Keep the complete stem,
    # including its processing history, without attempting to invent methods.
    marked = re.search(r"(?:^|[._ -])(registered|motion[-_ ]corrected)(?=$|[._ -])", original, re.I)
    if marked:
        return SourceName(original, track.channel, (), "registered")
    stage = fallback
    if stage == "auto":
        stage = "raw" if Path(track.order_source).suffix.lower() == ".xml" else "unknown"
    return SourceName(original, track.channel, ("registered",) if stage == "registered" else (), stage)
