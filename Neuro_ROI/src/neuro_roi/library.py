"""Read Neuro_processor and motion output metadata alongside TIFF collections."""

import csv
from dataclasses import replace
import json
from pathlib import Path
from neuro_processor.catalog import discover_inputs, file_signature


def load_recordings(paths, progress, previous):
    sources = []
    for path in map(Path, paths):
        if (path / "neuro_processor_run.json").is_file():
            data = json.loads((path / "neuro_processor_run.json").read_text())
            sources.extend(path / e["directory"] / f for e in data["channels"] for f in e["outputs"])
        elif (path / "motion.json").is_file():
            data = json.loads((path / "motion.json").read_text())
            sources.extend(path / e["movie"] for e in data["channels"])
        else:
            sources.append(path)
    (tracks, errors), roots = discover_inputs(sources, progress, previous=previous)
    for t in tracks:
        paths = {f.path for f in t.frames}
        if len(paths) != 1:
            continue
        path = paths.pop()
        motion = path.parent / "motion.json"
        processor = path.parent.parent / "neuro_processor_run.json"
        if motion.exists():
            data = json.loads(motion.read_text())
            entry = next((e for e in data["channels"] if path.name == e["movie"]), None)
            table = entry and entry["frame_map"]
            manifest = motion
        elif processor.exists():
            data = json.loads(processor.read_text())
            entry = next(
                (
                    e
                    for e in data["channels"]
                    if path.parent.name == e["directory"] and path.name in e["outputs"]
                ),
                None,
            )
            table = (entry and entry["frame_table"]) if len(t.frames) > 1 else None
            manifest = processor
        else:
            continue
        if not entry:
            continue
        t.source_signatures[manifest] = file_signature(manifest)
        t.spacing = tuple(entry.get("pixel_size_um_xy") or t.spacing)
        t.channel = entry["channel"]
        if table:
            table = path.parent / table
            with table.open(newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != len(t.frames) or any(
                int(row["output_frame_1based"]) != i for i, row in enumerate(rows, 1)
            ):
                raise ValueError(f"Frame map does not match the TIFF pages: {table}")
            t.frames = [
                replace(
                    frame,
                    index=int(row["acquisition_frame_1based"]),
                    time=float(row["time_seconds"]) if row["time_seconds"] else None,
                )
                for frame, row in zip(t.frames, rows)
            ]
            t.source_signatures[table] = file_signature(table)
    return (tracks, errors), roots
