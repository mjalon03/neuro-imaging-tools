"""Register one recording and atomically publish quantitative TIFFs and motion fields."""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import tifffile
from neuro_processor.naming import source_name
from neuro_processor.processing import frame_reader, safe_name, write_tiff

from .backends.runner import run_engine
from .registration import Settings
from .stage_support import common_rectangle


def pairing_gaps(source, target, source_frames, target_frames):
    """Identify missing evidence, raising immediately on any known conflict."""
    pair = f"{source.channel} → {target.channel}"
    if source.shape != target.shape:
        raise ValueError(f"{pair}: image dimensions differ (height × width: "
                         f"{source.shape[0]} × {source.shape[1]} and {target.shape[0]} × {target.shape[1]}).")
    if len(source_frames) != len(target_frames):
        raise ValueError(f"{pair}: frame counts differ ({len(source_frames):,} and {len(target_frames):,}).")
    missing = []
    for axis, a, b in zip(("X", "Y"), source.spacing, target.spacing):
        if a is None or b is None:
            missing.append(f"{axis} pixel size")
        elif not math.isclose(a, b, rel_tol=1e-5):
            raise ValueError(f"{pair}: {axis} pixel calibration differs ({a} and {b} µm/pixel).")
    missing_times = False
    for a, b in zip(source_frames, target_frames):
        if a.index != b.index:
            raise ValueError(f"{pair}: acquisition frame mismatch ({a.index} and {b.index}).")
        if a.time is None or b.time is None:
            missing_times = True
        elif abs(a.time - b.time) > 1e-6:
            raise ValueError(f"{pair}: timestamps differ at acquisition frame {a.index} ({a.time} and {b.time} s).")
    if missing_times:
        missing.append("frame timestamps")
    if not all(Path(track.order_source).is_absolute() for track in (source, target)):
        missing.append("acquisition-defined frame order")
    return f"{pair}: {', '.join(missing)}" if missing else None


def channel_selection(by_channel, targets, reference, start, end):
    """Select the exact run window and check all shared pairs before asking for confirmation."""
    if not targets:
        raise ValueError("Select at least one output channel.")
    channels = list(dict.fromkeys(([reference] if reference is not None else []) + list(targets)))
    absent = [ch for ch in channels if ch not in by_channel]
    if absent:
        raise ValueError(f"Missing required channel(s): {', '.join(absent)}.")
    if len({safe_name(c).casefold() for c in channels}) != len(channels):
        raise ValueError("Channel labels resolve to duplicate filenames")
    spans = {}
    for ch in channels:
        frames = by_channel[ch].frames
        last = len(frames) if end is None else end
        if not 1 <= start <= last <= len(frames):
            raise ValueError(f"{ch}: requested frames {start}–{last}, available range 1–{len(frames):,}.")
        spans[ch] = frames[start-1:last]
    missing = []
    if reference is not None:
        for ch in channels:
            if ch != reference:
                gap = pairing_gaps(by_channel[reference], by_channel[ch], spans[reference], spans[ch])
                if gap:
                    missing.append(gap)
    return spans, missing


def correlation(template, plane, mask):
    a, b = template[mask].astype(np.float64), plane[mask].astype(np.float64)
    if a.size < 2:
        return None
    a -= a.mean()
    b -= b.mean()
    divisor = np.sqrt(np.sum(a*a) * np.sum(b*b))
    return float(np.sum(a*b) / divisor) if divisor else None


def export_movie(track, frames, transform_dir, folder, progress, cancel, corrected, region, methods):
    lineage = source_name(track).append("registered", *methods, stage="registered")
    movie = folder / lineage.filename(".tif")
    mask = np.ones(track.shape, dtype=bool)
    table = folder / lineage.filename("_frames.csv")
    with table.open("w", newline="", encoding="utf-8") as handle:
        rows = csv.writer(handle)
        rows.writerow(("output_frame_1based", "acquisition_frame_1based", "time_seconds", "source_tiff", "page_1based"))
        def planes():
            for i, frame in enumerate(frames):
                cancel()
                plane = corrected[i]
                if region is not None and plane.shape != track.shape:
                    full = np.full(track.shape, np.nan, np.float32)
                    full[region] = plane
                    plane = full
                np.logical_and(mask, np.isfinite(plane), out=mask)
                rows.writerow((i+1, frame.index, frame.time, str(frame.path), frame.page))
                progress(i+1)
                yield plane
        dt = None
        if len(frames) > 1 and all(f.time is not None for f in frames):
            intervals = np.diff([f.time for f in frames])
            median = float(np.median(intervals))
            if median > 0 and np.allclose(intervals, median, rtol=1e-4, atol=1e-9):
                dt = median
        write_tiff(movie, planes(), track, (len(frames), *track.shape), np.float32, dt)
    with tifffile.TiffFile(movie, is_ome=False) as tif:
        if len(tif.pages) != len(frames) or tif.pages[-1].asarray().shape != track.shape:
            raise ValueError(f"Output TIFF verification failed: {movie.name}")
    mask_path = folder / "qc" / lineage.filename("_common_valid.tif")
    write_tiff(mask_path, mask.astype("uint8"), track, track.shape, np.uint8)
    return {"channel": track.channel, "movie": movie.name, "output_lineage": asdict(lineage), "transform_directory": str(transform_dir.relative_to(folder)),
            "frame_map": table.name, "common_valid_mask": f"qc/{mask_path.name}",
            "common_valid_fraction": float(mask.mean()), "pixel_size_um_xy": track.spacing,
            "source_dtype": str(track.dtype), "order_source": track.order_source, "input_warnings": track.warnings}


def backend_qc(track, frames, scratch, result, cancel, *, original=None, template_dir=None):
    """Evaluate upstream output on measured pixels, using the same frame identities as export."""
    aligned = np.load(scratch / "output-0.npy", mmap_mode="r")
    shape = aligned.shape[1:]
    raw = tifffile.memmap(scratch / "input-0.tif", mode="r").reshape(-1, *shape) if original is None else None
    ref_path = (template_dir or result) / "reference.npy"
    template = np.load(ref_path) if ref_path.exists() else aligned[0]
    write_tiff(result / "template.tif", template, track, shape, template.dtype)
    total = np.zeros(2)
    count = 0
    with (result / "motion.csv").open("w", newline="", encoding="utf-8") as handle:
        rows = csv.writer(handle)
        rows.writerow(("acquisition_frame_1based", "time_seconds", "source_tiff", "page_1based",
                       "correlation_before", "correlation_after"))
        for i, frame in enumerate(frames):
            cancel()
            before_plane = raw[i] if original is None else original(frame)
            valid = np.isfinite(template) & np.isfinite(before_plane) & np.isfinite(aligned[i])
            before = correlation(template, before_plane, valid)
            after = correlation(template, aligned[i], valid)
            if before is not None and after is not None:
                total += before, after
                count += 1
            rows.writerow((frame.index, frame.time, str(frame.path), frame.page, before, after))
    return {"mean_correlation_before_after": (total/count).tolist() if count else None,
            "correlation_frame_count": count,
            "qc_reference": "engine template" if ref_path.exists() else "first corrected frame"}


def correct(tracks, targets, output, *, reference=None, settings=Settings(), start=1, end=None,
            index_pairing=False, cache=None, notify=lambda done, total, text: None, cancel=lambda: None,
            settings_from_trial=None, stages=None):
    """reference=None estimates independently. Targets and reference are acquisition channel names."""
    sequence = tuple(stages) if stages is not None else (settings,)
    if not sequence:
        raise ValueError("Add at least one method to the sequence.")
    for stage in sequence:
        stage.validate()
    chained = len(sequence) > 1
    settings = sequence[0]
    tracks = list(tracks)
    if len({(t.folder, t.name) for t in tracks}) != 1:
        raise ValueError("Choose one recording per run")
    by_channel = {t.channel: t for t in tracks}
    targets = list(dict.fromkeys(targets))
    sources = [reference] if reference is not None else targets
    spans, missing = channel_selection(by_channel, targets, reference, start, end)
    if missing and not index_pairing:
        raise ValueError("Confirm index pairing for missing metadata:\n" + "\n".join(missing))
    channels = list(spans)
    for ch in channels:
        by_channel[ch].check_sources()
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    required = sum(math.prod(by_channel[c].shape)*len(spans[c])*4 + 1024*len(spans[c]) for c in targets)
    if required > shutil.disk_usage(output).free:
        raise OSError("Insufficient disk space for the selected float32 output movies")
    name = f"{safe_name(tracks[0].name)}_motion_{uuid4().hex[:8]}"
    total = len(sequence) * sum(len(spans[c]) for c in sources) + sum(len(spans[c]) for c in targets)
    completed = 0
    details, outputs = {}, []
    with TemporaryDirectory(dir=output, prefix=".motion-") as temp:
        folder = Path(temp)/name
        (folder/"qc").mkdir(parents=True)
        for ch in sources:
            members = list(dict.fromkeys([ch] + (targets if reference is not None else [])))
            transform_dir = folder / "qc" / safe_name(ch)
            transform_dir.mkdir()
            with TemporaryDirectory(dir=temp, prefix="engine-") as work:
                shape = by_channel[ch].shape
                region = (slice(0, shape[0]), slice(0, shape[1]))
                stage_records = []
                previous_dir = None
                for i, stage in enumerate(sequence, 1):
                    cancel()
                    stage_label = f"Stage {i}/{len(sequence)} · {stage.pipeline.label}"
                    notify(completed, total, stage_label)
                    scratch = Path(work) / f"stage-{i}"
                    scratch.mkdir()
                    stage_dir = transform_dir / f"{i:02d}-{stage.method}" if chained else transform_dir
                    stage_dir.mkdir(exist_ok=True)
                    input_options = {}
                    try:
                        if previous_dir is not None:
                            ys, xs = common_rectangle(previous_dir, members, shape, len(spans[ch]), cancel)
                            input_options["previous"] = (previous_dir, (ys, xs))
                            y, x = region[0].start, region[1].start
                            region = slice(y + ys.start, y + ys.stop), slice(x + xs.start, x + xs.stop)
                            shape = ys.stop - ys.start, xs.stop - xs.start
                        nbytes = len(spans[ch]) * math.prod(shape) * 4
                        extra = {"pyflowreg": 2, "suite2p": 1, "patchwarp": 3}.get(stage.pipeline.engine, 0)
                        if (2 * len(members) + extra) * nbytes > shutil.disk_usage(output).free:
                            raise OSError("Insufficient disk space for temporary movies and transforms.")
                        info = run_engine(by_channel, spans, members, stage, scratch, stage_dir, cache,
                                          lambda msg: notify(completed, total, f"{stage_label} · {msg}"),
                                          cancel, **input_options)
                        scores = backend_qc(by_channel[ch], spans[ch], scratch, stage_dir, cancel)
                    except InterruptedError:
                        raise
                    except (ValueError, OSError) as exc:
                        if not chained:
                            raise
                        raise type(exc)(f"{stage_label}: {exc}") from exc
                    if previous_dir is not None:
                        shutil.rmtree(previous_dir)
                    previous_dir = scratch
                    record = {"directory": str(stage_dir.relative_to(folder)), "backend": info,
                              "input_region_yx": [[a.start, a.stop] for a in region], **scores}
                    stage_records.append(record)
                    completed += len(spans[ch])
                    if i == len(sequence) and chained:
                        with frame_reader(by_channel[ch], cache) as read:
                            scores = backend_qc(by_channel[ch], spans[ch], scratch, transform_dir, cancel,
                                                original=lambda frame: read(frame)[region], template_dir=stage_dir)
                    for j in range(len(members)):
                        (scratch / f"input-{j}.tif").unlink()
                details[ch] = {"source_channel": ch, "directory": str(transform_dir.relative_to(folder)),
                               "frames_with_identity_fallback": None, **scores}
                if chained:
                    details[ch]["stages"] = stage_records
                else:
                    details[ch]["backend"] = info
                for j, member in enumerate(members):
                    corrected_path = scratch / f"output-{j}.npy"
                    if member in targets:
                        corrected = np.load(corrected_path, mmap_mode="r")
                        if corrected.shape != (len(spans[member]), *shape):
                            raise ValueError(f"Unexpected {member} backend movie dimensions.")
                        def report_export(n):
                            if n == 1 or n % 16 == 0:
                                notify(completed+n, total, f"Writing {member} · {n:,} frames")
                        outputs.append(export_movie(by_channel[member], spans[member], transform_dir,
                                                    folder, report_export, cancel, corrected, region,
                                                    [stage.method for stage in sequence]))
                        del corrected
                        completed += len(spans[member])
                    corrected_path.unlink()
        for ch in channels:
            by_channel[ch].check_sources()
        manifest = dict(format="neuro-imaging-tools.motion", version=2 if chained else 1, created_utc=datetime.now(timezone.utc).isoformat(),
                        recording=tracks[0].name, source_directory=str(tracks[0].folder), channels=outputs,
                        mode="shared" if reference is not None else "independent", reference_channel=reference,
                        settings=asdict(settings), registration_stages=settings.pipeline.describe(settings),
                        selected_range=[start, end], index_pairing_confirmed=bool(missing and index_pairing),
                        transforms=details, offset_convention="backend-native, see qc/<source>/backend.json",
                        template_policy=settings.template if settings.pipeline.uses_template else "upstream",
                        border="NaN", interpolation="backend-specific", software={k: version(k) for k in
                        ("neuro-motion-correction", "neuro-processor", "scikit-image", "scipy", "numpy", "tifffile")})
        if chained:
            manifest.pop("settings")
            manifest["workflow"] = "sequence"
            manifest["stage_settings"] = [asdict(stage) for stage in sequence]
            manifest["registration_stages"] = [entry for stage in sequence for entry in stage.pipeline.describe(stage)]
            manifest["template_policy"] = "per stage"
            manifest["offset_convention"] = "stage-local pixels; input_region_yx gives half-open acquisition-grid bounds"
        if settings_from_trial is not None:
            manifest["settings_from_trial"] = str(settings_from_trial)
        (folder/"motion.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        cancel()
        folder.rename(output/name)
    return output/name
