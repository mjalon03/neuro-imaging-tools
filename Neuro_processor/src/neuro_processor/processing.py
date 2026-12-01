"""Stream quantitative images and publish a verified batch as a new directory."""

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import tifffile

from . import __version__
from .catalog import Track, check_page
from .naming import source_name

PRODUCTS = ("mean", "sd", "max", "localcorr", "movie")


def channel_products(track, products):
    return tuple(p for p in products if p != "movie" or track.chunk_count > 1)


@dataclass
class Job:
    track: Track
    start: int
    end: int

    @property
    def count(self):
        return self.end - self.start + 1


def plan(tracks, start, end, products):
    if not tracks or not products or not set(products) <= set(PRODUCTS):
        raise ValueError("Select channels and at least one valid output")
    jobs = []
    for track in tracks:
        if not channel_products(track, products):
            continue
        last = len(track.frames) if end is None else end
        if not 1 <= start <= last <= len(track.frames):
            raise ValueError(f"{track.name} {track.channel}: range must fit 1–{len(track.frames):,}")
        if "localcorr" in products and last == start:
            raise ValueError("Local correlation requires at least two frames")
        jobs.append(Job(track, start, last))
    if not jobs:
        raise ValueError("Continuous movie requires a channel with multiple TIFF chunks")
    return jobs


def image_bytes(job, products):
    products = channel_products(job.track, products)
    area = math.prod(job.track.shape)
    return area * (("movie" in products) * job.count * job.track.dtype.itemsize
                   + ("max" in products) * job.track.dtype.itemsize
                   + len(set(products) & {"mean", "sd", "localcorr"}) * 4)


def bigtiff(nbytes, count):
    return nbytes + 1024 * count >= 2**32 - 2**25


class Summary:
    """Welford pixel moments and centered cross-products for unique neighbor pairs."""
    def __init__(self, shape, products):
        self.products = products
        self.count = 0
        self.mean = np.zeros(shape) if products & {"mean", "sd", "localcorr"} else None
        self.m2 = np.zeros(shape) if products & {"sd", "localcorr"} else None
        self.maximum = None
        self.pairs = []
        if "localcorr" in products:
            height, width = shape
            for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
                if height <= dy or width <= abs(dx):
                    continue
                left = (slice(0, height-dy), slice(max(0, -dx), width-max(0, dx)))
                right = (slice(dy, height), slice(max(0, dx), width-max(0, -dx)))
                self.pairs.append((left, right, np.zeros((height-dy, width-abs(dx)))))

    def add(self, plane):
        self.count += 1
        if "max" in self.products:
            if self.maximum is None:
                self.maximum = plane.copy()
            else:
                np.maximum(self.maximum, plane, out=self.maximum)
        if self.mean is None:
            return
        plane = plane.astype(np.float64, copy=False)
        if plane.dtype.kind == "f" and not np.isfinite(plane).all():
            plane = np.where(np.isfinite(plane), plane, np.nan)
        delta = plane - self.mean
        self.mean += delta / self.count
        if self.m2 is not None:
            residual = plane - self.mean
            self.m2 += delta * residual
            for left, right, cross in self.pairs:
                cross += delta[left] * residual[right]

    def maps(self):
        if "mean" in self.products:
            yield "mean", self.mean.astype("float32")
        if "sd" in self.products:
            yield "sd", np.sqrt(np.maximum(self.m2, 0) / self.count).astype("float32")
        if "max" in self.products:
            yield "max", self.maximum
        if "localcorr" in self.products:
            total = np.zeros_like(self.mean)
            neighbors = np.zeros(total.shape, dtype="uint8")
            norm = np.sqrt(np.maximum(self.m2, 0))
            for left, right, cross in self.pairs:
                denom = norm[left] * norm[right]
                valid = np.isfinite(denom) & (denom > 0)
                corr = np.divide(cross, denom, out=np.zeros_like(cross), where=valid)
                np.clip(corr, -1, 1, out=corr)
                for side in (left, right):
                    total[side] += corr
                    neighbors[side] += valid
            yield "localcorr", np.divide(total, neighbors, out=np.full_like(total, np.nan),
                                         where=neighbors > 0).astype("float32")


@contextmanager
def frame_reader(track, cache):
    handle = path = None
    def read(frame):
        nonlocal handle, path
        if frame.path != path:
            if handle and cache is None:
                handle.close()
            path = frame.path
            handle = cache.open(path) if cache is not None else tifffile.TiffFile(path, is_ome=False)
        page = handle.pages[frame.page-1]
        check_page(page)
        if page.shape != track.shape or page.dtype != track.dtype:
            raise ValueError(f"Dimensions or dtype changed at {path.name}, page {frame.page}")
        return page.asarray()
    try:
        yield read
    finally:
        if handle and cache is None:
            handle.close()


def write_tiff(path, data, track, shape, dtype, time_step=None):
    axes = "TYX" if len(shape) == 3 else "YX"
    metadata = {"axes": axes}
    if time_step is not None:
        metadata.update(TimeIncrement=time_step, TimeIncrementUnit="s")
    for axis, value in zip("XY", track.spacing):
        if value is not None:
            metadata["PhysicalSize" + axis] = value
            metadata["PhysicalSize" + axis + "Unit"] = "µm"
    # OME's pixel types exclude 64-bit integers and half precision.
    ome = np.dtype(dtype).name in {"int8", "int16", "int32", "uint8", "uint16", "uint32", "float32", "float64"}
    tifffile.imwrite(path, data, shape=shape, dtype=dtype, photometric="minisblack",
                     ome=ome, metadata=metadata, bigtiff=bigtiff(math.prod(shape)*np.dtype(dtype).itemsize,
                                                                shape[0] if axes == "TYX" else 1))


def run_track(job, products, folder, source, notify, cancel, cache):
    track = job.track
    track.check_sources()
    frames = track.frames[job.start-1:job.end]
    base = source
    if not source.steps and source.stage in {"raw", "unknown"}:
        base = source.append(source.stage)
    output_stage = "registered" if source.stage == "registered" else "processed"
    lineage = {name: base.append(name, stage=output_stage) for name in products}
    summary = Summary(track.shape, set(products))
    movie = folder / lineage["movie"].filename(".tif") if "movie" in products else None
    outputs = []
    check = {0, len(frames)-1}
    for i in range(1, len(frames)):
        if frames[i].path != frames[i-1].path:
            check.update((i-1, i))
    source_digests = {}
    with frame_reader(track, cache) as read:
        def planes():
            for i, frame in enumerate(frames):
                cancel()
                plane = read(frame)
                if "movie" in products and i in check:
                    source_digests[i] = hashlib.sha256(plane.tobytes()).digest()
                summary.add(plane)
                if i % 16 == 0 or i+1 == len(frames):
                    notify(i+1, f"{track.channel} · {i+1:,} / {len(frames):,} frames")
                yield plane
        if "movie" in products:
            time_step = None
            if len(frames) > 1 and all(f.time is not None for f in frames):
                steps = np.diff([f.time for f in frames])
                median = float(np.median(steps))
                if median > 0 and np.allclose(steps, median, rtol=1e-4, atol=1e-9):
                    time_step = median
            write_tiff(movie, planes(), track, (job.count, *track.shape), track.dtype, time_step)
            with tifffile.TiffFile(movie, is_ome=False) as tif:
                if len(tif.pages) != job.count:
                    raise ValueError("Movie read-back frame count mismatch")
                for i in sorted(check):
                    cancel()
                    plane = tif.pages[i].asarray()
                    if (plane.shape != track.shape or plane.dtype != track.dtype
                            or hashlib.sha256(plane.tobytes()).digest() != source_digests[i]):
                        raise ValueError(f"Movie read-back differs at output frame {i+1}")
            outputs.append(movie.name)
        else:
            for _ in planes():
                pass
    for product, array in summary.maps():
        cancel()
        path = folder / lineage[product].filename(".tif")
        write_tiff(path, array, track, array.shape, array.dtype)
        with tifffile.TiffFile(path) as tif:
            if not np.array_equal(array, tif.pages[0].asarray(), equal_nan=True):
                raise ValueError(f"Projection read-back failed for {path.name}")
        outputs.append(path.name)
    table = folder / base.filename("_frames.csv")
    with table.open("w", encoding="utf-8", newline="") as handle:
        csvout = csv.writer(handle)
        csvout.writerow(("output_frame_1based", "acquisition_frame_1based", "time_seconds",
                         "source_tiff", "physical_page_1based"))
        for i, frame in enumerate(frames, 1):
            csvout.writerow((i, frame.index, frame.time, str(frame.path), frame.page))
    track.check_sources()
    return dict(recording=source.original, channel=source.channel, source_stage=source.stage,
                output_lineage={info.filename(".tif"): asdict(info) for info in lineage.values()},
                source_directory=str(track.folder), order_source=track.order_source,
                frame_range_inclusive=[job.start, job.end], acquisition_frames=track.acquisition_count or len(track.frames),
                movie_axes="TYX", projection_axes="YX", shape_yx=track.shape, source_dtype=str(track.dtype),
                pixel_size_um_xy=track.spacing, warnings=track.warnings, frame_table=table.name,
                directory=folder.name, outputs=outputs,
                movie_readback_frames_1based=[i+1 for i in sorted(check)] if "movie" in products else [])


def safe_name(name):
    return re.sub(r"[^\w.-]+", "_", name).strip("._")[:100] or "recording"


def run(jobs, products, output, stage="auto", notify=lambda done, total, text: None, cancel=lambda: None, cache=None):
    if stage not in {"auto", "raw", "registered", "unknown"}:
        raise ValueError("Unknown input stage")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    total = sum(j.count for j in jobs)
    estimate = sum(image_bytes(j, products) + j.count * (2048 + len(str(j.track.folder))) for j in jobs)
    if estimate > shutil.disk_usage(output).free:
        raise OSError("Insufficient free disk space for selected exports")
    run_name = f"neuro-run-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    destination = output / run_name
    with TemporaryDirectory(prefix=".neuro-processing-", dir=output) as temp:
        staging = Path(temp) / run_name
        staging.mkdir()
        folders, records, processed = {}, [], 0
        for job in jobs:
            cancel()
            key = job.track.folder, job.track.name
            source = source_name(job.track, stage)
            if key not in folders:
                base = safe_name(source.original if source.steps else job.track.name)
                folder = staging / base
                suffix = 1
                while folder.exists():
                    suffix += 1
                    folder = staging / f"{base}_{suffix}"
                folder.mkdir()
                folders[key] = folder
            def report(done, message):
                notify(processed + done, total, f"{job.track.name} · {message}")
            record = run_track(job, channel_products(job.track, products), folders[key], source, report, cancel, cache)
            records.append(record)
            processed += job.count
        manifest = dict(processor_version=__version__, numpy_version=np.__version__,
                        tifffile_version=tifffile.__version__, created_utc=datetime.now(timezone.utc).isoformat(),
                        products=list(products), sd_ddof=0, localcorr="Mean valid 8-neighbor temporal Pearson r",
                        channels=records)
        (staging / "neuro_processor_run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        cancel()
        staging.rename(destination)
    return destination
