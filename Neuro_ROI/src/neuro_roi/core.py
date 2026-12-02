"""Recording preparation, provenance, native outlines and source-aligned review."""

from datetime import datetime
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
from scipy import sparse
import tifffile
from neuro_processor.naming import source_name
from neuro_processor.processing import frame_reader

PACKAGE = Path(__file__).resolve().parent
TOOL = Path(os.getenv("NEURO_ROI_HOME", Path(sys.prefix).parent))
if not (TOOL / ".backends").exists() and (PACKAGE.parent.parent / "pyproject.toml").is_file():
    TOOL = PACKAGE.parent.parent
LOCAL = TOOL / ".backends"
METHODS = {
    "Neuronal calcium": ("Suite2p", "Cellpose-SAM", "CaImAn CNMF"),
    "Voltage": ("VolPy Mask R-CNN",),
}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def identity(track):
    return dict(
        channel=track.channel,
        shape=list(track.shape),
        frames=len(track.frames),
        sources=[[str(p), list(sig)] for p, sig in sorted(track.source_signatures.items())],
        order_sha256=hashlib.sha256(
            "\n".join(f"{f.path}:{f.page}:{f.index}" for f in track.frames).encode()
        ).hexdigest(),
    )


def crop_valid(valid):
    # Largest all-valid rectangle, as in Neuro_motion_correction's common_rectangle.
    heights = np.zeros(valid.shape[1], int)
    best, rect = 0, None
    for y, row in enumerate(valid):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x, h in enumerate([*heights.tolist(), 0]):
            left = x
            while stack and stack[-1][1] > h:
                left, prev = stack.pop()
                area = (x - left) * prev
                if area > best:
                    best, rect = area, (y + 1 - prev, y + 1, left, x)
            if h and (not stack or stack[-1][1] < h):
                stack.append((left, h))
    if rect is None:
        raise ValueError("No pixels remain valid across the selected frames.")
    return rect


def prepare(track, run, p, progress):
    track.check_sources()
    first, last = p["first"], p["last"]
    if not 1 <= first <= last <= len(track.frames):
        raise ValueError("Frame interval is outside this channel.")
    frames = track.frames[first - 1 : last]
    movie = p["method"] != "Cellpose-SAM"
    if movie and len(frames) < 2:
        raise ValueError("This method requires a time series. Use Cellpose-SAM for a projection.")
    total = np.zeros(track.shape, float)
    count = np.zeros(track.shape, np.uint32)
    with frame_reader(track, None) as read:
        for i, frame in enumerate(frames):
            a = read(frame)
            finite = np.isfinite(a)
            np.add(total, a, where=finite, out=total)
            count += finite
            if i % 200 == 0:
                progress(f"Preparing mean · {i + 1} / {len(frames)}")
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0).astype("float32")
    tifffile.imwrite(run / "mean.tif", mean)
    tifffile.imwrite(run / "valid_frame_fraction.tif", (count / len(frames)).astype("float32"))
    valid = count == len(frames)
    rect = (0, track.shape[0], 0, track.shape[1]) if valid.all() else crop_valid(valid)
    y0, y1, x0, x1 = rect
    if movie:
        folder = run / "input"
        folder.mkdir()
        path = folder / "movie.tif"
        pixels = (y1 - y0) * (x1 - x0) * len(frames)
        with (
            frame_reader(track, None) as read,
            tifffile.TiffWriter(path, bigtiff=pixels * track.dtype.itemsize > 2**32 - 2**25) as writer,
        ):
            for i, frame in enumerate(frames):
                writer.write(
                    read(frame)[y0:y1, x0:x1], photometric="minisblack", contiguous=True, metadata=None
                )
                if i % 250 == 0:
                    progress(f"Preparing detector movie · {i + 1} / {len(frames)}")
        p["movie"] = str(path)
    else:
        tifffile.imwrite(run / "cellpose_input.tif", mean[y0:y1, x0:x1])
    p.update(crop_yx=list(rect), shape=[y1 - y0, x1 - x0])
    with (run / "frames.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["acquisition_frame", "time_s", "source", "page"])
        writer.writerows((f.index, f.time, f.path, f.page) for f in frames)
    track.check_sources()


def backend_python(method):
    name = {
        "Suite2p": "suite2p",
        "Cellpose-SAM": "suite2p",
        "VolPy Mask R-CNN": "caiman",
        "CaImAn CNMF": "caiman",
    }[method]
    env = os.getenv("NEURO_ROI_" + name.upper() + "_PYTHON")
    if env:
        return env
    suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for folder in [LOCAL / name, TOOL.parent / "Neuro_motion_correction/.backends" / name]:
        if (folder / suffix).is_file():
            return str(folder / suffix)
    raise ValueError(f"Set NEURO_ROI_{name.upper()}_PYTHON to the installed {name} Python. See README.")


def process(track, dest, options, progress=lambda _: None):
    p = dict(options)
    method = p["method"]
    if method not in METHODS.get(p["modality"], ()):
        raise ValueError("Method and imaging type do not match.")
    fps = p.get("fps")
    if method != "Cellpose-SAM" and (not fps or not math.isfinite(fps) or fps <= 0):
        raise ValueError("Enter the verified sampling rate (Hz).")
    if method == "VolPy Mask R-CNN" and p["last"] - p["first"] + 1 < round(4 * p["fps"]):
        raise ValueError("Select at least four seconds for VolPy’s correlation summary.")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    stem = source_name(track).append("roi", method.split(" (")[0].replace(" ", "-")).filename("")
    run = Path(dest).resolve() / (stem + "_" + stamp)
    run.mkdir(parents=True)
    p.update(run_id=stamp, source=identity(track), format="neuro-roi/1", status="running", method=method)

    def record():
        write_json(run / "job.json", p)

    record()

    try:
        python = backend_python(method)
        torch_home = Path(os.getenv("TORCH_HOME", str(LOCAL / "torch"))).expanduser().resolve()
        if method == "VolPy Mask R-CNN":
            backbone = torch_home / "hub/checkpoints/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
            if not backbone.is_file():
                raise ValueError(
                    f"Missing torchvision model at {backbone}. See the VolPy download in the Neuro ROI guide."
                )
        if method in ("Cellpose-SAM", "VolPy Mask R-CNN"):
            key, filename, download = (
                ("NEURO_ROI_CELLPOSE_WEIGHTS", "cpsam", "cellpose")
                if method == "Cellpose-SAM"
                else ("NEURO_ROI_VOLPY_WEIGHTS", "mrcnn_epoch_100.pt", "volpy")
            )
            path = (
                Path(p.get("weights") or os.getenv(key, str(LOCAL / "weights" / filename)))
                .expanduser()
                .resolve()
            )
            if not path.is_file():
                raise ValueError(
                    f"Missing model {path}. From Neuro_ROI run: python scripts/get_models.py {download}"
                )
            p["weights"] = str(path)
            with path.open("rb") as f:
                p["weights_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        prepare(track, run, p, progress)
        record()
        progress(f"Running {method}…")
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            CAIMAN_TEMP=str(run),
            LOKY_MAX_CPU_COUNT=os.environ.get("LOKY_MAX_CPU_COUNT", "2"),
            TORCH_HOME=str(torch_home),
        )
        with (run / "backend.log").open("a") as log:
            subprocess.run(
                [python, str(PACKAGE / "workers.py"), str(run / "job.json")],
                cwd=run,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env=env,
            )
        matrix = sparse.load_npz(run / "footprints.npz").tocsr()
        names = json.loads((run / "names.json").read_text())
        if matrix.shape != (len(names), math.prod(p["shape"])):
            raise ValueError("ROI names and spatial dimensions disagree.")
        p["status"] = "complete"
        record()
        return run
    except Exception as exc:
        p.update(status="failed", error=str(exc))
        record()
        detail = (
            (run / "backend.log").read_text(errors="replace")[-1300:]
            if (run / "backend.log").exists()
            else ""
        )
        raise RuntimeError(f"{method} did not finish.\n{exc}\n{detail}\nRun folder: {run}") from exc
