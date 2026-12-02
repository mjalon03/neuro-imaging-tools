import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_erosion
import tifffile
from neuro_processor.processing import frame_reader
from .core import identity, write_json


class Result:
    def __init__(self, path):
        self.folder = Path(path).resolve()
        self.job = json.loads((self.folder / "job.json").read_text())
        if self.job.get("format") != "neuro-roi/1":
            raise ValueError("Select a Neuro ROI run folder.")
        astro_done = self.folder / "astra-finished.json"
        if self.job["status"] == "prepared" and astro_done.exists():
            if json.loads(astro_done.read_text())["run_id"] != self.job["run_id"]:
                raise ValueError("Returned ASTRA run ID does not match.")
        elif self.job["status"] != "complete":
            raise ValueError("This run has no completed results yet.")
        self.mean = tifffile.imread(self.folder / "mean.tif")
        self.crop = self.job["crop_yx"]
        self.events = []
        self.activity = None
        self.matrix = None
        self.names = []
        if self.job["method"] == "Begonia":
            with (self.folder / "events.csv").open(newline="") as f:
                self.events = list(csv.DictReader(f))
            self.activity = tifffile.imread(self.folder / "activity_fraction_x65535.tif") / 65535.0
        else:
            self.matrix = sparse.load_npz(self.folder / "footprints.npz").tocsr()
            self.names = json.loads((self.folder / "names.json").read_text())
            if self.matrix.shape != (len(self.names), np.prod(self.job["shape"])):
                raise ValueError("Saved ROI footprints do not match the result grid.")
        self.flags_path = self.folder / "review.json"
        self.flags = json.loads(self.flags_path.read_text()) if self.flags_path.exists() else {}

    def set_status(self, indices, status):
        flags = self.flags.copy()
        flags.update({str(i): status for i in indices})
        write_json(self.flags_path, flags)
        self.flags = flags

    def overlay(self, selected=None, frame=None):
        plane = np.zeros(self.mean.shape, bool)
        y0, y1, x0, x1 = self.crop
        if self.activity is not None:
            if frame is None:
                plane[y0:y1, x0:x1] = self.activity > 0
            elif self.job["first"] <= frame <= self.job["last"]:
                with h5py.File(self.folder / "activity.h5") as f:
                    plane[y0:y1, x0:x1] = f["active"][frame - self.job["first"]] > 0
        else:
            indices = (
                [selected]
                if selected is not None
                else [i for i in range(len(self.names)) if self.flags.get(str(i)) != "Rejected"]
            )
            dst = np.zeros(self.job["shape"], bool)
            for i in indices:
                dst.flat[self.matrix.getrow(i).indices] = True
            plane[y0:y1, x0:x1] = dst
        return plane

    def boundaries(self, selected=None, frame=None):
        if self.matrix is None or selected is not None:
            mask = self.overlay(selected, frame)
            return mask ^ binary_erosion(mask)
        edge = np.zeros(self.mean.shape, bool)
        y0, y1, x0, x1 = self.crop
        for i in range(self.matrix.shape[0]):
            if self.flags.get(str(i)) == "Rejected":
                continue
            indices = self.matrix.getrow(i).indices
            if not len(indices):
                continue
            y, x = np.unravel_index(indices, (y1 - y0, x1 - x0))
            top, left = y.min(), x.min()
            region = np.zeros((y.max() - top + 1, x.max() - left + 1), bool)
            region[y - top, x - left] = True
            edge[y0 + top : y0 + y.max() + 1, x0 + left : x0 + x.max() + 1] |= region ^ binary_erosion(
                region
            )
        return edge

    def trace(self, track, index):
        if self.matrix is None or identity(track) != self.job["source"]:
            raise ValueError("Select the same recording and channel as the saved ROI set.")
        frames = track.frames[self.job["first"] - 1 : self.job["last"]]
        row = self.matrix.getrow(index)
        weights = np.asarray(row.data, dtype=float)
        values = np.full((len(frames), 2), np.nan)
        y0, y1, x0, x1 = self.crop
        track.check_sources()
        with frame_reader(track, None) as read:
            for n, f in enumerate(frames):
                pixels = read(f)[y0:y1, x0:x1].ravel()[row.indices]
                ok = np.isfinite(pixels)
                values[n, 1] = ok.mean() if ok.size else 0
                if ok.any() and weights[ok].sum() > 0:
                    values[n, 0] = np.average(pixels[ok], weights=weights[ok])
        track.check_sources()
        return frames, values


def write_trace(path, result, index, frames, values):
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_id",
                "roi_index",
                "roi_name",
                "acquisition_frame",
                "time_s",
                "weighted_mean_fluorescence",
                "finite_pixel_fraction",
            ]
        )
        writer.writerows(
            (
                result.job["run_id"],
                index + 1,
                result.names[index],
                frame.index,
                frame.time,
                value if np.isfinite(value) else "",
                coverage,
            )
            for frame, (value, coverage) in zip(frames, values)
        )
