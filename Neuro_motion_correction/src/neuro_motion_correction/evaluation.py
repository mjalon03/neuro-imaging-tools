"""Method-independent, matched-frame evaluation of single-plane fluorescence movies."""

from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np
from neuro_processor.catalog import Frame, check_page


@dataclass
class Movie:
    label: str
    key: str
    frames: dict[int, Frame]
    shape: tuple
    origin: tuple = (0, 0)  # row, column on the raw pixel grid
    valid_mask: np.ndarray | None = None


def plane(cache, frame):
    page = cache.open(frame.path).pages[frame.page - 1]
    check_page(page)
    return page.asarray()


class Comparison:
    def __init__(self, recording, channel, spacing, movies):
        self.recording = recording
        self.channel = channel
        self.spacing = tuple(spacing)
        self.movies = list(movies)
        self.shape = self.movies[0].shape
        self.ids = self.matched_ids(self.movies)
        self.anchor = self.ids[0]
        # (landmark name, acquisition frame, movie key) -> (x,y) or explicitly missing
        self.points = {}

    @staticmethod
    def matched_ids(movies):
        common = set(movies[0].frames)
        for movie in movies[1:]:
            common.intersection_update(movie.frames)
        if not common:
            raise ValueError("The movies have no acquisition frames in common.")
        return sorted(common)

    def add_external(self, cache, path, first_id, origin, mask_path=None, frame_map=None):
        path = Path(path).resolve()
        handle = cache.open(path)
        page = handle.pages[0]
        check_page(page)
        shape = page.shape
        y, x = origin
        if min(y, x) < 0 or y + shape[0] > self.shape[0] or x + shape[1] > self.shape[1]:
            raise ValueError("The crop must fit on the original pixel grid.")
        count = len(handle.pages)
        raw = self.movies[0]
        ids = range(first_id, first_id + count)
        if frame_map:
            with Path(frame_map).open(newline="", encoding="utf-8-sig") as stream:
                ids = [int(row["acquisition_frame_1based"]) for row in csv.DictReader(stream)]
            if len(ids) != count or ids != sorted(set(ids)):
                raise ValueError("Supply one unique increasing acquisition frame ID per TIFF page.")
        if not all(i in raw.frames for i in ids):
            raise ValueError("External frame IDs must exist in the raw recording. Import the source recording for a longer range.")
        mask = None
        if mask_path:
            mask = plane(cache, Frame(Path(mask_path), 1, None, 1))
            if mask.shape != shape:
                raise ValueError("The mask must have the same dimensions as the external movie.")
            mask = np.isfinite(mask) & (mask != 0)
        key = json.dumps([str(path), first_id, list(origin), str(mask_path or ""), str(frame_map or "")])
        if any(m.key == key for m in self.movies):
            raise ValueError("This output is already in the comparison.")
        frames = {i: Frame(path, j, raw.frames[i].time, i) for j, i in enumerate(ids, 1)}
        movie = Movie(path.name, key, frames, shape, origin, mask)
        matched = self.matched_ids([*self.movies, movie])
        if self.points and self.anchor not in matched:
            raise ValueError("This movie omits the annotated anchor frame. Open a fresh comparison for this range.")
        if self.points and any(i not in matched for _, i, _ in self.points):
            raise ValueError("This movie omits annotated frames. Open a fresh comparison for this range.")
        # Recheck annotations against the extra movie's valid support before committing it.
        updated = self.points.copy()
        for i in {i for _, i, _ in updated}:
            image = plane(cache, movie.frames[i])
            if image.shape != shape:
                raise ValueError("External frame dimensions vary.")
            for k in [k for k in updated if k[1] == i and updated[k] is not None]:
                px, py = updated[k]
                xx, yy = round(px) - x, round(py) - y
                if (not (0 <= xx < shape[1] and 0 <= yy < shape[0]) or not np.isfinite(image[yy, xx])
                        or (mask is not None and not mask[yy, xx])):
                    updated[k] = None
        self.points = updated
        self.movies.append(movie)
        self.ids = matched
        if self.anchor not in matched:
            self.anchor = matched[0]

    def read(self, cache, frame_id):
        planes = []
        for movie in self.movies:
            frame = plane(cache, movie.frames[frame_id])
            if frame.shape != movie.shape:
                raise ValueError(f"Unexpected frame dimensions in {movie.label}.")
            frame = frame.astype(np.float32, copy=False)
            if movie.valid_mask is not None:
                frame = np.where(movie.valid_mask, frame, np.nan)
            if frame.shape != self.shape:
                y, x = movie.origin
                padded = np.full(self.shape, np.nan, np.float32)
                padded[y:y+frame.shape[0], x:x+frame.shape[1]] = frame
                frame = padded
            planes.append(frame)
        return planes, np.logical_and.reduce([np.isfinite(a) for a in planes])

    def summarize(self):
        """Pair observations across all candidates. The anchor is excluded from error statistics."""
        groups = sorted({(name, i) for name, i, _ in self.points if i != self.anchor})
        pixel_errors = [[] for _ in self.movies]
        micron_errors = [[] for _ in self.movies]
        observations = []
        calibrated = all(s is not None and np.isfinite(s) and s > 0 for s in self.spacing)
        for name, i in groups:
            pair = [(self.points.get((name, self.anchor, m.key)), self.points.get((name, i, m.key)))
                    for m in self.movies]
            if any(a is None or b is None for a, b in pair):
                continue
            for j, (a, b) in enumerate(pair):
                delta = np.subtract(b, a)
                px = float(np.linalg.norm(delta))
                um = float(np.linalg.norm(delta * self.spacing)) if calibrated else None
                pixel_errors[j].append(px)
                if calibrated:
                    micron_errors[j].append(um)
                observations.append(dict(landmark=name, frame=i, movie=self.movies[j].key, dx_px=float(delta[0]),
                                         dy_px=float(delta[1]), error_px=px, error_um=um))
        def stats(values):
            return np.percentile(values, [50, 95]).tolist() if values else [None, None]
        rows = []
        union = set().union(*(m.frames.keys() for m in self.movies))
        for movie, px, um in zip(self.movies, pixel_errors, micron_errors):
            missing = sum(self.points.get((name, i, movie.key), False) is None for name, i in groups)
            rows.append(dict(movie=movie.key, label=movie.label, paired=len(px), attempted=len(groups),
                             marked_missing=missing, missing_frame_ids=len(union)-len(movie.frames),
                             total_frames=len(movie.frames), median_p95_px=stats(px), median_p95_um=stats(um)))
        return rows, observations

    def roi_samples(self, name, planes, radius):
        """Same offsets about each panel's fixed anatomical anchor, same finite samples."""
        anchors = [self.points.get((name, self.anchor, m.key)) for m in self.movies]
        if any(a is None for a in anchors):
            raise ValueError("Mark this landmark on the anchor frame in every panel first.")
        dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
        disk = dx**2 + dy**2 <= radius**2
        dx, dy = dx[disk], dy[disk]
        vectors = []
        for image, (x, y) in zip(planes, anchors):
            xx, yy = dx + round(x), dy + round(y)
            inside = (xx >= 0) & (xx < image.shape[1]) & (yy >= 0) & (yy < image.shape[0])
            v = np.full(len(xx), np.nan)
            v[inside] = image[yy[inside], xx[inside]]
            vectors.append(v)
        return np.asarray(vectors)

    def report(self):
        rows, observations = self.summarize()
        return dict(format="neuro-imaging-tools.landmark-review", version=1, recording=self.recording,
                    channel=self.channel, anchor=self.anchor, pixel_size_um_xy=self.spacing,
                    movies=[m.key for m in self.movies], matched_frames=self.ids, results=rows,
                    measurements=observations, points=[dict(name=k[0], frame=k[1], movie=k[2], xy=v)
                                                       for k,v in self.points.items()])

    def restore(self, data, cache):
        if not isinstance(data, dict):
            raise ValueError("Expected a saved landmark review.")
        if (data.get("format"), data.get("version"), data.get("recording"), data.get("channel")) != (
                "neuro-imaging-tools.landmark-review", 1, self.recording, self.channel):
            raise ValueError("Choose a review from this recording and channel.")
        anchor = data["anchor"]
        if anchor not in self.ids:
            raise ValueError("The saved anchor is outside the comparison.")
        keys = {m.key for m in self.movies}
        points = {}
        if not keys.intersection(data["movies"]):
            raise ValueError("No matching movies in the saved review.")
        for row in data["points"]:
            name, i, key, xy = row["name"], row["frame"], row["movie"], row["xy"]
            if i in self.ids and key in keys:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Invalid landmark name.")
                if xy is not None:
                    x, y = xy
                    if not (0 <= x <= self.shape[1]-1 and 0 <= y <= self.shape[0]-1):
                        raise ValueError("Landmark is outside the image.")
                    xy = (x,y)
                points[name, i, key] = xy
        # Re-evaluate common support if movies were added since the review.
        for i in {i for _, i, _ in points}:
            _, common = self.read(cache, i)
            for k in [k for k in points if k[1] == i and points[k] is not None]:
                x, y = points[k]
                if not common[round(y), round(x)]:
                    points[k] = None
        self.anchor, self.points = anchor, points


def open_comparisons(paths, cache, tracks=(), labels=None, *, only_channel=None):
    """Build per-channel comparisons from source-page identities, independent of estimator settings."""
    manifests = [(Path(p), json.loads(Path(p).read_text(encoding="utf-8"))) for p in paths]
    tracks = list(tracks)
    for track in tracks:
        track.check_sources()
    identities = {(str(t.folder), t.name) for t in tracks}
    identities.update((data["source_directory"], data["recording"]) for _, data in manifests)
    if len(identities) != 1:
        raise ValueError("Choose trials from a single acquisition.")
    folder, recording = identities.pop()
    channels = set(tr.channel for tr in tracks)
    for _, data in manifests:
        if data.get("format") != "neuro-imaging-tools.motion" or data.get("version") not in (1, 2):
            raise ValueError("Unsupported motion manifest.")
        exported = {c["channel"] for c in data["channels"]}
        channels = exported if not channels else channels & exported
        if not channels:
            raise ValueError("These trials have no shared output channel.")
    if only_channel is not None:
        if only_channel not in channels:
            raise ValueError(f"No matching output for channel {only_channel}.")
        channels = {only_channel}
    result = {}
    for ch in sorted(channels):
        track = next((t for t in tracks if t.channel == ch), None)
        raw = {f.index: f for f in track.frames} if track else {}
        shape = track.shape if track else None
        spacing = track.spacing if track else (None, None)
        candidates = []
        for path, data in manifests:
            entry = next(c for c in data["channels"] if c["channel"] == ch)
            movie_path = path.parent / entry["movie"]
            handle = cache.open(movie_path)
            check_page(handle.pages[0])
            output_shape = handle.pages[0].shape
            if shape is not None and shape != output_shape:
                raise ValueError(f"{ch} output grids differ.")
            shape = output_shape
            calibration = entry["pixel_size_um_xy"]
            if any(a and b and not np.isclose(a,b) for a,b in zip(spacing, calibration)):
                raise ValueError(f"{ch} pixel calibrations differ.")
            spacing = tuple(a or b for a,b in zip(spacing, calibration))
            frames = {}
            with (path.parent / entry["frame_map"]).open(newline="", encoding="utf-8") as stream:
                for n, row in enumerate(csv.DictReader(stream), 1):
                    i = int(row["acquisition_frame_1based"])
                    if i in frames or int(row["output_frame_1based"]) != n:
                        raise ValueError("Ambiguous or unordered output frame map.")
                    time = float(row["time_seconds"]) if row["time_seconds"] else None
                    source = Frame(Path(row["source_tiff"]), int(row["page_1based"]), time, i)
                    if source.page < 1 or (i in raw and raw[i] != source):
                        raise ValueError(f"{ch} source mismatch at acquisition frame {i}.")
                    raw[i] = source
                    frames[i] = Frame(movie_path, n, time, i)
            if len(handle.pages) != len(frames):
                raise ValueError(f"TIFF page count differs from frame map for {movie_path.name}.")
            methods = (data["stage_settings"] if data["version"] == 2 else [data["settings"]])
            workflow = " → ".join(stage["method"] for stage in methods)
            label = (labels or {}).get(path, f"{workflow} · {path.parent.name}")
            candidates.append(Movie(label, str(movie_path.resolve()), frames, shape))
        result[ch] = Comparison([folder,recording], ch, spacing,
                                [Movie("Raw", "raw", raw, shape), *candidates])
    return result


def measure_window(model, cache, ids, name=None, radius=3):
    """Two bounded-memory passes. Yield progress, then per-frame rows on fixed common support."""
    from .pipeline import correlation

    anchors, common = model.read(cache, model.anchor)
    coverage = np.ones((len(model.movies), *model.shape), dtype=bool)
    roi_valid = np.isfinite(model.roi_samples(name, anchors, radius)).all(axis=0) if name else None
    for frame_id in ids:
        frames, finite = model.read(cache, frame_id)
        common &= finite
        for mask, frame in zip(coverage, frames):
            mask &= np.isfinite(frame)
        if name:
            samples = model.roi_samples(name, frames, radius)
            support = np.isfinite(samples).all(axis=0)
            roi_valid &= support
        yield None
    area = float(common.mean())
    retained = [float(mask.mean()) for mask in coverage]
    raw = model.movies[0]
    for frame_id in ids:
        frames, _ = model.read(cache, frame_id)
        samples = model.roi_samples(name, frames, radius) if name else None
        rows = []
        for j, (movie, frame, anchor) in enumerate(zip(model.movies, frames, anchors)):
            value = float(samples[j, roi_valid].mean()) if name and roi_valid.any() else None
            rows.append(dict(recording=model.recording[1], source_directory=model.recording[0], channel=model.channel,
                             acquisition_frame=frame_id, time_seconds=raw.frames[frame_id].time, movie=movie.key,
                             label=movie.label, anchor_frame=model.anchor, common_grid_fraction=area,
                             retained_fraction=retained[j], correlation_to_anchor=correlation(anchor,frame,common),
                             landmark=name, radius_px=radius if name else None,
                             roi_pixels=int(roi_valid.sum()) if name else None, mean_fluorescence=value))
        yield rows


def transient_metrics(rows, baseline_end, polarity):
    """Characterize one user-isolated transient at native sampling; widths need two crossings."""
    ids = np.array([r["acquisition_frame"] for r in rows])
    baseline = ids <= baseline_end
    if not baseline.any() or baseline.all():
        raise ValueError("Include baseline and response frames in the measurement window.")
    summary = dict(baseline_end_frame=baseline_end, polarity=polarity, baseline_f=None, peak_change_f=None,
                   peak_frame=None, half_rise_frame=None, width_frames=None, width_ms=None)
    values = np.array([r["mean_fluorescence"] for r in rows], dtype=float)
    if not np.isfinite(values).all():
        return summary
    base = float(np.median(values[baseline]))
    response = (values - base) * (1 if polarity == "positive" else -1)
    idx = int(np.flatnonzero(~baseline)[np.argmax(response[~baseline])])
    summary["baseline_f"] = base
    if response[idx] <= 0:
        return summary
    summary.update(peak_change_f=float(values[idx]-base), peak_frame=int(ids[idx]))
    half = response[idx] / 2
    # Interpolate the two crossings immediately surrounding this peak.
    left = idx
    while left > 0 and response[left-1] >= half:
        left -= 1
    if left == 0 or baseline[left] or np.any(np.diff(ids[left-1:idx+1]) != 1):
        return summary
    rise = (half-response[left-1]) / (response[left]-response[left-1])
    onset = float(ids[left-1]+rise)
    summary["half_rise_frame"] = onset
    right = idx
    while right+1 < len(rows) and response[right+1] >= half:
        right += 1
    if right+1 == len(rows) or np.any(np.diff(ids[idx:right+2]) != 1):
        return summary
    fall = (half-response[right]) / (response[right+1]-response[right])
    summary["width_frames"] = float(ids[right]+fall-onset)
    times = np.array([r["time_seconds"] for r in rows[left-1:right+2]], dtype=float)
    if np.isfinite(times).all() and np.all(np.diff(times)>0):
        start_time = times[0]+rise*(times[1]-times[0])
        end_time = times[-2]+fall*(times[-1]-times[-2])
        summary["width_ms"] = float(1000*(end_time-start_time))
    return summary
