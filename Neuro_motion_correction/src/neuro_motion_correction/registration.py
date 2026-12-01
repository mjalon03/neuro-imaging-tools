"""Motion settings and reference preparation for upstream registration engines."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import shift
from skimage.registration import phase_cross_correlation

from .motion_correction_methods import get_pipeline


@dataclass(frozen=True)
class Settings:
    method: str = "caiman-rigid"
    template: str = "sample mean"
    max_shift: float = 8
    patch_size: int = 64
    local_limit: float = 3

    @property
    def pipeline(self):
        return get_pipeline(self.method)

    def validate(self):
        pipeline = self.pipeline
        if self.template not in {"first frame", "sample mean"}:
            raise ValueError("Unknown registration template")
        for key in pipeline.parameters:
            value = getattr(self, key)
            if not np.isfinite(value) or value <= 0 or int(value) != value:
                raise ValueError(f"{key.replace('_', ' ')} must be a positive integer for {pipeline.label}.")


def centered(plane):
    values = np.asarray(plane, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    values = np.where(finite, values - values[finite].mean(dtype=np.float64), 0).astype(np.float32)
    return values if np.any(values) and np.ptp(values) > 0 else None


def translation(reference, frame, limit):
    a, b = centered(reference), centered(frame)
    if a is None or b is None:
        return np.zeros(2, np.float32), False
    # Unnormalized correlation is less sensitive to high-frequency noise in dim movies.
    delta = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)[0]
    if not np.all(np.isfinite(delta)) or np.max(np.abs(delta)) > limit:
        return np.zeros(2, np.float32), False
    return delta.astype(np.float32), True


def warp_rigid(frame, delta):
    data = frame.astype(np.float32, copy=False)
    if not np.any(delta):
        return data.copy()
    return shift(data, delta, order=1, mode="constant", cval=np.nan, prefilter=False)


def make_template(read, frames, settings, cancel):
    if settings.template == "first frame":
        return read(frames[0]).astype(np.float32), [frames[0].index]
    indices = np.linspace(0, len(frames)-1, min(24, len(frames)), dtype=int)
    anchor = None
    used = []
    for i in indices:
        cancel()
        frame = read(frames[i]).astype(np.float32)
        if anchor is None:
            if centered(frame) is None:
                continue
            anchor = frame
            total = np.zeros(frame.shape, np.float64)
            counts = np.zeros(frame.shape, np.uint16)
        else:
            delta, ok = translation(anchor, frame, settings.max_shift)
            if not ok:
                continue
            frame = warp_rigid(frame, delta)
        good = np.isfinite(frame)
        total[good] += frame[good]
        counts += good
        used.append(frames[i].index)
    if not used:
        raise ValueError("No sampled frame has enough spatial structure to form a template")
    return np.divide(total, counts, out=np.full_like(total, np.nan), where=counts>0).astype(np.float32), used
