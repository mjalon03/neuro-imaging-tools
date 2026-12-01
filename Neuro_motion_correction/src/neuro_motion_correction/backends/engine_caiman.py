"""Use MotionCorrect and the upstream streaming equivalents of apply_shifts_movie."""
import math
import numpy as np
from caiman.motion_correction import (MotionCorrect, apply_shift_iteration,
                                      apply_pw_shifts_remap_2d, get_patch_centers)


def run(job, movies, outputs, result):
    s = job["settings"]
    local = s["method"] == "caiman-piecewise"
    n, h, w = movies[0].shape
    size = [min(int(s["patch_size"]), a) for a in (h, w)]
    stride = tuple(max(1, a // 2) for a in size)
    overlap = tuple(a - b for a, b in zip(size, stride))
    if local and size == [h, w]:
        raise ValueError("Choose a smaller CaImAn patch size to fit multiple patches.")
    limit = int(s["max_shift"])
    splits = max(1, math.ceil(n / 64))
    mc = MotionCorrect(job["inputs"][0], max_shifts=(limit, limit), pw_rigid=local,
                       strides=stride, overlaps=overlap, max_deviation_rigid=int(s["local_limit"]),
                       splits_rig=splits, splits_els=splits, border_nan=True, nonneg_movie=False)
    mc.motion_correct(save_movie=False)
    if local:
        centers = get_patch_centers((h, w), overlaps=overlap, strides=stride,
                                    shifts_opencv=True, upsample_factor_grid=mc.upsample_factor_grid)
        dy, dx = np.asarray(mc.x_shifts_els), np.asarray(mc.y_shifts_els)
        if dy.shape != dx.shape or len(dy) != n or not (np.isfinite(dy).all() and np.isfinite(dx).all()):
            raise ValueError("CaImAn returned incomplete patch shifts.")
        np.savez(result / "motion.npz", dy=dy, dx=dx, rows=centers[0], cols=centers[1])
        def apply(frame, i):
            return apply_pw_shifts_remap_2d(frame, shifts_y=-dy[i], shifts_x=-dx[i],
                                            patch_centers=centers, border_nan=True,
                                            shifts_interpolate=mc.shifts_interpolate)
    else:
        shifts = np.asarray(mc.shifts_rig)
        if shifts.shape != (n, 2) or not np.isfinite(shifts).all():
            raise ValueError("CaImAn returned incomplete rigid shifts.")
        np.save(result / "shifts_yx.npy", shifts)
        def apply(frame, i):
            return apply_shift_iteration(frame, shifts[i], border_nan=True)
    for i in range(n):
        for movie, out in zip(movies, outputs):
            out[i] = apply(movie[i], i)
    np.save(result / "reference.npy", mc.total_template_els if local else mc.total_template_rig)
    return {"entry_point": "caiman.motion_correction.MotionCorrect.motion_correct",
            "splits": splits, "stride_yx": stride, "overlap_yx": overlap, "template": "CaImAn native"}
