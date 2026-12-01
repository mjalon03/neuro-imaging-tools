"""Run the authors' MATLAB within-session pipeline, then replay its fitted transforms."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
import tifffile


def matlab_executable():
    override = os.environ.get("NEURO_MATLAB")
    if override:
        return override
    installed = sorted(Path("/Applications").glob("MATLAB*.app/bin/matlab"))
    return shutil.which("matlab") or (str(installed[-1]) if installed else None)


def run(job, movies, outputs, result):
    matlab = matlab_executable()
    source = Path(os.environ.get("PATCHWARP_HOME", Path(job["runtime_dir"]) / "PatchWarp")).resolve()
    if not matlab or not (source / "PatchWarp" / "patchwarp.m").is_file():
        raise ValueError("PatchWarp requires MATLAB with Parallel Computing Toolbox and the upstream repository. "
                         "Set NEURO_MATLAB and PATCHWARP_HOME (see README).")
    n, h, w = movies[0].shape
    if n < 16 or min(h,w) < 32:
        raise ValueError("Select at least 16 frames and a 32 × 32 field for this PatchWarp block configuration.")
    # Fit on ordinary signed 16-bit stacks supported by upstream's TIFF writer.
    # Keep the detector measurements untouched and replay the fits on float data.
    lo, hi = float(movies[0].min()), float(movies[0].max())
    if not hi > lo or not np.isfinite([hi, lo]).all():
        raise ValueError("PatchWarp requires finite, nonconstant source images.")
    gain = 30000. / (hi-lo)
    chunks = np.array_split(np.arange(n), max(4, (n+49)//50))
    root = Path("estimate")
    root.mkdir()
    for j, indices in enumerate(chunks):
        pages = movies[0][indices[0]:indices[-1]+1]
        tifffile.imwrite(root / f"block{j:06d}.tif", (1+(pages-lo)*gain).astype("int16"),
                         photometric="minisblack", metadata=None)
    opts = {"source_path": str(root.resolve()), "save_path": str(Path("native").resolve()),
            "n_ch": 1, "align_ch": 1, "save_ch": 1, "run_rigid_mc": 1, "run_affine_wc": 1,
            "rigid_norm_radius": 32, "rigid_template_tiffstack_num": 3, "rigid_template_block_num": 1,
            "warp_template_tiffstack_num": 3, "warp_blocksize": 2, "n_split4warpinit": 2,
            "downsample_frame_num": min(len(chunk) for chunk in chunks), "network_temp_copy": 0, "worker_num": 2}
    Path("options.json").write_text(json.dumps(opts))
    env = dict(os.environ, PATCHWARP_HOME=str(source))
    subprocess.run([matlab, "-batch", "addpath(genpath(getenv('PATCHWARP_HOME'))); "
                    "patchwarp(jsondecode(fileread('options.json')));"], env=env, check=True)
    native = Path("native")
    mat = native / "post_warp" / "affine_transformation_matrix.mat"
    shutil.copyfile(mat, result / mat.name)
    m = loadmat(mat)
    rows = np.flatnonzero(m["nonzero_row"].ravel())
    cols = np.flatnonzero(m["nonzero_column"].ravel())
    shifts = []
    for j, ids in enumerate(chunks):
        saved = loadmat(native / "pre_warp" / f"block{j:06d}_summary.mat")["t"]
        if saved.shape != (len(ids), 2):
            raise ValueError("PatchWarp returned an unexpected rigid-shift count.")
        shifts.extend(saved)
    shifts = np.stack(shifts)
    np.save(result / "rigid_applied_yx.npy", shifts)
    for j, ids in enumerate(chunks):
        patches = []
        for index in np.ndindex(m["qN_y"].shape):
            y = m["qN_y"][index].ravel().astype(int)-1
            x = m["qN_x"][index].ravel().astype(int)-1
            yy, xx = np.indices((len(y), len(x)), dtype="float32")
            matrix = m["warp_cell"][index + (j,)]
            sx = matrix[0,0]*(xx+1) + matrix[0,1]*(yy+1) + matrix[0,2]-1
            sy = matrix[1,0]*(xx+1) + matrix[1,1]*(yy+1) + matrix[1,2]-1
            valid = (sy >= 0) & (sy <= len(y)-1) & (sx >= 0) & (sx <= len(x)-1)
            coords = np.stack((np.interp(sy, np.arange(len(y)), rows[y]),
                               np.interp(sx, np.arange(len(x)), cols[x])))
            patches.append((np.ix_(rows[y],cols[x]), coords, valid))
        for i in ids:
            for movie, out in zip(movies, outputs):
                total = np.zeros((h,w), dtype="float32")
                count = np.zeros((h,w), dtype="uint8")
                for region, coords, valid in patches:
                    value = map_coordinates(movie[i], coords-shifts[i,:,None,None], order=1,
                                            mode="constant", cval=np.nan)
                    use = valid & np.isfinite(value)
                    total[region] += np.where(use, value, 0)
                    count[region] += use
                out[i] = np.divide(total, count, where=count>0, out=np.full_like(total,np.nan))
    return {"entry_point": "patchwarp(ops)", "options": opts, "estimation_min": lo,
            "estimation_gain": gain, "block_lengths": [len(v) for v in chunks],
            "replay": "composed native rigid and patch affine maps, float32 bilinear, finite overlap average"}
