"""Suite2p reference and registration; float-preserving replay on the raw channels."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import map_coordinates
from suite2p import default_settings
from suite2p.registration.register import compute_reference, register_frames


def run(job, movies, outputs, result):
    s = job["settings"]
    src = movies[0]
    n, h, w = src.shape
    local = s["method"] == "suite2p-nonrigid"
    size = min(s["patch_size"], h-1, w-1) if local else s["patch_size"]
    if local and size < 8:
        raise ValueError("Suite2p nonrigid requires room for multiple textured blocks.")
    if n < 2:
        raise ValueError("Suite2p reference estimation needs at least two frames.")
    cfg = default_settings()["registration"].copy()
    fraction = s["max_shift"] / min(h, w)
    cfg.update(maxregshift=fraction, batch_size=min(32, n))
    device = torch.device("cpu")
    # Suite2p builds its reference as signed int16. Scale estimation data only;
    # replay uses the unscaled raw float channels, including negative fluorescence.
    lo, hi = float(src.min()), float(src.max())
    if not hi > lo or not np.isfinite([hi, lo]).all():
        raise ValueError("Suite2p needs finite, nonconstant input.")
    gain = 30000. / (hi - lo)
    reg = np.lib.format.open_memmap("suite2p-input.npy", mode="w+", dtype="int16", shape=src.shape)
    for i in range(n):
        reg[i] = np.rint((src[i]-lo)*gain)
    sample = np.linspace(0, n-1, min(n, cfg["nimg_init"]), dtype=int)
    # Upstream reference refinement ranks the correlation array returned for
    # the last batch. Pass the whole reference sample in one batch.
    reference_cfg = dict(cfg, batch_size=len(sample))
    ref = compute_reference(reg[sample], settings=reference_cfg, device=device)
    np.save(result / "reference.npy", ref.astype("float32") / gain + lo)
    answer = register_frames(reg, ref, batch_size=cfg["batch_size"], device=device,
                             nonrigid=local, block_size=(size, size), maxregshift=fraction,
                             maxregshiftNR=int(s["local_limit"]), apply_shifts=False)
    dy, dx, corr, ly, lx = answer[3][:5]
    fields = dict(yoff=dy, xoff=dx, corrXY=corr)
    if local:
        yblock, xblock, grid = answer[4][:3]
        fields.update(yoff1=ly, xoff1=lx, yblock=yblock, xblock=xblock, nblocks=grid)
        # Same block-center interpolation and border extension as Suite2p's
        # transform_data. Its native replay casts to int16 and wraps rigid edges.
        by = np.array(yblock[::grid[1]]).mean(axis=1).astype(int)
        bx = np.array(xblock[:grid[1]]).mean(axis=1).astype(int)
    np.savez(result / "motion.npz", **fields)
    coords = np.indices((h,w), dtype="float32")
    for i in range(n):
        sampling = coords.copy()
        if local:
            offsets = torch.as_tensor(np.stack([ly[i], lx[i]]), dtype=torch.float32).reshape(1,2,*grid)
            dense = F.interpolate(offsets, size=(int(by[-1]-by[0]), int(bx[-1]-bx[0])),
                                  mode="bilinear", align_corners=True)
            sampling += F.pad(dense, (int(bx[0]), int(w-bx[-1]), int(by[0]), int(h-by[-1])),
                              mode="replicate")[0].numpy()
        sampling[0] += dy[i]
        sampling[1] += dx[i]
        for movie, out in zip(movies, outputs):
            out[i] = map_coordinates(movie[i], sampling, order=1, mode="constant", cval=np.nan)
    return {"entry_point": "suite2p.registration.register.compute_reference + register_frames",
            "estimation_intensity_offset": lo, "estimation_gain": gain, "maxregshift": fraction,
            "block_size": size, "sample_indices_0based": sample.tolist(),
            "replay": "composed block offsets, float32 bilinear, NaN outside raw detector"}
