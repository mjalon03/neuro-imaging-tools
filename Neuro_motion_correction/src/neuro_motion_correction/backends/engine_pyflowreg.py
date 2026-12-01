"""Estimate FlowReg displacement and replay it on the original intensity channels."""
import numpy as np
from pyflowreg.motion_correction.compensate_arr import compensate_arr
from pyflowreg.motion_correction.compensate_recording import RegistrationConfig
from pyflowreg.motion_correction.OF_options import OFOptions
from pyflowreg.core.warping import imregister_wrapper


def run(job, movies, outputs, result):
    ref = np.load("reference.npy")
    if not np.isfinite(ref).all():
        ref = np.where(np.isfinite(ref), ref, np.nanmedian(ref)).astype("float32")
    np.save(result / "reference.npy", ref)
    n, h, w = movies[0].shape
    fields = np.lib.format.open_memmap(result / "flow_xy.npy", mode="w+", dtype="float32", shape=(n,h,w,2))
    yy, xx = np.indices((h, w), dtype="float32")
    invalid = np.full((h, w), np.nan, dtype="float32")
    config = RegistrationConfig(parallelization="sequential")
    options = OFOptions(output_typename="single")
    size = min(32, max(1, (32 * 1024**2) // (h*w*4)))
    for start in range(0, n, size):
        stop = min(n, start + size)
        _, flows = compensate_arr(movies[0][start:stop], ref, options, registration_config=config)
        if np.shape(flows) != (stop - start, h, w, 2):
            raise ValueError("PyFlowReg returned an unexpected displacement field shape.")
        for i, flow in enumerate(flows, start):
            fields[i] = flow
            u, v = flow[..., 0], flow[..., 1]
            valid = (xx + u >= 0) & (xx + u <= w-1) & (yy + v >= 0) & (yy + v <= h-1)
            for movie, out in zip(movies, outputs):
                frame = imregister_wrapper(movie[i], u, v, invalid)
                out[i] = np.where(valid, frame, np.nan)
    fields.flush()
    return {"entry_point": "pyflowreg.motion_correction.compensate_arr", "batch_size": size,
            "flow_order": "XY pull", "template_acquisition_frames": job["template_acquisition_frames"]}
