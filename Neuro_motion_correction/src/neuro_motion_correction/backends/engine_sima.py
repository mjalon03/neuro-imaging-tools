"""Use SIMA's row HMM and native forward row-displacement reconstruction."""
import numpy as np
import sima
from sima.motion import HiddenMarkov2D


def run(job, movies, outputs, result):
    def sequence(movie):
        return sima.Sequence.create("ndarray", movie[:, None, :, :, None])
    src = sequence(movies[0])
    limit = int(job["settings"]["max_shift"])
    model = HiddenMarkov2D(granularity="row", max_displacement=[limit, limit], n_processes=1)
    shifts = model.estimate(sima.ImagingDataset([src], None))[0]
    if np.ma.is_masked(shifts):
        raise ValueError("SIMA returned undefined row displacements.")
    np.save(result / "row_shifts.npy", shifts)
    # SIMA expands its output canvas for nonnegative shifts. Center the original
    # detector-sized window on the median translation and use it for every channel.
    y, x = np.rint(np.median(shifts.reshape(-1, 2), axis=0)).astype(int)
    h, w = movies[0].shape[1:]
    for movie, out in zip(movies, outputs):
        registered = sequence(movie).apply_displacements(shifts)
        for i, frame in enumerate(registered):
            out[i] = frame[0, y:y+h, x:x+w, 0]
    return {"entry_point": "sima.motion.HiddenMarkov2D.estimate", "granularity": "row",
            "crop_origin_yx": [int(y), int(x)], "template": "SIMA native"}
