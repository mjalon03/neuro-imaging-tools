"""Feed known displacements into pipeline tests independently of optional engines."""
from unittest.mock import patch

import numpy as np
from scipy.ndimage import shift
import tifffile
from neuro_processor.processing import frame_reader


def staged_motion(displacements):
    def stage(tracks, spans, channels, settings, scratch, result, cache, notify, cancel):
        source = channels[0]
        # Center the known trajectory at the first selected frame.
        trajectory = np.asarray(displacements[(tracks[source].name, source)])
        indices = [frame.index - 1 for frame in spans[source]]
        shifts = trajectory[indices[0]] - trajectory[indices]
        for j, ch in enumerate(channels):
            with frame_reader(tracks[ch], cache) as read:
                frames = np.stack([read(frame) for frame in spans[ch]]).astype("float32")
            tifffile.imwrite(scratch / f"input-{j}.tif", frames, photometric="minisblack")
            aligned = []
            for frame, offset in zip(frames, shifts):
                cancel()
                aligned.append(shift(frame, offset, order=1, mode="constant", cval=np.nan))
            np.save(scratch / f"output-{j}.npy", aligned)
        return {"engine": "test fixture"}

    return patch("neuro_motion_correction.pipeline.run_engine", side_effect=stage)
