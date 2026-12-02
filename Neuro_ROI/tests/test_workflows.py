import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
import tifffile
from neuro_processor.catalog import discover_inputs
from neuro_roi.core import METHODS, crop_valid, identity, process, write_json
from neuro_roi.review import Result, write_trace


class RoiWorkflow(unittest.TestCase):
    def test_review_and_trace(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            path = base / "trial_Ch2_registered.tif"
            movie = np.arange(5 * 12 * 16, dtype=np.float32).reshape(5, 12, 16)
            movie[3, 3, 4] = np.nan
            tifffile.imwrite(path, movie, photometric="minisblack")
            (tracks, errors), _ = discover_inputs([path])
            self.assertFalse(errors)
            track = tracks[0]
            masks = np.zeros((2, 12, 16), bool)
            masks[0, 2:5, 4:8] = True
            masks[1, 2:5, 6:10] = True
            run = base / "result"
            run.mkdir()
            write_json(
                run / "job.json",
                dict(
                    format="neuro-roi/1",
                    status="complete",
                    method="Suite2p",
                    first=1,
                    last=5,
                    shape=[12, 16],
                    crop_yx=[0, 12, 0, 16],
                    source=identity(track),
                    run_id="test",
                ),
            )
            write_json(run / "names.json", ["Candidate 1", "Candidate 2"])
            sparse.save_npz(run / "footprints.npz", sparse.csr_matrix(masks.reshape(2, -1)))
            tifffile.imwrite(run / "mean.tif", np.nanmean(movie, axis=0))
            result = Result(run)
            self.assertEqual(np.sum(result.overlay(0) & result.overlay(1)), 6)
            frames, values = result.trace(track, 0)
            np.testing.assert_allclose(values[:, 0], np.nanmean(movie[:, 2:5, 4:8], axis=(1, 2)))
            self.assertAlmostEqual(values[3, 1], 11 / 12)
            result.set_status([0], "Rejected")
            self.assertEqual(Result(run).flags["0"], "Rejected")
            write_trace(base / "trace.csv", result, 0, frames, values)
            with (base / "trace.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5)

    def test_detector_choices(self):
        self.assertEqual(
            METHODS,
            {
                "Neuronal calcium": ("Suite2p", "Cellpose-SAM", "CaImAn CNMF"),
                "Voltage": ("VolPy Mask R-CNN",),
            },
        )
        for method in ["ASTRA", "Begonia", "Manual outline (Fiji)", "Import Fiji ROIs"]:
            with self.assertRaisesRegex(ValueError, "Method and imaging type"):
                process(None, None, dict(method=method, modality="Neuronal calcium"))

    def test_missing_volpy_backbone_before_movie_preparation(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            path = base / "trial_Ch2.tif"
            tifffile.imwrite(path, np.ones((8, 12, 16), np.uint16), photometric="minisblack")
            (tracks, _), _ = discover_inputs([path])
            with (
                patch.dict("os.environ", {"TORCH_HOME": temp}),
                patch("neuro_roi.core.backend_python", return_value="python"),
            ):
                with self.assertRaisesRegex(RuntimeError, "Missing torchvision model"):
                    process(
                        tracks[0],
                        base,
                        dict(method="VolPy Mask R-CNN", modality="Voltage", first=1, last=8, fps=2),
                    )
            self.assertFalse(list(base.glob("*/input/movie.tif")))

    def test_common_field(self):
        valid = np.ones((4, 8), bool)
        valid[:, 0] = False
        valid[-1, :] = False
        self.assertEqual(crop_valid(valid), (0, 3, 1, 8))


if __name__ == "__main__":
    unittest.main()
