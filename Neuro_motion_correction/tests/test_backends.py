"""Shared-channel regression using the installed upstream engines."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile
from neuro_processor.catalog import discover

from neuro_motion_correction.backends.catalog import EXTERNAL
from neuro_motion_correction.motion_correction_methods import PIPELINES
from neuro_motion_correction.pipeline import correct
from neuro_motion_correction.registration import Settings
from neuro_motion_correction.trials import Trial


class BackendTests(unittest.TestCase):
    def test_menu_families_and_manifest_settings(self):
        for family, count in (("Global", 3), ("Local", 5)):
            methods = [key for key, engine in EXTERNAL.items() if engine.group == family]
            self.assertEqual(len(methods), count)
            for key in methods:
                settings = Settings(method=key)
                settings.validate()
                self.assertTrue(PIPELINES[key].describe(settings))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            Settings(method="caiman-piecewise", local_limit=.5).validate()

    @unittest.skipUnless(os.environ.get("NEURO_TEST_METHODS"), "select installed methods with NEURO_TEST_METHODS")
    def test_installed_engines_shared_motion(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            rng = np.random.default_rng(10)
            base = (4000 * gaussian_filter(rng.uniform(size=(64, 80)), 1)).astype("float32")
            motion = [(0, 0), (1, -2), (-1, 2), (0, 0)] * 6
            source = np.stack([np.roll(base, d, (0, 1)) for d in motion])
            for i, channel in enumerate((source, source * 2 + 500), 1):
                tifffile.imwrite(raw / f"demo_Ch{i}.tif", channel, metadata={"axes": "TYX"},
                                 photometric="minisblack")
            tracks, errors = discover(raw)
            self.assertFalse(errors)
            for method in os.environ["NEURO_TEST_METHODS"].split(","):
                with self.subTest(method=method):
                    settings = Settings(method=method, patch_size=24, max_shift=4, local_limit=2)
                    folder = correct(tracks, ["Ch1", "Ch2"], Path(tmp) / "results", reference="Ch1",
                                     settings=settings, index_pairing=True)
                    a, b = (tifffile.imread(folder / f"demo_Ch{i}_registered_{method}.tif") for i in (1, 2))
                    self.assertEqual(a.shape, source.shape)
                    valid = np.isfinite(a) & np.isfinite(b)
                    self.assertGreater(valid.mean(), .5)
                    self.assertLess(np.quantile(np.abs((2*a[valid] + 500) - b[valid]), .99), 1)
                    interior = a[:, 10:-10, 10:-10]
                    residual = np.nanmean(np.abs(interior[1] - interior[0]))
                    initial = np.mean(np.abs(source[1, 10:-10, 10:-10] - base[10:-10, 10:-10]))
                    self.assertLess(residual, initial / 2)
                    trial = Trial.load(folder / "motion.json")
                    self.assertEqual(trial.settings, settings)
                    self.assertIn("→", trial.qc)
                    if method in EXTERNAL:
                        meta = json.loads((folder / "qc/Ch1/backend.json").read_text())
                        self.assertEqual(meta["engine"], EXTERNAL[method].engine)
                        with (folder / "qc/Ch1/motion.csv").open() as table:
                            self.assertEqual(len(list(csv.DictReader(table))), len(source))
