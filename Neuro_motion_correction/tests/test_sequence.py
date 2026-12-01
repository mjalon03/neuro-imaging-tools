import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from neuro_processor.catalog import PageCache, discover, discover_files
from neuro_processor.processing import plan, run
from neuro_motion_correction.backends.runner import input_reader
from neuro_motion_correction.evaluation import open_comparisons
from neuro_motion_correction.pipeline import correct
from neuro_motion_correction.registration import Settings
from neuro_motion_correction.trials import Trial


class SequenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        raw = root / "raw"
        raw.mkdir()
        self.out = root / "out"
        self.movie = np.arange(4*16*24, dtype=np.float32).reshape(4, 16, 24)
        for ch in (1, 2):
            tifffile.imwrite(raw / f"test_Ch{ch}.tif", ch * self.movie, photometric="minisblack")
        self.tracks, errors = discover(raw)
        self.assertFalse(errors)
        self.calls = []
        self.stages = (Settings(method="caiman-rigid", max_shift=3),
                       Settings(method="suite2p-nonrigid", patch_size=10))

    def engine(self, tracks, spans, channels, setting, scratch, result, cache, notify, cancel, previous=None):
        self.calls.append((setting, tuple(channels), previous is not None))
        for i, ch in enumerate(channels):
            with input_reader(tracks[ch], spans[ch], cache, previous, i) as (read, shape):
                data = np.stack([read(frame) for frame in spans[ch]])
                self.assertEqual(data.shape[1:], shape)
            tifffile.imwrite(scratch / f"input-{i}.tif", data, photometric="minisblack")
            if setting == self.stages[0]:
                transformed = data + 7
                transformed[-1, 0] = np.nan
            else:
                transformed = data * 2
                transformed[0, :, -1] = np.nan
            np.save(scratch / f"output-{i}.npy", transformed)
        return {"engine": "fixture"}

    def test_chain_uses_previous_pixels_and_restores_full_recipe(self):
        with patch("neuro_motion_correction.pipeline.run_engine", side_effect=self.engine):
            folder = correct(self.tracks, ["Ch2"], self.out, reference="Ch1", start=2, end=3,
                             index_pairing=True, stages=self.stages)
            self.assertEqual(self.calls, [(self.stages[0], ("Ch1", "Ch2"), False),
                                         (self.stages[1], ("Ch1", "Ch2"), True)])
            manifest = json.loads((folder / "motion.json").read_text())
            self.assertEqual(manifest["transforms"]["Ch1"]["stages"][1]["input_region_yx"], [[1,16],[0,24]])
            movie = folder / manifest["channels"][0]["movie"]
            self.assertEqual(movie.name, "test_Ch2_registered_caiman-rigid_suite2p-nonrigid.tif")
            tracks, errors = discover_files([movie])
            self.assertFalse(errors)
            projections = run(plan(tracks, 1, None, ["mean"]), ["mean"], self.out)
            mean = next(projections.rglob("*.tif"))
            self.assertEqual(mean.stem, movie.stem + "_mean")
            trial = Trial.load(folder / "motion.json")
            self.assertEqual(trial.stages, self.stages)
            self.assertFalse(any(folder.glob("*_Ch1_registered_*.tif")))
            cache = PageCache()
            try:
                model = open_comparisons([trial.path], cache)["Ch2"]
                self.assertEqual(model.ids, [2, 3])
                (raw, final), valid = model.read(cache, 2)
                np.testing.assert_array_equal(raw, 2*self.movie[1])
                np.testing.assert_array_equal(final[valid], (raw[valid]+7)*2)
                self.assertFalse(valid[0].any())
                self.assertFalse(valid[:, -1].any())
            finally:
                cache.close()
            batch = trial.apply(self.tracks, self.out, index_pairing=True)
            self.assertEqual(Trial.load(batch / "motion.json").stages, self.stages)
            self.assertEqual(tifffile.imread(batch/"test_Ch2_registered_caiman-rigid_suite2p-nonrigid.tif").shape, self.movie.shape)
            with next(batch.glob("*_Ch2_registered_*_frames.csv")).open() as handle:
                self.assertEqual([int(r["acquisition_frame_1based"]) for r in csv.DictReader(handle)], [1, 2, 3, 4])

    def test_reversed_order_and_cumulative_crop(self):
        stages = (self.stages[1], self.stages[0], self.stages[0])
        with patch("neuro_motion_correction.pipeline.run_engine", side_effect=self.engine):
            result = correct(self.tracks, ["Ch1", "Ch2"], self.out, stages=stages)
        self.assertEqual([call[0] for call in self.calls], list(stages)*2)
        for i in (1, 2):
            data = tifffile.imread(result/f"test_Ch{i}_registered_suite2p-nonrigid_caiman-rigid_caiman-rigid.tif")
            np.testing.assert_array_equal(data[:, 2:-1, 1:-1], (self.movie*i*2+14)[:, 2:-1, 1:-1])
            self.assertTrue(np.isnan(data[:, :, -1]).all())
            self.assertTrue(np.isnan(data[:, 0, :]).all())
            self.assertTrue(np.isnan(data[-1, 1, :]).all())

    def test_stage_failure_does_not_publish_partial_trial(self):
        def fail(*args, **kwargs):
            if kwargs.get("previous"):
                raise ValueError("unable to register")
            return self.engine(*args, **kwargs)
        with patch("neuro_motion_correction.pipeline.run_engine", side_effect=fail):
            with self.assertRaisesRegex(ValueError, "Stage 2/2"):
                correct(self.tracks, ["Ch1"], self.out, stages=self.stages)
        self.assertEqual(list(self.out.iterdir()), [])
