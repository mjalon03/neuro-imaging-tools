import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile
from dataclasses import replace
from neuro_processor.catalog import discover

from neuro_motion_correction.app import App
from engine_fixture import staged_motion
from neuro_motion_correction.trials import Trial
from neuro_motion_correction.pipeline import correct
from neuro_motion_correction.registration import Settings


class MotionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        raw = self.root/"input"
        raw.mkdir()
        rng = np.random.default_rng(32)
        self.ref = gaussian_filter(rng.normal(size=(33, 96)), 1).astype("float32")
        self.deltas = [(0, 0), (2, -3), (-1, 2), (1, 4)]
        self.data = {}
        for ch, base in enumerate((self.ref, self.ref*70+500, self.ref*(-3)+20), 1):
            movie = np.stack([np.roll(base, d, axis=(0, 1)) for d in self.deltas])
            if ch == 3:
                movie[2] = 14
            self.data[f"Ch{ch}"] = movie
            for n, chunk in enumerate((movie[:2], movie[2:]), 1):
                tifffile.imwrite(raw/f"test_Ch{ch}_part{n}.tif", chunk, photometric="minisblack",
                                 metadata={"axes":"TYX"}, ome=True)
        self.tracks, errors = discover(raw)
        self.assertFalse(errors)
        self.out = self.root/"output"
        self.trajectories = {(t.name, t.channel): self.deltas for t in self.tracks}
        engine = staged_motion(self.trajectories)
        engine.start()
        self.addCleanup(engine.stop)

    @patch("neuro_motion_correction.app.correct")
    def test_multi_method_trial_continues_after_engine_failure(self, run):
        app = Mock()
        app.busy = False
        app.records.selection.return_value = ("pilot",)
        app.groups = {"pilot": {t.channel: t for t in self.tracks}}
        app.methods = {key: Mock() for key in ("patchwarp", "caiman-rigid")}
        app.targets = {"Ch2": Mock()}
        app.reference.get.return_value = "Ch1"
        app.mode.get.return_value = "shared"
        app.limit.get.return_value = "4"
        app.template.get.return_value = "first frame"
        app.first.get.return_value = "1"
        app.last.get.return_value = "3"
        app.output.get.return_value = str(self.out)
        app.check_shared_pairing.return_value = {"pilot"}
        pilot = correct(self.tracks, ["Ch2"], self.out, reference="Ch1", end=3, index_pairing=True)
        run.side_effect = [ValueError("MATLAB unavailable"), pilot]
        App.run(app)
        work = app.start.call_args.args[1]
        key, saved, errors = work()
        self.assertEqual((key, saved), ("pilot", 1))
        self.assertIn("MATLAB unavailable", errors[0])
        self.assertEqual([call.kwargs["settings"].method for call in run.call_args_list], ["patchwarp", "caiman-rigid"])
        self.assertTrue(all(call.kwargs["index_pairing"] for call in run.call_args_list))
        app.check_shared_pairing.assert_called_once()
        self.assertEqual(app.events.put.call_args.args[0][0], "trial_saved")

    def test_shared_external_reference_and_voltage_geometry(self):
        folder = correct(self.tracks, ["Ch2", "Ch3"], self.out, reference="Ch1", index_pairing=True,
                         settings=Settings(template="first frame"))
        manifest = json.loads((folder/"motion.json").read_text())
        self.assertEqual(list(manifest["transforms"]), ["Ch1"])
        self.assertFalse(any(folder.glob("*_Ch1_registered_*.tif")))
        for ch in ("Ch2", "Ch3"):
            movie = tifffile.imread(next(folder.glob(f"*_{ch}_registered_*.tif")))
            self.assertEqual(movie.shape, (4, 33, 96))
            for i, frame in enumerate(movie):
                good = np.isfinite(frame)
                expected = 14 if ch == "Ch3" and i == 2 else self.data[ch][0][good]
                np.testing.assert_allclose(frame[good], expected, atol=0.001)
            mask = tifffile.imread(next((folder/"qc").glob(f"*_{ch}_registered_*_common_valid.tif")))
            np.testing.assert_array_equal(mask, np.all(np.isfinite(movie), axis=0))
            with next(folder.glob(f"*_{ch}_registered_*_frames.csv")).open() as f:
                self.assertEqual([r["page_1based"] for r in csv.DictReader(f)], ["1","2","1","2"])

    def test_independent_blank_and_range(self):
        result = correct(self.tracks, ["Ch1", "Ch3"], self.out, start=2, end=4,
                         settings=Settings(template="sample mean"))
        meta = json.loads((result/"motion.json").read_text())
        self.assertEqual(meta["transforms"]["Ch3"]["correlation_frame_count"], 2)
        self.assertEqual(meta["transforms"]["Ch1"]["correlation_frame_count"], 3)
        self.assertEqual(tifffile.imread(next(result.glob("*_Ch3_registered_*.tif"))).shape[0], 3)
        with next(result.glob("*_Ch3_registered_*_frames.csv")).open() as f:
            self.assertEqual(next(csv.DictReader(f))["acquisition_frame_1based"], "2")

    def test_reject_unverified_or_mismatched_shared(self):
        with self.assertRaisesRegex(ValueError, "index pairing"):
            correct(self.tracks, ["Ch2"], self.out, reference="Ch1")
        self.tracks[0].spacing = (1, 1)
        self.tracks[1].spacing = (2, 2)
        with self.assertRaisesRegex(ValueError, "calibration"):
            correct(self.tracks, ["Ch2"], self.out, reference="Ch1", index_pairing=True)
        self.assertFalse(self.out.exists())

    def test_pairing_confirmation_cannot_override_time_or_index_mismatch(self):
        source, target = self.tracks[:2]
        source.frames = [replace(f, time=i/400) for i, f in enumerate(source.frames)]
        target.frames = [replace(f, time=i/400 + 0.001) for i, f in enumerate(target.frames)]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            correct(self.tracks, ["Ch2"], self.out, reference="Ch1", index_pairing=True)
        target.frames = [replace(f, time=i/400, index=f.index+1) for i, f in enumerate(target.frames)]
        with self.assertRaisesRegex(ValueError, "frame mismatch"):
            correct(self.tracks, ["Ch2"], self.out, reference="Ch1", index_pairing=True)
        self.assertFalse(self.out.exists())

    @patch("neuro_motion_correction.app.messagebox")
    def test_run_specific_pairing_prompt(self, dialogs):
        app = App.__new__(App)
        app.root = None
        order_source = self.root / "acquisition.xml"
        order_source.touch()
        verified = [replace(t, spacing=(1., 1.), order_source=str(order_source),
                            frames=[replace(f, time=f.index / 400) for f in t.frames])
                    for t in self.tracks]
        jobs = [("complete", verified), ("generic TIFF", self.tracks)]
        self.assertEqual(app.check_shared_pairing(jobs, ["Ch2"], None), set())
        self.assertEqual(app.check_shared_pairing(jobs, ["Ch1"], "Ch1"), set())
        self.assertEqual(app.check_shared_pairing(jobs[:1], ["Ch2"], "Ch1"), set())
        dialogs.askyesno.assert_not_called()

        dialogs.askyesno.return_value = True
        self.assertEqual(app.check_shared_pairing(jobs, ["Ch2"], "Ch1"), {"generic TIFF"})
        detail = dialogs.askyesno.call_args.kwargs["detail"]
        self.assertIn("generic TIFF", detail)
        self.assertIn("Ch1 → Ch2", detail)
        self.assertIn("frame timestamps", detail)
        self.assertNotIn("complete", detail)
        dialogs.askyesno.return_value = False
        self.assertIsNone(app.check_shared_pairing(jobs, ["Ch2"], "Ch1"))
        self.assertEqual(dialogs.askyesno.call_count, 2)
        dialogs.showerror.assert_not_called()

    @patch("neuro_motion_correction.app.messagebox")
    def test_later_pairing_conflict_stops_shared_batch_before_processing(self, dialogs):
        app = App.__new__(App)
        app.root = None
        app.busy = False
        app.groups = {
            "first": {t.channel: t for t in self.tracks},
            "second": {t.channel: t for t in self.tracks},
        }
        app.groups["second"]["Ch3"] = replace(self.tracks[2], frames=self.tracks[2].frames[:-1])
        app.records = Mock()
        app.records.selection.return_value = tuple(app.groups)
        app.selected_trial = Mock(return_value=Mock(review_only=False, reference="Ch1", targets=("Ch2", "Ch3")))
        app.start = Mock()
        app.apply_trial()
        dialogs.askyesno.assert_not_called()
        dialogs.showerror.assert_called_once()
        reason = dialogs.showerror.call_args.args[1]
        for expected in ("second", "Ch1 → Ch3", "frame counts differ (4 and 3)"):
            self.assertIn(expected, reason)
        app.start.assert_not_called()
        with self.assertRaisesRegex(ValueError, "frame counts differ"):
            correct(app.groups["second"].values(), ["Ch2", "Ch3"], self.out, reference="Ch1")
        self.assertFalse(self.out.exists())

    def test_retired_methods_allow_review_only(self):
        folder = correct(self.tracks, ["Ch2"], self.out, reference="Ch1", index_pairing=True)
        path = folder / "motion.json"
        meta = json.loads(path.read_text())
        for method in ("rigid", "piecewise-rigid"):
            meta["settings"]["method"] = method
            path.write_text(json.dumps(meta))
            trial = Trial.load(path)
            self.assertTrue(trial.review_only)
            self.assertIn("review only", trial.method_label)
            with self.assertRaisesRegex(ValueError, "review only"):
                trial.apply(self.tracks, self.out)
            with self.assertRaisesRegex(ValueError, "Unavailable registration method"):
                correct(self.tracks, ["Ch1"], self.out, settings=trial.settings)

    def test_trial_reuses_settings_and_reestimates_full_recording(self):
        settings = Settings(template="first frame")
        pilot = correct(self.tracks, ["Ch2"], self.out, reference="Ch1", index_pairing=True,
                        start=2, end=3, settings=settings)
        trial = Trial.load(pilot / "motion.json")
        self.assertEqual(trial.span, "2–3")
        self.assertEqual(trial.targets, ("Ch2",))
        self.assertIn("→", trial.qc)
        raw = self.root / "another"
        raw.mkdir()
        shifts = [(0, 0), (-2, -3), (1, -2), (3, 1), (-1, 4)]
        for ch in (1, 2):
            sequence = np.stack([np.roll(self.ref * ch, delta, axis=(0, 1)) for delta in shifts])
            tifffile.imwrite(raw / f"another_Ch{ch}.tif", sequence, photometric="minisblack", metadata={"axes":"TYX"})
        tracks, errors = discover(raw)
        self.assertFalse(errors)
        with self.assertRaisesRegex(ValueError, "index pairing"):
            trial.apply(tracks, self.out)
        with self.assertRaisesRegex(ValueError, "Missing trial channel"):
            trial.apply([tracks[0]], self.out, index_pairing=True)
        self.trajectories.update({(t.name, t.channel): shifts for t in tracks})
        full = trial.apply(tracks, self.out, index_pairing=True)
        manifest = json.loads((full / "motion.json").read_text())
        self.assertEqual(manifest["settings_from_trial"], str(trial.path))
        self.assertEqual(manifest["selected_range"], [1, None])
        self.assertEqual(manifest["reference_channel"], "Ch1")
        self.assertEqual(manifest["transforms"]["Ch1"]["correlation_frame_count"], len(shifts))
        self.assertEqual(tifffile.imread(next(full.glob("*_Ch2_registered_*.tif"))).shape[0], len(shifts))

    def test_cancel(self):
        count = 0
        def stop():
            nonlocal count
            count += 1
            if count == 8:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            correct(self.tracks, ["Ch1"], self.out, cancel=stop)
        self.assertEqual(list(self.out.iterdir()), [])

if __name__ == "__main__":
    unittest.main()
