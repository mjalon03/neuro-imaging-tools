import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import numpy as np
import tifffile
from engine_fixture import staged_motion
from neuro_processor.catalog import PageCache, discover
from neuro_motion_correction.evaluation import measure_window, open_comparisons, transient_metrics
from neuro_motion_correction.preview import display_pair, project_pair
from neuro_motion_correction.pipeline import correct
from neuro_motion_correction.registration import Settings


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        raw = self.root / "raw"
        raw.mkdir()
        rng = np.random.default_rng(3)
        ref = rng.normal(size=(22, 32)).astype("float32")
        self.shifts = [0, 1, 2, 3, 1]
        self.source = np.stack([np.roll(ref, dx, axis=1) for dx in self.shifts])
        for ch in (1, 2):
            tifffile.imwrite(raw / f"record_Ch{ch}.tif", ch*self.source, photometric="minisblack",
                             metadata={"axes": "TYX"})
        self.tracks, errors = discover(raw)
        self.assertFalse(errors)
        for tr in self.tracks:
            tr.spacing = (0.75, 1.5)
        self.cache = PageCache()
        self.addCleanup(self.cache.close)
        self.trajectories = {(t.name, t.channel): [(0, x) for x in self.shifts] for t in self.tracks}
        engine = staged_motion(self.trajectories)
        engine.start()
        self.addCleanup(engine.stop)
        self.paths = [
            correct(self.tracks, ["Ch1", "Ch2"], self.root / "out", reference=ch,
                    settings=Settings(template="first frame"), start=start, end=end,
                    index_pairing=True) / "motion.json"
            for ch, start, end in [("Ch1", 1, 4), ("Ch2", 2, 5)]
        ]

    def test_preview_of_partial_two_channel_trial(self):
        model = open_comparisons([self.paths[1]], self.cache, only_channel="Ch2")["Ch2"]
        self.assertEqual(model.ids, [2, 3, 4, 5])
        products = {"mean", "sd", "max", "localcorr"}
        maps = project_pair(model, self.cache, products, Event(), lambda n, total: None)
        corrected_pages = [model.read(self.cache, i)[0][1] for i in model.ids]
        valid = np.isfinite(corrected_pages).all(axis=0)
        self.assertFalse(valid.all())
        for i, stack in enumerate((2 * self.source[1:], np.stack(corrected_pages))):
            for name, reduce in (("mean", np.mean), ("sd", np.std), ("max", np.max)):
                result = maps[name][i]
                np.testing.assert_allclose(result[valid], reduce(stack[:, valid], axis=0), atol=1e-6)
                self.assertTrue(np.isnan(result[~valid]).all())
        # Independent calculation for the 8-neighbor temporal correlation at one raw pixel.
        raw = self.source[1:]
        neighbors = [np.corrcoef(raw[:, 10, 10], raw[:, 10+dy, 10+dx])[0, 1]
                     for dy in [-1, 0, 1] for dx in [-1, 0, 1] if (dy, dx) != (0, 0)]
        self.assertAlmostEqual(maps["localcorr"][0][10, 10], np.mean(neighbors), places=6)
        stop = Event()
        stop.set()
        self.assertIsNone(project_pair(model, self.cache, products, stop, lambda *args: None))

    def test_shared_preview_levels_and_undefined_pixels(self):
        raw = np.array([[0., 1.], [2., np.nan]])
        corrected = np.array([[1., 1.], [1., 99.]])
        images, low, high = display_pair((raw, corrected), "mean")
        np.testing.assert_allclose([low, high], np.percentile([0, 1, 2, 1, 1, 1], [1, 99.8]))
        self.assertEqual(images[0].getpixel((1, 0)), images[1].getpixel((0, 0)))
        self.assertEqual(images[0].getpixel((1, 1)), images[1].getpixel((1, 1)))
        _, low, high = display_pair((raw, corrected), "localcorr")
        self.assertEqual((low, high), (-1., 1.))
        with self.assertRaisesRegex(ValueError, "No pixels"):
            display_pair((np.full_like(raw, np.nan), corrected), "localcorr")

    def test_native_matched_frames_and_different_anchor_origins(self):
        reviews = open_comparisons(self.paths, self.cache, self.tracks)
        self.assertEqual(set(reviews), {"Ch1", "Ch2"})
        review = reviews["Ch2"]
        self.assertEqual(review.ids, [2, 3, 4])
        planes, mask = review.read(self.cache, 3)
        np.testing.assert_allclose(planes[0], 2*self.source[2])
        self.assertFalse(mask.all())
        # The second trial uses a different first-frame template, so its anchor is shifted.
        raw, a, b = [m.key for m in review.movies]
        for i in (2, 3, 4):
            for key, x in [(raw, 10+self.shifts[i-1]), (a, 10), (b, 11)]:
                review.points["junction", i, key] = (x, 7)
        stats, errors = review.summarize()
        self.assertEqual(stats[0]["paired"], 2)
        np.testing.assert_allclose(stats[0]["median_p95_um"], [1.125, 1.4625])
        np.testing.assert_allclose(stats[2]["median_p95_px"], [0, 0])
        self.assertEqual(len(errors), 6)
        review.points["junction", 4, a] = None
        stats, _ = review.summarize()
        self.assertEqual([row["paired"] for row in stats], [1, 1, 1])
        self.assertEqual(stats[1]["marked_missing"], 1)
        other = open_comparisons(self.paths, self.cache, self.tracks)["Ch2"]
        other.restore(json.loads(json.dumps(review.report())), self.cache)
        self.assertEqual(review.points, other.points)

    def test_external_crop_dropped_frames_valid_roi_and_unknown_units(self):
        review = open_comparisons([], self.cache, self.tracks)["Ch1"]
        external = self.root / "external.tif"
        ids = [1, 3, 5]
        out = self.source[np.array(ids)-1, 3:20, 4:27].copy()
        out[1, 5, 6] = np.nan
        tifffile.imwrite(external, out, photometric="minisblack", metadata={"axes":"TYX"})
        mask = np.ones(out.shape[1:], np.uint8)
        mask[0] = 0
        mask_path = self.root / "valid.tif"
        tifffile.imwrite(mask_path, mask)
        mapping = self.root / "frames.csv"
        mapping.write_text("acquisition_frame_1based\n1\n3\n5\n")
        review.add_external(self.cache, external, 1, (3,4), mask_path, mapping)
        self.assertEqual(review.ids, ids)
        planes, common = review.read(self.cache, 3)
        self.assertFalse(common[8,10])
        self.assertFalse(common[3,5])
        self.assertEqual(planes[1][10,11], planes[0][10,11])
        for m in review.movies:
            review.points["cell", 1, m.key] = (11,8)
        rows = [r for chunk in measure_window(review,self.cache,ids,"cell",2) if chunk for r in chunk]
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["roi_pixels"] for r in rows}, {12})
        for left, right in zip(rows[::2], rows[1::2]):
            self.assertAlmostEqual(left["mean_fluorescence"], right["mean_fluorescence"])
            self.assertAlmostEqual(left["correlation_to_anchor"], right["correlation_to_anchor"])
        review.spacing = (None, None)
        for m in review.movies:
            review.points["cell",3,m.key] = (12,8)
        self.assertEqual(review.summarize()[0][0]["median_p95_um"], [None,None])
        with self.assertRaisesRegex(ValueError, "already"):
            review.add_external(self.cache, external, 1, (3,4), mask_path, mapping)

    def test_transient_polarity_subframe_crossings_and_incomplete_peak(self):
        rows = [dict(acquisition_frame=i+1, time_seconds=i*0.002, mean_fluorescence=v)
                for i,v in enumerate([10, 10, 9, 6, 9, 10])]
        metrics = transient_metrics(rows, 2, "negative")
        self.assertEqual(metrics["peak_change_f"], -4)
        self.assertEqual(metrics["peak_frame"], 4)
        self.assertAlmostEqual(metrics["half_rise_frame"], 3+1/3)
        self.assertAlmostEqual(metrics["width_frames"], 4/3)
        self.assertAlmostEqual(metrics["width_ms"], 8/3)
        self.assertIsNone(transient_metrics(rows[:4], 2, "negative")["width_frames"])
        self.assertIsNone(transient_metrics(rows[:2]+rows[3:], 2, "negative")["width_frames"])

    def test_signal_only_motion_stress_case(self):
        # Anatomy is stationary. Only the bright functional peak propagates.
        y,x = np.mgrid[:80,:96]
        anatomy = 10 + np.exp(-((x-24)**2+(y-20)**2)/12)
        def functional(dx):
            return (anatomy + 6*np.exp(-((x-48-dx)**2+(y-44)**2)/18)).astype("float32")
        folder = self.root / "wave"
        folder.mkdir()
        tifffile.imwrite(folder/"wave_Ch1.tif", np.stack([anatomy]*2).astype("float32"),
                         photometric="minisblack", metadata={"axes":"TYX"})
        tifffile.imwrite(folder/"wave_Ch2.tif", np.stack([functional(0), functional(4)]),
                         photometric="minisblack", metadata={"axes":"TYX"})
        tracks,_ = discover(folder)
        for t in tracks:
            self.trajectories[(t.name, t.channel)] = [(0, 0), (0, 4 if t.channel == "Ch2" else 0)]
        paths = [correct(tracks, ["Ch2"], self.root/"outputs", reference=ch, index_pairing=True,
                         settings=Settings(template="first frame"))/"motion.json" for ch in ("Ch1","Ch2")]
        comp = open_comparisons(paths,self.cache)["Ch2"]
        for i in comp.ids:
            frames,_ = comp.read(self.cache, i)
            for m,frame in zip(comp.movies,frames):
                # Locate the independently specified anatomy in its own small patch.
                yy,xx = np.unravel_index(np.nanargmax(frame[12:29,14:34]),(17,20))
                comp.points["anatomy",i,m.key] = (float(14+xx),float(12+yy))
        stats,_ = comp.summarize()
        self.assertEqual(stats[1]["median_p95_px"][0], 0)
        self.assertGreater(stats[2]["median_p95_px"][0], 3)

    def test_reject_mismatched_raw_pages_and_acquisitions(self):
        meta = json.loads(self.paths[1].read_text())
        path = self.paths[1].parent / meta["channels"][0]["frame_map"]
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0]["page_1based"] = "1"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            open_comparisons(self.paths, self.cache)
        meta["recording"] = "different"
        self.paths[1].write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "single acquisition"):
            open_comparisons(self.paths, self.cache)
