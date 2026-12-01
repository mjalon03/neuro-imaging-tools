import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import tifffile

from neuro_processor.catalog import PageCache, discover, discover_files, discover_inputs
from neuro_processor.processing import PRODUCTS, bigtiff, image_bytes, plan, run


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.raw = self.root / "source"
        self.raw.mkdir()
        self.stack = np.random.default_rng(42).integers(-20, 100, (7, 4, 6), dtype="int16")
        self.stack[:, 1, 3] = 4
        for part, block in enumerate((self.stack[:3], self.stack[3:]), 1):
            tifffile.imwrite(self.raw / f"sample_Ch1_part{part}.tif", block, photometric="minisblack",
                             imagej=True, metadata={"axes":"TYX", "unit":"um", "finterval":0.25},
                             resolution=(2, 4))

    def test_movie_requires_multiple_imported_chunks_per_channel(self):
        tifffile.imwrite(self.raw / "sample_Ch2.tif", self.stack, photometric="minisblack")
        tracks, errors = discover(self.raw)
        self.assertFalse(errors)
        multi, single = sorted(tracks, key=lambda t: t.channel)
        self.assertEqual((multi.chunk_count, single.chunk_count), (2, 1))
        with self.assertRaisesRegex(ValueError, "multiple TIFF chunks"):
            plan([single], 1, None, ["movie"])
        self.assertEqual([j.track.channel for j in plan(tracks, 1, None, ["movie"])], ["Ch1"])
        products = ("movie", "mean")
        jobs = plan(tracks, 1, None, products)
        single_job = next(job for job in jobs if job.track is single)
        self.assertEqual(image_bytes(single_job, products), image_bytes(single_job, ["mean"]))
        output = run(jobs, products, self.root / "out")
        self.assertEqual(sorted(p.name for p in output.rglob("*.tif")),
                         ["sample_Ch1_unknown_mean.tif", "sample_Ch1_unknown_movie.tif", "sample_Ch2_unknown_mean.tif"])

    def test_mean_from_legacy_registered_movie_retains_recording_and_method_order(self):
        registered = self.root / "motion-output"
        registered.mkdir()
        path = registered / "Ch2_registered.tif"
        tifffile.imwrite(path, self.stack, photometric="minisblack")
        (registered / "map.csv").write_text("source_tiff\n/archive/Recording-003.tif\n")
        (registered / "motion.json").write_text(json.dumps({
            "format": "neuro-imaging-tools.motion", "version": 2, "recording": "Recording-003_Cycle00001",
            "stage_settings": [{"method": "caiman-rigid"}, {"method": "caiman-piecewise"}],
            "channels": [{"movie": path.name, "frame_map": "map.csv", "channel": "Ch2"}]}))
        tracks, errors = discover(registered)
        self.assertFalse(errors)
        destination = run(plan(tracks, 1, None, ("mean",)), ("mean",), self.root/"out", stage="raw")
        manifest = json.loads((destination/"neuro_processor_run.json").read_text())
        entry, = manifest["channels"]
        self.assertEqual(entry["recording"], "Recording-003")
        self.assertEqual(entry["source_stage"], "registered")
        name = "Recording-003_Ch2_registered_caiman-rigid_caiman-piecewise_mean.tif"
        self.assertEqual(entry["outputs"], [name])
        np.testing.assert_allclose(tifffile.imread(destination/entry["directory"]/name), self.stack.mean(axis=0))

    def test_range_across_chunks(self):
        tracks, errors = discover(self.raw)
        self.assertEqual(errors, [])
        track, = tracks
        self.assertEqual((track.channel, track.spacing, track.fps), ("Ch1", (0.5, 0.25), 4.0))
        dest = run(plan(tracks, 2, 6, PRODUCTS), PRODUCTS, self.raw)
        manifest = json.loads((dest / "neuro_processor_run.json").read_text())
        record, = manifest["channels"]
        self.assertEqual(record["movie_readback_frames_1based"], [1, 2, 3, 5])
        out = dest / record["directory"]
        data = self.stack[1:6]
        expected = {"movie":data, "mean":data.mean(0), "sd":data.std(0), "max":data.max(0)}
        corr = np.full(data.shape[1:], np.nan)
        for y, x in np.ndindex(corr.shape):
            pixel = data[:, y, x]
            neighbors = [data[:, j, i] for j in range(max(y-1, 0), min(y+2, 4))
                         for i in range(max(x-1, 0), min(x+2, 6)) if (j, i)!=(y, x) and data[:, j, i].std()]
            if neighbors and pixel.std():
                corr[y, x] = np.mean([np.corrcoef(pixel, neighbor)[0, 1] for neighbor in neighbors])
        expected["localcorr"] = corr
        for product, array in expected.items():
            with tifffile.TiffFile(next(out.glob(f"*_{product}.tif"))) as tif:
                np.testing.assert_allclose(tif.asarray(), array, rtol=1e-6, atol=1e-7, equal_nan=True)
                self.assertIn('PhysicalSizeY="0.25"', tif.ome_metadata)
        with (out / record["frame_table"]).open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["physical_page_1based"]) for r in rows], [2, 3, 1, 2, 3])
        self.assertEqual(rows[0]["time_seconds"], "0.25")
        self.assertEqual(len(discover(self.raw)[0]), 1)

    def test_cancel_and_reprocess(self):
        tracks, _ = discover(self.raw)
        dest = self.root / "out"
        calls = 0
        def cancel():
            nonlocal calls
            calls += 1
            if calls == 4:
                raise InterruptedError
        jobs = plan(tracks, 1, None, ("movie",))
        with self.assertRaises(InterruptedError):
            run(jobs, ("movie",), dest, cancel=cancel)
        self.assertEqual(list(dest.iterdir()), [])
        first = run(jobs, ("movie",), dest)
        second = run(jobs, ("movie",), dest)
        self.assertNotEqual(first, second)
        self.assertTrue(bigtiff(9607*512*512*2, 9607))

    def test_reuse_index_and_detect_replaced_input(self):
        files = PageCache()
        self.addCleanup(files.close)
        tracks, errors = discover(self.raw, cache=files)
        self.assertFalse(errors)
        first = tracks[0].frames[0].path
        handle = files.open(first)
        jobs = plan(tracks, 2, 5, ("mean",))
        run(jobs, ("mean",), self.root/"out", cache=files)
        self.assertIs(handle, files.open(first))
        files.close()
        replaced = self.raw/"replacement.tif"
        tifffile.imwrite(replaced, self.stack, photometric="minisblack")
        replaced.replace(first)
        with self.assertRaisesRegex(ValueError, "changed since the scan"):
            run(jobs, ("mean",), self.root/"out", cache=files)

    def test_bad_range_and_chunk_gap(self):
        tracks, _ = discover(self.raw)
        with self.assertRaises(ValueError):
            plan(tracks, 1, 8, PRODUCTS)
        (self.raw/"sample_Ch1_part2.tif").rename(self.raw/"sample_Ch1_part3.tif")
        tracks, errors = discover(self.raw)
        self.assertFalse(tracks)
        self.assertIn("Missing or duplicate", errors[0])

    def test_mixed_folder_batch_skips_overlaps_and_keeps_file_scope(self):
        nested = self.raw / "nested"
        nested.mkdir()
        loose = self.root / "loose"
        loose.mkdir()
        second = self.root / "another recording"
        second.mkdir()
        for path in (nested/"nested.tif", second/"second.tif", loose/"chosen.tif", loose/"skip.tif"):
            tifffile.imwrite(path, self.stack[0], photometric="minisblack")
        (tracks, errors), _ = discover_inputs([self.raw, nested, nested/"nested.tif", second, loose/"chosen.tif"])
        self.assertFalse(errors)
        self.assertCountEqual([t.name for t in tracks], ["sample", "nested", "second", "chosen"])

    def test_selected_files_group_order_and_ignore_siblings(self):
        other = self.raw / "another_Ch2.tif"
        tifffile.imwrite(other, self.stack[:2], photometric="minisblack")
        first, second = sorted(self.raw.glob("sample*.tif"))
        (self.raw / "sample_Ch1_part3.tif").write_bytes(b"unselected")
        tracks, errors = discover_files([second, other, first, second])
        self.assertFalse(errors)
        self.assertEqual(len(tracks), 2)
        sample = next(t for t in tracks if t.name == "sample")
        self.assertEqual([f.path for f in sample.frames], [first]*3 + [second]*4)

    def test_selected_prairie_chunk_preserves_acquisition_indices(self):
        first = self.raw / "trial_Cycle00001_Ch2_000001.ome.tif"
        second = self.raw / "trial_Cycle00001_Ch2_000002.ome.tif"
        tifffile.imwrite(second, self.stack[:2], photometric="minisblack")
        xml = self.raw / "trial.xml"
        refs = []
        for i, source in enumerate((first, first, second, second), 1):
            refs.append(f'<Frame index="{i}" relativeTime="{i / 10}">'
                        f'<File channel="1" filename="unselected.tif" page="{i}"/>'
                        f'<File channel="2" filename="{source.name}" page="{1 + (i-1) % 2}"/></Frame>')
        xml.write_text('<PVScan><Sequence cycle="1" type="TSeries Timed Element">'
                       + ''.join(refs) + '</Sequence></PVScan>')
        tracks, errors = discover_files([second])
        self.assertFalse(errors)
        track, = tracks
        self.assertEqual(track.channel, "Ch2")
        self.assertEqual(track.acquisition_count, 4)
        self.assertEqual([(f.index, f.time) for f in track.frames], [(3, 0.3), (4, 0.4)])
        self.assertEqual(set(track.source_signatures), {second, xml})

    def test_single_frame_export(self):
        tracks, _ = discover(self.raw)
        products = ("movie", "mean", "sd")
        dest = run(plan(tracks, 3, 3, products), products, self.root/"out")
        with tifffile.TiffFile(next(dest.rglob("*_movie.tif"))) as tif:
            np.testing.assert_array_equal(tif.pages[0].asarray(), self.stack[2])

    def test_streamed_bigtiff(self):
        tracks, _ = discover(self.raw)
        products = ("movie",)
        with patch("neuro_processor.processing.bigtiff", return_value=True):
            output = run(plan(tracks, 1, None, products), products, self.root/"out")
        with tifffile.TiffFile(next(output.rglob("*_movie.tif"))) as tif:
            self.assertTrue(tif.is_bigtiff)
            self.assertIn('TimeIncrement="0.25"', tif.ome_metadata)
            np.testing.assert_array_equal(tif.asarray(), self.stack)

    def test_ome_timestamp_and_axes(self):
        tifffile.imwrite(self.raw/"time.ome.tif", self.stack[:3], photometric="minisblack",
                         metadata={"axes":"TYX", "Plane":{"DeltaT":[0, 11, 29], "DeltaTUnit":["ms"]*3}})
        tifffile.imwrite(self.raw/"depth.ome.tif", self.stack[:3], photometric="minisblack",
                         metadata={"axes":"ZYX"})
        tracks, errors = discover(self.raw)
        track = next(t for t in tracks if t.name == "time")
        np.testing.assert_allclose([f.time for f in track.frames], [0, 0.011, 0.029])
        self.assertFalse(any(t.name == "depth" for t in tracks))
        self.assertTrue(any("depth" in e for e in errors))

    def test_consolidated_prairieview_and_calibration_override(self):
        stack = self.raw/"voltage.tif"
        labels = ["frame1.tif", "frame2.tif"]
        tifffile.imwrite(stack, self.stack[:2], imagej=True, photometric="minisblack",
                         metadata={"axes":"ZYX", "Labels":labels})
        xml = self.raw/"voltage.xml"
        def calibration(x):
            return f'<PVStateShard><PVStateValue key="micronsPerPixel"><IndexedValue index="XAxis" value="{x}"/></PVStateValue></PVStateShard>'
        frames = "".join(f'<Frame index="{i}" relativeTime="{i/423}">{calibration(0.5)}'
                         f'<File channel="2" filename="{label}"/></Frame>'
                         for i, label in enumerate(labels, 1))
        xml.write_text(f'<PVScan>{calibration(1)}<Sequence cycle="1" type="TSeries Timed Element">{frames}</Sequence></PVScan>')
        tracks, errors = discover(self.raw)
        self.assertFalse(errors)
        track = next(t for t in tracks if t.channel == "Ch2")
        self.assertEqual(track.spacing, (0.5, None))
        self.assertAlmostEqual(track.fps, 423)
        self.assertEqual([f.path for f in track.frames], [stack, stack])
        xml.write_text(xml.read_text().replace("frame2.tif", "unmatched.tif"))
        tracks, errors = discover(self.raw)
        self.assertTrue(any("label mismatch" in e for e in errors))
        self.assertFalse(any(t.channel == "Ch2" for t in tracks))

    def test_xml_validation(self):
        path = self.raw/"trial_Cycle00001_Ch1_000001.ome.tif"
        tifffile.imwrite(path, self.stack[:2], photometric="minisblack")
        xml = self.raw/"trial.xml"
        def write(second_page):
            xml.write_text(f"""<PVScan><Sequence cycle="1" type="TSeries Timed Element">
            <Frame index="1" relativeTime="0"><File filename="{path.name}" channel="1" page="1"/></Frame>
            <Frame index="2" relativeTime="0.03"><File filename="{path.name}" channel="1" page="{second_page}"/></Frame>
            </Sequence></PVScan>""")
        write(2)
        tracks, errors = discover(self.raw)
        self.assertFalse(errors)
        track = next(t for t in tracks if t.order_source == str(xml))
        self.assertEqual(track.frames[1].time, 0.03)
        write(1)
        tracks, errors = discover(self.raw)
        self.assertIn("Duplicate page", errors[0])
        self.assertFalse(any(t.name.startswith("trial") for t in tracks))


if __name__ == "__main__":
    unittest.main()
