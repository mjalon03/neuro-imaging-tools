"""Stage verified frame windows and run upstream engines outside the GUI process."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import tifffile
from neuro_processor.processing import frame_reader

from .catalog import interpreter, runtime_dir, missing_runtime
from ..registration import make_template


@contextmanager
def input_reader(track, frames, cache, previous, member):
    if previous is None:
        with frame_reader(track, cache) as read:
            yield read, track.shape
    else:
        directory, (ys, xs) = previous
        movie = np.load(directory / f"output-{member}.npy", mmap_mode="r")
        indices = {frame.index: i for i, frame in enumerate(frames)}
        yield lambda frame: movie[indices[frame.index], ys, xs], (ys.stop - ys.start, xs.stop - xs.start)


def run_engine(tracks, spans, channels, settings, scratch, result, cache, notify, cancel, *, previous=None):
    engine = settings.pipeline.engine
    missing = missing_runtime(engine)
    if missing:
        raise ValueError(f"{settings.pipeline.label} {missing}. See the optional backend setup in the README.")
    job = {"settings": asdict(settings), "engine": engine, "result": str(result),
           "inputs": [], "runtime_dir": str(runtime_dir().resolve()), "channels": channels}
    for n, ch in enumerate(channels):
        track = tracks[ch]
        frames = spans[ch]
        path = scratch / f"input-{n}.tif"
        notify(f"Staging {ch} for {settings.pipeline.label}")
        with input_reader(track, frames, cache, previous, n) as (read, shape):
            if n == 0 and settings.pipeline.uses_template:
                template, sampled = make_template(read, frames, settings, cancel)
                np.save(scratch / "reference.npy", template)
                job["template_acquisition_frames"] = sampled

            def planes():
                for frame in frames:
                    cancel()
                    yield np.ascontiguousarray(read(frame), dtype=np.float32)

            tifffile.imwrite(path, planes(), shape=(len(frames), *shape),
                             dtype="float32", photometric="minisblack", bigtiff=True,
                             metadata={"axes": "TYX"})
        job["inputs"].append(str(path))

    (scratch / "job.json").write_text(json.dumps(job), encoding="utf-8")
    notify(f"Running {settings.pipeline.label}")
    command = [interpreter(engine), str(Path(__file__).with_name("worker.py"))]
    with (scratch / "engine.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=scratch, stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, CAIMAN_TEMP=str(scratch), MPLBACKEND="Agg"),
                                   start_new_session=os.name != "nt")
        try:
            while process.poll() is None:
                cancel()
                time.sleep(0.12)
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if process.returncode:
        with (scratch / "engine.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - 3500))
            tail = log.read().decode(errors="replace")
        raise ValueError(f"{settings.pipeline.label} stopped.\n{tail.strip()}")
    return json.loads((result / "backend.json").read_text())
