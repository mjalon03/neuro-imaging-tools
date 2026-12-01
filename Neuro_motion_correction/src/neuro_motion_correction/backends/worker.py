"""Standalone worker; compatible with the Python version of each upstream package."""
import hashlib
import importlib
from importlib.metadata import distribution
import json
from pathlib import Path

import numpy as np
import tifffile


def main():
    job = json.loads(Path("job.json").read_text())
    engine = job["engine"]
    module = importlib.import_module("engine_" + engine)
    movies = []
    for path in job["inputs"]:
        movie = tifffile.memmap(path, mode="r")
        movies.append(movie.reshape((-1, *movie.shape[-2:])))
    result = Path(job["result"])
    outputs = [np.lib.format.open_memmap("output-%d.npy" % i, mode="w+", dtype="float32",
                                        shape=m.shape) for i, m in enumerate(movies)]
    info = module.run(job, movies, outputs, result)
    for m in outputs:
        m.flush()
    if engine not in ("stackreg", "patchwarp"):
        estimator_modules = {
            "caiman": "caiman.motion_correction", "suite2p": "suite2p.registration.register",
            "sima": "sima.motion.hmm", "pyflowreg": "pyflowreg.motion_correction.compensate_arr",
        }
        estimator = importlib.import_module(estimator_modules[engine])
        info["estimator_source_sha256"] = hashlib.sha256(Path(estimator.__file__).read_bytes()).hexdigest()
        dist = distribution(engine)
        info["version"] = dist.version
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        if origin.get("vcs_info"):
            info["source_commit"] = origin["vcs_info"].get("commit_id")
    info.update(engine=engine, channels=job["channels"], settings=job["settings"])
    (result / "backend.json").write_text(json.dumps(info, indent=2))
    print("Registration complete.")


if __name__ == "__main__":
    main()
