"""Headless bridge to the original Fiji StackReg and TurboReg Java classes."""
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
from scipy.ndimage import affine_transform


def run(job, movies, outputs, result):
    root = Path(job["runtime_dir"]) / "stackreg"
    fiji = Path(os.environ.get("FIJI_HOME", "/Applications/Fiji"))
    jars = list((fiji / "jars").glob("ij-1*.jar"))
    java = os.environ.get("NEURO_STACKREG_JAVA") or next(
        (str(p) for p in (fiji / "java").rglob("bin/java")), shutil.which("java"))
    cp = os.environ.get("NEURO_STACKREG_CLASSPATH") or os.pathsep.join(map(str, [*jars, root, root / "*", fiji / "plugins" / "*"]))
    if not java:
        raise ValueError("StackReg requires Java 11+ and ImageJ, StackReg and TurboReg on the classpath.")
    src = movies[0]
    # Keep plugin temp TIFFs isolated, including between concurrent runs. Upstream
    # tokenizes macro arguments on spaces, so use the relative working directory.
    command = [java, "-Djava.awt.headless=true", "-Djava.io.tmpdir=.", "-cp", cp,
               str(Path(__file__).with_name("StackRegBridge.java")), job["inputs"][0],
               *map(str, src.shape), str(src.offset)]
    subprocess.run(command, check=True)
    mats = np.loadtxt("stackreg.csv", delimiter=",").reshape(-1,3,3)
    if len(mats) != len(src) or not np.isfinite(mats).all():
        raise ValueError("StackReg returned incomplete rigid-body matrices.")
    np.save(result / "output_to_input_xy.npy", mats)
    np.save(result / "reference.npy", src[0])
    for i, m in enumerate(mats):
        for movie, out in zip(movies, outputs):
            out[i] = affine_transform(movie[i], m[:2,:2][::-1,::-1], offset=m[:2,2][::-1],
                                      order=1, mode="constant", cval=np.nan)
    hashes = dict(line.split() for line in Path("plugin-hashes.txt").read_text().splitlines())
    return {"plugin_class_sha256": hashes, "entry_point": "StackReg_.registerSlice (rigid body), TurboReg_", "template": "first slice, sequential alignment",
            "replay": "native cumulative rigid-body matrix, float32 bilinear"}
