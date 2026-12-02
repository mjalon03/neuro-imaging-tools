"""Cache checksum-verified official model files for selected ROI detectors."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE = Path(os.environ.get("NEURO_ROI_HOME", Path(__file__).resolve().parents[1])) / ".backends"
MODELS = {
    "cellpose": [
        (
            "weights/cpsam",
            "https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam",
            "e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2",
        )
    ],
    "volpy": [
        (
            "weights/mrcnn_epoch_100.pt",
            "https://users.flatironinstitute.org/~neuro/caiman_downloadables/model/mrcnn_epoch_100.pt",
            "367f80d046396030a0b8c05cac9ece5d8b9e853b3a5388a1af84dce1d61817a2",
        ),
        (
            "torch/hub/checkpoints/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
            "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
            "73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e",
        ),
    ],
}


def fetch(relative, url, checksum):
    target = BASE / relative
    if relative.startswith("torch/") and os.getenv("TORCH_HOME"):
        target = Path(os.environ["TORCH_HOME"]).expanduser() / Path(relative).relative_to("torch")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == checksum:
                print("Verified", target.name)
                return
        raise ValueError(f"{target} has a different checksum. Move it before retrying.")
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        digest = hashlib.sha256()
        with urlopen(url, timeout=90) as source, tmp.open("wb") as dest:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                dest.write(block)
        if digest.hexdigest() != checksum:
            raise ValueError(
                f"The upstream download for {target.name} does not match the verified weights."
            )
        tmp.replace(target)
        print("Installed", target.name)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods", choices=tuple(MODELS), nargs="+")
    for method in cli.parse_args().methods:
        for model in MODELS[method]:
            fetch(*model)
