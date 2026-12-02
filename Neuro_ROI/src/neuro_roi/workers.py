"""Isolated worker entry points for the published detector implementations."""

from pathlib import Path
import json
import sys
from importlib.metadata import version

import numpy as np
from scipy import sparse
import tifffile


def save_rows(rows, names, shape):
    n = int(np.prod(shape))
    matrix = sparse.vstack(rows, format="csr") if rows else sparse.csr_matrix((0, n))
    sparse.save_npz("footprints.npz", matrix)
    Path("names.json").write_text(json.dumps(names))


def mask_row(mask):
    return sparse.csr_matrix(mask.reshape(1, -1))


def cellpose(p):
    from cellpose import models

    model = models.CellposeModel(gpu=False, pretrained_model=p["weights"])
    masks, *_ = model.eval(tifffile.imread("cellpose_input.tif"))
    tifffile.imwrite("cellpose_labels.tif", masks)
    ids = np.unique(masks[masks > 0])
    save_rows([mask_row(masks == i) for i in ids], [f"Cell {i}" for i in ids], masks.shape)


def suite2p(p):
    from suite2p import default_settings, run_s2p

    settings = default_settings()
    settings["run"]["do_registration"] = 0
    settings["fs"] = p["fps"]
    settings["detection"]["algorithm"] = "sparsery"
    db = dict(
        data_path=[str(Path(p["movie"]).parent)],
        tiff_list=[Path(p["movie"]).name],
        save_path0=str(Path.cwd()),
        nplanes=1,
        nchannels=1,
    )
    run_s2p(db=db, settings=settings)
    plane = Path("suite2p/plane0")
    stats = np.load(plane / "stat.npy", allow_pickle=True)  # produced by this run
    rows = []
    for stat in stats:
        idx = np.ravel_multi_index((stat["ypix"], stat["xpix"]), p["shape"])
        rows.append(
            sparse.csr_matrix((stat["lam"], (np.zeros_like(idx), idx)), shape=(1, np.prod(p["shape"])))
        )
    save_rows(rows, [f"Candidate {i + 1}" for i in range(len(rows))], p["shape"])


def cnmf(p):
    from caiman.source_extraction.cnmf.cnmf import CNMF
    from caiman.source_extraction.cnmf.params import CNMFParams

    model = CNMF(
        1,
        params=CNMFParams(
            params_dict=dict(
                fnames=[p["movie"]],
                fr=p["fps"],
                motion_correct=False,
                p=1,
                rf=24,
                stride=12,
                K=4,
                gSig=[4, 4],
            )
        ),
    )
    model.fit_file(motion_correct=False)
    model.save("cnmf.hdf5")
    # CaImAn flattens XY in Fortran order. Convert to our row-major display grid.
    a = model.estimates.A.tocsc()
    ids = np.arange(np.prod(p["shape"])).reshape(p["shape"], order="F").ravel()
    matrix = a[ids, :].T.tocsr()
    sparse.save_npz("footprints.npz", matrix)
    Path("names.json").write_text(json.dumps([f"Component {i + 1}" for i in range(matrix.shape[0])]))


def volpy(p):
    from caiman.summary_images import local_correlations_movie_offline, mean_image
    from caiman.source_extraction.volpy import utils as voltage_utils
    import caiman as cm

    # VolPy's official demo supplies a registered memory map to both summary functions.
    mmap = cm.save_memmap([p["movie"]], base_name=str(Path.cwd() / "voltage"), order="C")
    window = round(4 * p["fps"])
    img = mean_image(mmap, window=1000)
    corr = local_correlations_movie_offline(
        mmap,
        fr=p["fps"],
        window=window,
        stride=window,
        winSize_baseline=max(1, round(p["fps"])),
        remove_baseline=True,
        gaussian_blur=False,
    ).max(axis=0)

    def standardize(plane):
        if not np.isfinite(plane).all() or plane.std() == 0:
            raise ValueError("VolPy summary is constant or undefined. Inspect the movie and frame rate.")
        return (plane - plane.mean()) / plane.std()

    mean, corr = standardize(img), standardize(corr)
    summary = np.stack((mean, mean, corr), axis=-1).astype("float32")
    # Upstream squeezes away the instance axis for a single prediction. Restore
    # that axis before the unmodified size filter sees the official binary masks.
    infer = voltage_utils.mrcnn_inference

    def retain_instances(*args, **kwargs):
        scores, boxes, binary = infer(*args, **kwargs)
        if binary.ndim == 2 and len(boxes) == 1:
            binary = binary[None, :, :]
        return scores, boxes, binary

    voltage_utils.mrcnn_inference = retain_instances
    try:
        masks = voltage_utils.mrcnn_inference_pytorch(
            summary, [5, 22], p["weights"], display_result=False
        )
    finally:
        voltage_utils.mrcnn_inference = infer
    save_rows([mask_row(m) for m in masks], [f"Cell {i + 1}" for i in range(len(masks))], img.shape)


def main():
    p = json.loads(Path(sys.argv[1]).read_text())
    methods = {
        "Cellpose-SAM": (cellpose, "cellpose"),
        "Suite2p": (suite2p, "suite2p"),
        "CaImAn CNMF": (cnmf, "caiman"),
        "VolPy Mask R-CNN": (volpy, "caiman"),
    }
    fn, package = methods[p["method"]]
    Path("backend.json").write_text(json.dumps({package: version(package)}))
    fn(p)


if __name__ == "__main__":
    main()
