# Neuro ROI

A desktop application for detecting and reviewing neuronal ROIs in planar fluorescence recordings. Open a channel or a quantitative projection, run a calcium or voltage detector, then reopen, compare, curate and export results. Each run gets its own directory.

## Start the app

On the lab Mac, double-click **Neuro ROI.app** in the main neuro-imaging-tools folder. From a terminal in Neuro_ROI, run `.venv/bin/neuro-roi`. The launcher and downloaded models are local.

For a new installation, use Python 3.11 or newer with Tk support and install the sibling tools in the same checkout. The GUI uses Neuro_processor to identify recordings and frames, and Neuro_visualizer for its window style.

```sh
# From neuro-imaging-tools/Neuro_ROI on macOS or Linux
python3 -m venv .venv
.venv/bin/python -m pip install -e ../Neuro_processor -e ../Neuro_visualizer -e .
.venv/bin/neuro-roi
```

On Windows use `py -3 -m venv .venv`, then `.venv\Scripts\python -m pip install -e ../Neuro_processor -e ../Neuro_visualizer -e .` and `.venv\Scripts\neuro-roi.exe`. The native integrations here were exercised on macOS.

## First use

1. Click **Add recordings…** and select TIFFs or recording folders. Select the channel row. For neuronal calcium in 007/008 choose Ch1. Inputs can be registered or raw. Choose the registered source when movement would confound segmentation.
2. In **Edit → Detect** choose the imaging type, method and inclusive frame interval. A quantitative mean TIFF supports Cellpose-SAM. Movie-based methods require ordered time frames. For a large movie, start with a representative interval. Check the Hz value against acquisition timing.
3. Run the method and choose an output directory. The status line reports preparation and backend activity. **Review** lists the detected regions. A folder containing `job.json` can be reopened via **Open saved result…**. A partial or failed run reports its status and retains the backend log.
4. Select an ROI in the list or click the image to inspect its contour. Repeated clicks cycle through overlapping regions. Accept, reject or mark it uncertain. **Show raw fluorescence trace** calculates a weighted mean on the original finite pixels. **Save trace CSV…** includes frame identity, available timestamps and per-frame valid-pixel coverage. Click its trace to jump to a source frame. Add the original recording to the library when reopening a run to access source frames and traces.
5. **Compare sets…** overlays two results from the same source and interval over their common field. Green and magenta show the boundaries, white their agreement. Click again to exit. **View** expands the image and **Edit** restores the inspector.

## Official backends

| Method | Implementation and result |
| --- | --- |
| **Cellpose-SAM** | Cellpose 4.2.1.1, original `cpsam` checkpoint, `CellposeModel.eval` on the quantitative mean. Produces instance labels. [Cellpose](https://github.com/MouseLand/cellpose) |
| **Suite2p** | Suite2p 1.1.0 `run_s2p` with functional `sparsery` detection and registration disabled. All proposed ROIs appear for review. Original `stat.npy`, classification, fluorescence, and neuropil outputs are in the suite2p folder. [Suite2p](https://github.com/MouseLand/suite2p) |
| **CaImAn CNMF** | CaImAn 1.13.2 `CNMF.fit_file` on the selected movie. App starting parameters are p=1, rf=24, stride=12, K=4, gSig=[4,4]. Saves the native model and separate weighted components that may overlap. [CaImAn](https://github.com/flatironinstitute/CaImAn) |
| **VolPy Mask R-CNN** | Uses CaImAn 1.13.2’s official voltage notebook summary (mean, mean, local correlation), PyTorch detector and supplied weights. The sampling rate sets the four-second correlation window, rounded to frames. The official size filter is 5–22 pixels as specified in the notebook. The adapter restores a missing singleton axis for one proposal before the original size filter. This workflow outputs masks. [Official voltage notebook](https://github.com/flatironinstitute/CaImAn/blob/main/demos/notebooks/demo_pipeline_voltage_imaging.ipynb) |

## Install the backends on another computer

The GUI and detectors install separately. The app looks under `.backends/suite2p` and `.backends/caiman` in this tool or the sibling Neuro_motion_correction tool. To use another location, set the interpreter paths below.

| Method | Detector environment | Additional model files |
| --- | --- | --- |
| Suite2p | Suite2p 1.1.0 | The classifier ships with Suite2p. |
| Cellpose-SAM | Cellpose 4.2.1.1 in the Suite2p environment | Original `cpsam` checkpoint (about 1.1 GiB). |
| CaImAn CNMF | CaImAn 1.13.2 | The configured CNMF workflow fits components from the input movie. |
| VolPy Mask R-CNN | CaImAn 1.13.2, PyTorch and torchvision | VolPy checkpoint (175 MiB) and torchvision COCO checkpoint (177 MiB). |

Set `NEURO_ROI_SUITE2P_PYTHON` and `NEURO_ROI_CAIMAN_PYTHON` to the respective Python executables. From Neuro_ROI, use the command below to fetch the two pretrained detectors’ official model files or verify an existing cache. You can also specify just `cellpose` or `volpy`.

```sh
.venv/bin/python scripts/get_models.py cellpose volpy
```

The downloader checks each file’s SHA-256 digest. The default weights directory is `.backends/weights`, and torchvision uses `.backends/torch` or `TORCH_HOME` if set. To supply an existing detector checkpoint, use `NEURO_ROI_CELLPOSE_WEIGHTS` or `NEURO_ROI_VOLPY_WEIGHTS`. For alternate installation layouts set `NEURO_ROI_HOME` to the directory containing `.backends`.

## Data and display

The acquisition TIFFs are opened read-only. Every run records the chosen source, channel, signatures, frame interval, crop and method in `job.json`, and the exact source path/page/timestamp for each input frame in `frames.csv`. Native outputs, display masks, and human review decisions are kept separately. Automatic movie workflows stage one channel in a run-local input folder. Allow disk space for this and any backend-generated movie files.

The mean projection and the ROI fluorescence trace ignore missing samples and retain coverage. Automatic detection uses a rectangle finite across the selected frames. On input with undocumented finite border fills the app cannot infer which pixels were acquired. The app maps displayed outlines back to the source grid. Preview contrast is linear from the 1st to the 99.8th percentile and missing pixels are gray-blue. These display settings do not affect detector input.

A trial on a short clip verifies execution. Accuracy, cell identity, and responses to the grating stimulus require independent review on the actual recordings.

## Local validation

Run `.venv/bin/python -m unittest discover -s tests` for the workflow checks. To verify installation on a new machine, run each desired detector on a representative test input, reopen its result, and check the footprints against the source. Each run saves its package version in `backend.json`.

On the lab Mac, all four workers completed with outbound Python network connections blocked, and their results reopened. Suite2p returned 3 candidates and CNMF returned 6 on the same 640-frame synthetic calcium movie. Cellpose-SAM returned 82 on the 007 Ch1 mean image. VolPy returned 1 on a 2,177-frame clip from the 003 voltage recording. These are execution checks on specific inputs.
