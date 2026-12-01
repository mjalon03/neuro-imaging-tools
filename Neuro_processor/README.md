# Neuro_processor

Prepare channel-separated fluorescence movies and quantitative summary TIFFs on your computer. Select recording folders, individual TIFF files or both, inspect its channels and chunk order, then export continuous movies, summary images, or both. You can generate projections directly from the original chunks.

## Installation

Use Python 3.11 or newer with Tkinter. Test Tk with `python3 -m tkinter` on macOS/Linux or `py -3 -m tkinter` on Windows. The command should open a small test window. A Python distribution with Tk support is required for the desktop app.

From this **Neuro_processor** folder, create its own environment and install the tool.

**macOS / Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/neuro-process
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\neuro-process.exe
```

For subsequent sessions run the last command. Append a quoted recording or parent folder to scan it at launch. Setup installs NumPy and tifffile, plus the Cocoa bindings for the native file picker on macOS. For TIFFs that need optional compression codecs, use `pip install ".[codecs]"` with the same environment's Python. Fiji and MATLAB are optional external applications. Processing works independently of the viewer.

## First recording

1. Click **Add recordings…**. On macOS, the standard Open dialog lets you select folders and TIFF files together. Use the Finder sidebar to browse drives, Command-click individual items or Shift-click a range, then click **Open**. On Windows/Linux, use **Location**, Control-click the items, then click **Add selected**. Folder imports include recordings in subfolders. Recognized chunks are grouped in acquisition order, and adding more chunks extends the corresponding channel. Keep the matching PrairieView XML beside the TIFFs to preserve original frame numbers and times. The table lists one row per recording, cycle and channel. Separate acquisitions of the same field of view stay separate. Select a row and choose **Inspect selected channel** to see its source, data type and ordered page ranges. Review **Scan issues** for errors and timing warnings.
2. Select the rows to process. Use Command-click on macOS, Control-click on Windows/Linux or Shift-click to select a range. Choose any combination of outputs. Mean and temporal SD start selected. **Continuous movie** becomes available when a selected channel has at least two imported TIFF chunks. In a mixed batch it exports movies for those channels and applies the selected projections to all selected channels.
3. Leave the range at **1** through **blank** for all imported frames. For a partial import the range is relative to those frames. Both endpoints are inclusive and one-based. A numeric ending frame applies to every selected channel. Leave **Source stage fallback** on **auto**. The app reads the motion or processor manifest for the selected TIFF. For older channel-only registered TIFFs, keep the movie beside its motion manifest and frame table to recover the acquisition name and registration methods. A standalone filename marked registered keeps that designation. Auto labels PrairieView acquisition inputs raw and unclassified TIFFs unknown. Use the fallback to identify an otherwise undocumented input.
4. Choose an output folder and click **Process selected**. The estimate covers the uncompressed image pixels. The app checks free space with an additional allowance for page headers and frame tables. Cancel discards the current batch. A successful run appears in a new, uniquely named folder.
5. Click **Open results in Neuro_visualizer** to browse the exported movies and maps. Install the [viewer](../Neuro_visualizer/README.md) separately for this action. The processor searches the current environment, a sibling viewer environment and the system path. You can also select the viewer executable or open the result folder in the viewer yourself.

## Input formats and ordering

- **PrairieView time series.** Keep the acquisition XML and original TIFFs together. The processor uses the XML's frame indices, channel identities, timestamps and physical file/page references. It checks page coverage, duplicate references, frame continuity, dimensions, pixel type and scan/sequence/frame calibration. The table's Hz value is the reciprocal median positive timestamp interval. Investigate unusually short or long intervals in the frame table. The filename's nominal rate can differ from the measured rate.
- **Consolidated PrairieView movies.** A single-channel ImageJ stack can use a same-named XML if the ordered ImageJ slice labels match the acquisition frame filenames, dimensions and page count. This supports the lab's consolidated voltage scans.
- **Other single-plane TIFF movies.** Use one physical grayscale directory per time point. Separate channel files such as `run_Ch1_part1.tif`, `run_Ch1_000002.tif` and `run/Ch1/chunk2.tif` group by recording and sort by numeric chunk ID. An independently named file appears as a separate input. Identify multi-channel or Z data and separate their axes before importing. Supported acquisition metadata provide spatial calibration. Unknown values stay blank. The frame table uses available OME plane times, or records a regular time axis inferred from a supported TIFF interval.
- **Custom chunk names.** Choose **Manual file order**, select files for one channel, arrange them from earliest to latest, then enter the recording name and channel number. Use this for a known sequence after verifying that successive pages represent time. Manual ordering records your choice in the processing record.
- **Large recordings.** Export reads one plane at a time and retains image-sized accumulators for projections. The initial scan walks the on-disk page directories, which can take several minutes on an external drive. The app keeps up to eight read-only TIFF handles so recently indexed chunks can be reused for export. Indexing and frame tables scale with the number of frames. Optional continuous movies use uncompressed TIFF or BigTIFF according to estimated size. All outputs are local.

## Quantitative outputs

| Output | Calculation over the selected frames | Output pixels |
| --- | --- | --- |
| Continuous movie | One physical grayscale TIFF page per source time point, in acquisition order | Original dtype and pixel values |
| Mean | Arithmetic mean per pixel | Float32 |
| Temporal SD | Population standard deviation per pixel, divisor N | Float32 |
| Temporal max | Highest observed value per pixel | Original dtype |
| Local correlation | Mean zero-lag temporal Pearson correlation with valid adjacent pixels in the 8-connected neighborhood. Edges use available neighbors. Constant or nonfinite traces are excluded from pairs. A pixel with no defined pairs is NaN. | Float32 |

Moments and correlations span the entire selected interval, including chunk joins. Mean and SD use float64 accumulators. Missing or nonfinite values in a pixel trace produce NaN for its mean and SD. Max follows NumPy maximum semantics. The exports retain native image dimensions and carry known X and Y pixel sizes in OME metadata for supported OME pixel types. For a verified regular frame interval, OME movie metadata also include the time increment in seconds. The manifest records calibration, and the frame CSV preserves individual acquisition times. Colors, contrast, gamma and scale bars are viewer settings.

## Results and verification

Each run contains one directory per recording with its selected TIFFs and a **frame CSV per channel**. The CSV maps every output frame to the acquisition frame index, timestamp in seconds when available, original TIFF path and physical page. A root **neuro_processor_run.json** records source stage, inputs, warnings, frame range, geometry, software versions, projection definitions and output paths. Paths in these files can identify local research locations.

Before publishing a run, the processor checks each movie's physical page count and compares the first/last frame and both sides of each chunk join against the source. It also reads back every projection and compares its pixels with the calculated map. The completed run appears only after all selected channels pass. Acquisition files are opened read-only.

To run the regression tests from this folder, use the environment's Python with `-m unittest discover -s tests -v`.

Output filenames retain the original TIFF stem (or recording name for grouped chunks), channel, ordered processing steps and product. For example, a mean after two registration stages is named `Recording-003_Ch2_registered_caiman-rigid_caiman-piecewise_mean.tif`. The run manifest records the naming history and the source frame table.
