# Neuro_motion_correction

A local desktop app for correcting motion in single-plane, grayscale fluorescence movies. It supports neuronal and astrocyte calcium, voltage imaging, and multiple channels recorded together. It uses the recording importer from Neuro_processor and keeps recording IDs, acquisition frame indices and timestamps. Compare trial runs on one recording, then apply the chosen settings to any selection of recordings. Each acquisition gets its own template, motion estimates and output folder.

## Install and launch

Use Python 3.11 or newer with Tkinter. From this **Neuro_motion_correction** folder in the neuro-imaging-tools checkout, install the sibling Neuro_processor package and this app into one environment. Install a [registration backend](BACKENDS.md) to process movies. Python installs NumPy, SciPy, scikit-image, tifffile, and the native macOS file picker bindings where applicable.

**macOS / Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ../Neuro_processor .
.venv/bin/neuro-motion
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ..\Neuro_processor .
.\.venv\Scripts\neuro-motion.exe
```

Append a recording folder or TIFF path to the launch command to open it directly. For TIFFs requiring additional compression codecs install `"../Neuro_processor[codecs]"` in this environment. See the [recording import guide](../Neuro_processor/README.md) for format and naming conventions.

## Try settings on one recording

1. Click **Add recordings…** to import multiple folders and/or TIFFs together. On macOS use the native Finder picker. The recording table shows each acquisition, its channels, frames per channel, dimensions, folder and last run status. Select one row and open **Run a trial**.
2. Choose **Estimate each channel separately** or **Use one reference channel**, then select the channels to write. When you run shared correction, the app compares the selected frame span across the reference and output channels. Matching image dimensions, frame counts, acquisition frame order and indices, timestamps and pixel sizes allow the run to start automatically. If metadata is missing, the dialog lists the affected channel pairs and missing fields. Choose **Yes** only if you can verify synchronized frames on the same pixel grid. A known mismatch stops the run and displays the reason. Independent correction and reference-only output skip the pairing prompt.
3. Under **Method workflow**, choose **Compare separately**, then open **Trial methods** and tick the Global and Local methods to compare. To feed corrected frames into another method, choose **Run in sequence** instead. Set the app template for methods that use it. The trial starts with the first 200 available frames or the whole recording if shorter. Set the same representative range for a fair comparison. A blank last frame runs to the end. Choose an output folder and click **Run trial on selected recording**.
4. Repeat with another method, reference channel or parameter setting. **Compare & apply** lists the completed trials. Select a row to see its settings. Mean template correlations are reported before and after correction for each source, using frames with both correlations defined. Fallbacks count identity-fallback frames summed across sources. Valid area shows the smallest common-valid fraction among outputs. Use **Open trial folder** to inspect the corrected movies, motion traces and masks before choosing. The table is kept for the current session. **Load saved trial…** reopens a previous run from its `motion.json`. Older manifests can show a dash for unavailable correlation summaries.

## Run methods in sequence

1. On **Run a trial**, choose the recording, frame range and channels. Select **Run in sequence → Edit sequence…**.
2. Use **Add stage** to pick a Global or Local method. Add as many stages as needed in the order you want. **Move up**, **Move down** and **Remove** act on the selected row. **Settings…** edits that stage's available parameters. You can add the same method twice with different settings.
3. Confirm the order with **OK**, then click **Run sequence on selected recording**. For example, with CaImAn rigid followed by Suite2p nonrigid, CaImAn reads the selected source frames and Suite2p reads the CaImAn-corrected frames. Each method uses its own upstream registration procedure. In shared-channel mode, each stage fits the current reference channel and applies that fit to its current target channels.
4. The sequence produces one trial. Its preview compares the final corrected movie with the original raw frames. Select that trial in **Compare & apply** to reuse the entire ordered sequence on other recordings. **Load saved trial…** restores the sequence from its manifest.

Between stages the app uses the largest rectangular region that is finite in every frame of the preceding output. Shared channels use one common rectangle. Independent channels use their own. Each stage resamples the preceding output, which can reduce the valid area and soften fine detail. The final TIFF keeps the original frame dimensions and marks excluded pixels with NaN. Backend-specific requirements for patch sizes and image dimensions still apply to the retained region.

For multi-stage trials, `motion.json` (version 2) saves the ordered settings and each stage’s crop bounds in original pixel coordinates. Stage transforms, templates and before/after QC are under `qc/<source>/<stage>-<method>/`. The top-level channel QC compares raw and final frames against the final reference on matching pixels. Intermediate movies are temporary. Failed or cancelled sequences do not publish a partial trial.

## Preview raw and corrected images

A side-by-side preview opens after a trial or batch finishes. Choose the result, output channel and comparison. To reopen it, select rows in **Compare & apply** and click **Preview raw & corrected…**. For an older run, load its `motion.json` first. Keep the original TIFFs accessible at the paths recorded during correction.

| Comparison | What each pixel shows |
| --- | --- |
| Mean intensity | Average fluorescence over the processed frames. Use it to inspect anatomical detail and blur. |
| Temporal SD | Population standard deviation of fluorescence over time. Both motion and biological activity contribute. |
| Maximum intensity | Brightest value reached during the processed frames. Brief transients and bright artifacts can both appear. |
| Local correlation | Average defined temporal Pearson correlation with up to eight neighboring pixels, using Neuro_processor’s definition. |

Both panels use exactly the same acquisition frames. Pixels must be finite in both movies throughout the interval. Blue-gray marks excluded pixels, including undefined correlations. Both intensity panels share a linear grayscale range from the pooled 1st to 99.8th percentiles, with the full range used if the percentiles coincide. Local correlation uses a fixed range from −1 to +1. The preview streams TIFF pages in the background. Mean, SD and maximum share one pass per selected result and channel. Local correlation is calculated on demand. For individual frames and landmark measurements, use **Evaluate selected…**.

## Evaluate selected trials

1. In **Compare & apply**, select one or more completed trials from the same acquisition (Command/Ctrl-click). Choose **Evaluate selected…**. A raw baseline and each corrected output appear side by side. Switch channels to evaluate shared motion transfer on each output. The viewer matches acquisition frame IDs and verifies source TIFF/page identity across native trials. Only output channels shared by the selected trials are offered.
2. Pick a reference acquisition frame with visible anatomy and choose **Set anchor here** before annotating. Name a landmark, then click that same feature in every panel on the anchor frame. Advance to another frame and click it again in each panel. Use **Missing** when a feature is lost. Select 2×–8× zoom and Shift-click to center the linked views. The raw anchor sets one display range for all movies of that channel. **Show common support** shades pixels outside the current shared valid grid.
3. The table shows the median and 95th percentile of residual landmark displacement relative to that movie’s location of the same feature on the anchor frame. This accounts for constant differences between template origins. Only landmark/frame observations scored in **every** panel contribute, and anchor-frame zeroes are excluded. Pixel measurements are always available. Physical distance uses separate X and Y calibration when both are known. Report the paired observation count, coverage and missing features alongside the distances. **Save review…** writes per-channel annotations, acquisition IDs, aggregate scores and individual displacement measurements to JSON. **Load marks…** reuses annotations for matching movies and frames.
4. Choose **Measure fluorescence & QC…** and select a frame interval. With the landmark name blank, measure coverage and correlation only. With a named landmark marked in every anchor panel, measure a circular ROI fixed at each panel’s anchor position. The radius is in pixels and the same relative ROI pixels must be valid across all movies and times. Traces show mean source fluorescence. For one isolated event or spike, enter the **last baseline frame** and polarity. The result includes peak change from the median baseline, peak frame and interpolated full width at half maximum when both crossings are observed. CSV includes the half-rise frame and width in ms when timestamps support it. For propagation, compare traces measured at successive positions on the same branch. The output measures agreement and signal sensitivity; calibrated motion or electrical references are needed to quantify absolute accuracy.
5. **Export CSV…** saves one row per movie and matched frame, including timestamps where available, per-movie retained area and common grid area, anchor correlation, ROI values and optional transient measurements. The correlation summary gives the fifth percentile and count of defined observations. Constant or invalid images give an undefined correlation. Close the evaluator and select a single trial to enable **Apply trial**.

### Comparing a corrected TIFF from another tool

Open an evaluation, select its channel and click **Add external TIFF…**. To compare only raw and external movies, select one imported recording with no trial rows selected before opening the evaluator. Map the TIFF to the same raw channel, pixel scale and orientation. For a crop, enter its zero-based X/Y origin on the raw grid. The app reads one grayscale page per timepoint. Enter the first acquisition frame for consecutive pages, or provide a CSV with an `acquisition_frame_1based` column listing one increasing ID per physical page for dropped frames. A positive/nonzero finite mask pixel marks valid tissue. Supply a static mask or encode invalid pixels as NaN if the external program pads its borders. Time-varying padded areas need frame-specific NaNs. A shape match alone cannot establish channel identity, calibration or orientation. A rotated, rescaled or volumetric output must first be mapped to the same evaluation grid. External outputs participate in QC and do not supply a runnable registration pipeline for batch processing.

## Apply the chosen trial

1. On **Compare & apply**, select the trial whose settings you want. In the recording table, Command-click on macOS or Ctrl-click on Windows/Linux to select individual recordings, Shift-click a range, or click **Select all**. Include the pilot recording if you want its full-length output.
2. Check that the saved reference and output channel names have the intended roles in each acquisition. The app checks the full frame span of every selected recording before starting a shared batch. A missing required channel or a pairing conflict stops the entire batch before any output is written. If the only issue is incomplete metadata, one dialog covers the affected recordings. Confirmation applies only to this run.
3. Click **Apply trial to … full recording(s)**. The app uses the saved method, limits, template policy and channel choices over each imported recording's full available frame span. It builds fresh templates and estimates new offsets from that recording. Each finished output records the source trial manifest in `settings_from_trial`. Once processing starts, a recording that fails is marked in **Run details…** and the batch continues with subsequent recordings. Cancel stops the active job and preserves completed recording outputs.

## Registration methods

The menu contains three global and five local methods from upstream packages. Install at least one [registration backend](BACKENDS.md) to run a trial. The menu selects CaImAn rigid initially when available, or the first available method. In **Compare separately**, each selected method runs a separate trial on the original frame window.

Saved trials from the retired Whole-frame translation and Whole-frame → local patches methods can still be opened and evaluated. To process another recording, select a current method and run a new trial.

## Adding a registration backend

Add the upstream adapter under [backends](src/neuro_motion_correction/backends/) and register the method, family, engine and supported parameters in the [backend catalog](src/neuro_motion_correction/backends/catalog.py). Document its software requirements, template policy and transform convention. Check shared-channel replay on a movie with known motion.

## Outputs

| File | Contents |
| --- | --- |
| `<original>_<channel>_registered_<methods-in-order>.tif` | Quantitative float32 TIFF, one grayscale page per selected frame. Known pixel spacing is embedded, with a time increment when the timing is regular. Large outputs use BigTIFF. Interpolation depends on the selected engine. Out-of-field samples are NaN. |
| `<movie-stem>_frames.csv` | Output-to-acquisition frame mapping, timestamp if available, original source TIFF and physical page. |
| `qc/<source>/template.tif` | The QC reference image for that source channel. |
| `qc/<source>/motion.csv` | Per-frame correlations with the QC reference before and after correction, measured on the same finite pixels. |
| `qc/<source>/backend.json` | External engine, parameters and replay details. Backend-native transforms are saved alongside it. |
| `qc/<movie-stem>_common_valid.tif` | Pixels with finite registered values in every output frame, encoded as 1. |
| `motion.json` | Recording, channel roles, settings, ordered `registration_stages` with their parameters, sampled template frames, grid coordinates, source and output metadata, software versions and fallback counts. |

Use the common-valid mask or an appropriate common crop for downstream tools that require finite input throughout. For paired-channel studies, independent corrections can establish different spatial references. Shared correction preserves the channels' existing spatial relationship.
