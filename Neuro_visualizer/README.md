# Neuro Image Viewer

Use Neuro Image Viewer to browse raw or motion-corrected fluorescence recordings on your computer. Open a TIFF movie to inspect individual frames, or open a mean TIFF to inspect a single projection. You can adjust each channel, overlay channels from one recording, compare two recordings side by side, and export the displayed frame.

## Prerequisites

| Component | When you need it |
| --- | --- |
| Python 3.11 or newer, with Tkinter and Tk | Required to run the desktop window. On macOS or Linux, check with `python3 --version` and `python3 -m tkinter`. On Windows, use `py -3 --version` and `py -3 -m tkinter`. The Tk check should open a small window, which you can then close. If it fails, install Tk support for that Python interpreter before continuing. |
| NumPy, tifffile, Pillow | Installed automatically by the setup command below. |
| Fiji / ImageJ | Optional. The viewer opens TIFFs directly and computes **Fiji Auto** contrast in Python. You only need Fiji if you choose to use it for a separate task such as creating a mean projection. |
| imagecodecs | Optional. Some compressed TIFFs require it. If you get a missing-codec error, repeat the pip install command below with `".[codecs]"` in place of the final `.`. |

## Install and launch

Download and extract the repository or clone it with Git. From the repository root, run `cd Neuro_visualizer` in Terminal or PowerShell. If you already have the tool folder on its own, open your terminal there. Run the commands below in the folder containing this README and `pyproject.toml`.

**macOS or Linux — Terminal**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/neuro-view
```

**Windows — PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\neuro-view.exe
```

For later sessions, open the same folder and run just the last command. You can also append a quoted path to a recording folder or an individual TIFF to open it directly.

## Open your first recording

1. **Choose a folder.** In the viewer, click **Library → Add folder…**. For a first look, choose the folder containing one recording’s TIFF files. Keep channel files, numbered chunks and any matching PrairieView XML together in their acquisition folders. For a single mean TIFF, select its containing folder.
2. **Pick a recording and frame.** Click the recording name under **Recordings**. A movie opens at frame 1. Drag the **Page** slider and release it, or enter a page number and press **Return**. A single-page mean TIFF has one image to view.
3. **Inspect or edit channels.** **View** starts with all channels visible. Click an eye to show or hide its channel in the overlay. Click a channel **name** to open **Edit**, which shows that channel alone. Adjust its color, black point, white point or gamma, then return to **View** to see the result with your previous eye selections. Scale bar settings apply across the recording.
4. **Export the displayed frame.** In **View**, choose **Export overlay → Save PNG…** to save the visible channels at native resolution. In **Edit**, **Export channel** saves the selected channel. Choose **Save settings…** to record the source TIFFs, page numbers and display settings. The original TIFFs are opened read-only.

## Browse and compare recordings

- Add a parent folder to browse multiple recordings. Scroll the Library, click a folder heading to fold its list, drag the divider to resize it, or use the chevron to collapse it.
- Choose **Compare recordings** to open a second recording alongside the first. Click an image to select its channels and exports. Each recording has independent frame navigation. **Edit** opens the selected channel, and **View** returns to the comparison. **End comparison** keeps the selected recording on screen. Spatial registration and stimulus-time alignment are separate processing steps.
- The overlay adds the visible channels’ RGB values up to 255 per component. Hiding every channel clears the overlay. Pixels with no finite value in any visible channel are transparent in the viewer and exported PNG. Measured zero-intensity pixels keep their display color.

**Folder conventions.** For PrairieView acquisition names such as `TSeries_gratings-007_Cycle00001_Ch2_000002.ome.tif`, the viewer groups files by folder and cycle. When the matching acquisition XML is present, it uses each frame's channel, filename and physical page references, plus the horizontal pixel calibration when available. Folder scans skip hidden entries and `References` subfolders.

For other channel-separated datasets, recognized names include `run_Ch1_part2.tif`, `run_Ch1_000002.tif`, `run_chunk2.tif` and `run/Ch1/chunk2.tif`. Chunk numbers sort numerically. Explicitly named derived products such as `007_Ch1_raw_mean.tif` stay separate from raw chunks. With no acquisition XML, an overlay pairs matching chunk numbers and page positions and requires equal per-chunk page counts and compatible dimensions. Confirm these pages correspond to the same acquisition instants. Unrecognized filenames appear individually. Interleaved multi-channel TIFFs require conversion to channel-separated stacks for overlay.

## Display and export controls

- **Page** selects a recording frame across chunks (numbering starts at 1). An individual TIFF uses physical page numbers. The viewer reads the requested planes on demand. Confirm time, channel and depth ordering from the acquisition metadata.
- **Display** sets the lookup-table color, black and white points, and gamma. Drag the black point, white point, or gamma slider for a live preview, or type an exact value beside it. A gamma above 1 brightens midtones.
- **Auto contrast** applies the method selected in the dropdown. Choosing a method applies it immediately. The limits stay fixed while browsing until you adjust them or click again. Both methods preserve gamma and image color.
  - **Percentile** (default) offers editable black and white percentiles, initially 1 and 99.8. Type values or use the arrows. Valid edits apply immediately to up to 65,536 sampled pixels on the current page. Choose 0 through 100 with the black percentile below the white percentile. The settings JSON records both percentiles and the resulting intensity limits.
  - **Fiji Auto** uses the full-page grayscale histogram and the bin-count rule from ImageJ 1.54p Brightness/Contrast. Repeated clicks on the same page advance its threshold. Manual level edits, changing methods, or changing pages restart that sequence. Signed 16-bit levels are shown in the TIFF's signed units. [ImageJ implementation](https://github.com/imagej/ImageJ/blob/v1.54p/ij/plugin/frame/ContrastAdjuster.java)
  - The viewer skips nonfinite intensities. Empty or collapsed intensity ranges use a nonzero display interval. The settings JSON identifies the applied contrast method and its source page. Editing either intensity limit marks the bounds as manual.
- **Scale bar** reads horizontal pixel spacing from supported PrairieView acquisitions, OME metadata, or ImageJ calibration. For a consolidated ImageJ stack without embedded calibration, the viewer checks a same-named PrairieView XML beside the TIFF. It uses its spacing only when the dimensions, physical page count and ordered slice filenames match a single acquisition channel. Without a verified calibration, the bar starts hidden. Enter a known pixel size and click **Auto scale bar** to use it.
- On opening a recording, the viewer chooses a rounded physical length from the field of view, sizes the line, semibold label and margin in source pixels, and selects a corner and black or white ink using the initial display. These choices stay fixed across frames. Edit individual fields or click **Auto scale bar** to recompute from the current display. Very small images may have too little room for a legible label.
- **Save PNG** exports the displayed page and annotation at the TIFF's native width and height. **Save settings** records the recording frame, source path and one-based physical page of each layer, per-channel color and contrast settings, composition and scale-bar parameters in JSON. The original TIFF is opened read-only.

The viewer reads classic TIFF and BigTIFF with physical two-dimensional grayscale pages of consistent dimensions and type. Convert single-directory ImageJ stacks to a TIFF with one physical directory per page for stack browsing.
