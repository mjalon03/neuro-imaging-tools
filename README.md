# Neuro Imaging Tools

## Neuro Image Viewer

A Python desktop viewer for folders of channel-separated TIFF recordings, individual grayscale images and stacks, including raw and motion-corrected calcium and voltage imaging data. Tk provides the window, tifffile reads physical pages, NumPy maps measured intensities to display colors, and Pillow renders the preview and PNG. Fiji is optional. The viewer can read calibrated mean projections exported by Fiji.

### Launch

On a Mac with the project environment installed, double-click **Neuro Image Viewer.app** in this folder and choose **Add folder…**. Keep the launcher in the repository alongside the environment. You can also start the viewer from the activated environment on macOS, Windows, or Linux:

```sh
neuro-view
neuro-view "/path/to/recordings"
neuro-view "/path/to/image-or-stack.tif"
```

### Install

Use Python 3.11 or later with Tk support. Running `python3 -m tkinter` should open a small test window. From this repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows, activate with `.venv\Scripts\activate`. Some compressed TIFFs require additional codecs. Install those with `python -m pip install ".[codecs]"`.

### Browse recordings

1. Open **Library → Add folder…** and select a recording folder or its parent. Click a recording to open it. Scroll the sidebar with the trackpad, mouse wheel or scrollbar. Click a folder heading to fold its list, drag the sidebar divider to resize it, or use the chevron to collapse it.
2. **Merge channels for display.** In **View**, each channel under **Overlay channels** has an eye icon. An open eye means visible and a crossed-out eye means hidden. All channels start visible. Click an eye to toggle its channel at the current frame. For the 007 mean TIFFs, select `007_raw_mean` and leave both **Ch1** and **Ch2** visible. RGB colors add up to a maximum of 255 per component. An empty selection clears the overlay.
3. **Edit individual channels.** Click a channel **name** in either mode to open its single-channel editor. The preview and **Export channel** use only that channel, even if its eye is closed in View. Color, intensity limits, gamma and auto contrast apply to the selected channel. Scale bar settings apply across the recording.
4. Return to **View** to see the overlay with your previous eye selections and updated channel settings. **Export overlay → Save PNG…** saves the visible channels at native resolution. **Save settings…** records their source TIFFs, pages and display settings. The source TIFFs remain read-only.
5. **Compare recordings** opens a second recording alongside the first. Click an image to target its channel list and exports. Each recording has independent frame navigation. Edit opens the selected recording’s channel editor, and View returns to the comparison. **Compare recordings → End comparison** keeps the selected recording on screen. Spatial registration and stimulus-time alignment are separate processing steps.

**Folder conventions.** For PrairieView acquisition names such as `TSeries_gratings-007_Cycle00001_Ch2_000002.ome.tif`, the viewer groups files by folder and cycle. When the matching acquisition XML is present, it uses each frame's channel, filename and physical page references, plus the horizontal pixel calibration when available. Folder scans skip hidden entries and `References` subfolders.

For other channel-separated datasets, recognized names include `run_Ch1_part2.tif`, `run_Ch1_000002.tif`, `run_chunk2.tif` and `run/Ch1/chunk2.tif`. Chunk numbers sort numerically. Explicitly named derived products such as `007_Ch1_raw_mean.tif` stay separate from raw chunks. With no acquisition XML, an overlay pairs matching chunk numbers and page positions and requires equal per-chunk page counts and compatible dimensions. Confirm these pages correspond to the same acquisition instants. Unrecognized filenames appear individually. Interleaved multi-channel TIFFs require conversion to channel-separated stacks for overlay.

### Use

- **Page** selects a recording frame across chunks (numbering starts at 1). An individual TIFF uses physical page numbers. The viewer reads the requested planes on demand. Confirm time, channel and depth ordering from the acquisition metadata.
- **Display** sets the lookup-table color, black and white points, and gamma. Drag the black point, white point, or gamma slider for a live preview, or type an exact value beside it. A gamma above 1 brightens midtones.
- **Auto contrast** applies the method selected in the dropdown. Choosing a method applies it immediately. The limits stay fixed while browsing until you adjust them or click again. Both methods preserve gamma and image color.
  - **Percentile** (default) offers editable black and white percentiles, initially 1 and 99.8. Type values or use the arrows. Valid edits apply immediately to up to 65,536 sampled pixels on the current page. Choose 0 through 100 with the black percentile below the white percentile. The settings JSON records both percentiles and the resulting intensity limits.
  - **Fiji Auto** uses the full-page grayscale histogram and the bin-count rule from ImageJ 1.54p Brightness/Contrast. Repeated clicks on the same page advance its threshold. Manual level edits, changing methods, or changing pages restart that sequence. Signed 16-bit levels are shown in the TIFF's signed units. [ImageJ implementation](https://github.com/imagej/ImageJ/blob/v1.54p/ij/plugin/frame/ContrastAdjuster.java)
  - The viewer skips nonfinite intensities. Empty or collapsed intensity ranges use a nonzero display interval. The settings JSON identifies the applied contrast method and its source page. Editing either intensity limit marks the bounds as manual.
- **Scale bar** uses the horizontal pixel size from embedded ImageJ or unambiguous OME calibration. For separate acquisition metadata, enter the spacing in µm/px and select **Show scale bar**. Adjust length in µm, corner, thickness, label size, weight and color. Thickness and font size are expressed in original image pixels.
- **Save PNG** exports the displayed page and annotation at the TIFF's native width and height. **Save settings** records the recording frame, source path and one-based physical page of each layer, per-channel color and contrast settings, composition and scale-bar parameters in JSON. The original TIFF is opened read-only.

The viewer reads classic TIFF and BigTIFF with physical two-dimensional grayscale pages of consistent dimensions and type. Convert single-directory ImageJ stacks to a TIFF with one physical directory per page for stack browsing.
