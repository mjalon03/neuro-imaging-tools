# Optional motion-correction engines

For independent comparisons, open **Run a trial → Compare separately → Trial methods**. Tick any number of Global and Local methods. Each runs against the original selected frame window with the same channel choices. Successful trials appear individually in **Compare & apply**. An engine failure appears in **Run details**. In **Run in sequence**, add and reorder methods in **Edit sequence…**. Each stage fits the preceding corrected movie. Batch application reuses the selected trial's complete workflow and parameters.

| Family | Menu choice | Implementation |
| --- | --- | --- |
| Global | CaImAn rigid | [Official MotionCorrect](https://github.com/flatironinstitute/CaImAn/blob/240e1f2edbaefd8e6e0311004daedf38695f49ca/caiman/motion_correction.py) |
| Global | Suite2p rigid | [Official reference builder and registration](https://github.com/MouseLand/suite2p/blob/90be8953c03c6f4275dcd392ac1c6f554116169e/suite2p/registration/register.py) |
| Global | StackReg rigid-body | [StackReg Java](https://github.com/fiji/StackReg/blob/9ee280f372260b732dbe10aa8ad99a44cc72f7a5/src/main/java/StackReg_.java) and [TurboReg Java](https://github.com/fiji/TurboReg/tree/TurboReg-2.0.0) |
| Local | CaImAn / NoRMCorre piecewise-rigid | CaImAn MotionCorrect with pw_rigid enabled |
| Local | Suite2p nonrigid | Suite2p register_frames with nonrigid enabled |
| Local | PatchWarp affine | [Original within-session MATLAB pipeline](https://github.com/ryhattori/PatchWarp/tree/9120e04b6296d156822b8504a005a251d51d0b54) |
| Local | SIMA row-wise HMM | [HiddenMarkov2D](https://github.com/losonczylab/sima/blob/0b16818d9ba47fe4aae6d4aad1a9735d16da00dc/sima/motion/hmm.py) with row granularity |
| Local | PyFlowReg dense flow | [Original Python FlowReg implementation](https://github.com/FlowRegSuite/pyflowreg/tree/f2879cf1b5373ad1b3373fe51818b5fd7a26d105) |

## Per-engine setup

Run these examples from the Neuro_motion_correction directory. The launcher looks in `.backends/<engine>/` beside the app's virtual environment. Override the root with `NEURO_BACKEND_DIR`, or select an existing Python executable with `NEURO_CAIMAN_PYTHON`, `NEURO_SUITE2P_PYTHON`, `NEURO_SIMA_PYTHON`, or `NEURO_PYFLOWREG_PYTHON`. If no dedicated environment exists, the app tries its own interpreter. The commands below use macOS/Linux executable paths. Windows venvs use `Scripts/python.exe`, Windows conda environments use `python.exe`. Source code and environments are installed separately from the app.

**CaImAn** uses the conda-forge calcium-imaging package and its native template. Install with conda, mamba or micromamba.

```sh
conda create -y -p .backends/caiman -c conda-forge caiman=1.13.2 python=3.11
```

**Suite2p and PyFlowReg** use isolated Python environments. A Python 3.12 interpreter was used for these revisions.

```sh
python3 -m venv .backends/suite2p
.backends/suite2p/bin/python -m pip install 'git+https://github.com/MouseLand/suite2p.git@90be8953c03c6f4275dcd392ac1c6f554116169e'
python3 -m venv .backends/pyflowreg
.backends/pyflowreg/bin/python -m pip install 'git+https://github.com/FlowRegSuite/pyflowreg.git@f2879cf1b5373ad1b3373fe51818b5fd7a26d105'
```

**StackReg** requires ImageJ, a Java 11+ runtime and the StackReg and TurboReg classes. Build the pinned upstream Java releases with a Fiji JDK using the command below. Set `FIJI_HOME` when launching if Fiji is outside /Applications/Fiji. Custom Java installations can set `NEURO_STACKREG_JAVA` and `NEURO_STACKREG_CLASSPATH`.

```sh
python3 scripts/install_stackreg.py --fiji /Applications/Fiji
```

**SIMA** requires a legacy Python environment and compiled extensions. Build this environment at a path without spaces for the C compiler and configure the executable with `NEURO_SIMA_PYTHON`. A conda installation can also be placed directly under .backends/sima if the prefix is suitable for compilation.

```sh
conda create -y -n neuro-sima -c conda-forge python=3.8 numpy=1.23 scipy=1.9 scikit-image=0.19 scikit-learn=1.1 shapely=1 h5py pillow cython=0.29 six future bottleneck tifffile pip
conda run -n neuro-sima python -m pip install --no-build-isolation 'git+https://github.com/losonczylab/sima.git@0b16818d9ba47fe4aae6d4aad1a9735d16da00dc'
```

**PatchWarp** requires the authors' MATLAB code and Parallel Computing Toolbox. The authors recommend a MATLAB release before 2023. Place the pinned repository at .backends/PatchWarp or set `PATCHWARP_HOME` to the repository root. Set `NEURO_MATLAB` to the MATLAB executable when it is outside PATH or /Applications. The menu disables PatchWarp and shows the missing MATLAB requirement when the runtime is unavailable. Reopen the app after installing a backend.

```sh
git clone https://github.com/ryhattori/PatchWarp.git .backends/PatchWarp
git -C .backends/PatchWarp checkout 9120e04b6296d156822b8504a005a251d51d0b54
```

## Output conventions

The app stages the selected, ordered TIFF pages on disk and starts an isolated engine process per motion source. Shared mode uses one fit for all synchronized targets. The app template selector applies to PyFlowReg. Other engines use their own reference policy. The native transforms and backend settings are in `qc/<source>/`. Each trial also has a frame map, registered float32 TIFF, QC correlations and common valid mask. A dash in the fallback column means the engine did not supply a comparable identity-fallback count.

- CaImAn estimates on the staged reference movie and uses its native per-frame shift application functions on each channel. Suite2p estimates on a linearly scaled signed-int16 copy. The app composes the saved Suite2p rigid and block offsets on the original intensities, using float bilinear interpolation and NaN outside the detector. This preserves signed and high-range fluorescence values during export.
- StackReg uses the original slice routine and accumulates rigid-body matrices starting at the first frame. It exports the same matrices on all channels using float bilinear interpolation. PyFlowReg estimates X/Y pull fields in bounded batches against the same reference and uses its upstream warp function for replay.
- SIMA estimates forward scan-row displacements from one channel, reconstructs all selected channels with SIMA, and crops its expanded canvas at the recorded median displacement. The HMM uses one model across the selected time range.
- The PatchWarp adapter fits rigid and patch-affine stages on consecutive signed-int16 estimation stacks and retains the native MATLAB affine file and rigid shifts. Export replays those fits on the original channels in float with overlap averaging. MATLAB execution requires separate verification on a licensed installation.
- The engine's fitting code, interpolation, reference policy, estimation intensity scale, crop and chunking can all affect comparisons. Match the settings and output conventions when comparing to a standalone upstream run. For recording-scale dense flow, allow two additional float32 movies of scratch/output storage for the X and Y fields.
