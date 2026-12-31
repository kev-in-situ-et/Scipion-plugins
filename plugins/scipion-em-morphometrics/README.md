# scipion-em-morphometrics

Scipion 3 plugin wrapping **Surface Morphometrics** (`surface_morphometrics` / `pycurv`) for converting membrane segmentations into 3D surface meshes, computing local curvature, and generating morphometric statistics.

## Installation

```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-morphometrics"
```

## Included Protocols

- **Segmentation to meshes (`MorphometricsMeshes`)** — Wraps `segmentation_to_meshes.py` with automatic YAML config generation from Scipion `SetOfTomograms` segmentations.
- **Curvature calculation (`MorphometricsCurvature`)** — Wraps `run_pycurv.py` to measure membrane surface curvature on generated `.surface.vtp` meshes.
- **Morphometrics stats (`MorphometricsStats`)** — Wraps `morphometrics_stats.py` to generate quantitative morphometric summary statistics.

## Prerequisites & Configuration

Clone [surface_morphometrics](https://github.com/GrotjahnLab/surface_morphometrics) (default location: `~/surface_morphometrics`) and install its conda environment (default name: `morphometrics`).

Optional overrides in `~/.config/scipion/scipion.conf`:
```ini
MORPHOMETRICS_HOME = /path/to/surface_morphometrics
MORPHOMETRICS_ENV_BIN = /path/to/conda/envs/morphometrics/bin
```
