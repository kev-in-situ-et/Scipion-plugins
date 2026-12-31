# Scipion Cryo-ET Plugins

A collection of standalone **Scipion 3** plugins for cryo-electron tomography (cryo-ET) processing, denoising, segmentation, template matching, surface morphometrics, and high-resolution multi-particle subtomogram refinement developed with GEMINI Antigravity.

Each plugin lives in its own self-contained package under `plugins/` so users can **install any plugin individually** into their existing Scipion 3 environment without pulling in the others.

---

## Available Plugins

| Plugin | Protocols Included | Upstream Tool |
| :--- | :--- | :--- |
| **[`scipion-em-warp`](plugins/scipion-em-warp)** | **M High-Resolution Refinement**, Import M Results, Tilt-Series Motion & CTF, Tomo Reconstruction, Template Matching, Export Tomo Particles, Deconvolution (Tomo / TS / Mics), SPA Motion Correction | [WarpTools / M](https://warpem.github.io/warp/) |
| **[`scipion-em-pytom`](plugins/scipion-em-pytom)** | Create Template, Create Mask, **Match Template** (with ROC estimation & auto `--volume-split`), **Mask-Guided Sparse Match Template**, Extract Candidates, Clean Duplicates | [pytom-match-pick](https://github.com/SBC-Utrecht/pytom-match-pick) |
| **[`scipion-em-easymode`](plugins/scipion-em-easymode)** | Denoise, Segment, Clean Membrane, Merge Masks, Merge Segmentations, Split Pieces (+ ChimeraX viewers) | [EasyMode](https://github.com/mgflast/easymode) |
| **[`scipion-em-isonet2`](plugins/scipion-em-isonet2)** | Train & Restore (single-GPU denoising + missing-wedge restoration), Predict with Pretrained Model | [IsoNet2](https://github.com/IsoNet-cryoET/IsoNet2) |
| **[`scipion-em-morphometrics`](plugins/scipion-em-morphometrics)** | Segmentation to Meshes, Curvature Calculation (`pycurv`), Morphometrics Stats + Built-in VTK / ParaView / ChimeraX `.vtp` Viewer | [surface_morphometrics](https://github.com/GrotjahnLab/surface_morphometrics) |

---

## Quick Installation (Pick Only What You Need)

Each plugin can be installed directly from GitHub into your Scipion 3 environment with a single command:

### Warp & M (`scipion-em-warp`)
```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-warp"
```

### PyTom Template Matching (`scipion-em-pytom`)
```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-pytom"
```

### EasyMode (`scipion-em-easymode`)
```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-easymode"
```

### IsoNet2 (`scipion-em-isonet2`)
```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-isonet2"
```

### Surface Morphometrics (`scipion-em-morphometrics`)
```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-morphometrics"
```

### Development / Editable Install (Alternative)
If you prefer to clone the repository and install specific plugins in editable mode:
```bash
git clone https://github.com/kev-in-situ-et/Scipion-plugins.git
cd Scipion-plugins
scipion3 installp -p ./plugins/scipion-em-warp --devel
# repeat for any other plugin under ./plugins/
```

---

## Configuring External Software / Conda Environments

Each plugin automatically searches standard conda locations (`CONDA_ROOT`, `CONDA_EXE`, `~/miniconda3`, `~/miniforge3`, `~/mambaforge`, `~/anaconda3`) for its default conda environment. If your environments or source checkouts live elsewhere, override any variable in `~/.config/scipion/scipion.conf` under `[PLUGINS]` (or export them in your shell):

```ini
[PLUGINS]
# Warp / M
WARP_ENV_BIN = /path/to/conda/envs/warp-2.0.0/bin

# PyTom
PYTOM_ENV_BIN = /path/to/conda/envs/pytom_tm/bin

# EasyMode
EASYMODE_ENV_ACTIVATION = source /path/to/conda/etc/profile.d/conda.sh && conda activate easymode_env
EASYMODE_ENV_BIN = /path/to/conda/envs/easymode_env/bin

# IsoNet2
ISONET2_ENV_ACTIVATION = export PYTHONNOUSERSITE=1 && source /path/to/conda/etc/profile.d/conda.sh && conda activate isonet2
ISONET2_HOME = /path/to/IsoNet2

# Surface Morphometrics
MORPHOMETRICS_ENV_BIN = /path/to/conda/envs/morphometrics/bin
MORPHOMETRICS_HOME = /path/to/surface_morphometrics
PARAVIEW_BIN = /path/to/paraview  # optional; built-in VTK & ChimeraX viewers work without ParaView
```

See each plugin's own `README.md` inside `plugins/<plugin-name>/` for detailed protocol descriptions and prerequisite setup.

---

## License

Released under the [GNU General Public License v3.0](LICENSE). Please also cite the respective upstream software packages when publishing results generated with these plugins.
