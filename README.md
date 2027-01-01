# Scipion Cryo-ET Plugins

A collection of standalone **Scipion 3** plugins for cryo-electron tomography (cryo-ET) processing, denoising, segmentation, template matching, surface morphometrics, and high-resolution multi-particle subtomogram refinement developed with GEMINI Antigravity.

Each plugin lives in its own self-contained package under `plugins/` so users can **install any plugin individually** into their existing Scipion 3 environment without pulling in the others.

---

## Available Plugins

| Plugin | Protocols Included | Upstream Docs & Source | Original Reference(s) |
| :--- | :--- | :--- | :--- |
| **[`scipion-em-warp`](plugins/scipion-em-warp)** | **M High-Resolution Refinement**, Import M Results, Tilt-Series Motion & CTF, Tomo Reconstruction, Template Matching, Export Tomo Particles, Deconvolution (Tomo / TS / Mics), SPA Motion Correction | [Docs](https://warpem.github.io/warp/) · [GitHub](https://github.com/warpem/warp) | [Tegunov & Cramer (2019)](https://doi.org/10.1038/s41592-019-0580-y) · [Tegunov et al. (2021)](https://doi.org/10.1038/s41592-020-01054-7) |
| **[`scipion-em-pytom`](plugins/scipion-em-pytom)** | Create Template, Create Mask, **Match Template** (with ROC estimation & auto `--volume-split`), **Mask-Guided Sparse Match Template**, Extract Candidates, Clean Duplicates | [Docs](https://sbc-utrecht.github.io/pytom-match-pick/) · [GitHub](https://github.com/SBC-Utrecht/pytom-match-pick) | [Chaillet et al. (2025)](https://doi.org/10.1016/j.yjsbx.2025.100125) |
| **[`scipion-em-easymode`](plugins/scipion-em-easymode)** | Denoise, Segment, Clean Membrane, Merge Masks, Merge Segmentations, Split Pieces (+ ChimeraX viewers) | [Docs](https://mgflast.github.io/easymode/) · [GitHub](https://github.com/mgflast/easymode) | [So-Last et al. (2026)](https://doi.org/10.64898/2026.05.19.726344) |
| **[`scipion-em-isonet2`](plugins/scipion-em-isonet2)** | Train & Restore (single-GPU denoising + missing-wedge restoration), Predict with Pretrained Model | [GitHub](https://github.com/IsoNet-cryoET/IsoNet2) | [Liu et al. (2025)](https://doi.org/10.64898/2025.12.09.693325) · [IsoNet1 (2022)](https://doi.org/10.1038/s41467-022-33957-8) |
| **[`scipion-em-morphometrics`](plugins/scipion-em-morphometrics)** | Segmentation to Meshes, Curvature Calculation (`pycurv`), Morphometrics Stats + Built-in VTK / ParaView / ChimeraX `.vtp` Viewer | [GitHub](https://github.com/GrotjahnLab/surface_morphometrics) · [PyCurv](https://github.com/kalemaria/pycurv) | [Barad et al. (2023)](https://doi.org/10.1083/jcb.202204093) · [Salfer et al. (2020)](https://doi.org/10.1371/journal.pcbi.1007962) |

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

See each plugin's own `README.md` inside `plugins/<plugin-name>/` for **tested example Scipion workflows, starting parameters**, protocol details, and prerequisite setup.

---

## CLEM Tools (Standalone — Separate from Scipion)

Standalone cryo-CLEM tools for **Thermo Fisher Aquilos 2** FIB milling that run in any standard Python/PyQt5 environment without Scipion:

| Tool | Capabilities | Quick Start |
| :--- | :--- | :--- |
| **[`aquilos-iflm-fib-correlator`](clem_tools/aquilos-iflm-fib-correlator)** | Zero-fiducial 3×3 iFLM → Pre-Milling FIB & Final Polished Lamella 3D warping (`Scale`, `Pitch`, `Roll`, `Yaw` + automatic 81-slice `L385` carbon-foil plane), 3D PSF chromatic correction, `Cyan Holes` lattice overlay, `Place Lamella (200 nm)` white target line, and automatic Pre-Mill → Final lamella drift lock | See [`clem_tools/aquilos-iflm-fib-correlator/README.md`](clem_tools/aquilos-iflm-fib-correlator/README.md) |

---

## Original Software Documentation & References

For full parameter explanations, tutorials, and theoretical background, please consult the original software documentation and cite the corresponding manuscripts:

- **WarpTools & M** — [Documentation](https://warpem.github.io/warp/) | [GitHub](https://github.com/warpem/warp)
  - Tegunov, D., & Cramer, P. (2019). *Real-time cryo-electron microscopy data preprocessing with Warp.* Nature Methods, 16(11), 1146–1152. https://doi.org/10.1038/s41592-019-0580-y
  - Tegunov, D., Xue, L., Dienemann, C., Cramer, P., & Mahamid, J. (2021). *Multi-particle cryo-EM refinement with M visualizes ribosome-antibiotic complex at 3.5 Å in cells.* Nature Methods, 18(2), 186–193. https://doi.org/10.1038/s41592-020-01054-7
- **PyTom Template Matching (`pytom-match-pick`)** — [Documentation](https://sbc-utrecht.github.io/pytom-match-pick/) | [GitHub](https://github.com/SBC-Utrecht/pytom-match-pick)
  - Chaillet, M. L., Roet, S., Veltkamp, R. C., & Förster, F. (2025). *pytom-match-pick: A tophat-transform constraint for automated classification in template matching.* Journal of Structural Biology: X, 11, 100125. https://doi.org/10.1016/j.yjsbx.2025.100125
- **EasyMode** — [Documentation](https://mgflast.github.io/easymode/) | [GitHub](https://github.com/mgflast/easymode)
  - So-Last, M. G. F., Burt, A., Hale, T., & Allegretti, M. (2026). *Easymode: general pretrained networks for cellular cryo-ET enable flexible approaches to subtomogram averaging.* bioRxiv. https://doi.org/10.64898/2026.05.19.726344
- **IsoNet2** — [GitHub & Tutorials](https://github.com/IsoNet-cryoET/IsoNet2)
  - Liu, Y.-T., Fan, H., Jih, J., Tran, L., Zhang, X., & Zhou, Z. H. (2025). *IsoNet2 determines cellular structures at submolecular resolution without averaging.* bioRxiv. https://doi.org/10.64898/2025.12.09.693325
  - Liu, Y.-T., Zhang, H., Wang, H., Tao, C.-L., Bi, G.-Q., & Zhou, Z. H. (2022). *Isotropic reconstruction for electron tomography with deep learning.* Nature Communications, 13, 6482. https://doi.org/10.1038/s41467-022-33957-8
- **Surface Morphometrics & PyCurv** — [surface_morphometrics GitHub](https://github.com/GrotjahnLab/surface_morphometrics) | [PyCurv GitHub](https://github.com/kalemaria/pycurv)
  - Barad, B. A., Medina, M., Fuentes, D., Wiseman, R. L., & Grotjahn, D. A. (2023). *Quantifying organellar ultrastructure in cryo-electron tomography using a surface morphometrics pipeline.* Journal of Cell Biology, 222(4), e202204093. https://doi.org/10.1083/jcb.202204093
  - Salfer, M., Collado, J. F., Baumeister, W., Fernández-Busnadiego, R., & Martínez-Sánchez, A. (2020). *Reliable estimation of membrane curvature for cryo-electron tomography.* PLOS Computational Biology, 16(8), e1007962. https://doi.org/10.1371/journal.pcbi.1007962

---

## License

Released under the [GNU General Public License v3.0](LICENSE). Please also cite the respective upstream software packages when publishing results generated with these plugins.
