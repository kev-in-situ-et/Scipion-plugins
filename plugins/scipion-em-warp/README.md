# scipion-em-warp (WarpTools + M)

Scipion 3 plugin wrapping **WarpTools 2.0** and **M** high-resolution multi-particle cryo-ET refinement.

## Installation

```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-warp"
```

## Included Protocols

- **M high resolution refinement (`ProtWarpMHigResolutionRefinement`)** — Multi-species / single-species M population setup, RELION-5 / Scipion subtomogram import, multi-stage image/volume warp, CTF, stage angle, and particle pose refinement with full half-map & FSC output.
- **Import M refinement results (`ProtWarpImportMResults`)** — Import refined M half-maps, masks, and updated particle alignments back into Scipion / RELION-5.
- **Tilt-series motion and CTF estimation (`ProtWarpTSMotionCorr`)**
- **Tomo reconstruction (`ProtWarpTomoReconstruct`)**
- **Tomo template matching (`ProtWarpTSTemplateMatch`)**
- **Export tomo particles (`ProtWarpExportParticles`)**
- **Deconvolution** (`ProtWarpDeconvTomo`, `ProtWarpDeconvTS`, `ProtWarpDeconvMics`) & **SPA motion correction** (`ProtWarpMotionCorr`)

## Prerequisites & Configuration

Install [WarpTools / M](https://warpem.github.io/warp/) into a conda environment (default name: `warp-2.0.0`) containing `WarpTools`, `MTools`, and `MCore`.

Optional override in `~/.config/scipion/scipion.conf`:
```ini
WARP_ENV_BIN = /path/to/conda/envs/warp-2.0.0/bin
```

## Documentation & References

- **WarpTools / M Documentation:** https://warpem.github.io/warp/
- **Source Repository:** https://github.com/warpem/warp
- **Warp:** Tegunov, D., & Cramer, P. (2019). *Real-time cryo-electron microscopy data preprocessing with Warp.* Nature Methods, 16(11), 1146–1152. https://doi.org/10.1038/s41592-019-0580-y
- **M:** Tegunov, D., Xue, L., Dienemann, C., Cramer, P., & Mahamid, J. (2021). *Multi-particle cryo-EM refinement with M visualizes ribosome-antibiotic complex at 3.5 Å in cells.* Nature Methods, 18(2), 186–193. https://doi.org/10.1038/s41592-020-01054-7
