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
