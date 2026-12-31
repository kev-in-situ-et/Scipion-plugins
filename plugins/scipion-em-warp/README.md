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

## Example Workflow & Tested Starting Parameters

The staged workflow below was tested on cellular cryo-ET tilt-series (`42` tomograms, `2.71 Å/px` unbinned, 80S ribosomes, `C1` symmetry) on 2× 20 GB GPUs (`perdevice_refine = 1`):

```mermaid
flowchart LR
    A["RELION-5 AutoRefine<br/>(Bin-2 / Bin-1 particles + half-maps + mask)"] --> B["M Stage 1<br/>IW 2x2 + Stage Angles + Poses"]
    B --> C["M Stage 2<br/>+ Exhaustive Defocus + IW 2x2"]
    C --> D["M Stage 3<br/>IW 3x3 + Defocus + Zernike3 + Export"]
    D --> E["Import M Results<br/>(to RELION-5 for Round-2 polish)"]
```

### Progressive 3-Stage M Refinement (`ProtWarpMHigResolutionRefinement`)

| Parameter | Stage 1 (Geometry) | Stage 2 (+ Defocus) | Stage 3 (+ High-Order CTF & Export) |
| :--- | :--- | :--- | :--- |
| `inputFromMProtocol` | `False` (from RELION / Scipion) | `True` (from Stage 1) | `True` (from Stage 2) |
| `iter` | `3` | `3` | `3` |
| `refine_particles` | `True` | `True` | `True` |
| `refine_imagewarp` | `2x2` | `2x2` | `3x3` |
| `refine_stageangles` | `True` | `True` | `True` |
| `ctf_defocus` | `False` | `True` | `True` |
| `ctf_defocusexhaustive` | `False` | `True` | `False` |
| `ctf_minresolution` | `16.0` Å | `18.0` Å | `18.0` Å |
| `ctf_zernike3` | `False` | `False` | `True` |
| `export_particles` | `False` | `False` | `True` |
| `perdevice_refine` / `gpuList` | `1` / `0 1` | `1` / `0 1` | `1` / `0 1` |

> **Tip:** Start with `refine_imagewarp = 2x2` and no CTF refinement in Stage 1 to lock in particle poses and stage geometry first, run `ctf_defocusexhaustive = True` once in Stage 2, and save `3x3` image warp + `ctf_zernike3` + `export_particles = True` for Stage 3. Use **`ProtWarpImportMResults`** afterwards if you want to feed M-refined subtomograms into a second round of RELION-5 3D AutoRefine/Classification.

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
