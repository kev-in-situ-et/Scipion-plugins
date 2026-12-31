# scipion-em-pytom

Scipion 3 plugin for GPU-accelerated 3D template matching with **PyTom (`pytom-match-pick`)**, including mask-guided sparse template matching, ROC threshold estimation, and per-tomogram duplicate cleaning.

## Installation

```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-pytom"
```

## Included Protocols

- **Create template (`PyTomCreateTemplate`)** — Resample, invert, and center a reference volume via `pytom_create_template.py`.
- **Create mask (`PyTomCreateMask`)** — Generate a soft spherical mask via `pytom_create_mask.py`.
- **Match template (`PyTomMatchTemplate`)** — Full GPU 3D template matching (`pytom_match_template.py`) with automatic `--volume-split` OOM protection for large tomograms, per-tomogram masks, ROC estimation (`pytom_estimate_roc.py`), and optional immediate candidate extraction.
- **Mask-guided sparse match template (`PyTomMaskGuidedMatchTemplate`)** — Accelerated GPU sparse template matching evaluated strictly inside input segmentation masks (`SetOfTomoMasks`) or coordinate boxes.
- **Extract candidates (`PyTomExtractCandidates`)** — Extract particles from a completed match job using per-tomogram ROC auto-thresholds or a manual cross-correlation cutoff.
- **Clean duplicates per tomogram (`PyTomCleanDuplicates`)** — Per-tomogram minimum-distance deduplication retaining the highest-scoring peak.

## Example Workflows & Tested Starting Parameters

### Workflow A — Full-Tomogram 3D Template Matching + ROC Extraction
Tested on `42` cellular tomograms (`1022 × 1440 × 300`, `10.85 Å/px`, 80S ribosome target, 2× 20 GB GPUs):

```mermaid
flowchart LR
    V["Reference Volume<br/>(e.g. 2.71 Å/px)"] --> T["PyTomCreateTemplate<br/>(10.85 Å/px, box 64, invert)"]
    M["PyTomCreateMask<br/>(box 64, R=13.5 px, σ=1.0)"] --> MT["PyTomMatchTemplate<br/>(15°, RPC, half-precision)"]
    T --> MT
    TOMO["SetOfTomograms<br/>(10.85 Å/px)"] --> MT
    MT --> EX["PyTomExtractCandidates<br/>(ROC auto or manual CC)"]
    EX --> CL["PyTomCleanDuplicates<br/>(minDistance = 13–20 nm)"]
```

| Protocol | Key Tested Parameters |
| :--- | :--- |
| **`PyTomCreateTemplate`** | `outputVoxelSize = 10.8516`, `boxSize = 64`, `invert = True`, `center = True` |
| **`PyTomCreateMask`** | `voxelSize = 10.8516`, `boxSize = 64`, `radius = 13.5` px, `sigma = 1.0` |
| **`PyTomMatchTemplate`** | `particleDiameter = 300.0` Å, `angularSearch = 15.0°`, `zSymmetry = 1`, `minAngle = -60°`, `maxAngle = 60°`, `defocus = 4.0` µm, `voltage = 300` kV, `spherical = 2.7` mm, `amplitude = 0.1`, `halfPrecision = True`, `randomPhaseCorrection = True`, `volumeSplit = 1 1 1` *(auto-splits `2 2 1` above 240M voxels)*, `searchZ = 50 255`, `numCandidates = 1000`, `doExtract = True` |
| **`PyTomCleanDuplicates`** | `minDistance = 13.0–20.0` nm *(set to ~0.7× particle diameter)* |

### Workflow B — Mask-Guided Sparse Template Matching
Tested on `43` cellular tomograms (`818 × 818 × 240`, `12.30 Å/px`) constrained by segmentation masks (`SetOfTomoMasks`) or coordinate boxes (`SetOfCoordinates3D`):

| Parameter | Tested Starting Value |
| :--- | :--- |
| `maskSource` | `Segmentation Masks (SetOfTomoMasks)` or `3D Coordinates + Box (SetOfCoordinates3D)` |
| `particleDiameter` / `angularSearch` / `fineAngularStep` | `260.0` Å / `15.0°` / `1.0°` |
| `phaseRandomization` / `coarseStride` | `True` / `2` (`1` for small coordinate boxes) |
| `ccThreshold` / `numCandidates` / `boxSize` | `0.16` / `800` / `64` |

## Prerequisites & Configuration

Install [pytom-match-pick](https://github.com/SBC-Utrecht/pytom-match-pick) into a conda environment (default name: `pytom_tm`).

Optional override in `~/.config/scipion/scipion.conf`:
```ini
PYTOM_ENV_BIN = /path/to/conda/envs/pytom_tm/bin
```

## Documentation & References

- **pytom-match-pick Documentation:** https://sbc-utrecht.github.io/pytom-match-pick/
- **Source Repository:** https://github.com/SBC-Utrecht/pytom-match-pick
- **Reference:** Chaillet, M. L., Roet, S., Veltkamp, R. C., & Förster, F. (2025). *pytom-match-pick: A tophat-transform constraint for automated classification in template matching.* Journal of Structural Biology: X, 11, 100125. https://doi.org/10.1016/j.yjsbx.2025.100125
