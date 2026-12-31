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
