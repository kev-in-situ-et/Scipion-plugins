# scipion-em-easymode

Scipion 3 plugin for **EasyMode** deep-learning tomogram denoising, 3D membrane/organelle segmentation, mask cleanup/merging/splitting utilities, and ChimeraX inspection viewers.

## Installation

```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-easymode"
```

## Included Protocols & Viewers

- **Denoise (`ProtEasymodeDenoise`)** — GPU tomogram denoising with test-time augmentation (TTA) and iterative refinement.
- **Segment (`ProtEasymodeSegment`)** — Multi-model 3D U-Net segmentation outputting `SetOfTomoMasks`.
- **Clean Membrane (`ProtEasymodeCleanMembrane`)** — Morphological filtering and connected-component cleanup of membrane segmentations.
- **Merge Masks (`ProtEasymodeMergeMasks`)** — Combine multiple mask sets into unified multi-label masks with ChimeraX viewer support (`EasymodeMergeMasksViewer`).
- **Merge Segmentations (`ProtEasymodeMergeSegmentations`)** — Multi-class segmentation merging.
- **Split Pieces (`ProtEasymodeSplitPieces`)** — Split connected membrane/segmentation masks into individually addressable pieces with ChimeraX viewer (`EasymodeSplitPiecesViewer`).

## Prerequisites & Configuration

Install [EasyMode](https://github.com/mgflast/easymode) into a conda environment (default name: `easymode_env`).

Optional overrides in `~/.config/scipion/scipion.conf`:
```ini
EASYMODE_ENV_ACTIVATION = source /path/to/conda/etc/profile.d/conda.sh && conda activate easymode_env
EASYMODE_ENV_BIN = /path/to/conda/envs/easymode_env/bin
```

## Documentation & References

- **EasyMode Documentation:** https://mgflast.github.io/easymode/
- **Source Repository:** https://github.com/mgflast/easymode
- **Reference:** So-Last, M. G. F., Burt, A., Hale, T., & Allegretti, M. (2026). *Easymode: general pretrained networks for cellular cryo-ET enable flexible approaches to subtomogram averaging.* bioRxiv. https://doi.org/10.64898/2026.05.19.726344
