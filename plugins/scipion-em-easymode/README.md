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

## Example Workflow & Tested Starting Parameters

Tested on cellular cryo-ET tomograms (`818 × 1152 × 200` to `1022 × 1440 × 300`, `9–12 Å/px`) for denoising, multi-class segmentation, membrane cleanup, and ChimeraX visualization:

```mermaid
flowchart LR
    T["Raw SetOfTomograms<br/>(~10–12 Å/px)"] --> D["ProtEasymodeDenoise<br/>(batch=2, TTA=1, iter=1)"]
    D --> S["ProtEasymodeSegment<br/>(batch=2, TTA=4)"]
    S --> C["ProtEasymodeCleanMembrane<br/>(breakBridges, minVoxels=500)"]
    S --> M["ProtEasymodeMergeMasks<br/>(membraneMargin=1, maxOverlap=0.3)"]
    M --> SP["ProtEasymodeSplitPieces<br/>(maxPiecesPerClass=150, ChimeraX)"]
```

| Protocol | Tested Starting Parameters | Notes |
| :--- | :--- | :--- |
| **`ProtEasymodeDenoise`** | `batchSize = 2`, `tta = 1`, `iterations = 1`, `gpuList = 0` | Fast single-pass restoration for `~10–12 Å/px` tomograms |
| **`ProtEasymodeSegment`** | `batchSize = 2`, `tta = 4`, `outputFormat = 0`, `invertContrast = False` | Use `tta = 4` for cleaner membrane/organelle boundaries |
| **`ProtEasymodeCleanMembrane`** | `breakBridges = True`, `bridgeRadius = 1`, `minVoxels = 500`, `exportChimeraX = True` | Removes small noise islands and breaks thin false membrane bridges |
| **`ProtEasymodeMergeMasks`** | `enableFilter = True`, `membraneMargin = 1`, `maxOverlapRatio = 0.3`, `threshold = 0.2` | Combines multi-class masks anchored to the membrane mask |
| **`ProtEasymodeSplitPieces`** | `threshold = 0.2–0.5`, `maxPiecesPerClass = 150`, `exportChimeraX = True` | Exports individually selectable/hideable pieces with `.cxc` viewer script |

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
