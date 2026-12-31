# scipion-em-isonet2

Scipion 3 plugin for **IsoNet2** tomogram denoising and missing-wedge restoration.

## Installation

```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-isonet2"
```

## Included Protocols

- **Train & Restore (`ProtIsoNet2TrainRestore`)** — Supports standard single tomograms or odd/even half-tomogram pairs, optional CTF tilt-series defocus extraction, mask generation, training, and restored tomogram output.
- **Predict with Pretrained Model (`ProtIsoNet2Predict`)** — Apply a trained IsoNet2 `.pt` checkpoint to new tomograms without retraining.

## Prerequisites & Configuration

Clone [IsoNet2](https://github.com/IsoNet-cryoET/IsoNet2) (default location: `~/IsoNet2`) and create its conda environment (default name: `isonet2`).

Optional overrides in `~/.config/scipion/scipion.conf`:
```ini
ISONET2_HOME = /path/to/IsoNet2
ISONET2_ENV_ACTIVATION = export PYTHONNOUSERSITE=1 && source /path/to/conda/etc/profile.d/conda.sh && conda activate isonet2
```

## Documentation & References

- **IsoNet2 Repository & Guide:** https://github.com/IsoNet-cryoET/IsoNet2
- **IsoNet2 Preprint:** Liu, Y.-T., Fan, H., Jih, J., Tran, L., Zhang, X., & Zhou, Z. H. (2025). *IsoNet2 determines cellular structures at submolecular resolution without averaging.* bioRxiv. https://doi.org/10.64898/2025.12.09.693325
- **Original IsoNet:** Liu, Y.-T., Zhang, H., Wang, H., Tao, C.-L., Bi, G.-Q., & Zhou, Z. H. (2022). *Isotropic reconstruction for electron tomography with deep learning.* Nature Communications, 13, 6482. https://doi.org/10.1038/s41467-022-33957-8
