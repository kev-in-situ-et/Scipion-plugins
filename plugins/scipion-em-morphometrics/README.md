# scipion-em-morphometrics

Scipion 3 plugin wrapping **Surface Morphometrics** (`surface_morphometrics` / `pycurv`) for converting membrane segmentations into 3D surface meshes, computing local curvature, generating morphometric statistics, and **visualizing `.vtp` / `.ply` curved meshes directly from Scipion**.

## Installation

```bash
scipion3 python -m pip install "git+https://github.com/kev-in-situ-et/Scipion-plugins.git#subdirectory=plugins/scipion-em-morphometrics"
```

## Included Protocols & Viewer

- **Segmentation to meshes (`MorphometricsMeshes`)** — Wraps `segmentation_to_meshes.py` with automatic YAML config generation from Scipion `SetOfTomograms` segmentations (outputs `.ply` and `.surface.vtp` meshes).
- **Curvature calculation (`MorphometricsCurvature`)** — Wraps `run_pycurv.py` to measure membrane surface curvature on generated `.surface.vtp` meshes (outputs `.AVV_rh*.vtp` meshes containing `curvedness_VV`, `kappa_1`, `kappa_2`, `mean_curvature`, `gauss_curvature`, etc., plus `.csv` tables).
- **Morphometrics stats (`MorphometricsStats`)** — Wraps `morphometrics_stats.py` to generate quantitative morphometric summary statistics and plots.
- **Built-in Scipion Viewer (`MorphometricsViewer`)** — Click **Analyze Results** on any morphometrics protocol in Scipion to inspect `.vtp` curvature meshes directly.

## Viewing Curved Meshes (`.vtp` / `.ply`)

Surface Morphometrics stores per-triangle curvature and distance measurements inside **VTK PolyData (`.vtp`)** files, which standard cryo-EM volume viewers cannot display natively. This plugin provides **three ways** to inspect your results right from Scipion's **Analyze Results** dialog:

1. **Built-in Interactive 3D VTK Viewer + Instant Transparent Figure Export (no extra installation required):**
   Uses VTK already installed in the `morphometrics` conda environment to open the color-mapped 3D mesh on a clean white background right from Scipion.
   - **`s`** — Export a high-resolution (3× supersampled) **transparent-background RGBA PNG** straight to `extra/figures/` (HUD text automatically hidden; ready to drop into Illustrator/PowerPoint).
   - **`n` / `p`** — Cycle through all scalar fields (`curvedness_VV`, `mean_curvature_VV`, `gauss_curvature_VV`, `shape_index_VV`, `kappa_1`, `kappa_2`, etc.).
   - **`m`** — Cycle colormaps (`viridis`, `plasma`, `magma`, `coolwarm`, `turbo`).
   - **`b`** — Cycle viewport background (`White` → `Dark` → `Black`).
   - **`c`** / **`h`** — Toggle colorbar or HUD overlay on/off.
2. **ParaView (recommended external viewer for full `.vtp` analysis & figures):**
   Install **[ParaView](https://www.paraview.org/download/)** (Linux tarball, apt/conda, or macOS/Windows installer) so `paraview` is on your `PATH` (or set `PARAVIEW_BIN` in `scipion.conf`). Clicking **Open in ParaView** in Scipion launches ParaView directly on the selected `.AVV_rh*.vtp` / `.surface.vtp` mesh.
3. **ChimeraX (automatic color-mapped `.ply` export):**
   Clicking **Open in ChimeraX** automatically bakes the selected `.vtp` curvature array onto a vertex-colored `.ply` mesh (using your chosen colormap) and opens it directly in ChimeraX so you can overlay it alongside tomograms or subtomogram averages.

## Example Workflow & Tested Starting Parameters

Tested on a bin-4 cellular membrane segmentation (`1022 × 1440 × 300`, `10.85 Å/px`, from MemBrain `SetOfTomoMasks`); both meshing and AVV curvature finished in **`~3 min 20 s`** on 4 CPU cores:

```mermaid
flowchart LR
    SEG["MemBrain / EasyMode<br/>SetOfTomoMasks (10.85 Å/px)"] --> MESH["MorphometricsMeshes<br/>(ds=2, octree=9, extrap=auto, 80k faces)"]
    MESH --> CURV["MorphometricsCurvature<br/>(radiusHit=9.0 nm, 4 cores)"]
    CURV --> VIZ["Analyze Results -> MorphometricsViewer<br/>(Built-in VTK: press 's' for transparent PNG)"]
    CURV --> STATS["MorphometricsStats<br/>(population CSV & plots)"]
```

| Protocol | Tested Starting Parameters | Notes |
| :--- | :--- | :--- |
| **`MorphometricsMeshes`** | `segmentationMapping = Membrane:1`, `downsampleFactor = 2`, `octreeDepth = 9`, `smoothingSteps = 1`, `pointWeight = 0.7`, `extrapolationDistance = 0` *(auto → `3.91 nm`)*, `maxTriangles = 80000` | Use `tomoFilter` (e.g. `Position_10_4`) to test on 1 tomogram first; keep `extrapolationDistance = 0` (auto) so downsampled meshes have no grid holes |
| **`MorphometricsCurvature`** | `inputMeshes = <MorphometricsMeshes job>`, `radiusHit = 9.0` nm, `minComponent = 30`, `excludeBorders = 1.0` nm, `numberOfCores = 4` | Outputs `.AVV_rh9.0.vtp` with 13 scalar fields (`curvedness_VV`, `mean_curvature_VV`, `shape_index_VV`, `kappa_1`, `kappa_2`, etc.) |
| **`MorphometricsViewer`** | `meshIndex = 0`, `scalarField = auto` (`curvedness_VV`), `colormap = viridis`, `bgStyle = White (figure-ready)`, `exportScale = 3` | Click **View 3D Mesh (Built-in VTK Viewer)**, rotate to your desired angle, and press **`s`** for a transparent-background RGBA PNG |

## Prerequisites & Configuration

1. Clone [surface_morphometrics](https://github.com/GrotjahnLab/surface_morphometrics) (default location: `~/surface_morphometrics`) and create its conda environment (default name: `morphometrics`):
   ```bash
   git clone https://github.com/GrotjahnLab/surface_morphometrics.git ~/surface_morphometrics
   cd ~/surface_morphometrics
   conda env create -f environment.yml
   ```
2. *(Optional, recommended for publication figures)* Install [ParaView](https://www.paraview.org/download/).

Optional overrides in `~/.config/scipion/scipion.conf` under `[PLUGINS]`:
```ini
MORPHOMETRICS_HOME = /path/to/surface_morphometrics
MORPHOMETRICS_ENV_BIN = /path/to/conda/envs/morphometrics/bin
PARAVIEW_BIN = /path/to/paraview
```

## Documentation & References

- **Surface Morphometrics Repository & Quantifications Guide:** https://github.com/GrotjahnLab/surface_morphometrics
- **PyCurv Repository:** https://github.com/kalemaria/pycurv
- **Surface Morphometrics:** Barad, B. A., Medina, M., Fuentes, D., Wiseman, R. L., & Grotjahn, D. A. (2023). *Quantifying organellar ultrastructure in cryo-electron tomography using a surface morphometrics pipeline.* Journal of Cell Biology, 222(4), e202204093. https://doi.org/10.1083/jcb.202204093
- **PyCurv:** Salfer, M., Collado, J. F., Baumeister, W., Fernández-Busnadiego, R., & Martínez-Sánchez, A. (2020). *Reliable estimation of membrane curvature for cryo-electron tomography.* PLOS Computational Biology, 16(8), e1007962. https://doi.org/10.1371/journal.pcbi.1007962
