# Aquilos 2 Zero-Fiducial 3D iFLM → FIB Correlator

Standalone PyQt5 + Matplotlib CLEM targeting and post-milling verification GUIs for **Thermo Fisher Aquilos 2** (with integrated fluorescence microscope, iFLM). Warps 3×3 iFLM tilesets and 81-slice Z-stacks directly onto **pre-milling FIB** and **final polished lamella** views **without fiducial beads**.

> **Note:** This is a standalone Python tool — it does **not** require Scipion.

---

## Key Capabilities

- **Native `MapsProject.xml` & Standalone 3×3 `*_MIP` Support:**
  - Automatically parses Thermo Fisher `MapsProject.xml` WCF metadata (`AnnotationLayer` lamella crosshairs, WPF 3-point SEM→iFLM alignment matrices, and `image_pyramid` Z-stacks), or falls back to standalone 3×3 iFLM MIP/Z-stack directories + AutoTEM `Sites/` folders.
- **Zero-Fiducial 3D Tilted-Plane Physics (`Scale`, `Rx` Pitch, `Ry` Roll, `Rz` Yaw, `Tx`, `Ty`, `Tz`):**
  - Automatically measures the local 3D carbon-foil plane $z_{\text{carbon}}(x, y) = z_0 + s_x x + s_y y$ from the **81-slice `L385` reflection Z-stack** to predict local grid pitch ($\alpha_{\text{eff}} = \alpha_{\text{stage}} + \text{Pitch}_{\text{L385}}$) and roll ($\text{Roll} = \text{Roll}_{\text{sys}} + \text{Roll}_{\text{L385}}$), combined with Aquilos 2 magnification scale calibration (`Scale ≈ 0.955`) and **3D PSF chromatic aberration correction** (aligning FL470 & FL565 to L385 reflection in X, Y, and Z).
  - Achieves **~0.18–0.32 µm RMS** (sub-pixel in iFLM) across entire 1.5 mm grids without fiducial beads, transferring directly across grids and biological samples.
- **Interactive 200 nm Lamella Targeting Bar (`Place Lamella (200 nm)`):**
  - Left-click/drag on the pre-milling FIB view to place a true-physical-scale `200 nm × 12.0 µm` (adjustable) white lamella line, simultaneously back-projected onto the iFLM view to confirm which fluorescent targets are captured inside the lamella.
- **Automatic Pre-Mill → Final Polished Lamella Drift Lock:**
  - Switches cleanly from `Pre-Mill: Reference-Definition` to `Final: Polishing 2 Lamella (Drift-Locked)` (`LamellaEvaluationImages/*Polishing*Ion*.png`), locking the unmilled outer wings via masked NCC (`Border NCC ~0.43–0.61`) to transfer both the 3D fluorescence and your placed `200 nm` lamella line directly onto the finished lamella.
- **Quantifoil Carbon-Hole Overlay & Adaptive-CC Diagnostics:**
  - Overlays bandpass-filtered `L385` carbon holes (`Cyan Holes`), computes live crop-adaptive Bump-Energy & Top-Lit Dome Shading CC, and compares Manual 3D, Best-Fit 3D Euler (5-DOF), Full Affine (6-DOF), and Projective Homography (8-DOF) residuals with Leave-One-Out CV.

### Example Results

**Whole-grid zero-fiducial 3D calibration across 10 lamellae (`Scale=0.9545`, `Roll_sys=+3.75°`, `Rz=-0.68°` + per-site `L385` carbon-foil plane):**

![Whole-Grid 3D Calibration](docs/all_10_lamellae_calibrated_grid.png)

**Automatic drift-locked transfer from Pre-Milling FIB → Final Polished Lamella (`Polishing 2 - Ion Image.png`):**

![Pre-Mill vs Final Polished Lamella](docs/premill_vs_final_lamella_toxo.png)

---

## Installation

Install into any clean Python 3.9+ / conda environment (separate from Scipion to avoid Qt library conflicts):

```bash
conda create -n aquilos-clem python=3.10 -y
conda activate aquilos-clem
pip install -r requirements.txt
```

---

## Usage

### 1. Interactive Cropped 3D Explorer & Lamella Targeting GUI (Recommended)
```bash
python lamella_aberration_analyzer.py /path/to/Aquilos_Project_Folder "Lamella (5)"
```
*(Omit arguments to pick a project folder interactively.)*

**Controls:**
- **Arrow buttons (`◀◀ ◀ [val] ▶ ▶▶`)** for `Rx Pitch(α)`, `Ry Roll`, `Rz Yaw`, `Tx`, `Ty`, `Tz`, and `Scale` (plus optional mouse drag-rotate mode).
- **`Apply Grid 3D Calib (L385+Scale)`** — applies the measured local `L385` carbon-foil 3D plane + Aquilos 2 calibration constants.
- **`Auto-XY Lock (2-DOF)`** — holds calibrated 3D angles & scale fixed and slides `(Tx, Ty)` to lock onto dome/bump features.
- **`Place Lamella (200 nm)`** — click/drag on the FIB panel to place a true-scale `200 nm` white lamella line (mirrored on iFLM and drift-locked onto the final polished lamella).
- **`FIB:` dropdown** — flip between `Pre-Mill: Reference-Definition (Zoomed)` and `Final: Polishing 2 Lamella (Drift-Locked)`.
- **`Save Pairs + Nudges`** — persists per-site nudges, clicked pairs, and placed lamella coordinates under `~/.aquilos_iflm_fib_gui/` (override via `AQUILOS_GUI_HOME`).

### 2. Full 3×3 Grid Overview & 3D Z-Ruler Correlator GUI
```bash
python aquilos_iflm_fib_correlator.py /path/to/Aquilos_Project_Folder
```
- **Tab 1:** Full stitched 3×3 iFLM overview with clickable AutoTEM/Maps lamella crosshairs.
- **Tab 2:** Pre-milling & final FIB overlay with 81-slice Z-profile extraction (`Δz` carbon-to-target parallax ruler), carbon-hole overlay, and per-site nudge persistence.

---

## Instrument Calibration Notes

Default built-in calibration values reflect a Thermo Fisher Aquilos 2 with Zeiss 20×/0.7 iFLM objective:
- **3D PSF Chromatic Aberration (relative to L385 reflection):** `FL470: Δx = -1.715 µm, Δy = +0.061 µm, Δz = -1.273 µm`; `FL565: Δx = -1.823 µm, Δy = +0.166 µm, Δz = -1.119 µm`. Supply your own bead CSV via `AQUILOS_CHROMATIC_CSV`.
- **iFLM → FIB 3D Calibration:** `Scale = 0.9545`, `dPitch_sys = -0.19°`, `Roll_sys = +3.75°`, `Rz_sys = -0.68°`. Can be overridden per project in `~/.aquilos_iflm_fib_gui/registrations/<project>_sem35_to_iflm.json` under `"aquilos_3d_cal"`.
