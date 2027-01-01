#!/usr/bin/env python3
"""
Aquilos 2 Interactive 3D XYZ Rotation, Cropped View & Adaptive-CC Explorer
==========================================================================
Opens directly on a zoomed-in crop of a lamella site (default: Lamella (5)) so you can:
  1. Interactively rotate & translate the iFLM overlay in full 3D:
       - Rx (Pitch / effective FIB grazing tilt α)
       - Ry (Roll / left-right grid tilt dz/dx)
       - Rz (Yaw / in-plane grid rotation)
       - Tx, Ty, Tz (3D shifts)
     via smooth live sliders, fine spinboxes, OR direct mouse drag on the cropped FIB image!
  2. Pick paired corresponding parasite points [iFLM left] <-> [Pre-Mill FIB right]
     and immediately compare:
       - Manual 3D (Rx, Ry, Rz, Tx, Ty, Tz)
       - Best-Fit 3D Rigid Euler (5-DOF from pairs: Tx, Ty, Rx, Ry, Rz)
       - Full 2D Affine (6-DOF: reveals any extra scale/shear beyond pure 3D rotation)
       - Projective Homography (8-DOF: reveals any perspective/keystone)
  3. Watch a live ADAPTIVE Cross-Correlation scoreboard computed strictly inside your
     currently zoomed crop (Parasite Bump-Energy CC + Top-Lit Dome Shading CC +
     Carbon-Hole Lattice CC), with a live peak tracker ("Restore Best CC").
  4. Directly compare your optimal (Rx, Ry) against the local 3D Carbon-Foil Plane
     measured automatically from the 81-slice L385 reflection Z-stack (Pitch, Roll,
     and Foil Flatness RMS) to test whether the grid itself carries enough 3D info
     to correct each lamella automatically!
"""

import os
import sys
import json
import math
import glob
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares, minimize
from skimage.transform import AffineTransform, ProjectiveTransform

from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aquilos_iflm_fib_correlator as core


def compute_loo_error_um(src_pts, dst_pts, model_cls, fib_px_um):
    """Leave-One-Out cross-validation RMS error (µm) on FIB plane."""
    n = len(src_pts)
    min_n = 4 if model_cls is AffineTransform else 5
    if n < min_n:
        return None
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    sq_errs = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        tf = model_cls()
        if tf.estimate(src[mask], dst[mask]):
            pred = tf(src[i:i + 1])[0]
            sq_errs.append(np.sum((pred - dst[i]) ** 2))
    if not sq_errs:
        return None
    return float(np.sqrt(np.mean(sq_errs)) * fib_px_um)


def euler3d_uv_to_fib(uv_arr, u0, v0, iflm_px, fib_px, H_fib, W_fib, tx, ty, tz, rx_alpha, ry_roll, rz_yaw):
    """
    Exact proper 3D Euler rotation R = Rx(alpha) * Ry(-roll) * Rz(-yaw) applied to
    iFLM plane points (du, dv, z=tz):
      x1 =  cos(-yaw)*du - sin(-yaw)*dv
      y1 =  sin(-yaw)*du + cos(-yaw)*dv
      X_fib = cos(roll)*x1 - sin(roll)*tz + tx
      Y_fib = y1*sin(alpha) + (sin(roll)*x1 + cos(roll)*tz)*cos(alpha) + ty
    """
    uv = np.asarray(uv_arr, dtype=np.float64)
    du = (uv[:, 0] - u0) * iflm_px
    dv = (uv[:, 1] - v0) * iflm_px
    sa = max(math.sin(math.radians(rx_alpha)), 0.05)
    ca = math.cos(math.radians(rx_alpha))
    cf = max(math.cos(math.radians(ry_roll)), 0.1)
    sf = math.sin(math.radians(ry_roll))
    r = math.radians(-rz_yaw)
    cr, sr = math.cos(r), math.sin(r)

    x1 = cr * du - sr * dv
    y1 = sr * du + cr * dv
    fx = W_fib * 0.5 + (cf * x1 - sf * tz + tx) / fib_px
    fy = H_fib * 0.5 + (y1 * sa + (sf * x1 + cf * tz) * ca + ty) / fib_px
    return np.column_stack([fx, fy])


def euler3d_fib_to_uv(xx, yy, u0, v0, iflm_px, fib_px, H_fib, W_fib, tx, ty, tz, rx_alpha, ry_roll, rz_yaw):
    """Exact analytical inverse of euler3d_uv_to_fib on the plane z = tz."""
    sa = max(math.sin(math.radians(rx_alpha)), 0.05)
    ca = math.cos(math.radians(rx_alpha))
    cf = max(math.cos(math.radians(ry_roll)), 0.1)
    sf = math.sin(math.radians(ry_roll))
    r = math.radians(rz_yaw)
    cr, sr = math.cos(r), math.sin(r)

    dx_fib = (xx - W_fib * 0.5) * fib_px
    dy_fib = (yy - H_fib * 0.5) * fib_px
    x1 = (dx_fib - tx + sf * tz) / cf
    y1 = (dy_fib - ty - (sf * x1 + cf * tz) * ca) / sa
    uu = u0 + (cr * x1 - sr * y1) / iflm_px
    vv = v0 + (sr * x1 + cr * y1) / iflm_px
    return uu, vv


def fit_euler3d_model(src_uv, dst_fib, u0, v0, iflm_px, fib_px, H_fib, W_fib, init_params):
    """
    Fit exact 3D Euler rigid-plane projection from clicked pairs:
      - n >= 3: 5-DOF (tx, ty, rx_alpha, ry_roll, rz_yaw) with tz=0
      - n == 2: 4-DOF (tx, ty, rx_alpha, rz_yaw) with ry_roll fixed
    """
    src = np.asarray(src_uv, dtype=np.float64)
    dst = np.asarray(dst_fib, dtype=np.float64)
    n = len(src)
    tx0, ty0, rx0, ry0, rz0 = init_params

    if n >= 3:
        def resid(p):
            pred = euler3d_uv_to_fib(src, u0, v0, iflm_px, fib_px, H_fib, W_fib, p[0], p[1], 0.0, p[2], p[3], p[4])
            return (pred - dst).ravel()

        res = least_squares(
            resid,
            x0=[tx0, ty0, rx0, ry0, rz0],
            bounds=([-60.0, -60.0, 3.0, -15.0, -45.0], [60.0, 60.0, 35.0, 15.0, 45.0]),
        )
        tx, ty, rx, ry, rz = [float(v) for v in res.x]
    else:
        def resid(p):
            pred = euler3d_uv_to_fib(src, u0, v0, iflm_px, fib_px, H_fib, W_fib, p[0], p[1], 0.0, p[2], ry0, p[3])
            return (pred - dst).ravel()

        res = least_squares(
            resid,
            x0=[tx0, ty0, rx0, rz0],
            bounds=([-60.0, -60.0, 3.0, -45.0], [60.0, 60.0, 35.0, 45.0]),
        )
        tx, ty, rx, rz = [float(v) for v in res.x]
        ry = float(ry0)

    pred = euler3d_uv_to_fib(src, u0, v0, iflm_px, fib_px, H_fib, W_fib, tx, ty, 0.0, rx, ry, rz)
    diff_um = (pred - dst) * fib_px
    rms_x = float(np.sqrt(np.mean(diff_um[:, 0] ** 2)))
    rms_y = float(np.sqrt(np.mean(diff_um[:, 1] ** 2)))
    rms_tot = float(np.sqrt(np.mean(np.sum(diff_um ** 2, axis=1))))

    # Leave-One-Out CV for 5-DOF Euler when n >= 4
    loo = None
    if n >= 4:
        sq = []
        for i in range(n):
            m = np.ones(n, dtype=bool); m[i] = False
            def r_i(p):
                pr = euler3d_uv_to_fib(src[m], u0, v0, iflm_px, fib_px, H_fib, W_fib, p[0], p[1], 0.0, p[2], p[3], p[4])
                return (pr - dst[m]).ravel()
            ri = least_squares(r_i, x0=[tx, ty, rx, ry, rz], bounds=([-60, -60, 3, -15, -45], [60, 60, 35, 15, 45]))
            pi = euler3d_uv_to_fib(src[i:i + 1], u0, v0, iflm_px, fib_px, H_fib, W_fib, ri.x[0], ri.x[1], 0.0, ri.x[2], ri.x[3], ri.x[4])[0]
            sq.append(np.sum((pi - dst[i]) ** 2))
        loo = float(np.sqrt(np.mean(sq)) * fib_px)

    return {
        "params": [tx, ty, rx, ry, rz],
        "pred": pred, "diff_um": diff_um,
        "rms_x": rms_x, "rms_y": rms_y, "rms_tot": rms_tot, "loo": loo,
    }


def measure_l385_grid_plane(stack_dir, u0, v0, n_z=81, z_step_um=0.5, px_um=0.49818, half_px=70):
    """
    Measure the local 3D carbon-foil plane z_carbon(x, y) = z0 + sx*x + sy*y directly
    from the 81-slice L385 reflection Z-stack around (u0, v0).
    Returns pitch_deg (dz/dy), roll_deg (dz/dx), plane_rms_um, best_z, hole_bp_full.
    """
    if not stack_dir or not os.path.isdir(stack_dir):
        return None
    col_t = int(np.clip(int(u0) // 1000, 0, 2))
    row_t = int(np.clip(int(v0) // 1000, 0, 2))
    tile_tag = f"{row_t}x{col_t}"
    lx0 = int(round(u0)) - col_t * 1000
    ly0 = int(round(v0)) - row_t * 1000
    y0 = max(4, ly0 - half_px); y1 = min(996, ly0 + half_px)
    x0 = max(4, lx0 - half_px); x1 = min(996, lx0 + half_px)
    h, w = y1 - y0, x1 - x0
    if h < 24 or w < 24:
        return None

    # Sample every 2nd slice for fast (~0.4s) 3D plane extraction, refine around peak
    zs_coarse = list(range(0, n_z, 2))
    vol = np.zeros((len(zs_coarse), h, w), dtype=np.float32)
    valid_slices = 0
    for idx, zi in enumerate(zs_coarse):
        fp = os.path.join(stack_dir, f"stack_z{zi:03d}_{tile_tag}_L385_refl.tif")
        if os.path.exists(fp):
            vol[idx] = tifffile.imread(fp)[y0:y1, x0:x1].astype(np.float32)
            valid_slices += 1
    if valid_slices < 5:
        return None

    # Focus sharpness proxy (high-pass energy + intensity) on 7x7 grid of sub-blocks
    step = 12
    xs_um, ys_um, zs_um = [], [], []
    # Find overall carbon peak Z first to restrict outliers
    z_energy = np.array([float(np.std(vol[i] - gaussian_filter(vol[i], 3.0))) for i in range(len(zs_coarse))])
    best_ci = int(np.argmax(z_energy))
    best_z = int(zs_coarse[best_ci])
    z_lo = max(0, best_ci - 12)
    z_hi = min(len(zs_coarse), best_ci + 13)

    for by in range(6, h - 6, step):
        for bx in range(6, w - 6, step):
            sub = vol[z_lo:z_hi, by - 6:by + 6, bx - 6:bx + 6]
            # Carbon film has sharp local reflection intensity + hole edge contrast
            prof = np.std(sub, axis=(1, 2)) + 0.15 * np.mean(sub, axis=(1, 2))
            prof = gaussian_filter1d(prof, 1.0)
            pk = int(np.argmax(prof))
            if pk <= 0 or pk >= len(prof) - 1:
                continue
            # Parabolic sub-slice peak interpolation
            y_m, y_0, y_p = float(prof[pk - 1]), float(prof[pk]), float(prof[pk + 1])
            denom = (y_m - 2.0 * y_0 + y_p)
            delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-8 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            z_sl = zs_coarse[z_lo + pk] + 2.0 * delta
            xs_um.append((x0 + bx - lx0) * px_um)
            ys_um.append((y0 + by - ly0) * px_um)
            zs_um.append(z_sl * z_step_um)

    if len(xs_um) < 10:
        return None

    X = np.column_stack([np.ones(len(xs_um)), xs_um, ys_um])
    Z = np.asarray(zs_um, dtype=np.float64)
    # Robust 2-pass IRLS plane fit (drops parasite-occluded outlier blocks)
    coef, _, _, _ = np.linalg.lstsq(X, Z, rcond=None)
    res = Z - X @ coef
    mad = float(np.median(np.abs(res - np.median(res)))) + 1e-4
    inl = np.abs(res - np.median(res)) < 2.2 * 1.4826 * mad
    if inl.sum() >= 8:
        coef, _, _, _ = np.linalg.lstsq(X[inl], Z[inl], rcond=None)
        res = Z[inl] - X[inl] @ coef
    plane_rms = float(np.sqrt(np.mean(res ** 2)))
    sx, sy = float(coef[1]), float(coef[2])
    roll_deg = math.degrees(math.atan(sx))
    pitch_deg = math.degrees(math.atan(sy))

    # Build bandpass carbon-hole map at best_z for cyan overlay & Hole-CC
    hole_bp_full = np.zeros((3000, 3000), dtype=np.float32)
    fp_best = os.path.join(stack_dir, f"stack_z{best_z:03d}_{tile_tag}_L385_refl.tif")
    if os.path.exists(fp_best):
        tile_im = tifffile.imread(fp_best).astype(np.float32)
        bp = gaussian_filter(tile_im, 1.0) - gaussian_filter(tile_im, 3.8)
        bp = bp / (np.std(bp) + 1e-6)
        hole_bp_full[row_t * 1000:(row_t + 1) * 1000, col_t * 1000:(col_t + 1) * 1000] = bp

    return {
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "plane_rms_um": plane_rms,
        "best_z": best_z,
        "n_inliers": int(inl.sum()) if inl.sum() >= 8 else len(xs_um),
        "hole_bp_full": hole_bp_full,
    }


class ArrowSpin3D(QtWidgets.QWidget):
    """Tactile arrow-button + precision QDoubleSpinBox control (◀◀ ◀ [val] ▶ ▶▶) for repeatable 3D nudges."""
    valueChanged = QtCore.pyqtSignal(float)

    def __init__(self, label, vmin, vmax, val, fine_step=0.2, coarse_step=1.0, suffix="", color="#f8fafc", decimals=2):
        super().__init__()
        self._vmin = vmin
        self._vmax = vmax
        self._updating = False
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(2, 0, 6, 0)
        lay.setSpacing(2)

        lbl = QtWidgets.QLabel(label)
        lbl.setStyleSheet(f"font-weight: bold; color: {color};")
        lay.addWidget(lbl)

        btn_style = (
            "QPushButton { background-color: #21262d; border: 1px solid #30363d; "
            "padding: 2px 5px; border-radius: 3px; font-weight: bold; min-width: 22px; }"
            "QPushButton:hover { background-color: #388bfd; color: white; }"
            "QPushButton:pressed { background-color: #1f6feb; }"
        )

        def _mk_btn(txt, delta, tip):
            b = QtWidgets.QPushButton(txt)
            b.setStyleSheet(btn_style)
            b.setToolTip(tip)
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(300)
            b.setAutoRepeatInterval(110)
            b.clicked.connect(lambda _=False, d=delta: self._step(d))
            return b

        lay.addWidget(_mk_btn("◀◀", -coarse_step, f"-{coarse_step:g}{suffix}"))
        lay.addWidget(_mk_btn("◀", -fine_step, f"-{fine_step:g}{suffix}"))

        self.spn = QtWidgets.QDoubleSpinBox()
        self.spn.setRange(vmin, vmax)
        self.spn.setSingleStep(round(fine_step * 0.5, decimals))
        self.spn.setDecimals(decimals)
        if suffix:
            self.spn.setSuffix(suffix)
        self.spn.setValue(val)
        self.spn.setFixedWidth(78)
        self.spn.valueChanged.connect(self._on_spn)
        lay.addWidget(self.spn)

        lay.addWidget(_mk_btn("▶", fine_step, f"+{fine_step:g}{suffix}"))
        lay.addWidget(_mk_btn("▶▶", coarse_step, f"+{coarse_step:g}{suffix}"))

    def value(self):
        return float(self.spn.value())

    def setValue(self, val, emit=False):
        self._updating = True
        self.spn.setValue(float(np.clip(val, self._vmin, self._vmax)))
        self._updating = False
        if emit:
            self.valueChanged.emit(self.value())

    def _step(self, delta):
        nv = float(np.clip(round(self.spn.value() + delta, 4), self._vmin, self._vmax))
        self.spn.setValue(nv)

    def _on_spn(self, v):
        if self._updating:
            return
        self.valueChanged.emit(float(v))


class AberrationAnalyzerGUI(QtWidgets.QMainWindow):
    def __init__(self, proj_dir=None, initial_site=None):
        super().__init__()
        self.setWindowTitle(f"Aquilos 2 3D Rotation & Adaptive-CC Explorer — {initial_site}")
        self.resize(1680, 1020)

        if not proj_dir or not os.path.isdir(proj_dir):
            proj_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Aquilos 2 / Maps Project Folder")
            if not proj_dir:
                raise SystemExit("No project directory selected.")
        self.proj_dir = proj_dir
        self.maps_data = None
        self.active_tile = None
        self.iflm = None
        self.stage35_to_mip = None
        self.aquilos_cal = {"scale": 0.9545, "dpitch_sys": -0.19, "roll_sys": 3.75, "rz_sys": -0.68}

        # Auto-detect native MapsProject.xml (>= 8 KB) vs standalone 3x3 *_MIP project
        xml_cands = [os.path.join(proj_dir, "MapsProject.xml")] + sorted(glob.glob(os.path.join(proj_dir, "*", "MapsProject.xml")))
        maps_xml = None
        best_sz = 0
        for p in xml_cands:
            if os.path.isfile(p) and os.path.getsize(p) > best_sz:
                maps_xml, best_sz = p, os.path.getsize(p)
        if maps_xml and best_sz >= 8000:
            md = core.MapsProjectData(maps_xml)
            if md.iflm_groups:
                self.maps_data = md

        if self.maps_data is None:
            mip_dirs = sorted(glob.glob(os.path.join(proj_dir, "iflm", "*_MIP")) + glob.glob(os.path.join(proj_dir, "*_MIP")))
            self.mip_dir = next((d for d in mip_dirs if "toxoplasma" in d.lower()), mip_dirs[0] if mip_dirs else os.path.join(proj_dir, "iflm", "toxoplasma_2_stack_81_MIP"))
            self.iflm = core.read_iflm_mip_dir(self.mip_dir)

        reg_p = os.path.join(
            os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), "registrations"),
            f"{os.path.basename(proj_dir.rstrip('/'))}_sem35_to_iflm.json",
        )
        if os.path.exists(reg_p):
            rj = json.load(open(reg_p))
            self.stage35_to_mip = np.asarray(rj["stage35_to_mip_matrix"], dtype=np.float64)
            if "aquilos_3d_cal" in rj:
                self.aquilos_cal.update(rj["aquilos_3d_cal"])

        self.nudges_path = os.path.join(
            os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), "sessions"),
            f"{os.path.basename(proj_dir.rstrip('/'))}_site_nudges.json",
        )
        self.saved_nudges = {}
        if os.path.exists(self.nudges_path):
            try:
                self.saved_nudges = json.load(open(self.nudges_path)).get("sites", {})
            except Exception:
                pass

        self.sites = {}
        for sd in sorted(glob.glob(os.path.join(proj_dir, "*", "Sites", "*")) + glob.glob(os.path.join(proj_dir, "Sites", "*")), key=lambda p: core.natkey(os.path.basename(p))):
            nm = os.path.basename(sd)
            if glob.glob(os.path.join(sd, "LoggedReferences", "*chunk-mill-pattern-reference-001.png")):
                if self.maps_data is not None:
                    ch = self.maps_data.crosshairs.get(nm)
                    if not (ch and ch.get("tile") is not None):
                        continue
                self.sites[nm] = sd

        self.site_name = initial_site if initial_site in self.sites else (next(iter(self.sites)) if self.sites else None)
        self.u0, self.v0 = 1500.0, 1500.0
        self.fib_img = None
        self.fib_meta = None
        self.fib_path = None
        self.pre_fib_shape = None
        self.pre_fib_px = None
        self.fib_drift_um = (0.0, 0.0)
        self._fib_drift_cache = {}
        self.lamella_site_um = None  # (lx_um, ly_um) in Pre-Mill FIB physical µm from center
        self._placing_lamella_drag = False
        self.fib_cache = {}          # precomputed bg, hp, bump, not_ice for fast ~25 ms updates
        self.grid_plane_cache = {}   # site_name -> L385 3D grid plane dict
        self.z_slice_imgs = None
        self.cropped_mode = True
        self.best_cc_state = None    # (score, (tx, ty, tz, rx, ry, rz))

        # Drag-to-rotate state
        self._dragging = False
        self._drag_btn = None
        self._drag_shift = False
        self._drag_xy0 = None
        self._drag_p0 = None

        self.pts_iflm = []
        self.pts_fib = []

        self._build_ui()
        if self.site_name:
            idx = self.cmb_site.findText(self.site_name)
            if idx >= 0:
                self.cmb_site.blockSignals(True)
                self.cmb_site.setCurrentIndex(idx)
                self.cmb_site.blockSignals(False)
        self.load_site(self.site_name)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        central.setStyleSheet("QWidget { background-color: #161b22; color: #e6edf3; } QPushButton { background-color: #21262d; border: 1px solid #30363d; padding: 4px 8px; border-radius: 4px; } QPushButton:hover { background-color: #30363d; } QComboBox, QDoubleSpinBox, QSpinBox { background-color: #0d1117; border: 1px solid #30363d; padding: 2px; }")
        self.setCentralWidget(central)
        lay = QtWidgets.QVBoxLayout(central)
        lay.setSpacing(5)
        lay.setContentsMargins(6, 6, 6, 6)

        # Row 1: Site, FIB View, Mouse Mode, Display Warp, Cropped toggle, Channels, Opacity
        r1 = QtWidgets.QHBoxLayout()
        r1.addWidget(QtWidgets.QLabel("Site:"))
        self.cmb_site = QtWidgets.QComboBox()
        for nm in self.sites:
            self.cmb_site.addItem(nm)
        self.cmb_site.currentTextChanged.connect(self.load_site)
        r1.addWidget(self.cmb_site)

        r1.addWidget(QtWidgets.QLabel("FIB:"))
        self.cmb_fib = QtWidgets.QComboBox()
        self.cmb_fib.addItems(core.FIB_VIEW_MODES)
        self.cmb_fib.setMaximumWidth(210)
        self.cmb_fib.currentIndexChanged.connect(lambda: self.load_site(self.site_name, keep_pairs=True))
        r1.addWidget(self.cmb_fib)

        r1.addWidget(QtWidgets.QLabel("Mouse Mode:"))
        self.cmb_mouse = QtWidgets.QComboBox()
        self.cmb_mouse.addItems([
            "Pick Pairs (Left=Click, Right=Undo)",
            "Drag 3D Rotate (L=Yaw/Pitch, R=Roll/Z, Shift+L=XY)",
        ])
        self.cmb_mouse.setStyleSheet("background-color: #1f3a5f; font-weight: bold;")
        r1.addWidget(self.cmb_mouse)

        r1.addWidget(QtWidgets.QLabel("Warp:"))
        self.cmb_model = QtWidgets.QComboBox()
        self.cmb_model.addItems([
            "0. Manual 3D (Rx/Ry/Rz/Tx/Ty/Tz)",
            "1. Best-Fit 3D Euler (5-DOF pairs)",
            "2. Full 2D Affine (6-DOF pairs)",
            "3. Homography (8-DOF pairs)",
        ])
        self.cmb_model.currentIndexChanged.connect(self.refresh_all)
        r1.addWidget(self.cmb_model)

        self.btn_crop = QtWidgets.QPushButton("View: Cropped Cluster")
        self.btn_crop.setCheckable(True)
        self.btn_crop.setChecked(True)
        self.btn_crop.setStyleSheet("QPushButton:checked { background-color: #0e7490; font-weight: bold; }")
        self.btn_crop.clicked.connect(self.on_toggle_crop)
        r1.addWidget(self.btn_crop)

        self.btn_lamella = QtWidgets.QPushButton("Place Lamella (200 nm)")
        self.btn_lamella.setCheckable(True)
        self.btn_lamella.setChecked(False)
        self.btn_lamella.setStyleSheet(
            "QPushButton { background-color: #334155; font-weight: bold; }"
            "QPushButton:checked { background-color: #f8fafc; color: #0f172a; border: 2px solid #38bdf8; }"
        )
        self.btn_lamella.setToolTip("Toggle ON then left-click (or drag) on the FIB view to place a true-scale 200 nm white lamella target line (right-click clears).")
        self.btn_lamella.clicked.connect(self.on_toggle_place_lamella)
        r1.addWidget(self.btn_lamella)

        self.spn_lam_w = QtWidgets.QDoubleSpinBox()
        self.spn_lam_w.setRange(2.0, 35.0); self.spn_lam_w.setSingleStep(1.0); self.spn_lam_w.setDecimals(1)
        self.spn_lam_w.setValue(12.0); self.spn_lam_w.setSuffix("µm"); self.spn_lam_w.setFixedWidth(68)
        self.spn_lam_w.setToolTip("Lamella width (µm)")
        self.spn_lam_w.valueChanged.connect(self.refresh_all)
        r1.addWidget(self.spn_lam_w)

        self.spn_lam_t = QtWidgets.QSpinBox()
        self.spn_lam_t.setRange(50, 1000); self.spn_lam_t.setSingleStep(50)
        self.spn_lam_t.setValue(200); self.spn_lam_t.setSuffix("nm"); self.spn_lam_t.setFixedWidth(66)
        self.spn_lam_t.setToolTip("Lamella thickness (nm)")
        self.spn_lam_t.valueChanged.connect(self.refresh_all)
        r1.addWidget(self.spn_lam_t)

        btn_clr_lam = QtWidgets.QPushButton("×")
        btn_clr_lam.setFixedWidth(24)
        btn_clr_lam.setToolTip("Clear placed lamella target line")
        btn_clr_lam.clicked.connect(self.clear_lamella_site)
        r1.addWidget(btn_clr_lam)

        self.chk_chrom = QtWidgets.QCheckBox("Chrom3D"); self.chk_chrom.setChecked(True)
        self.chk_chrom.stateChanged.connect(self.on_z_or_chrom_changed)
        r1.addWidget(self.chk_chrom)

        self.chk_ch0 = QtWidgets.QCheckBox("Ch0 (Red/Mag)"); self.chk_ch0.setChecked(True)
        self.chk_ch1 = QtWidgets.QCheckBox("Ch1 (Green/Lime)"); self.chk_ch1.setChecked(self.maps_data is not None)
        self.chk_holes = QtWidgets.QCheckBox("Cyan Holes"); self.chk_holes.setChecked(self.maps_data is not None)
        for cb in (self.chk_ch0, self.chk_ch1, self.chk_holes):
            cb.stateChanged.connect(self.refresh_all)
            r1.addWidget(cb)

        r1.addWidget(QtWidgets.QLabel("Op:"))
        self.spn_op = QtWidgets.QSpinBox()
        self.spn_op.setRange(0, 100); self.spn_op.setSingleStep(10); self.spn_op.setValue(68); self.spn_op.setSuffix("%")
        self.spn_op.setFixedWidth(64)
        self.spn_op.valueChanged.connect(self.refresh_all)
        r1.addWidget(self.spn_op)
        lay.addLayout(r1)

        # Row 2: Full 3D XYZ Rotation Arrow Controls (Rx Pitch, Ry Roll, Rz Yaw) + Action Buttons
        r2 = QtWidgets.QHBoxLayout()
        self.ctrl_rx = ArrowSpin3D("Rx Pitch(α):", 3.0, 35.0, 11.5, fine_step=0.2, coarse_step=1.0, suffix="°", color="#38bdf8")
        self.ctrl_ry = ArrowSpin3D("Ry Roll:", -15.0, 15.0, 0.0, fine_step=0.2, coarse_step=1.0, suffix="°", color="#fb923c")
        self.ctrl_rz = ArrowSpin3D("Rz Yaw:", -45.0, 45.0, 0.0, fine_step=0.2, coarse_step=1.0, suffix="°", color="#a78bfa")
        for c in (self.ctrl_rx, self.ctrl_ry, self.ctrl_rz):
            c.valueChanged.connect(self.on_3d_param_changed)
            r2.addWidget(c)

        btn_grid = QtWidgets.QPushButton("Apply Grid 3D Calib (L385+Scale)")
        btn_grid.setStyleSheet("background-color: #155e75; font-weight: bold;")
        btn_grid.clicked.connect(self.apply_l385_grid_tilt)
        r2.addWidget(btn_grid)

        btn_xy = QtWidgets.QPushButton("Auto-XY Lock (2-DOF)")
        btn_xy.setStyleSheet("background-color: #0f766e; font-weight: bold;")
        btn_xy.setToolTip("Holds calibrated 3D angles & Scale rock-solid and slides only (Tx, Ty) to maximize Bump-Energy CC.")
        btn_xy.clicked.connect(self.auto_xy_lock_2dof)
        r2.addWidget(btn_xy)

        btn_opt = QtWidgets.QPushButton("Opt 5D CC (Crop)")
        btn_opt.setStyleSheet("background-color: #166534; font-weight: bold;")
        btn_opt.clicked.connect(self.optimize_adaptive_cc_in_crop)
        r2.addWidget(btn_opt)

        btn_best = QtWidgets.QPushButton("Peak CC")
        btn_best.clicked.connect(self.restore_best_cc)
        r2.addWidget(btn_best)
        r2.addStretch(1)
        lay.addLayout(r2)

        # Row 3: Full 3D Translation + Scale Arrow Controls (Tx, Ty, Tz, Scale) + Z-slice + Pair Controls
        r3 = QtWidgets.QHBoxLayout()
        self.ctrl_tx = ArrowSpin3D("Tx:", -40.0, 40.0, 0.0, fine_step=0.2, coarse_step=1.0, suffix="µm", color="#94a3b8")
        self.ctrl_ty = ArrowSpin3D("Ty:", -40.0, 40.0, 0.0, fine_step=0.2, coarse_step=1.0, suffix="µm", color="#94a3b8")
        self.ctrl_tz = ArrowSpin3D("Tz:", -15.0, 15.0, 0.0, fine_step=0.2, coarse_step=1.0, suffix="µm", color="#facc15")
        self.ctrl_sc = ArrowSpin3D("Scale:", 0.85, 1.15, self.aquilos_cal["scale"], fine_step=0.005, coarse_step=0.02, suffix="×", color="#34d399", decimals=3)
        for c in (self.ctrl_tx, self.ctrl_ty, self.ctrl_tz, self.ctrl_sc):
            c.valueChanged.connect(self.on_3d_param_changed)
            r3.addWidget(c)

        self.chk_mip = QtWidgets.QCheckBox("MIP"); self.chk_mip.setChecked(True)
        self.chk_mip.stateChanged.connect(self.on_z_or_chrom_changed)
        r3.addWidget(self.chk_mip)

        r3.addWidget(QtWidgets.QLabel("Z:"))
        self.spn_z = QtWidgets.QSpinBox()
        self.spn_z.setRange(0, 80); self.spn_z.setValue(40); self.spn_z.setFixedWidth(52)
        self.spn_z.valueChanged.connect(self.on_z_spin_changed)
        r3.addWidget(self.spn_z)

        btn_fit = QtWidgets.QPushButton("Fit 3D (Rx,Ry,Rz) from Pairs")
        btn_fit.setStyleSheet("background-color: #6b21a8; font-weight: bold;")
        btn_fit.clicked.connect(self.apply_best_fit_3d)
        r3.addWidget(btn_fit)

        btn_undo = QtWidgets.QPushButton("Undo Pair")
        btn_undo.clicked.connect(self.undo_pair)
        r3.addWidget(btn_undo)

        btn_clr = QtWidgets.QPushButton("Clear Pairs")
        btn_clr.clicked.connect(self.clear_pairs)
        r3.addWidget(btn_clr)

        btn_save = QtWidgets.QPushButton("Save Pairs + Nudges")
        btn_save.clicked.connect(self.save_pairs_and_nudges)
        r3.addWidget(btn_save)
        r3.addStretch(1)
        lay.addLayout(r3)

        # Row 4: Live Adaptive-CC & Grid-vs-Truth Scoreboard Banner
        self.lbl_cc = QtWidgets.QLabel("Adaptive Crop CC: computing...")
        self.lbl_cc.setStyleSheet(
            "background-color: #0f291e; color: #86efac; padding: 5px 8px; "
            "font-family: monospace; font-size: 11.5px; font-weight: bold; border: 1px solid #166534;"
        )
        lay.addWidget(self.lbl_cc)

        self.lbl_metrics = QtWidgets.QLabel("Grid vs. Clicked-Pair Diagnosis: ...")
        self.lbl_metrics.setStyleSheet(
            "background-color: #1e293b; color: #f8fafc; padding: 5px 8px; "
            "font-family: monospace; font-size: 11px; border: 1px solid #334155;"
        )
        lay.addWidget(self.lbl_metrics)

        # Main Figure: Top-Left = Zoomed iFLM (smaller 38% width), Top-Right = Big Cropped Pre-Mill FIB + 3D Overlay (62% width),
        #              Bottom-Left = 2D Residual Vectors (µm), Bottom-Right = Model Hierarchy (Manual 3D vs Best-Fit 3D vs Affine vs Homography)
        self.fig = Figure(facecolor="#0d1117")
        self.can = FigureCanvas(self.fig)
        gs = self.fig.add_gridspec(3, 2, width_ratios=[1.0, 1.65], height_ratios=[4.2, 4.2, 1.8], hspace=0.24, wspace=0.07)
        self.ax_iflm = self.fig.add_subplot(gs[:2, 0])
        self.ax_fib = self.fig.add_subplot(gs[:2, 1])
        self.ax_res = self.fig.add_subplot(gs[2, 0])
        self.ax_bar = self.fig.add_subplot(gs[2, 1])

        self.can.mpl_connect("button_press_event", self.on_mouse_press)
        self.can.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.can.mpl_connect("button_release_event", self.on_mouse_release)

        tb = NavToolbar(self.can, self)
        tb.setStyleSheet("background-color: #21262d; color: #e6edf3;")
        lay.addWidget(tb)
        lay.addWidget(self.can, stretch=1)
        self.status = self.statusBar()

    def _pairs_path(self):
        d = os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), "aberration_studies")
        os.makedirs(d, exist_ok=True)
        tag = (self.site_name or "site").replace(" ", "_").replace("(", "").replace(")", "")
        return os.path.join(d, f"{os.path.basename(self.proj_dir)}_{tag}_pairs.json")

    def _extract_35deg_uv(self, site_dir):
        eucs = sorted(glob.glob(os.path.join(site_dir, "EucentricTiltImages", "*.png")))
        sem_p = os.path.join(site_dir, "SetupImages", "PreparationElectron.tif")
        if eucs and os.path.exists(sem_p) and self.stage35_to_mip is not None:
            from PIL import Image
            im = np.asarray(Image.open(eucs[0]))
            green = (im[:, :, 1].astype(int) - im[:, :, 2].astype(int) > 150) & (im[:, :, 1] > 200)
            if green.sum() >= 200:
                gx = float(np.argmax(green.sum(axis=0)))
                gy = float(np.argmax(green.sum(axis=1)))
                _, ms = core.read_fei_image(sem_p)
                H, W = im.shape[:2]
                px = ms["px_um"]
                cos_t = math.cos(math.radians(ms["stage_t_deg"]))
                sx35 = ms["stage_x"] - (gx - W * 0.5) * px
                sy35 = ms["stage_y"] + (gy - H * 0.5) * px * cos_t
                u, v, _ = self.stage35_to_mip @ np.array([sx35, sy35, 1.0])
                return float(u), float(v)
        return 1500.0, 1500.0

    def _precompute_fib_features(self):
        """Precompute FIB background, top-lit high-pass, bump-energy, and hole-bandpass ONCE per site for fast ~25ms ticks."""
        fib = self.fib_img
        bg = core.norm_img(fib, 1, 99.5)
        hp = gaussian_filter(fib, 2.5) - gaussian_filter(fib, 22.0)
        hp = np.clip(hp, -2.5 * hp.std(), 2.5 * hp.std())
        f_mean = gaussian_filter(fib, 14.0)
        bump = np.sqrt(np.maximum(gaussian_filter((fib - f_mean) ** 2, 14.0), 0.0))
        not_ice = fib > np.percentile(fib, 8)
        # Hole-scale bandpass (~3 µm pitch foreshortened by sin(10°))
        fib_px = self.fib_meta["px_um"]
        sa0 = max(math.sin(math.radians(10.0)), 0.1)
        fib_hbp = (
            gaussian_filter(fib, (max(1.0, 0.35 * sa0 / fib_px), 0.35 / fib_px))
            - gaussian_filter(fib, (max(2.2, 1.6 * sa0 / fib_px), 1.6 / fib_px))
        )
        self.fib_cache = {
            "bg": bg, "hp": hp.astype(np.float32), "bump": bump.astype(np.float32),
            "not_ice": not_ice, "hole_bp": fib_hbp.astype(np.float32),
        }

    def _default_crop_box(self):
        """Return crisp zoomed FIB crop (x0, x1, y0, y1) focused on the central parasite cluster."""
        H, W = self.fib_img.shape
        if self.cmb_fib.currentText().startswith(("Final:", "Post-Mill:")):
            return (0, W, 0, H)
        if self.site_name == "Lamella (5)" and W >= 1400 and H >= 900:
            # Matches the crisp central rosette + back cluster + right-edge parasite crop
            return (160, min(W, 1480), 210, min(H, 920))
        if len(self.pts_fib) >= 2:
            pf = np.asarray(self.pts_fib, dtype=np.float64)
            cx, cy = float(pf[:, 0].mean()), float(pf[:, 1].mean())
            hw = max(320.0, float(pf[:, 0].ptp()) * 0.85 + 180.0)
            hh = max(220.0, float(pf[:, 1].ptp()) * 0.85 + 140.0)
            return (max(0, cx - hw), min(W, cx + hw), max(0, cy - hh), min(H, cy + hh))
        return (int(W * 0.12), int(W * 0.88), int(H * 0.18), int(H * 0.88))

    def load_site(self, site_name, keep_pairs=False):
        if not site_name or site_name not in self.sites:
            return
        self.site_name = site_name
        proj_tag = os.path.basename(self.proj_dir.rstrip("/"))
        self.setWindowTitle(f"Aquilos 2 3D Rotation & Adaptive-CC Explorer — {proj_tag} / {site_name}")
        sd = self.sites[site_name]
        if self.maps_data is not None:
            ch = self.maps_data.crosshairs[site_name]
            self.active_tile = ch["tile"]
            self.u0, self.v0 = float(ch["u_px"]), float(ch["v_px"])
        else:
            self.active_tile = None
            self.u0, self.v0 = self._extract_35deg_uv(sd)
        fib_mode = self.cmb_fib.currentText()
        pre_p = core.resolve_site_fib_path(sd, core.FIB_VIEW_MODES[0])
        fp = core.resolve_site_fib_path(sd, fib_mode)
        self.fib_drift_um = (0.0, 0.0)
        self.pre_fib_shape = None
        self.pre_fib_px = None
        if fp:
            self.fib_path = fp
            self.fib_img, self.fib_meta = core.read_fei_image(fp)
            t_deg = self.fib_meta["stage_t_deg"]
            alpha_est = round(float(np.clip(t_deg + 3.0 if t_deg < 22.0 else max(8.0, 52.0 - t_deg), 5.0, 35.0)), 1)
            self._precompute_fib_features()
            if pre_p and pre_p == fp:
                self.pre_fib_shape = self.fib_img.shape
                self.pre_fib_px = self.fib_meta["px_um"]
            elif pre_p:
                pre_im, pre_m = core.read_fei_image(pre_p)
                self.pre_fib_shape = pre_im.shape
                self.pre_fib_px = pre_m["px_um"]
                if fib_mode.startswith("Final:") or fib_mode.startswith("Post-Mill:"):
                    ck = (site_name, fp)
                    if ck not in self._fib_drift_cache:
                        self.status.showMessage(f"Drift-locking final lamella FIB to pre-milling reference for {site_name}...")
                        QtWidgets.QApplication.processEvents()
                        self._fib_drift_cache[ck] = core.align_final_to_premill_fib(pre_im, pre_m, self.fib_img, self.fib_meta)
                    dx_d, dy_d, ncc_d = self._fib_drift_cache[ck]
                    self.fib_drift_um = (dx_d, dy_d)
                    self.status.showMessage(f"Final Lamella Drift-Locked to Pre-Mill: drift=({dx_d:+.2f}, {dy_d:+.2f}) µm (Border NCC={ncc_d:+.3f})")
        else:
            alpha_est = 10.0

        # Load saved clicked pairs (and fallback physics_params if site not yet in site_nudges.json)
        pair_phys = {}
        pp = self._pairs_path()
        if os.path.exists(pp):
            try:
                obj = json.load(open(pp))
                pair_phys = obj.get("physics_params", {})
                if not keep_pairs:
                    self.pts_iflm = [tuple(p) for p in obj.get("pts_iflm", [])]
                    self.pts_fib = [tuple(p) for p in obj.get("pts_fib", [])]
            except Exception:
                pass
        elif not keep_pairs:
            self.pts_iflm.clear(); self.pts_fib.clear()

        # Measure 3D carbon-foil plane from L385 reflection stack (cached per site)
        if site_name not in self.grid_plane_cache:
            self.status.showMessage(f"Measuring local 3D L385 carbon-foil plane for {site_name}...")
            QtWidgets.QApplication.processEvents()
            if self.maps_data is not None and self.active_tile is not None:
                self.grid_plane_cache[site_name] = self.maps_data.measure_tile_l385_plane(self.active_tile, self.u0, self.v0)
            elif self.iflm is not None and self.iflm["meta"].get("stack_dir"):
                m = self.iflm["meta"]
                self.grid_plane_cache[site_name] = measure_l385_grid_plane(
                    m["stack_dir"], self.u0, self.v0,
                    n_z=m["n_z"], z_step_um=m["z_step_um"], px_um=m["px_um"],
                )
            else:
                self.grid_plane_cache[site_name] = None

        gp = self.grid_plane_cache.get(site_name)
        rx_cal = round(alpha_est + self.aquilos_cal["dpitch_sys"] + (gp["pitch_deg"] if gp else 0.0), 2)
        ry_cal = round(self.aquilos_cal["roll_sys"] + (gp["roll_deg"] if gp else 0.0), 2)
        rz_cal = round(self.aquilos_cal["rz_sys"], 2)
        sc_cal = float(self.aquilos_cal["scale"])

        # Restore saved nudges (prefer site_nudges.json, else calibrated 3D Grid model!)
        sn = self.saved_nudges.get(site_name)
        if not keep_pairs:
            lam_saved = (sn or {}).get("lamella_site_um") or pair_phys.get("lamella_site_um")
            self.lamella_site_um = tuple(lam_saved) if (lam_saved and len(lam_saved) == 2) else None
        if sn is not None:
            self.ctrl_tx.setValue(float(sn.get("nx", 0.0)))
            self.ctrl_ty.setValue(float(sn.get("ny", 0.0)))
            self.ctrl_tz.setValue(float(sn.get("dz", 0.0)))
            self.ctrl_rx.setValue(float(sn.get("alpha", rx_cal)))
            self.ctrl_ry.setValue(float(sn.get("roll", ry_cal)))
            self.ctrl_rz.setValue(float(sn.get("rot", rz_cal)))
            self.ctrl_sc.setValue(float(sn.get("scale", sc_cal)))
        else:
            self.ctrl_tx.setValue(0.0)
            self.ctrl_ty.setValue(0.0)
            self.ctrl_tz.setValue(0.0)
            self.ctrl_rx.setValue(rx_cal)
            self.ctrl_ry.setValue(ry_cal)
            self.ctrl_rz.setValue(rz_cal)
            self.ctrl_sc.setValue(sc_cal)
        self.best_cc_state = None

        self.z_slice_imgs = None
        self.ax_iflm.clear(); self.ax_fib.clear()
        self.refresh_all(reset_crop=True)

    def _cur_params(self):
        return (
            self.ctrl_tx.value(), self.ctrl_ty.value(), self.ctrl_tz.value(),
            self.ctrl_rx.value(), self.ctrl_ry.value(), self.ctrl_rz.value(),
        )

    def _cur_scale(self):
        return float(self.ctrl_sc.value())

    def _raw_iflm_px(self):
        if self.maps_data is not None and self.active_tile is not None:
            return float(self.active_tile["px_um"])
        return float(self.iflm["meta"]["px_um"])

    def _eff_iflm_px(self):
        return self._raw_iflm_px() * self._cur_scale()

    def _set_params(self, tx, ty, tz, rx, ry, rz):
        self.ctrl_tx.setValue(tx)
        self.ctrl_ty.setValue(ty)
        self.ctrl_tz.setValue(tz)
        self.ctrl_rx.setValue(rx)
        self.ctrl_ry.setValue(ry)
        self.ctrl_rz.setValue(rz)

    def on_3d_param_changed(self, _=None):
        if self.cmb_model.currentIndex() != 0:
            self.cmb_model.blockSignals(True)
            self.cmb_model.setCurrentIndex(0)
            self.cmb_model.blockSignals(False)
        self.refresh_all(fast=False)

    def on_toggle_crop(self):
        self.cropped_mode = self.btn_crop.isChecked()
        self.btn_crop.setText("View: Cropped Cluster" if self.cropped_mode else "View: Full FIB FOV")
        self.refresh_all(reset_crop=True)

    def _active_iflm_imgs(self):
        if self.maps_data is not None and self.active_tile is not None:
            if self.chk_mip.isChecked():
                return self.maps_data.read_tile_plane(self.active_tile, z_idx=None, mip_stride=2, chromatic_corr=self.chk_chrom.isChecked())
            return self.maps_data.read_tile_plane(self.active_tile, z_idx=self.spn_z.value(), mip_stride=None, chromatic_corr=self.chk_chrom.isChecked())
        if not self.chk_mip.isChecked() and self.z_slice_imgs is not None:
            return self.z_slice_imgs
        if self.chk_chrom.isChecked():
            return {"refl": self.iflm["refl"], "ch0": self.iflm["ch0"], "ch1": self.iflm["ch1"]}
        return {"refl": self.iflm["refl"], "ch0": self.iflm["raw_ch0"], "ch1": self.iflm["raw_ch1"]}

    def on_z_spin_changed(self):
        if self.chk_mip.isChecked():
            self.chk_mip.blockSignals(True); self.chk_mip.setChecked(False); self.chk_mip.blockSignals(False)
        self.on_z_or_chrom_changed()

    def on_z_or_chrom_changed(self):
        if self.maps_data is None and not self.chk_mip.isChecked() and self.iflm is not None:
            m = self.iflm["meta"]
            if m.get("stack_dir"):
                self.z_slice_imgs = core.read_standalone_z_slice_crop(
                    m["stack_dir"], self.u0, self.v0, self.spn_z.value(),
                    full_shape=(m["h_px"], m["w_px"]),
                    n_z=m["n_z"], z_step_um=m["z_step_um"], px_um=m["px_um"],
                    chromatic_corr=self.chk_chrom.isChecked(),
                )
        else:
            self.z_slice_imgs = None
        self.refresh_all()

    def _get_active_fib_roi(self):
        """Return integer pixel bounds (x0, x1, y0, y1) of the currently visible FIB crop."""
        H, W = self.fib_img.shape
        if self.ax_fib.images:
            xl = self.ax_fib.get_xlim()
            yl = self.ax_fib.get_ylim()
            if xl != (0.0, 1.0):
                x0 = int(np.clip(min(xl), 0, W - 4))
                x1 = int(np.clip(max(xl), x0 + 4, W))
                y0 = int(np.clip(min(yl), 0, H - 4))
                y1 = int(np.clip(max(yl), y0 + 4, H))
                return x0, x1, y0, y1
        if self.cropped_mode:
            bx0, bx1, by0, by1 = self._default_crop_box()
            return int(bx0), int(bx1), int(by0), int(by1)
        return 0, W, 0, H

    def warp_iflm_to_fib_roi(self, mode_idx, fit_info, roi, step=1):
        """Warp iFLM (and optional L385 carbon holes) strictly over the active FIB ROI for instant responsiveness."""
        imgs = self._active_iflm_imgs()
        H, W = self.fib_img.shape
        iflm_px = self._eff_iflm_px()
        fib_px = self.fib_meta["px_um"]
        x0, x1, y0, y1 = roi
        yy, xx = np.mgrid[y0:y1:step, x0:x1:step].astype(np.float64)

        if mode_idx == 2 and fit_info.get("affine_tf") is not None:
            sc = fit_info["affine_tf"].inverse(np.column_stack([xx.ravel(), yy.ravel()]))
            uu, vv = sc[:, 0].reshape(xx.shape), sc[:, 1].reshape(xx.shape)
        elif mode_idx == 3 and fit_info.get("proj_tf") is not None:
            sc = fit_info["proj_tf"].inverse(np.column_stack([xx.ravel(), yy.ravel()]))
            uu, vv = sc[:, 0].reshape(xx.shape), sc[:, 1].reshape(xx.shape)
        else:
            if mode_idx == 1 and fit_info.get("euler_fit") is not None:
                tx, ty, rx, ry, rz = fit_info["euler_fit"]["params"]
                tz = 0.0
            else:
                tx, ty, tz, rx, ry, rz = self._cur_params()
            uu, vv = euler3d_fib_to_uv(
                xx, yy, self.u0, self.v0, iflm_px, fib_px, H, W,
                tx - self.fib_drift_um[0], ty - self.fib_drift_um[1], tz, rx, ry, rz,
            )

        out = {
            "ch0": map_coordinates(imgs["ch0"], [vv, uu], order=1, mode="constant", cval=0.0).astype(np.float32),
            "ch1": map_coordinates(imgs["ch1"], [vv, uu], order=1, mode="constant", cval=0.0).astype(np.float32),
        }
        gp = self.grid_plane_cache.get(self.site_name)
        if gp is not None and gp.get("hole_bp_full") is not None:
            out["holes"] = map_coordinates(gp["hole_bp_full"], [vv, uu], order=1, mode="constant", cval=0.0).astype(np.float32)
        return out

    def compute_adaptive_cc(self, warped_roi, roi, step=1):
        """
        Compute live ADAPTIVE CC strictly inside the active zoomed FIB crop:
          1. Bump-Energy CC (warped fluo vs ice-masked FIB local dome energy)
          2. Top-Lit Dome Shading CC (+∂Fluo/∂y vs high-pass FIB bright-top/dark-bottom shading)
          3. Local Parasite-Zone Bump-CC (restricted to dilated neighborhood around bright fluo!)
          4. Carbon-Hole Lattice |CC| (if L385 hole map available)
        """
        x0, x1, y0, y1 = roi
        fc = self.fib_cache
        bump = fc["bump"][y0:y1:step, x0:x1:step]
        hp = fc["hp"][y0:y1:step, x0:x1:step]
        not_ice = fc["not_ice"][y0:y1:step, x0:x1:step]

        fl = np.zeros_like(bump, dtype=np.float32)
        if self.chk_ch0.isChecked() and warped_roi["ch0"].max() > 0:
            fl += core.norm_img(warped_roi["ch0"], 50, 99.8)
        if self.chk_ch1.isChecked() and warped_roi["ch1"].max() > 0:
            fl += core.norm_img(warped_roi["ch1"], 50, 99.8) * (0.35 if self.chk_ch0.isChecked() else 1.0)
        if fl.max() <= 0:
            fl = core.norm_img(warped_roi["ch0"], 50, 99.8)

        # Adaptive support mask: focuses strictly on pixels near fluorescence + surrounding context
        fl_env = gaussian_filter(fl, max(4.0, 22.0 / step))
        adapt_mask = not_ice & (fl_env > max(0.015, float(np.percentile(fl_env, 30))))
        if adapt_mask.sum() < 200:
            adapt_mask = not_ice

        def _ncc(a, b, m):
            av, bv = a[m], b[m]
            sa, sb = float(av.std()), float(bv.std())
            if sa < 1e-6 or sb < 1e-6:
                return 0.0
            return float(np.mean(((av - av.mean()) / sa) * ((bv - bv.mean()) / sb)))

        cc_bump = _ncc(fl, bump, adapt_mask)
        # Note: in SciPy, gaussian_filter(w, order=(1,0)) = -∂w/∂y, so -gaussian_filter = +∂w/∂y (white top, dark bottom)
        dw_dy = -gaussian_filter(fl, (max(1.0, 3.0 / step), max(1.5, 5.0 / step)), order=(1, 0))
        cc_shade = _ncc(dw_dy, hp, adapt_mask)
        combined = cc_bump + 0.85 * max(cc_shade, 0.0)

        cc_holes = None
        if "holes" in warped_roi:
            hbp = fc["hole_bp"][y0:y1:step, x0:x1:step]
            cc_holes = abs(_ncc(warped_roi["holes"], hbp, not_ice))

        return {"bump": cc_bump, "shade": cc_shade, "combined": combined, "holes": cc_holes}

    def _pre_to_cur_fib_pts(self, pts_pre):
        """Convert Pre-Milling FIB pixel coordinates into the currently displayed FIB view (handles zoom & drift lock)."""
        if not pts_pre or self.fib_img is None:
            return np.zeros((0, 2), dtype=np.float64)
        arr = np.asarray(pts_pre, dtype=np.float64)
        if self.pre_fib_shape is None or self.pre_fib_px is None:
            return arr
        Hp, Wp = self.pre_fib_shape
        pp = self.pre_fib_px
        Hf, Wf = self.fib_img.shape
        pf = self.fib_meta["px_um"]
        if (Hp, Wp) == (Hf, Wf) and abs(pp - pf) < 1e-6 and self.fib_drift_um == (0.0, 0.0):
            return arr
        x_um = (arr[:, 0] - Wp * 0.5) * pp - self.fib_drift_um[0]
        y_um = (arr[:, 1] - Hp * 0.5) * pp - self.fib_drift_um[1]
        return np.column_stack([Wf * 0.5 + x_um / pf, Hf * 0.5 + y_um / pf])

    def _cur_to_pre_fib_pt(self, x_cur, y_cur):
        """Convert a click in the currently displayed FIB view back into canonical Pre-Milling FIB pixel coords."""
        if self.pre_fib_shape is None or self.pre_fib_px is None or self.fib_img is None:
            return (float(x_cur), float(y_cur))
        Hp, Wp = self.pre_fib_shape
        pp = self.pre_fib_px
        Hf, Wf = self.fib_img.shape
        pf = self.fib_meta["px_um"]
        x_um = (x_cur - Wf * 0.5) * pf + self.fib_drift_um[0]
        y_um = (y_cur - Hf * 0.5) * pf + self.fib_drift_um[1]
        return (float(Wp * 0.5 + x_um / pp), float(Hp * 0.5 + y_um / pp))

    def on_toggle_place_lamella(self):
        if self.btn_lamella.isChecked():
            self.status.showMessage("Place Lamella (200 nm) mode ON: left-click (or drag) on the FIB view to position the 200 nm white lamella bar. Right-click clears.")
        else:
            self.status.showMessage("Returned to normal mouse mode.")
        self.refresh_all()

    def clear_lamella_site(self):
        self.lamella_site_um = None
        self.refresh_all()

    def compute_all_models(self):
        n = min(len(self.pts_iflm), len(self.pts_fib))
        info = {"n": n}
        if n == 0 or self.fib_img is None:
            return info
        src = np.asarray(self.pts_iflm[:n], dtype=np.float64)
        dst = self._pre_to_cur_fib_pts(self.pts_fib[:n])
        fib_px = self.fib_meta["px_um"]
        iflm_px_raw = self._raw_iflm_px()
        iflm_px = self._eff_iflm_px()
        H, W = self.fib_img.shape

        tx, ty, tz, rx, ry, rz = self._cur_params()
        tx_eff = tx - self.fib_drift_um[0]
        ty_eff = ty - self.fib_drift_um[1]
        # Model 0: Current Manual 3D Euler (at current Scale & view drift)
        p0 = euler3d_uv_to_fib(src, self.u0, self.v0, iflm_px, fib_px, H, W, tx_eff, ty_eff, tz, rx, ry, rz)
        d0 = (p0 - dst) * fib_px
        info["euler_cur"] = {
            "pred": p0, "diff_um": d0,
            "rms_x": float(np.sqrt(np.mean(d0[:, 0] ** 2))),
            "rms_y": float(np.sqrt(np.mean(d0[:, 1] ** 2))),
            "rms_tot": float(np.sqrt(np.mean(np.sum(d0 ** 2, axis=1)))),
        }

        # Model 1: Best-Fit 3D Euler (5-DOF at current calibrated Scale)
        if n >= 2:
            info["euler_fit"] = fit_euler3d_model(
                src, dst, self.u0, self.v0, iflm_px, fib_px, H, W,
                init_params=(tx_eff, ty_eff, rx, ry, rz),
            )

        # Model 2: Full 2D Affine (6-DOF: check scale_x/scale_y/shear beyond pure 3D rotation!)
        if n >= 3:
            tf = AffineTransform()
            if tf.estimate(src, dst):
                pa = tf(src)
                da = (pa - dst) * fib_px
                # Compute physical scale ratio (FIB µm per raw iFLM µm) in X and Y
                M = tf.params[:2, :2] * (fib_px / max(iflm_px_raw, 1e-4))
                sx_phys = float(np.hypot(M[0, 0], M[1, 0]))
                sy_phys = float(np.hypot(M[0, 1], M[1, 1]))
                info["affine_tf"] = tf
                info["affine"] = {
                    "pred": pa, "diff_um": da,
                    "rms_x": float(np.sqrt(np.mean(da[:, 0] ** 2))),
                    "rms_y": float(np.sqrt(np.mean(da[:, 1] ** 2))),
                    "rms_tot": float(np.sqrt(np.mean(np.sum(da ** 2, axis=1)))),
                    "loo": compute_loo_error_um(src, dst, AffineTransform, fib_px),
                    "scale_x": sx_phys, "scale_y": sy_phys,
                }

        # Model 3: Projective Homography (8-DOF)
        if n >= 4:
            tfp = ProjectiveTransform()
            if tfp.estimate(src, dst):
                pp = tfp(src)
                dp = (pp - dst) * fib_px
                info["proj_tf"] = tfp
                info["proj"] = {
                    "pred": pp, "diff_um": dp,
                    "rms_x": float(np.sqrt(np.mean(dp[:, 0] ** 2))),
                    "rms_y": float(np.sqrt(np.mean(dp[:, 1] ** 2))),
                    "rms_tot": float(np.sqrt(np.mean(np.sum(dp ** 2, axis=1)))),
                    "loo": compute_loo_error_um(src, dst, ProjectiveTransform, fib_px),
                }
        return info

    # ---------------- ACTION BUTTONS ----------------
    def apply_l385_grid_tilt(self):
        gp = self.grid_plane_cache.get(self.site_name)
        t_deg = self.fib_meta["stage_t_deg"]
        alpha_stage = t_deg + 3.0 if t_deg < 22.0 else max(8.0, 52.0 - t_deg)
        p_l385 = gp["pitch_deg"] if gp else 0.0
        r_l385 = gp["roll_deg"] if gp else 0.0
        rx_pred = float(np.clip(alpha_stage + self.aquilos_cal["dpitch_sys"] + p_l385, 3.0, 35.0))
        ry_pred = float(np.clip(self.aquilos_cal["roll_sys"] + r_l385, -15.0, 15.0))
        rz_pred = float(self.aquilos_cal["rz_sys"])
        sc_pred = float(self.aquilos_cal["scale"])
        tx, ty, tz, _, _, _ = self._cur_params()
        self._set_params(tx, ty, tz, round(rx_pred, 2), round(ry_pred, 2), round(rz_pred, 2))
        self.ctrl_sc.setValue(sc_pred)
        self.cmb_model.setCurrentIndex(0)
        self.status.showMessage(
            f"Applied Whole-Grid 3D Calib: Scale={sc_pred:.4f}, Rx={rx_pred:.2f}° (stage {alpha_stage:.1f}°+L385 {p_l385:+.2f}°), "
            f"Ry={ry_pred:+.2f}° (sys {self.aquilos_cal['roll_sys']:+.2f}°+L385 {r_l385:+.2f}°), Rz={rz_pred:+.2f}°"
        )
        self.refresh_all()

    def auto_xy_lock_2dof(self):
        """Rock-solid 2-DOF (Tx, Ty) Bump-Energy shift lock holding calibrated 3D angles & Scale fixed."""
        if self.fib_img is None:
            return
        tx0, ty0, tz0, rx, ry, rz = self._cur_params()
        imgs = self._active_iflm_imgs()
        H, W = self.fib_img.shape
        iflm_px = self._eff_iflm_px()
        fib_px = self.fib_meta["px_um"]
        if self.chk_ch0.isChecked() and self.chk_ch1.isChecked() and imgs["ch0"].max() > 0 and imgs["ch1"].max() > 0:
            fl_src = core.norm_img(imgs["ch0"], 50, 99.8) * 0.8 + core.norm_img(imgs["ch1"], 50, 99.8) * 0.2
        elif self.chk_ch0.isChecked() and imgs["ch0"].max() > 0:
            fl_src = core.norm_img(imgs["ch0"], 50, 99.8)
        else:
            fl_src = core.norm_img(imgs["ch1"], 50, 99.8)

        y0, y1, x0, x1 = int(H * 0.12), int(H * 0.88), int(W * 0.08), int(W * 0.92)
        yy, xx = np.mgrid[y0:y1:4, x0:x1:4].astype(np.float64)
        fb = self.fib_cache["bump"][y0:y1:4, x0:x1:4]
        ni = self.fib_cache["not_ice"][y0:y1:4, x0:x1:4]
        bv = fb[ni]; bv = (bv - bv.mean()) / (bv.std() + 1e-6)

        best_tx, best_ty, best_cc = tx0, ty0, -1e9
        for ty_ in np.linspace(ty0 - 3.5, ty0 + 3.5, 15):
            for tx_ in np.linspace(tx0 - 6.0, tx0 + 6.0, 25):
                uu, vv = euler3d_fib_to_uv(xx, yy, self.u0, self.v0, iflm_px, fib_px, H, W, tx_, ty_, tz0, rx, ry, rz)
                w = map_coordinates(fl_src, [vv, uu], order=1, mode="constant", cval=0.0)
                wv = w[ni]
                if wv.std() < 1e-5:
                    continue
                c = float(np.mean(((wv - wv.mean()) / wv.std()) * bv)) - 0.002 * ((tx_ - tx0) ** 2 + (ty_ - ty0) ** 2)
                if c > best_cc:
                    best_cc, best_tx, best_ty = c, float(tx_), float(ty_)
        # Fine polish (±0.6 µm)
        for ty_ in np.linspace(best_ty - 0.6, best_ty + 0.6, 9):
            for tx_ in np.linspace(best_tx - 0.6, best_tx + 0.6, 9):
                uu, vv = euler3d_fib_to_uv(xx, yy, self.u0, self.v0, iflm_px, fib_px, H, W, tx_, ty_, tz0, rx, ry, rz)
                w = map_coordinates(fl_src, [vv, uu], order=1, mode="constant", cval=0.0)
                wv = w[ni]
                if wv.std() < 1e-5:
                    continue
                c = float(np.mean(((wv - wv.mean()) / wv.std()) * bv))
                if c > best_cc:
                    best_cc, best_tx, best_ty = c, float(tx_), float(ty_)
        self._set_params(round(best_tx, 2), round(best_ty, 2), tz0, rx, ry, rz)
        self.cmb_model.setCurrentIndex(0)
        self.refresh_all()
        self.status.showMessage(f"2-DOF Auto-XY Lock: Tx={tx0:+.2f}→{best_tx:+.2f}µm, Ty={ty0:+.2f}→{best_ty:+.2f}µm (Bump-CC={best_cc:+.3f})")

    def apply_best_fit_3d(self):
        info = self.compute_all_models()
        ef = info.get("euler_fit")
        if not ef:
            self.status.showMessage("Click at least 2 (ideally ≥3) parasite pairs first to fit 3D Rx/Ry/Rz.")
            return
        tx_eff, ty_eff, rx, ry, rz = ef["params"]
        tx, ty = tx_eff + self.fib_drift_um[0], ty_eff + self.fib_drift_um[1]
        self._set_params(round(tx, 2), round(ty, 2), 0.0, round(rx, 2), round(ry, 2), round(rz, 2))
        self.cmb_model.setCurrentIndex(0)
        self.status.showMessage(
            f"Applied Best-Fit 3D Euler ({info['n']} pairs): Rx={rx:.2f}°, Ry={ry:+.2f}°, Rz={rz:+.2f}°, "
            f"Tx={tx:+.2f}, Ty={ty:+.2f} µm (RMS={ef['rms_tot']:.2f} µm)"
        )
        self.refresh_all()

    def optimize_adaptive_cc_in_crop(self):
        """Fast Nelder-Mead 5-DOF (Tx, Ty, Rx, Ry, Rz) optimization strictly inside the active cropped view."""
        if self.fib_img is None:
            return
        roi = self._get_active_fib_roi()
        tx0, ty0, tz0, rx0, ry0, rz0 = self._cur_params()
        imgs = self._active_iflm_imgs()
        H, W = self.fib_img.shape
        iflm_px = self._eff_iflm_px()
        fib_px = self.fib_meta["px_um"]

        # Background-clipped fluorescence source
        if self.chk_ch0.isChecked() and self.chk_ch1.isChecked() and imgs["ch0"].max() > 0 and imgs["ch1"].max() > 0:
            fl_src = core.norm_img(imgs["ch0"], 50, 99.8) * 0.75 + core.norm_img(imgs["ch1"], 50, 99.8) * 0.25
        elif self.chk_ch0.isChecked() and imgs["ch0"].max() > 0:
            fl_src = core.norm_img(imgs["ch0"], 50, 99.8)
        else:
            fl_src = core.norm_img(imgs["ch1"], 50, 99.8)

        x0, x1, y0, y1 = roi
        step = 2
        yy, xx = np.mgrid[y0:y1:step, x0:x1:step].astype(np.float64)
        bump = self.fib_cache["bump"][y0:y1:step, x0:x1:step]
        hp = self.fib_cache["hp"][y0:y1:step, x0:x1:step]
        not_ice = self.fib_cache["not_ice"][y0:y1:step, x0:x1:step]

        n_pairs = min(len(self.pts_iflm), len(self.pts_fib))
        src_p = np.asarray(self.pts_iflm[:n_pairs], dtype=np.float64) if n_pairs > 0 else None
        dst_p = np.asarray(self.pts_fib[:n_pairs], dtype=np.float64) if n_pairs > 0 else None

        self.status.showMessage("Optimizing 3D (Tx, Ty, Rx, Ry, Rz) on active cropped view...")
        QtWidgets.QApplication.processEvents()

        def eval_p(p):
            tx_, ty_, rx_, ry_, rz_ = p
            if not (3.0 <= rx_ <= 30.0 and -12.0 <= ry_ <= 12.0 and abs(rz_ - rz0) <= 10.0 and abs(tx_ - tx0) <= 4.0 and abs(ty_ - ty0) <= 2.5):
                return -10.0
            uu, vv = euler3d_fib_to_uv(xx, yy, self.u0, self.v0, iflm_px, fib_px, H, W, tx_, ty_, tz0, rx_, ry_, rz_)
            w = map_coordinates(fl_src, [vv, uu], order=1, mode="constant", cval=0.0)
            env = gaussian_filter(w, 11.0)
            m = not_ice & (env > max(0.015, float(np.percentile(env, 30))))
            if m.sum() < 200:
                m = not_ice
            wv = w[m]
            if wv.std() < 1e-5:
                return -5.0
            bv = bump[m]; hv = hp[m]
            cc_b = float(np.mean(((wv - wv.mean()) / wv.std()) * ((bv - bv.mean()) / (bv.std() + 1e-6))))
            dw = -gaussian_filter(w, (1.5, 2.5), order=(1, 0))
            dv = dw[m]
            cc_s = float(np.mean(((dv - dv.mean()) / (dv.std() + 1e-6)) * ((hv - hv.mean()) / (hv.std() + 1e-6)))) if dv.std() > 1e-6 else 0.0
            pen = 0.0
            if n_pairs > 0:
                pr = euler3d_uv_to_fib(src_p, self.u0, self.v0, iflm_px, fib_px, H, W, tx_, ty_, tz0, rx_, ry_, rz_)
                rms = float(np.sqrt(np.mean(np.sum(((pr - dst_p) * fib_px) ** 2, axis=1))))
                pen = 0.08 * (rms ** 2)
            return cc_b + 0.85 * max(cc_s, 0.0) - pen

        res = minimize(
            lambda p: -eval_p(p),
            x0=[tx0, ty0, rx0, ry0, rz0],
            method="Nelder-Mead",
            options={"maxiter": 220, "xatol": 0.03, "fatol": 1e-4},
        )
        tx1, ty1, rx1, ry1, rz1 = [float(v) for v in res.x]
        self._set_params(round(tx1, 2), round(ty1, 2), tz0, round(rx1, 2), round(ry1, 2), round(rz1, 2))
        self.cmb_model.setCurrentIndex(0)
        self.refresh_all()
        self.status.showMessage(
            f"Crop Adaptive-CC Opt done: Rx={rx1:.2f}°, Ry={ry1:+.2f}°, Rz={rz1:+.2f}°, Tx={tx1:+.2f}, Ty={ty1:+.2f} µm"
        )

    def restore_best_cc(self):
        if self.best_cc_state is None:
            return
        sc, params = self.best_cc_state
        self._set_params(*params)
        self.cmb_model.setCurrentIndex(0)
        self.refresh_all()
        self.status.showMessage(f"Restored Peak Adaptive CC state (Combined CC={sc:+.3f})")

    def undo_pair(self):
        if len(self.pts_iflm) > len(self.pts_fib):
            self.pts_iflm.pop()
        elif self.pts_fib:
            self.pts_iflm.pop(); self.pts_fib.pop()
        self.refresh_all()

    def clear_pairs(self):
        self.pts_iflm.clear(); self.pts_fib.clear()
        self.refresh_all()

    def save_pairs_and_nudges(self):
        info = self.compute_all_models()
        tx, ty, tz, rx, ry, rz = self._cur_params()
        pp = self._pairs_path()
        out = {
            "project_dir": self.proj_dir, "site": self.site_name,
            "fib_path": self.fib_path, "chromatic_corr": self.chk_chrom.isChecked(),
            "physics_params": {
                "nx": tx, "ny": ty, "dz": tz, "rot": rz, "alpha": rx, "roll": ry, "scale": self._cur_scale(),
                "lamella_site_um": list(self.lamella_site_um) if self.lamella_site_um is not None else None,
            },
            "l385_grid_plane": {
                k: v for k, v in (self.grid_plane_cache.get(self.site_name) or {}).items()
                if k != "hole_bp_full"
            },
            "pts_iflm": [list(p) for p in self.pts_iflm],
            "pts_fib": [list(p) for p in self.pts_fib],
            "summary": {
                k: {kk: vv for kk, vv in info[k].items() if kk in ("rms_x", "rms_y", "rms_tot", "loo", "params", "scale_x", "scale_y")}
                for k in ("euler_cur", "euler_fit", "affine", "proj") if k in info
            },
        }
        with open(pp, "w") as f:
            json.dump(out, f, indent=2)

        # Also update main GUI's per-site nudges JSON cleanly
        try:
            obj = json.load(open(self.nudges_path)) if os.path.exists(self.nudges_path) else {"project_dir": self.proj_dir, "sites": {}}
            srec = obj.setdefault("sites", {}).get(self.site_name, {})
            srec.update({
                "nx": round(tx, 2), "ny": round(ty, 2), "dz": round(tz, 2),
                "rot": round(rz, 2), "alpha": round(rx, 2), "roll": round(ry, 2),
                "scale": round(self._cur_scale(), 4),
                "lamella_site_um": list(self.lamella_site_um) if self.lamella_site_um is not None else None,
                "pts_left": [list(p) for p in self.pts_iflm],
                "pts_fib": [list(p) for p in self.pts_fib],
            })
            obj["sites"][self.site_name] = srec
            with open(self.nudges_path, "w") as f:
                json.dump(obj, f, indent=2)
        except Exception:
            pass
        self.status.showMessage(f"Saved {info['n']} pairs + 3D (Rx={rx:.2f}°, Ry={ry:+.2f}°, Rz={rz:+.2f}°) -> {pp}")

    # ---------------- MOUSE INTERACTION (LAMELLA SITE, PICK PAIRS, OR DRAG-ROTATE 3D) ----------------
    def _set_lamella_from_fib_click(self, x_cur, y_cur):
        H, W = self.fib_img.shape
        pf = self.fib_meta["px_um"]
        lx_um = (float(x_cur) - W * 0.5) * pf + self.fib_drift_um[0]
        ly_um = (float(y_cur) - H * 0.5) * pf + self.fib_drift_um[1]
        self.lamella_site_um = (round(lx_um, 3), round(ly_um, 3))
        self.status.showMessage(
            f"Placed {self.spn_lam_t.value()} nm × {self.spn_lam_w.value():.1f} µm Lamella Site at "
            f"({lx_um:+.2f}, {ly_um:+.2f}) µm (Pre-Mill FIB frame)"
        )

    def on_mouse_press(self, event):
        if event.inaxes not in (self.ax_iflm, self.ax_fib) or event.xdata is None:
            return
        if self.can.toolbar and self.can.toolbar.mode != "":
            return

        # Place Lamella Site (200 nm) mode on FIB panel
        if self.btn_lamella.isChecked() and event.inaxes == self.ax_fib:
            if event.button == 3:
                self.clear_lamella_site(); return
            if event.button == 1:
                self._placing_lamella_drag = True
                self._set_lamella_from_fib_click(event.xdata, event.ydata)
                self.refresh_all(fast=False)
            return

        # Drag-Rotate 3D mode on FIB panel
        if self.cmb_mouse.currentIndex() == 1 and event.inaxes == self.ax_fib:
            self._dragging = True
            self._drag_btn = event.button
            mods = QtWidgets.QApplication.keyboardModifiers()
            self._drag_shift = bool(mods & QtCore.Qt.ShiftModifier)
            self._drag_xy0 = (event.x, event.y)
            self._drag_p0 = self._cur_params()
            if self.cmb_model.currentIndex() != 0:
                self.cmb_model.blockSignals(True)
                self.cmb_model.setCurrentIndex(0)
                self.cmb_model.blockSignals(False)
            return

        # Pick Pairs mode
        if event.button == 3:
            self.undo_pair(); return
        if event.button != 1:
            return
        if event.inaxes == self.ax_iflm:
            if len(self.pts_iflm) <= len(self.pts_fib):
                self.pts_iflm.append((float(event.xdata), float(event.ydata)))
            else:
                self.pts_iflm[-1] = (float(event.xdata), float(event.ydata))
        else:
            pt_pre = self._cur_to_pre_fib_pt(event.xdata, event.ydata)
            if len(self.pts_fib) < len(self.pts_iflm):
                self.pts_fib.append(pt_pre)
            elif len(self.pts_fib) == len(self.pts_iflm) and self.pts_fib:
                self.pts_fib[-1] = pt_pre
        self.refresh_all()

    def on_mouse_move(self, event):
        if self._placing_lamella_drag and event.inaxes == self.ax_fib and event.xdata is not None:
            self._set_lamella_from_fib_click(event.xdata, event.ydata)
            self.refresh_all(fast=True)
            return
        if not self._dragging or event.x is None or event.y is None:
            return
        dx_px = float(event.x - self._drag_xy0[0])
        dy_px = float(event.y - self._drag_xy0[1])
        tx0, ty0, tz0, rx0, ry0, rz0 = self._drag_p0
        tx, ty, tz, rx, ry, rz = tx0, ty0, tz0, rx0, ry0, rz0

        if self._drag_btn == 2 or (self._drag_btn == 1 and self._drag_shift):
            # Pan Tx, Ty (µm)
            tx = float(np.clip(tx0 + dx_px * 0.03, -40.0, 40.0))
            ty = float(np.clip(ty0 - dy_px * 0.03, -40.0, 40.0))
        elif self._drag_btn == 1:
            # Left-drag: horizontal = Rz Yaw, vertical = Rx Pitch (α)
            rz = float(np.clip(rz0 + dx_px * 0.04, -45.0, 45.0))
            rx = float(np.clip(rx0 + dy_px * 0.03, 3.0, 35.0))
        elif self._drag_btn == 3:
            # Right-drag: horizontal = Ry Roll, vertical = Tz
            ry = float(np.clip(ry0 + dx_px * 0.04, -15.0, 15.0))
            tz = float(np.clip(tz0 + dy_px * 0.03, -15.0, 15.0))

        self._set_params(tx, ty, tz, rx, ry, rz)
        self.refresh_all(fast=True)

    def on_mouse_release(self, _event):
        if self._placing_lamella_drag:
            self._placing_lamella_drag = False
            self.refresh_all(fast=False)
            return
        if self._dragging:
            self._dragging = False
            self.refresh_all(fast=False)

    # ---------------- RENDERING ----------------
    def _make_iflm_rgb(self, d):
        h, w = d["ch0"].shape
        r = np.zeros((h, w), np.float32)
        g = np.zeros((h, w), np.float32)
        b = np.zeros((h, w), np.float32)
        if d["refl"].max() > 0:
            rn = core.norm_img(d["refl"], 5, 99.0) * 0.25
            r += rn; g += rn; b += rn
        if self.chk_ch0.isChecked() and d["ch0"].max() > 0:
            r += core.norm_img(d["ch0"], 50, 99.8)
        if self.chk_ch1.isChecked() and d["ch1"].max() > 0:
            g += core.norm_img(d["ch1"], 50, 99.8)
        return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)

    def _make_fib_overlay_roi(self, wdict, roi, step=1):
        x0, x1, y0, y1 = roi
        bg = self.fib_cache["bg"][y0:y1:step, x0:x1:step]
        rgb = np.stack([bg * 0.88, bg * 0.96, bg], axis=-1)
        a = self.spn_op.value() / 100.0
        fl = np.zeros_like(rgb)
        if self.chk_ch0.isChecked() and wdict["ch0"].max() > 0:
            fl[:, :, 0] += core.norm_img(wdict["ch0"], 55, 99.7)
        if self.chk_ch1.isChecked() and wdict["ch1"].max() > 0:
            fl[:, :, 1] += core.norm_img(wdict["ch1"], 55, 99.7)
        if self.chk_holes.isChecked() and "holes" in wdict:
            hc = np.clip((wdict["holes"] - 0.3) / 2.2, 0.0, 1.0) * 0.55
            fl[:, :, 1] += hc; fl[:, :, 2] += hc
        return np.clip(rgb * (1.0 - 0.35 * a) + np.clip(fl, 0.0, 1.0) * a, 0.0, 1.0)

    def refresh_all(self, fast=False, reset_crop=False):
        if self.fib_img is None:
            return
        H, W = self.fib_img.shape
        xl1, yl1 = (self.ax_iflm.get_xlim(), self.ax_iflm.get_ylim()) if (self.ax_iflm.images and not reset_crop) else (None, None)
        if self.ax_fib.images and not reset_crop:
            xl2, yl2 = self.ax_fib.get_xlim(), self.ax_fib.get_ylim()
        elif self.cropped_mode:
            bx0, bx1, by0, by1 = self._default_crop_box()
            xl2, yl2 = (bx0, bx1), (by1, by0)
        else:
            xl2, yl2 = (0, W), (H, 0)

        x0 = int(np.clip(min(xl2), 0, W - 4)); x1 = int(np.clip(max(xl2), x0 + 4, W))
        y0 = int(np.clip(min(yl2), 0, H - 4)); y1 = int(np.clip(max(yl2), y0 + 4, H))
        roi = (x0, x1, y0, y1)
        step = 2 if fast else 1

        info = self.compute_all_models()
        mode_idx = self.cmb_model.currentIndex()
        warped_roi = self.warp_iflm_to_fib_roi(mode_idx, info, roi, step=step)
        cc = self.compute_adaptive_cc(warped_roi, roi, step=step)

        if mode_idx == 0:
            if self.best_cc_state is None or cc["combined"] > self.best_cc_state[0]:
                self.best_cc_state = (cc["combined"], self._cur_params())

        # Update Adaptive CC Banner
        best_s = f" | Peak Seen: {self.best_cc_state[0]:+.3f}" if self.best_cc_state else ""
        hole_s = f" | Carbon-Holes |CC|={cc['holes']:.3f}" if cc["holes"] is not None else ""
        tx, ty, tz, rx, ry, rz = self._cur_params()
        self.lbl_cc.setText(
            f"ADAPTIVE CROP CC [{x1-x0}×{y1-y0}px]:  Combined={cc['combined']:+.3f}  "
            f"(Bump={cc['bump']:+.3f}, TopLit={cc['shade']:+.3f}{hole_s}){best_s}   "
            f"| 3D Pose: Sc={self._cur_scale():.3f}×, Rx={rx:.2f}°, Ry={ry:+.2f}°, Rz={rz:+.2f}°, T=({tx:+.2f}, {ty:+.2f}, {tz:+.2f})µm"
        )

        # Update Grid-vs-Pairs Diagnosis Banner
        gp = self.grid_plane_cache.get(self.site_name)
        t_deg = self.fib_meta["stage_t_deg"]
        a_stg = t_deg + 3.0 if t_deg < 22.0 else max(8.0, 52.0 - t_deg)
        parts = [f"Pairs: {info['n']}"]
        if gp:
            a_grid = a_stg + self.aquilos_cal["dpitch_sys"] + gp["pitch_deg"]
            r_grid = self.aquilos_cal["roll_sys"] + gp["roll_deg"]
            parts.append(
                f"Calib Grid: α={a_grid:.2f}°, Roll={r_grid:+.2f}° (L385 p={gp['pitch_deg']:+.2f}°, r={gp['roll_deg']:+.2f}°) "
                f"[ΔRx={rx - a_grid:+.2f}°, ΔRy={ry - r_grid:+.2f}°]"
            )
        if "euler_cur" in info:
            parts.append(f"|| Cur3D RMS={info['euler_cur']['rms_tot']:.2f}µm")
        if "euler_fit" in info:
            ef = info["euler_fit"]
            _, _, rx_f, ry_f, rz_f = ef["params"]
            loo_s = f", LOO={ef['loo']:.2f}" if ef.get("loo") is not None else ""
            parts.append(f"| Fit3D(5DOF) RMS={ef['rms_tot']:.2f}µm{loo_s} [Rx={rx_f:.1f}°,Ry={ry_f:+.1f}°,Rz={rz_f:+.1f}°]")
        if "affine" in info:
            af = info["affine"]
            loo_s = f", LOO={af['loo']:.2f}" if af.get("loo") is not None else ""
            parts.append(f"| Affine(6DOF) RMS={af['rms_tot']:.2f}µm{loo_s} (Sx={af['scale_x']:.3f})")
        if "proj" in info:
            pr = info["proj"]
            loo_s = f", LOO={pr['loo']:.2f}" if pr.get("loo") is not None else ""
            parts.append(f"| Homog(8DOF) RMS={pr['rms_tot']:.2f}µm{loo_s}")
        self.lbl_metrics.setText("  ".join(parts))

        # Redraw Right Panel (Cropped FIB + 3D Warped Fluorescence)
        self.ax_fib.clear(); self.ax_fib.set_facecolor("#0d1117")
        self.ax_fib.imshow(
            self._make_fib_overlay_roi(warped_roi, roi, step=step),
            extent=(x0, x1, y1, y0), aspect="equal",
        )
        active_key = ["euler_cur", "euler_fit", "affine", "proj"][mode_idx]
        active_mod = info.get(active_key) or info.get("euler_cur")
        pts_fib_cur = self._pre_to_cur_fib_pts(self.pts_fib)
        for i, (px, py) in enumerate(pts_fib_cur, 1):
            self.ax_fib.plot(px, py, "o", color="#00ff88", ms=7, mec="black")
            self.ax_fib.text(px + 8, py - 8, f"P{i}", color="#00ff88", fontsize=9, fontweight="bold")
        if active_mod is not None and info["n"] > 0:
            preds = active_mod["pred"]
            for i in range(info["n"]):
                txp, typ = pts_fib_cur[i]
                px_, py_ = preds[i]
                self.ax_fib.plot([txp, px_], [typ, py_], "-", color="#ffd600", lw=1.8)
                self.ax_fib.plot(px_, py_, "x", color="#ff5252", ms=8, mew=1.8)

        # Draw placed 200 nm white lamella target bar (true physical scale in FIB pixels!)
        if self.lamella_site_um is not None:
            pf = self.fib_meta["px_um"]
            lx_px = W * 0.5 + (self.lamella_site_um[0] - self.fib_drift_um[0]) / pf
            ly_px = H * 0.5 + (self.lamella_site_um[1] - self.fib_drift_um[1]) / pf
            lw_px = self.spn_lam_w.value() / pf
            lt_px = (self.spn_lam_t.value() / 1000.0) / pf
            from matplotlib.patches import Rectangle
            self.ax_fib.add_patch(
                Rectangle(
                    (lx_px - lw_px * 0.5, ly_px - lt_px * 0.5), lw_px, lt_px,
                    facecolor="white", edgecolor="white", alpha=0.30, lw=0.8, zorder=9,
                )
            )
            # Razor-sharp bright white top & bottom lamella cut lines + side ticks
            self.ax_fib.plot([lx_px - lw_px * 0.5, lx_px + lw_px * 0.5], [ly_px - lt_px * 0.5, ly_px - lt_px * 0.5], "-", color="white", lw=1.1, zorder=10)
            self.ax_fib.plot([lx_px - lw_px * 0.5, lx_px + lw_px * 0.5], [ly_px + lt_px * 0.5, ly_px + lt_px * 0.5], "-", color="white", lw=1.1, zorder=10)
            tick_h = max(lt_px * 2.5, 14.0)
            self.ax_fib.plot([lx_px - lw_px * 0.5, lx_px - lw_px * 0.5], [ly_px - tick_h, ly_px + tick_h], "--", color="white", lw=0.8, alpha=0.75, zorder=10)
            self.ax_fib.plot([lx_px + lw_px * 0.5, lx_px + lw_px * 0.5], [ly_px - tick_h, ly_px + tick_h], "--", color="white", lw=0.8, alpha=0.75, zorder=10)
            self.ax_fib.text(
                lx_px + lw_px * 0.5 + 8, ly_px,
                f"{self.spn_lam_t.value()} nm × {self.spn_lam_w.value():.1f} µm",
                color="white", fontsize=8.5, fontweight="bold", va="center",
                bbox=dict(facecolor="#0d1117", edgecolor="white", alpha=0.65, pad=1.5), zorder=11,
            )

        if self.btn_lamella.isChecked():
            m_hint = f"PLACE LAMELLA ({self.spn_lam_t.value()} nm) — Left-click/drag to position, Right-click to clear"
        elif self.cmb_mouse.currentIndex() == 1:
            m_hint = "DRAG 3D ROTATE ACTIVE (L=Yaw/Pitch, R=Roll/Z, Shift+L=XY)"
        else:
            m_hint = "Click Pairs (Green=FIB, Red X=Pred, Yellow=Err)"
        view_lbl = "Final Polished Lamella" if self.cmb_fib.currentText().startswith(("Final:", "Post-Mill:")) else "Pre-Mill FIB"
        self.ax_fib.set_title(f"{self.site_name} {view_lbl} — {m_hint}", color="white", fontsize=9.5)
        self.ax_fib.set_xlim(xl2); self.ax_fib.set_ylim(yl2)

        if fast:
            self.can.draw_idle()
            return

        # Redraw Left Panel (Zoomed iFLM)
        self.ax_iflm.clear(); self.ax_iflm.set_facecolor("#0d1117")
        imgs = self._active_iflm_imgs()
        iflm_px = self._raw_iflm_px()
        im_h, im_w = imgs["ch0"].shape
        self.ax_iflm.imshow(self._make_iflm_rgb(imgs))
        self.ax_iflm.plot(self.u0, self.v0, "+", color="#00e5ff", ms=14, mew=1.5, alpha=0.8)
        # Draw current active FIB crop footprint back-projected onto iFLM!
        corners_x = np.array([x0, x1, x1, x0, x0], dtype=np.float64)
        corners_y = np.array([y0, y0, y1, y1, y0], dtype=np.float64)
        cu, cv = euler3d_fib_to_uv(
            corners_x, corners_y, self.u0, self.v0, self._eff_iflm_px(), self.fib_meta["px_um"], H, W,
            tx - self.fib_drift_um[0], ty - self.fib_drift_um[1], tz, rx, ry, rz,
        )
        self.ax_iflm.plot(cu, cv, "--", color="#ffd600", lw=1.2, alpha=0.75)
        # Back-project placed 200 nm lamella bar onto iFLM so you see its exact fluorescence footprint!
        if self.lamella_site_um is not None:
            pf = self.fib_meta["px_um"]
            lx_px = W * 0.5 + (self.lamella_site_um[0] - self.fib_drift_um[0]) / pf
            ly_px = H * 0.5 + (self.lamella_site_um[1] - self.fib_drift_um[1]) / pf
            lw_px = self.spn_lam_w.value() / pf
            lt_px = (self.spn_lam_t.value() / 1000.0) / pf
            bx = np.array([lx_px - lw_px * 0.5, lx_px + lw_px * 0.5, lx_px + lw_px * 0.5, lx_px - lw_px * 0.5, lx_px - lw_px * 0.5])
            by = np.array([ly_px - lt_px * 0.5, ly_px - lt_px * 0.5, ly_px + lt_px * 0.5, ly_px + lt_px * 0.5, ly_px - lt_px * 0.5])
            lu, lv = euler3d_fib_to_uv(
                bx, by, self.u0, self.v0, self._eff_iflm_px(), pf, H, W,
                tx - self.fib_drift_um[0], ty - self.fib_drift_um[1], tz, rx, ry, rz,
            )
            self.ax_iflm.fill(lu[:4], lv[:4], color="white", alpha=0.25, zorder=8)
            self.ax_iflm.plot(lu, lv, "-", color="white", lw=1.4, zorder=9)
        for i, (px, py) in enumerate(self.pts_iflm, 1):
            self.ax_iflm.plot(px, py, "o", color="#00ff88", ms=7, mec="black")
            self.ax_iflm.text(px + 2.0, py - 2.0, f"P{i}", color="#00ff88", fontsize=9, fontweight="bold")
        z_lbl = "MIP" if self.chk_mip.isChecked() else f"Z={self.spn_z.value()}"
        self.ax_iflm.set_title(f"{self.site_name} iFLM [{z_lbl}] (Yellow = Active FIB Crop)", color="white", fontsize=9.5)
        if xl1 is None or xl1 == (0.0, 1.0):
            # Center tightly around the mapped crop footprint
            u_mid, v_mid = float(np.mean(cu[:4])), float(np.mean(cv[:4]))
            half_u = max(32.0 / iflm_px, float(np.ptp(cu[:4])) * 0.62)
            half_v = max(32.0 / iflm_px, float(np.ptp(cv[:4])) * 0.62)
            half_m = max(half_u, half_v)
            self.ax_iflm.set_xlim(max(0, u_mid - half_m), min(im_w, u_mid + half_m))
            self.ax_iflm.set_ylim(min(im_h, v_mid + half_m), max(0, v_mid - half_m))
        else:
            self.ax_iflm.set_xlim(xl1); self.ax_iflm.set_ylim(yl1)

        # Bottom-Left: 2D Residual Vectors (µm)
        self.ax_res.clear(); self.ax_res.set_facecolor("#0d1117")
        if active_mod is not None and info["n"] > 0:
            du = active_mod["diff_um"]
            self.ax_res.axhline(0, color="#64748b", lw=0.8, ls="--")
            self.ax_res.axvline(0, color="#64748b", lw=0.8, ls="--")
            th = np.linspace(0, 2 * np.pi, 100)
            for rad, col in ((0.5, "#22c55e"), (1.0, "#eab308")):
                self.ax_res.plot(rad * np.cos(th), rad * np.sin(th), ":", color=col, lw=0.9, alpha=0.75)
            for i, (ex, ey) in enumerate(du, 1):
                self.ax_res.plot([0, ex], [0, ey], "-", color="#ffd600", lw=1.1)
                self.ax_res.plot(ex, ey, "o", color="#ff5252", ms=6)
                self.ax_res.text(ex + 0.04, ey + 0.04, f"P{i}", color="white", fontsize=8)
            lim = max(1.2, float(np.max(np.abs(du))) * 1.3)
            self.ax_res.set_xlim(-lim, lim); self.ax_res.set_ylim(-lim, lim)
            self.ax_res.set_aspect("equal", adjustable="box")
            self.ax_res.set_xlabel("Error X (µm)", color="white", fontsize=8)
            self.ax_res.set_ylabel("Error Y (µm)", color="white", fontsize=8)
            self.ax_res.set_title(f"Residual Vectors — RMS={active_mod['rms_tot']:.2f}µm (0.5µm green / 1µm yellow)", color="white", fontsize=8.5)
            self.ax_res.tick_params(colors="white", labelsize=7.5)
        else:
            self.ax_res.text(0.5, 0.5, "Pick pairs [iFLM left] -> [FIB right] to plot residuals (µm)", color="#9ca3af", ha="center", va="center", transform=self.ax_res.transAxes, fontsize=8.5)
            self.ax_res.set_xticks([]); self.ax_res.set_yticks([])

        # Bottom-Right: Model Hierarchy Bar Chart (Cur3D vs Fit3D Euler vs Affine vs Homography)
        self.ax_bar.clear(); self.ax_bar.set_facecolor("#0d1117")
        labels, rx_vals, ry_vals, tot_vals, loo_vals = [], [], [], [], []
        for lbl, key in [("Cur3D", "euler_cur"), ("Fit3D(5DOF)", "euler_fit"), ("Affine(6DOF)", "affine"), ("Homog(8DOF)", "proj")]:
            if key in info:
                labels.append(lbl)
                rx_vals.append(info[key]["rms_x"])
                ry_vals.append(info[key]["rms_y"])
                tot_vals.append(info[key]["rms_tot"])
                loo_vals.append(info[key].get("loo") or 0.0)
        if labels:
            x = np.arange(len(labels)); w = 0.22
            self.ax_bar.bar(x - w, rx_vals, w, color="#38bdf8", label="RMS X")
            self.ax_bar.bar(x, ry_vals, w, color="#fb923c", label="RMS Y")
            self.ax_bar.bar(x + w, tot_vals, w, color="#f43f5e", label="Total RMS")
            for xi, lv in zip(x, loo_vals):
                if lv > 0:
                    self.ax_bar.plot(xi + w, lv, "*", color="#facc15", ms=10, label="LOO CV" if xi == x[0] else "")
            self.ax_bar.set_xticks(x); self.ax_bar.set_xticklabels(labels, color="white", fontsize=8.5)
            self.ax_bar.set_ylabel("Error (µm)", color="white", fontsize=8)
            self.ax_bar.set_title("3D Rotation vs Higher-Order Warp Diagnosis (★ = LOO CV)", color="white", fontsize=8.5)
            self.ax_bar.tick_params(colors="white", labelsize=7.5)
            self.ax_bar.legend(loc="upper right", fontsize=7.5, facecolor="#161b22", labelcolor="white")
        else:
            self.ax_bar.text(0.5, 0.5, "Model comparison appears once ≥1 pair is clicked", color="#9ca3af", ha="center", va="center", transform=self.ax_bar.transAxes, fontsize=8.5)
            self.ax_bar.set_xticks([]); self.ax_bar.set_yticks([])

        self.can.draw_idle()


def main():
    app = QtWidgets.QApplication(sys.argv)
    proj_dir = None
    site = None
    if len(sys.argv) >= 2:
        if os.path.isdir(sys.argv[1]):
            proj_dir = sys.argv[1]
            site = sys.argv[2] if len(sys.argv) >= 3 else None
        else:
            site = sys.argv[1]
    win = AberrationAnalyzerGUI(proj_dir=proj_dir, initial_site=site)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
