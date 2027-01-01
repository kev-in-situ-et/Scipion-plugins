#!/usr/bin/env python3
"""
Aquilos 2 Maps-Crosshair & Zero-Fiducial iFLM (3x3 + Z-Stack) -> Pre-Milling FIB 3D Targeting GUI
==================================================================================================
Supports BOTH:
  A. Full Thermo Fisher Maps Projects (MapsProject.xml + MetaData/ + AutoTEM Sites/):
     - Automatically parses MapsProject.xml (handling WCF z:Id/z:Ref) to extract every
       Maps Lamella Crosshair (AnnotationLayer) and Maps's exact 3-pt alignment matrix
       (matrixValuesD, 0.00 px residual shift!) to map every crosshair onto its stitched
       fluorescence tile with ZERO manual clicks.
  B. Standalone AutoTEM + iFLM 3x3 *_MIP Projects (e.g. 20261211-KMR Toxo when MapsProject.xml
     is not yet exported):
     - Reads the .tfs.xml stage center + FOV & every AutoTEM site's embedded FEI stage position,
       plotting ALL sites on the 3x3 fluorescence mosaic with live Global Stage Offset (ΔX, ΔY µm)
       controls + full 81-slice Z-stack focus profiling.

Default FIB View = PRISTINE PRE-MILLING FIB IMAGE (before any trenches are milled!):
  1. Pre-Mill: Reference-Definition (Zoomed)  [LoggedReferences/*Reference-Definition-chunk-mill*.png]
  2. Pre-Mill: Milling-Angle (Wide)           [LoggedReferences/*Milling-Angle-chunk-mill*.png]
  3. Post-Mill: SetupMillingIon.tif (Compare) [SetupImages/SetupMillingIon.tif]
  4. Post-Mill: Thinning.tif (Compare)        [SetupImages/Thinning.tif]
"""

import os
import re
import csv
import sys
import glob
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d, shift as ndi_shift
from scipy.optimize import least_squares, minimize
from skimage.transform import ProjectiveTransform, AffineTransform

from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure


XSI_TYPE = "{http://www.w3.org/2001/XMLSchema-instance}type"
Z_ID = "{http://schemas.microsoft.com/2003/10/Serialization/}Id"
Z_REF = "{http://schemas.microsoft.com/2003/10/Serialization/}Ref"

FIB_VIEW_MODES = [
    "Pre-Mill: Reference-Definition (Zoomed)",
    "Final: Polishing 2 Lamella (Drift-Locked)",
    "Pre-Mill: Milling-Angle (Wide)",
    "Post-Mill: Thinning.tif (Drift-Locked)",
    "Post-Mill: SetupMillingIon.tif (Drift-Locked)",
]

CHROMATIC_CSV_DEFAULT = os.environ.get("AQUILOS_CHROMATIC_CSV", os.path.expanduser("~/two_stage_3d_psf_bead_measurements.csv"))


def load_iflm_chromatic_calibration(csv_path=CHROMATIC_CSV_DEFAULT):
    """
    Load 3D PSF chromatic aberration offsets (fluorescence relative to L385 Reflection)
    from Kevin's 6-bead Aquilos 2 calibration CSV.
    Returns applied shifts (dx_um, dy_um, dz_um) that align each fluorescence channel
    ONTO the L385 Reflection reference frame (matching lamellae_chromatic_registered!).
    """
    # Exact verified fallback values from two_stage_3d_psf_bead_measurements.csv (N=6 beads)
    cal = {
        "source": "built-in 6-bead Aquilos 2 3D PSF calibration",
        "FL470": {"shift_x_um": -1.71460, "shift_y_um": +0.06137, "shift_z_um": -1.27329},
        "FL565": {"shift_x_um": -1.82293, "shift_y_um": +0.16566, "shift_z_um": -1.11852},
    }
    if csv_path and os.path.exists(csv_path):
        try:
            dx470, dy470, dz470 = [], [], []
            dx565, dy565, dz565 = [], [], []
            with open(csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    dx470.append(float(row["FL470_dX_nm"]) / 1000.0)
                    dy470.append(float(row["FL470_dY_nm"]) / 1000.0)
                    dz470.append(float(row["FL470_dZ_um"]))
                    dx565.append(float(row["FL565_dX_nm"]) / 1000.0)
                    dy565.append(float(row["FL565_dY_nm"]) / 1000.0)
                    dz565.append(float(row["FL565_dZ_um"]))
            if dx470 and dx565:
                cal["source"] = f"{os.path.basename(csv_path)} (N={len(dx470)} beads)"
                cal["FL470"] = {
                    "shift_x_um": -float(np.mean(dx470)),
                    "shift_y_um": -float(np.mean(dy470)),
                    "shift_z_um": -float(np.mean(dz470)),
                }
                cal["FL565"] = {
                    "shift_x_um": -float(np.mean(dx565)),
                    "shift_y_um": -float(np.mean(dy565)),
                    "shift_z_um": -float(np.mean(dz565)),
                }
        except Exception:
            pass
    return cal


IFLM_CHROMATIC_CAL = load_iflm_chromatic_calibration()


def apply_chromatic_xy_shift(img, shift_x_um, shift_y_um, px_um, tiled_3x3=False):
    """Apply sub-pixel lateral chromatic aberration shift (in µm) to a single tile or 3x3 mosaic."""
    if img is None or img.size == 0 or img.max() <= 0:
        return img
    dx_px = shift_x_um / max(px_um, 1e-4)
    dy_px = shift_y_um / max(px_um, 1e-4)
    if tiled_3x3 and img.shape == (3000, 3000):
        out = np.zeros_like(img, dtype=np.float32)
        for r in range(3):
            for c in range(3):
                ys = slice(r * 1000, (r + 1) * 1000)
                xs = slice(c * 1000, (c + 1) * 1000)
                out[ys, xs] = ndi_shift(img[ys, xs], shift=(dy_px, dx_px), order=1, mode="nearest")
        return out
    return ndi_shift(img, shift=(dy_px, dx_px), order=1, mode="nearest").astype(np.float32)


def natkey(s):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(s))]


def norm_img(arr, p_lo=2.0, p_hi=99.5):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = np.percentile(arr, [p_lo, p_hi])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _parse_fei_xml_meta(xml_str, meta):
    try:
        rt = ET.fromstring(xml_str)
        sx = rt.findtext(".//StageSettings/StagePosition/X")
        sy = rt.findtext(".//StageSettings/StagePosition/Y")
        st = rt.findtext(".//StageSettings/StagePosition/Tilt/Alpha")
        sr = rt.findtext(".//StageSettings/StagePosition/Rotation")
        px = rt.findtext(".//BinaryResult/PixelSize/X")
        srot = rt.findtext(".//ScanSettings/ScanRotation")
        bts = [e.text for e in rt.iter("BeamType") if e.text]
        if sx: meta["stage_x"] = float(sx) * 1e6
        if sy: meta["stage_y"] = float(sy) * 1e6
        if st: meta["stage_t_deg"] = math.degrees(float(st))
        if sr: meta["stage_r_deg"] = math.degrees(float(sr))
        if px: meta["px_um"] = float(px) * 1e6
        if srot: meta["scan_rot_deg"] = math.degrees(float(srot))
        if bts: meta["beam"] = bts[-1]
    except Exception:
        pass
    return meta


def read_fei_image(path):
    """Read a Thermo Fisher / FEI TIFF OR AutoTEM LoggedReferences PNG + embedded FEI XML metadata."""
    meta = {
        "path": path, "stage_x": 0.0, "stage_y": 0.0, "stage_t_deg": 10.0,
        "stage_r_deg": 0.0, "px_um": 0.05, "beam": "Ion", "scan_rot_deg": 180.0,
    }
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tf:
            img = tf.pages[0].asarray().astype(np.float32)
            if 34683 in tf.pages[0].tags:
                _parse_fei_xml_meta(tf.pages[0].tags[34683].value, meta)
        return img, meta
    else:
        im = Image.open(path)
        xml_str = im.info.get("Metadata", "")
        if xml_str:
            _parse_fei_xml_meta(xml_str, meta)
        arr = np.asarray(im)
        if arr.ndim == 3:
            arr = arr[:, :, :3].mean(axis=-1)
        return arr.astype(np.float32), meta


def resolve_site_fib_path(site_dir, mode_label):
    """Resolve the requested pre-milling or final/post-milling FIB image for an AutoTEM site."""
    lr = os.path.join(site_dir, "LoggedReferences")
    si = os.path.join(site_dir, "SetupImages")
    ma = os.path.join(site_dir, "MillingAngleImages")
    le = os.path.join(site_dir, "LamellaEvaluationImages")

    def _first(pattern):
        hits = sorted(glob.glob(pattern))
        return hits[0] if hits else None

    def _last(pattern):
        hits = sorted(glob.glob(pattern))
        return hits[-1] if hits else None

    cands = []
    if mode_label.startswith("Pre-Mill: Reference-Definition"):
        cands = [
            _first(os.path.join(lr, "*Reference-Definition-chunk-mill-pattern-reference-001.png")),
            _first(os.path.join(lr, "*Milling-Angle-chunk-mill-pattern-reference-001.png")),
            _last(os.path.join(ma, "*.png")),
            os.path.join(si, "SetupMillingIon.tif"),
        ]
    elif mode_label.startswith("Final: Polishing"):
        cands = [
            _last(os.path.join(le, "*Polishing*Ion*.png")),
            _last(os.path.join(le, "*.png")),
            os.path.join(si, "Thinning.tif"),
            os.path.join(si, "SetupMillingIon.tif"),
        ]
    elif mode_label.startswith("Pre-Mill: Milling-Angle"):
        cands = [
            _first(os.path.join(lr, "*Milling-Angle-chunk-mill-pattern-reference-001.png")),
            _last(os.path.join(ma, "*.png")),
            _first(os.path.join(lr, "*Reference-Definition-chunk-mill-pattern-reference-001.png")),
            os.path.join(si, "SetupMillingIon.tif"),
        ]
    elif "Thinning" in mode_label:
        cands = [os.path.join(si, "Thinning.tif"), os.path.join(si, "SetupMillingIon.tif")]
    else:
        cands = [os.path.join(si, "SetupMillingIon.tif"), os.path.join(si, "Preparation.tif")]

    for p in cands:
        if p and os.path.exists(p):
            return p
    return None


def align_final_to_premill_fib(pre_img, pre_meta, fin_img, fin_meta):
    """
    Register a Final/Post-Milling FIB image onto the Pre-Milling FIB reference using
    masked outer-border NCC (ignoring the central milled trenches) in physical µm.
    Returns (dx_um, dy_um, best_ncc) where pos_pre_um = pos_fin_um + (dx_um, dy_um).
    """
    Hp, Wp = pre_img.shape; pp = max(pre_meta["px_um"], 1e-5)
    Hf, Wf = fin_img.shape; pf = max(fin_meta["px_um"], 1e-5)

    pre_hp = gaussian_filter(pre_img, 1.5) - gaussian_filter(pre_img, 18.0)
    pre_hp = np.clip(pre_hp, -3.0 * pre_hp.std(), 3.0 * pre_hp.std())
    sig_ratio = pp / pf
    fin_hp = gaussian_filter(fin_img, max(1.0, 1.5 * sig_ratio)) - gaussian_filter(fin_img, max(6.0, 18.0 * sig_ratio))
    fin_hp = np.clip(fin_hp, -3.0 * fin_hp.std(), 3.0 * fin_hp.std())

    step = max(4, int(round(4.0 * max(sig_ratio, 1.0))))
    yy, xx = np.mgrid[0:Hf:step, 0:Wf:step].astype(np.float64)
    fx_n = xx / Wf; fy_n = yy / Hf
    unmilled = (fx_n < 0.24) | (fx_n > 0.76) | (fy_n < 0.14) | (fy_n > 0.88)
    f_sub = fin_hp[::step, ::step]
    valid_f = unmilled & (np.abs(f_sub) < 2.8 * fin_hp.std())
    if valid_f.sum() < 200:
        valid_f = unmilled
    fv = f_sub[valid_f]
    fv = (fv - fv.mean()) / (fv.std() + 1e-6)

    xf_um = (xx[valid_f] - Wf * 0.5) * pf
    yf_um = (yy[valid_f] - Hf * 0.5) * pf

    best_c, best_dx, best_dy = -1.0, 0.0, 0.0
    for dy in np.linspace(-8.0, 8.0, 33):
        py = Hp * 0.5 + (yf_um + dy) / pp
        for dx in np.linspace(-12.0, 12.0, 49):
            px = Wp * 0.5 + (xf_um + dx) / pp
            inb = (px >= 2) & (px < Wp - 2) & (py >= 2) & (py < Hp - 2)
            if inb.sum() < 200:
                continue
            pv = map_coordinates(pre_hp, [py[inb], px[inb]], order=1)
            if pv.std() < 1e-5:
                continue
            c = float(np.mean(((pv - pv.mean()) / pv.std()) * fv[inb]))
            if c > best_c:
                best_c, best_dx, best_dy = c, float(dx), float(dy)

    dx0, dy0 = best_dx, best_dy
    for dy in np.linspace(dy0 - 0.6, dy0 + 0.6, 25):
        py = Hp * 0.5 + (yf_um + dy) / pp
        for dx in np.linspace(dx0 - 0.6, dx0 + 0.6, 25):
            px = Wp * 0.5 + (xf_um + dx) / pp
            inb = (px >= 2) & (px < Wp - 2) & (py >= 2) & (py < Hp - 2)
            if inb.sum() < 200:
                continue
            pv = map_coordinates(pre_hp, [py[inb], px[inb]], order=1)
            if pv.std() < 1e-5:
                continue
            c = float(np.mean(((pv - pv.mean()) / pv.std()) * fv[inb]))
            if c > best_c:
                best_c, best_dx, best_dy = c, float(dx), float(dy)
    return best_dx, best_dy, best_c


def read_iflm_mip_dir(mip_dir):
    """Load standalone 3x3 MIP_refl.tif, MIP_L470.tif, MIP_L565.tif + companion .tfs.xml & Z-stack."""
    refl_p = os.path.join(mip_dir, "MIP_refl.tif")
    g470_p = os.path.join(mip_dir, "MIP_L470.tif")
    r565_p = os.path.join(mip_dir, "MIP_L565.tif")
    refl = tifffile.imread(refl_p).astype(np.float32) if os.path.exists(refl_p) else None
    g470 = tifffile.imread(g470_p).astype(np.float32) if os.path.exists(g470_p) else None
    r565 = tifffile.imread(r565_p).astype(np.float32) if os.path.exists(r565_p) else None
    ref = refl if refl is not None else (g470 if g470 is not None else r565)
    if ref is None:
        raise FileNotFoundError(f"No MIP_*.tif found in {mip_dir}")
    h, w = ref.shape
    if refl is None: refl = np.zeros((h, w), dtype=np.float32)
    if g470 is None: g470 = np.zeros((h, w), dtype=np.float32)
    if r565 is None: r565 = np.zeros((h, w), dtype=np.float32)

    meta = {
        "px_um": 0.49818, "fov_w_um": w * 0.49818, "fov_h_um": h * 0.49818,
        "stage_x_um": 0.0, "stage_y_um": 0.0, "has_stage": False,
        "z_step_um": 0.5, "n_z": 81, "stack_dir": None,
        "w_px": w, "h_px": h,
    }
    xml_p = mip_dir.rstrip("/") + ".tfs.xml"
    if os.path.exists(xml_p):
        try:
            txt = open(xml_p, errors="ignore").read()
            rt = ET.fromstring(txt)
            tw = rt.findtext(".//TileWidth")
            th = rt.findtext(".//TileHeight")
            tpw = rt.findtext(".//TilePixelWidth")
            if tw and tpw:
                meta["fov_w_um"] = float(tw)
                meta["fov_h_um"] = float(th) if th else float(tw)
                meta["px_um"] = float(tw) / float(tpw)
            sx = rt.findtext(".//{*}Position/{*}X") or rt.findtext(".//X")
            sy = rt.findtext(".//{*}Position/{*}Y") or rt.findtext(".//Y")
            if sx and sy:
                meta["stage_x_um"] = float(sx)
                meta["stage_y_um"] = float(sy)
                meta["has_stage"] = True
            m_dz = re.search(r"z_slice_distance:\s*([-0-9.]+)", txt)
            m_nz = re.search(r"num_z_slices:\s*(\d+)", txt)
            if m_dz:
                raw_dz = abs(float(m_dz.group(1)))
                meta["z_step_um"] = raw_dz / 1e6 if raw_dz > 1e4 else (raw_dz / 1e3 if raw_dz > 20 else raw_dz)
            if m_nz:
                meta["n_z"] = int(m_nz.group(1))
        except Exception:
            pass
    if mip_dir.rstrip("/").endswith("_MIP"):
        cand = mip_dir.rstrip("/")[:-4]
        if os.path.isdir(cand):
            meta["stack_dir"] = cand

    # Precompute chromatically corrected (3D PSF calibrated) 3x3 fluorescence channels aligned onto L385 Refl
    px_um = meta["px_um"]
    is_3x3 = (h == 3000 and w == 3000)
    ch0_corr = apply_chromatic_xy_shift(
        r565, IFLM_CHROMATIC_CAL["FL565"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL565"]["shift_y_um"], px_um, tiled_3x3=is_3x3
    )
    ch1_corr = apply_chromatic_xy_shift(
        g470, IFLM_CHROMATIC_CAL["FL470"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL470"]["shift_y_um"], px_um, tiled_3x3=is_3x3
    )
    return {
        "refl": refl, "ch0": ch0_corr, "ch1": ch1_corr,
        "raw_ch0": r565, "raw_ch1": g470, "meta": meta,
    }


def extract_standalone_z_profile(stack_dir, x_mip, y_mip, n_z=81, z_step_um=0.5, px_um=0.49818, half_win=6, chromatic_corr=True):
    if not stack_dir or not os.path.isdir(stack_dir):
        return None
    col_t = int(np.clip(int(x_mip) // 1000, 0, 2))
    row_t = int(np.clip(int(y_mip) // 1000, 0, 2))
    lx = int(np.clip(int(round(x_mip)) - col_t * 1000, half_win, 999 - half_win))
    ly = int(np.clip(int(round(y_mip)) - row_t * 1000, half_win, 999 - half_win))

    def _win_for(sx_um, sy_um):
        # Chromatic-aligned coordinate (lx, ly) samples raw fluorescence at (lx - shift_x_px, ly - shift_y_px)
        dx = int(round(sx_um / max(px_um, 1e-4))) if chromatic_corr else 0
        dy = int(round(sy_um / max(px_um, 1e-4))) if chromatic_corr else 0
        cx = int(np.clip(lx - dx, half_win, 999 - half_win))
        cy = int(np.clip(ly - dy, half_win, 999 - half_win))
        return slice(cy - half_win, cy + half_win + 1), slice(cx - half_win, cx + half_win + 1)

    ys_re, xs_re = _win_for(0.0, 0.0)
    ys_r, xs_r = _win_for(IFLM_CHROMATIC_CAL["FL565"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL565"]["shift_y_um"])
    ys_g, xs_g = _win_for(IFLM_CHROMATIC_CAL["FL470"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL470"]["shift_y_um"])

    prof_re = np.zeros(n_z, dtype=np.float32)
    prof_c0 = np.zeros(n_z, dtype=np.float32)
    prof_c1 = np.zeros(n_z, dtype=np.float32)
    tile_tag = f"{row_t}x{col_t}"
    for zi in range(n_z):
        f_re = os.path.join(stack_dir, f"stack_z{zi:03d}_{tile_tag}_L385_refl.tif")
        f_g = os.path.join(stack_dir, f"stack_z{zi:03d}_{tile_tag}_L470.tif")
        f_r = os.path.join(stack_dir, f"stack_z{zi:03d}_{tile_tag}_L565.tif")
        if os.path.exists(f_re):
            p = tifffile.imread(f_re)[ys_re, xs_re].astype(np.float32)
            prof_re[zi] = float(p.std() + 0.25 * p.mean())
        if os.path.exists(f_r):
            p = tifffile.imread(f_r)[ys_r, xs_r].astype(np.float32)
            prof_c0[zi] = float(np.percentile(p, 92))
        if os.path.exists(f_g):
            p = tifffile.imread(f_g)[ys_g, xs_g].astype(np.float32)
            prof_c1[zi] = float(np.percentile(p, 92))

    # Apply calibrated axial (Z) chromatic aberration shift relative to L385 Reflection
    if chromatic_corr:
        dz0_sl = IFLM_CHROMATIC_CAL["FL565"]["shift_z_um"] / max(z_step_um, 1e-4)
        dz1_sl = IFLM_CHROMATIC_CAL["FL470"]["shift_z_um"] / max(z_step_um, 1e-4)
        prof_c0 = ndi_shift(prof_c0, shift=dz0_sl, order=1, mode="nearest")
        prof_c1 = ndi_shift(prof_c1, shift=dz1_sl, order=1, mode="nearest")

    s_re = gaussian_filter1d(prof_re, sigma=1.2)
    s_c0 = gaussian_filter1d(prof_c0, sigma=1.2)
    s_c1 = gaussian_filter1d(prof_c1, sigma=1.2)
    z_carbon_idx = int(np.argmax(s_re)) if s_re.max() > 0 else n_z // 2
    snr0 = (s_c0.max() - np.median(s_c0)) / (np.std(s_c0) + 1e-6)
    snr1 = (s_c1.max() - np.median(s_c1)) / (np.std(s_c1) + 1e-6)
    z_fl_idx, dom_ch = (int(np.argmax(s_c0)), "L565 (Red)") if snr0 >= snr1 else (int(np.argmax(s_c1)), "L470 (Green)")
    z_um = (np.arange(n_z) - z_carbon_idx) * z_step_um
    return {
        "z_um": z_um, "refl": norm_img(s_re, 0, 100),
        "ch0": norm_img(s_c0, 0, 100), "ch1": norm_img(s_c1, 0, 100),
        "ch0_lbl": "L565 (Red)" + (" [Chrom-Corr]" if chromatic_corr else ""),
        "ch1_lbl": "L470 (Green)" + (" [Chrom-Corr]" if chromatic_corr else ""),
        "dz_auto": float((z_fl_idx - z_carbon_idx) * z_step_um),
        "dom_ch": dom_ch, "tile": f"tile {tile_tag}",
        "z_carbon_idx": z_carbon_idx, "z_fl_idx": z_fl_idx,
    }


def read_standalone_z_slice_crop(stack_dir, x_mip, y_mip, z_idx, full_shape=(3000, 3000), n_z=81, z_step_um=0.5, px_um=0.49818, chromatic_corr=True):
    """Read a single Z-slice of the 1000x1000 tile containing (x_mip, y_mip), with optional 3D chromatic correction."""
    col_t = int(np.clip(int(x_mip) // 1000, 0, 2))
    row_t = int(np.clip(int(y_mip) // 1000, 0, 2))
    tile_tag = f"{row_t}x{col_t}"
    H, W = full_shape
    out = {k: np.zeros((H, W), dtype=np.float32) for k in ("ch0", "ch1", "refl")}
    y0, x0 = row_t * 1000, col_t * 1000

    # Axial chromatic slice index offset: to align onto L385 z_idx, sample raw fluo at z_idx - shift_z_sl
    z0_idx = int(np.clip(round(z_idx - (IFLM_CHROMATIC_CAL["FL565"]["shift_z_um"] / max(z_step_um, 1e-4) if chromatic_corr else 0.0)), 0, n_z - 1))
    z1_idx = int(np.clip(round(z_idx - (IFLM_CHROMATIC_CAL["FL470"]["shift_z_um"] / max(z_step_um, 1e-4) if chromatic_corr else 0.0)), 0, n_z - 1))

    specs = [
        ("refl", "L385_refl", z_idx, 0.0, 0.0),
        ("ch1", "L470", z1_idx, IFLM_CHROMATIC_CAL["FL470"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL470"]["shift_y_um"]),
        ("ch0", "L565", z0_idx, IFLM_CHROMATIC_CAL["FL565"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL565"]["shift_y_um"]),
    ]
    for key, suf, zi, sx_um, sy_um in specs:
        fp = os.path.join(stack_dir, f"stack_z{zi:03d}_{tile_tag}_{suf}.tif")
        if os.path.exists(fp):
            im = tifffile.imread(fp).astype(np.float32)
            if chromatic_corr and key != "refl":
                im = apply_chromatic_xy_shift(im, sx_um, sy_um, px_um, tiled_3x3=False)
            out[key][y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    return out


# =====================================================================
#  THERMO FISHER MAPS PROJECT PARSER (MapsProject.xml)
# =====================================================================
class MapsProjectData:
    def __init__(self, maps_xml_path):
        self.xml_path = maps_xml_path
        self.maps_dir = os.path.dirname(maps_xml_path)
        self.crosshairs = {}
        self.iflm_groups = {}
        self.refl_tiles = {}
        self.active_group = None
        self._tile_img_cache = {}
        self._parse()

    def _parse(self):
        if not os.path.exists(self.xml_path) or os.path.getsize(self.xml_path) < 8000:
            return
        rt = ET.parse(self.xml_path).getroot()
        id_map = {el.attrib[Z_ID]: el for el in rt.iter() if Z_ID in el.attrib}

        def res(el):
            if el is None: return None
            return id_map.get(el.attrib[Z_REF], el) if Z_REF in el.attrib else el

        def get_sp(el):
            sp = res(el.find("{*}StagePosition"))
            if sp is None: return None
            xe, ye = res(sp.find("{*}x")), res(sp.find("{*}y"))
            if xe is None or ye is None or not xe.text or not ye.text: return None
            return float(xe.text), float(ye.text)

        raw_iflm, raw_refl, raw_annos = [], {}, []
        for el in rt.iter():
            tp = el.attrib.get(XSI_TYPE, "")
            if "ImagePyramidLayer" in tp:
                rdn = (res(el.find("{*}RealDisplayName")).text if el.find("{*}RealDisplayName") is not None else "") or ""
                if not any(k in rdn.lower() for k in ("stack", "iflm", "mip", "fluo", "toxo", "500ms", "pet_", "image_")):
                    continue
                sp = get_sp(el)
                if sp is None: continue
                hfw_el = res(el.find("{*}HorizontalFieldWidth"))
                vfw_el = res(el.find("{*}VerticalFieldWidth"))
                ml_el = res(el.find("{*}metaDataLocation"))
                if hfw_el is None or vfw_el is None or ml_el is None or not ml_el.text: continue
                hfw, vfw = float(hfw_el.attrib["Value"]), float(vfw_el.attrib["Value"])
                ml = ml_el.text.replace("\\", "/")
                p_dir = os.path.join(self.maps_dir, ml, "image_pyramid")
                if not os.path.isdir(p_dir): continue
                mats = [[float(c.text) for c in m] for m in el.iter() if m.tag.endswith("matrixValuesD")]
                mat = mats[-1] if mats else None
                nz = int(el.findtext("{*}NumPlanes") or 1)
                cz = int(el.findtext("{*}currentPlane") or (nz // 2))
                ps_el = res(el.find("{*}planeSpacing"))
                z_step_um = float(ps_el.attrib["Value"]) * 1e6 if (ps_el is not None and "Value" in ps_el.attrib) else 0.5
                w_px, h_px = 1000, 1000
                pxmls = sorted(glob.glob(os.path.join(p_dir, "T000-Z*-CH*", "data", "pyramid.xml")))
                if pxmls:
                    try:
                        ims = ET.parse(pxmls[0]).getroot().find("imageset")
                        if ims is not None:
                            w_px, h_px = int(ims.attrib.get("width", 1000)), int(ims.attrib.get("height", 1000))
                    except Exception:
                        pass
                chs = []
                for cd in el.findall(".//{*}ChannelDefinition"):
                    cname = cd.findtext("{*}displayName") or "Ch"
                    col = cd.find("{*}displayColor")
                    rgb = (int(col.findtext("{*}R") or 255), int(col.findtext("{*}G") or 255), int(col.findtext("{*}B") or 255)) if col is not None else (255,255,255)
                    chs.append((cname, rgb))
                tile = {
                    "name": rdn, "sx": sp[0], "sy": sp[1], "hfw": hfw, "vfw": vfw,
                    "w_px": w_px, "h_px": h_px, "px_um": (hfw * 1e6) / max(w_px, 1),
                    "p_dir": p_dir, "mat": mat, "nz": nz, "cz": cz, "z_step_um": z_step_um, "chs": chs,
                }
                if rdn.endswith("_refl"):
                    raw_refl[rdn[:-5]] = tile
                else:
                    raw_iflm.append(tile)
            elif "AnnotationLayer" in tp:
                dn_el, rdn_el = res(el.find("{*}displayName")), res(el.find("{*}RealDisplayName"))
                dn = (dn_el.text if dn_el is not None else "") or ""
                rdn = (rdn_el.text if rdn_el is not None else os.path.basename(dn.replace("\\", "/"))) or ""
                if "Autofunctions" in dn or "Reduced Area" in dn or not rdn: continue
                sp = get_sp(el)
                if sp is not None:
                    raw_annos.append({"name": rdn, "x_m": sp[0], "y_m": sp[1]})

        self.refl_tiles = raw_refl
        for t in raw_iflm:
            m = re.match(r"^(.+)_(\d+)x(\d+)$", t["name"])
            if m:
                grp, t["row"], t["col"] = m.group(1), int(m.group(2)), int(m.group(3))
            else:
                grp, t["row"], t["col"] = t["name"], 0, 0
            t["group"] = grp
            t["refl_tile"] = raw_refl.get(t["name"])
            self.iflm_groups.setdefault(grp, []).append(t)
        for grp in self.iflm_groups:
            self.iflm_groups[grp].sort(key=lambda x: (x["row"], x["col"]))
        if self.iflm_groups:
            self.active_group = max(self.iflm_groups.keys(), key=lambda g: len(self.iflm_groups[g]))

        for a in sorted(raw_annos, key=lambda x: natkey(x["name"])):
            rec = dict(a, tile=None, tile_name=None, u_px=None, v_px=None, mosaic_xy=None, group=None)
            groups_order = ([self.active_group] if self.active_group else []) + [g for g in self.iflm_groups if g != self.active_group]
            for grp in groups_order:
                hit = self.map_world_to_group(a["x_m"], a["y_m"], grp)
                if hit is not None:
                    t, u, v, mx, my = hit
                    rec.update(tile=t, tile_name=t["name"], u_px=u, v_px=v, mosaic_xy=(mx, my), group=grp)
                    break
            self.crosshairs[a["name"]] = rec

    def map_world_to_tile(self, x_m, y_m, tile):
        m = tile["mat"]
        if m is not None:
            A = np.array([[m[0], m[2]], [m[1], m[3]]], dtype=np.float64)
            b = np.array([m[4], m[5]], dtype=np.float64)
            rx, ry = np.linalg.solve(A, np.array([x_m, y_m], dtype=np.float64) - b)
        else:
            rx, ry = x_m, y_m
        u = ((tile["sx"] - rx) / tile["hfw"] + 0.5) * tile["w_px"]
        v = ((ry - tile["sy"]) / tile["vfw"] + 0.5) * tile["h_px"]
        return float(u), float(v)

    def map_world_to_group(self, x_m, y_m, grp):
        tiles = self.iflm_groups.get(grp, [])
        if not tiles: return None
        xs = sorted({round(t["sx"] * 1e6, 1) for t in tiles}, reverse=True)
        ys = sorted({round(t["sy"] * 1e6, 1) for t in tiles})
        for t in tiles:
            u, v = self.map_world_to_tile(x_m, y_m, t)
            if -2.0 <= u <= t["w_px"] + 2.0 and -2.0 <= v <= t["h_px"] + 2.0:
                ci = xs.index(round(t["sx"] * 1e6, 1))
                ri = ys.index(round(t["sy"] * 1e6, 1))
                return t, float(np.clip(u, 0, t["w_px"] - 1)), float(np.clip(v, 0, t["h_px"] - 1)), float(ci * t["w_px"] + u), float(ri * t["h_px"] + v)
        return None

    def read_tile_plane(self, tile, z_idx=None, mip_stride=None, chromatic_corr=True):
        key = (tile["name"], f"mip{mip_stride}" if mip_stride else f"z{z_idx}", bool(chromatic_corr))
        if key in self._tile_img_cache:
            return self._tile_img_cache[key]
        w, h, nz = tile["w_px"], tile["h_px"], tile["nz"]
        z_list = list(range(0, nz, mip_stride)) if mip_stride is not None else [int(np.clip(tile["cz"] if z_idx is None else z_idx, 0, nz - 1))]

        def _r1(p_dir, zi, ci):
            fp = os.path.join(p_dir, f"T000-Z{zi:03d}-CH{ci}", "data", "l_0", "c_0", "tile_0.tif")
            return tifffile.imread(fp).astype(np.float32)[:h, :w] if os.path.exists(fp) else None

        ch0 = np.zeros((h, w), dtype=np.float32)
        ch1 = np.zeros((h, w), dtype=np.float32)
        refl = np.zeros((h, w), dtype=np.float32)
        for zi in z_list:
            im0 = _r1(tile["p_dir"], zi, 0)
            if im0 is not None: ch0 = np.maximum(ch0, im0)
            im1 = _r1(tile["p_dir"], zi, 1)
            if im1 is not None: ch1 = np.maximum(ch1, im1)
        rt = tile.get("refl_tile")
        if rt is not None:
            r_zlist = z_list if mip_stride is not None else [int(np.clip(rt["cz"] if z_idx is None else z_idx, 0, rt["nz"] - 1))]
            for zi in r_zlist:
                ir = _r1(rt["p_dir"], zi, 0)
                if ir is not None: refl = np.maximum(refl, ir)
        if chromatic_corr:
            px_um = max(tile.get("px_um", 0.49818), 1e-4)
            ch0 = apply_chromatic_xy_shift(ch0, IFLM_CHROMATIC_CAL["FL565"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL565"]["shift_y_um"], px_um, tiled_3x3=False)
            ch1 = apply_chromatic_xy_shift(ch1, IFLM_CHROMATIC_CAL["FL470"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL470"]["shift_y_um"], px_um, tiled_3x3=False)
        out = {"ch0": ch0, "ch1": ch1, "refl": refl}
        self._tile_img_cache[key] = out
        return out

    def measure_tile_l385_plane(self, tile, u0, v0, half_px=70):
        """Measure local 3D carbon-foil plane (pitch, roll, flatness, best_z, hole_bp) from MapsProject L385 reflection pyramid."""
        rt = tile.get("refl_tile")
        if rt is None:
            return None
        nz = rt["nz"]; px_um = rt["px_um"]; z_step = rt["z_step_um"]
        w_t, h_t = rt["w_px"], rt["h_px"]
        lx0, ly0 = int(round(u0)), int(round(v0))
        y0, y1 = max(4, ly0 - half_px), min(h_t - 4, ly0 + half_px)
        x0, x1 = max(4, lx0 - half_px), min(w_t - 4, lx0 + half_px)
        h, w = y1 - y0, x1 - x0
        if h < 24 or w < 24:
            return None
        zs = list(range(0, nz, 2))
        vol = np.zeros((len(zs), h, w), dtype=np.float32)
        valid = 0
        for idx, zi in enumerate(zs):
            fp = os.path.join(rt["p_dir"], f"T000-Z{zi:03d}-CH0", "data", "l_0", "c_0", "tile_0.tif")
            if os.path.exists(fp):
                vol[idx] = tifffile.imread(fp)[y0:y1, x0:x1].astype(np.float32)
                valid += 1
        if valid < 5:
            return None
        z_en = np.array([float(np.std(vol[i] - gaussian_filter(vol[i], 3.0))) for i in range(len(zs))])
        best_ci = int(np.argmax(z_en))
        best_z = int(zs[best_ci])
        z_lo, z_hi = max(0, best_ci - 12), min(len(zs), best_ci + 13)
        xs_u, ys_u, zs_u = [], [], []
        for by in range(6, h - 6, 12):
            for bx in range(6, w - 6, 12):
                sub = vol[z_lo:z_hi, by - 6:by + 6, bx - 6:bx + 6]
                prof = gaussian_filter1d(np.std(sub, axis=(1, 2)) + 0.15 * np.mean(sub, axis=(1, 2)), 1.0)
                pk = int(np.argmax(prof))
                if pk <= 0 or pk >= len(prof) - 1:
                    continue
                ym, y0v, yp = float(prof[pk - 1]), float(prof[pk]), float(prof[pk + 1])
                den = ym - 2.0 * y0v + yp
                delta = float(np.clip(0.5 * (ym - yp) / den if abs(den) > 1e-8 else 0.0, -0.5, 0.5))
                z_sl = zs[z_lo + pk] + 2.0 * delta
                xs_u.append((x0 + bx - lx0) * px_um)
                ys_u.append((y0 + by - ly0) * px_um)
                zs_u.append(z_sl * z_step)
        if len(xs_u) < 10:
            return None
        X = np.column_stack([np.ones(len(xs_u)), xs_u, ys_u])
        Z = np.asarray(zs_u, dtype=np.float64)
        coef, _, _, _ = np.linalg.lstsq(X, Z, rcond=None)
        res = Z - X @ coef
        mad = float(np.median(np.abs(res - np.median(res)))) + 1e-4
        inl = np.abs(res - np.median(res)) < 2.2 * 1.4826 * mad
        if inl.sum() >= 8:
            coef, _, _, _ = np.linalg.lstsq(X[inl], Z[inl], rcond=None)
            res = Z[inl] - X[inl] @ coef
        hole_bp = np.zeros((h_t, w_t), dtype=np.float32)
        fp_best = os.path.join(rt["p_dir"], f"T000-Z{best_z:03d}-CH0", "data", "l_0", "c_0", "tile_0.tif")
        if os.path.exists(fp_best):
            tim = tifffile.imread(fp_best).astype(np.float32)[:h_t, :w_t]
            bp = gaussian_filter(tim, 1.0) - gaussian_filter(tim, 3.8)
            hole_bp = (bp / (np.std(bp) + 1e-6)).astype(np.float32)
        return {
            "pitch_deg": math.degrees(math.atan(float(coef[2]))),
            "roll_deg": math.degrees(math.atan(float(coef[1]))),
            "plane_rms_um": float(np.sqrt(np.mean(res ** 2))),
            "best_z": best_z,
            "hole_bp_full": hole_bp,
        }

    def build_group_mosaic(self, grp, mip_stride=None):
        tiles = self.iflm_groups.get(grp, [])
        if not tiles: return None
        w, h = tiles[0]["w_px"], tiles[0]["h_px"]
        xs = sorted({round(t["sx"] * 1e6, 1) for t in tiles}, reverse=True)
        ys = sorted({round(t["sy"] * 1e6, 1) for t in tiles})
        ch0 = np.zeros((len(ys) * h, len(xs) * w), dtype=np.float32)
        ch1 = np.zeros_like(ch0); refl = np.zeros_like(ch0)
        for t in tiles:
            ci, ri = xs.index(round(t["sx"] * 1e6, 1)), ys.index(round(t["sy"] * 1e6, 1))
            d = self.read_tile_plane(t, z_idx=None, mip_stride=mip_stride)
            ch0[ri * h:(ri + 1) * h, ci * w:(ci + 1) * w] = d["ch0"]
            ch1[ri * h:(ri + 1) * h, ci * w:(ci + 1) * w] = d["ch1"]
            refl[ri * h:(ri + 1) * h, ci * w:(ci + 1) * w] = d["refl"]
        return {"ch0": ch0, "ch1": ch1, "refl": refl, "px_um": tiles[0]["px_um"]}

    def extract_z_profile_at_tile_uv(self, tile, u_px, v_px, half_win=6):
        nz, w, h = tile["nz"], tile["w_px"], tile["h_px"]
        lx = int(np.clip(int(round(u_px)), half_win, w - 1 - half_win))
        ly = int(np.clip(int(round(v_px)), half_win, h - 1 - half_win))
        ys, xs = slice(ly - half_win, ly + half_win + 1), slice(lx - half_win, lx + half_win + 1)
        prof_re, prof_c0, prof_c1 = np.zeros(nz, np.float32), np.zeros(nz, np.float32), np.zeros(nz, np.float32)
        rt = tile.get("refl_tile")
        for zi in range(nz):
            f0 = os.path.join(tile["p_dir"], f"T000-Z{zi:03d}-CH0", "data", "l_0", "c_0", "tile_0.tif")
            f1 = os.path.join(tile["p_dir"], f"T000-Z{zi:03d}-CH1", "data", "l_0", "c_0", "tile_0.tif")
            if os.path.exists(f0): prof_c0[zi] = float(np.percentile(tifffile.imread(f0)[ys, xs].astype(np.float32), 92))
            if os.path.exists(f1): prof_c1[zi] = float(np.percentile(tifffile.imread(f1)[ys, xs].astype(np.float32), 92))
            if rt is not None:
                fr = os.path.join(rt["p_dir"], f"T000-Z{zi:03d}-CH0", "data", "l_0", "c_0", "tile_0.tif")
                if os.path.exists(fr):
                    p = tifffile.imread(fr)[ys, xs].astype(np.float32)
                    prof_re[zi] = float(p.std() + 0.25 * p.mean())
        s_re = gaussian_filter1d(prof_re, sigma=1.2)
        s_c0 = gaussian_filter1d(prof_c0, sigma=1.2)
        s_c1 = gaussian_filter1d(prof_c1, sigma=1.2)
        z_carbon_idx = int(np.argmax(s_re)) if s_re.max() > 0 else nz // 2
        snr0 = (s_c0.max() - np.median(s_c0)) / (np.std(s_c0) + 1e-6)
        snr1 = (s_c1.max() - np.median(s_c1)) / (np.std(s_c1) + 1e-6)
        c0_l = tile["chs"][0][0] if len(tile["chs"]) > 0 else "CH0"
        c1_l = tile["chs"][1][0] if len(tile["chs"]) > 1 else "CH1"
        z_fl_idx, dom_ch = (int(np.argmax(s_c0)), c0_l) if snr0 >= snr1 else (int(np.argmax(s_c1)), c1_l)
        z_um = (np.arange(nz) - z_carbon_idx) * tile["z_step_um"]
        return {
            "z_um": z_um, "refl": norm_img(s_re, 0, 100), "ch0": norm_img(s_c0, 0, 100), "ch1": norm_img(s_c1, 0, 100),
            "ch0_lbl": c0_l, "ch1_lbl": c1_l, "dz_auto": float((z_fl_idx - z_carbon_idx) * tile["z_step_um"]),
            "dom_ch": dom_ch, "tile": tile["name"], "z_carbon_idx": z_carbon_idx, "z_fl_idx": z_fl_idx,
        }


def fit_transform(src_pts, dst_pts):
    src, dst = np.asarray(src_pts, dtype=np.float64), np.asarray(dst_pts, dtype=np.float64)
    if len(src) < 3 or len(src) != len(dst): return None, None
    tform = AffineTransform() if len(src) == 3 else ProjectiveTransform()
    if not tform.estimate(src, dst): return None, None
    rms = float(np.sqrt(np.mean(np.sum((tform(src) - dst) ** 2, axis=1))))
    return tform, rms


# =====================================================================
#  MAIN PYQT5 GUI
# =====================================================================
class AquilosCorrelatorGUI(QtWidgets.QMainWindow):
    def __init__(self, initial_project=None):
        super().__init__()
        self.setWindowTitle("Aquilos 2 Maps-Crosshair iFLM → Pre-Milling FIB 3D Targeting GUI")
        self.resize(1600, 960)

        self.project_dir = None
        self.maps_data = None
        self.maps_mosaic = None
        self.standalone_iflm = None
        self.standalone_z_imgs = None
        self.sites = {}             # site_name -> site dir
        self.site_stage_coords = {} # site_name -> (sx35_um, sy35_um) extracted at 35° tilt (no 35->7° tilt-Y shift!)
        self.stage35_to_mip_mat = None  # 3x3 affine matrix registering 35° SEM stage -> iFLM MIP pixel coords
        self.aquilos_cal = {"scale": 0.9545, "dpitch_sys": -0.19, "roll_sys": 3.75, "rz_sys": -0.68}

        self.active_site_name = None
        self.active_crosshair = None
        self.active_tile_imgs = None
        self.fib_img = None
        self.fib_meta = None
        self.fib_path = None
        self.fib_drift_um = (0.0, 0.0)
        self._fib_drift_cache = {}

        self.pts_left = []
        self.pts_fib = []
        self.tform_lm_to_fib = None
        self.targets = []
        self.last_zprof = None
        self.site_nudges = {}        # per-site saved nudges/orientations/landmarks (for local grid warps)
        self._restoring_site = False
        self._carbon_hole_cache = {} # site_name -> (best_z, hole_bp_full, refl_peaks)
        self._prev_lock_params = None

        self._build_ui()
        if initial_project and os.path.isdir(initial_project):
            self.load_project(initial_project)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_lay = QtWidgets.QVBoxLayout(central)

        # Top toolbar
        top = QtWidgets.QHBoxLayout()
        btn_proj = QtWidgets.QPushButton("Open Aquilos/Maps Project...")
        btn_proj.clicked.connect(self.on_browse_project)
        top.addWidget(btn_proj)

        top.addWidget(QtWidgets.QLabel("iFLM Mosaic:"))
        self.cmb_group = QtWidgets.QComboBox()
        self.cmb_group.currentIndexChanged.connect(self.on_select_group)
        top.addWidget(self.cmb_group)

        top.addWidget(QtWidgets.QLabel("Lamella Site:"))
        self.cmb_site = QtWidgets.QComboBox()
        self.cmb_site.setMinimumWidth(155)
        self.cmb_site.currentIndexChanged.connect(self.on_select_site)
        top.addWidget(self.cmb_site)

        top.addWidget(QtWidgets.QLabel("FIB View:"))
        self.cmb_fib_type = QtWidgets.QComboBox()
        self.cmb_fib_type.addItems(FIB_VIEW_MODES)
        self.cmb_fib_type.currentIndexChanged.connect(self.on_select_site)
        top.addWidget(self.cmb_fib_type)

        top.addSpacing(8)
        self.chk_ch0 = QtWidgets.QCheckBox("Ch0 (Red/Mag)"); self.chk_ch0.setChecked(True)
        self.chk_ch1 = QtWidgets.QCheckBox("Ch1 (Green)"); self.chk_ch1.setChecked(True)
        self.chk_refl = QtWidgets.QCheckBox("Refl"); self.chk_refl.setChecked(False)
        for cb in (self.chk_ch0, self.chk_ch1, self.chk_refl):
            cb.stateChanged.connect(self.refresh_all_views)
            top.addWidget(cb)

        self.chk_chrom = QtWidgets.QCheckBox("Chromatic Corr (3D PSF)")
        self.chk_chrom.setChecked(True)
        self.chk_chrom.setToolTip(
            f"3D PSF chromatic aberration correction from {IFLM_CHROMATIC_CAL['source']}:\n"
            f"  L470: Δx={IFLM_CHROMATIC_CAL['FL470']['shift_x_um']:+.2f} µm, Δy={IFLM_CHROMATIC_CAL['FL470']['shift_y_um']:+.2f} µm, Δz={IFLM_CHROMATIC_CAL['FL470']['shift_z_um']:+.2f} µm\n"
            f"  L565: Δx={IFLM_CHROMATIC_CAL['FL565']['shift_x_um']:+.2f} µm, Δy={IFLM_CHROMATIC_CAL['FL565']['shift_y_um']:+.2f} µm, Δz={IFLM_CHROMATIC_CAL['FL565']['shift_z_um']:+.2f} µm"
        )
        self.chk_chrom.stateChanged.connect(self.on_chromatic_toggled)
        top.addWidget(self.chk_chrom)

        top.addWidget(QtWidgets.QLabel("Opacity:"))
        self.sld_alpha = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_alpha.setRange(0, 100); self.sld_alpha.setValue(70); self.sld_alpha.setFixedWidth(85)
        self.sld_alpha.valueChanged.connect(self.refresh_all_views)
        top.addWidget(self.sld_alpha)

        btn_export = QtWidgets.QPushButton("Export FIB PNG")
        btn_export.clicked.connect(self.export_fib_png)
        top.addWidget(btn_export)
        main_lay.addLayout(top)

        self.tabs = QtWidgets.QTabWidget()
        main_lay.addWidget(self.tabs, stretch=1)

        # ---- TAB 1: Stitched 3x3 iFLM Mosaic + ALL Lamella Crosshairs ----
        t1 = QtWidgets.QWidget()
        t1_lay = QtWidgets.QVBoxLayout(t1)
        t1_bar = QtWidgets.QHBoxLayout()
        self.lbl_t1 = QtWidgets.QLabel("Open an Aquilos 2 project folder to view lamella sites mapped onto the 3×3 iFLM mosaic.")
        t1_bar.addWidget(self.lbl_t1, stretch=1)

        # Global stage-to-iFLM offset controls (used when MapsProject.xml isn't present, e.g. 20261211-KMR)
        self.lbl_goff = QtWidgets.QLabel("Global Stage→iFLM Shift (µm) X:")
        t1_bar.addWidget(self.lbl_goff)
        self.spn_gx = QtWidgets.QDoubleSpinBox()
        self.spn_gx.setRange(-500.0, 500.0); self.spn_gx.setSingleStep(10.0); self.spn_gx.setValue(0.0)
        self.spn_gx.valueChanged.connect(self.on_global_shift_changed)
        t1_bar.addWidget(self.spn_gx)

        t1_bar.addWidget(QtWidgets.QLabel("Y:"))
        self.spn_gy = QtWidgets.QDoubleSpinBox()
        self.spn_gy.setRange(-500.0, 500.0); self.spn_gy.setSingleStep(10.0); self.spn_gy.setValue(0.0)
        self.spn_gy.valueChanged.connect(self.on_global_shift_changed)
        t1_bar.addWidget(self.spn_gy)

        self.btn_snap_site = QtWidgets.QPushButton("Shift-Click = Snap Active Site Here")
        self.btn_snap_site.setCheckable(True)
        t1_bar.addWidget(self.btn_snap_site)

        self.btn_build_mip = QtWidgets.QPushButton("Build Full-Z MIP")
        self.btn_build_mip.clicked.connect(self.on_build_full_mip)
        t1_bar.addWidget(self.btn_build_mip)
        t1_lay.addLayout(t1_bar)

        self.fig1 = Figure(facecolor="#111111")
        self.can1 = FigureCanvas(self.fig1)
        self.ax1 = self.fig1.add_subplot(111)
        self.can1.mpl_connect("button_press_event", self.on_click_tab1)
        t1_lay.addWidget(NavToolbar(self.can1, self))
        t1_lay.addWidget(self.can1, stretch=1)
        self.tabs.addTab(t1, "1. Lamella Crosshairs on Stitched 3×3 iFLM (Click Any Crosshair)")

        # ---- TAB 2: Crosshair iFLM -> Pre-Milling FIB + 3D Parallax ----
        t2 = QtWidgets.QWidget()
        t2_lay = QtWidgets.QVBoxLayout(t2)

        r1 = QtWidgets.QHBoxLayout()
        self.chk_use_mip = QtWidgets.QCheckBox("Use MIP")
        self.chk_use_mip.setChecked(True)
        self.chk_use_mip.stateChanged.connect(self.on_z_source_changed)
        r1.addWidget(self.chk_use_mip)

        r1.addWidget(QtWidgets.QLabel("Z-Slice:"))
        self.spn_zslice = QtWidgets.QSpinBox()
        self.spn_zslice.setRange(0, 80); self.spn_zslice.setValue(40); self.spn_zslice.setSingleStep(1)
        self.spn_zslice.setFixedWidth(68)
        self.spn_zslice.valueChanged.connect(self.on_z_slider_changed)
        r1.addWidget(self.spn_zslice)

        btn_autoz = QtWidgets.QPushButton("Extract 81-Slice Auto-3D Z-Height")
        btn_autoz.setStyleSheet("font-weight: bold;")
        btn_autoz.clicked.connect(self.on_extract_crosshair_zprof)
        r1.addWidget(btn_autoz)

        self.chk_holes = QtWidgets.QCheckBox("Show Carbon Holes (L385)")
        self.chk_holes.setChecked(False)
        self.chk_holes.stateChanged.connect(self.on_toggle_carbon_holes)
        r1.addWidget(self.chk_holes)

        btn_lock_holes = QtWidgets.QPushButton("Lock Carbon Holes (z=0)")
        btn_lock_holes.setToolTip(
            "Jointly locks onto Quantifoil carbon holes + your clicked pairs (Rot, α, X, Y)."
        )
        btn_lock_holes.clicked.connect(self.on_lock_carbon_holes)
        r1.addWidget(btn_lock_holes)

        btn_opt_bumps = QtWidgets.QPushButton("Optimize Parasite-Bump CC (+Roll)")
        btn_opt_bumps.setStyleSheet("font-weight: bold;")
        btn_opt_bumps.setToolTip(
            "Optimizes 5-parameter 3D Tilted-Plane (X, Y, Rot, α, Roll) by maximizing:\n"
            "  • Ice-masked FIB Parasite Bump-Energy CC\n"
            "  • Synthetic Top-Lit FIB Shading CC (-∂Fluo/∂y vs FIB high-pass)\n"
            "  • Anchored gently to your clicked pairs (if any)"
        )
        btn_opt_bumps.clicked.connect(self.on_optimize_parasite_bump_cc)
        r1.addWidget(btn_opt_bumps)

        btn_undo_lock = QtWidgets.QPushButton("Undo Lock")
        btn_undo_lock.clicked.connect(self.on_undo_hole_lock)
        r1.addWidget(btn_undo_lock)

        r1.addSpacing(8)
        self.rb_mode_tgt = QtWidgets.QRadioButton("Click Target (3D Z-Ruler)")
        self.rb_mode_tgt.setChecked(True)
        self.rb_mode_lm = QtWidgets.QRadioButton("Click Pairs (2–4 pts)")
        r1.addWidget(self.rb_mode_tgt)
        r1.addWidget(self.rb_mode_lm)

        btn_fit_phys = QtWidgets.QPushButton("Fit α/X/Y/Rot (≥2 pts)")
        btn_fit_phys.clicked.connect(self.on_fit_physics_from_pairs)
        r1.addWidget(btn_fit_phys)

        btn_clr_lm = QtWidgets.QPushButton("Clear Pairs")
        btn_clr_lm.clicked.connect(self.clear_landmarks)
        r1.addWidget(btn_clr_lm)
        r1.addStretch(1)
        t2_lay.addLayout(r1)

        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(QtWidgets.QLabel("α (°):"))
        self.spn_alpha = QtWidgets.QDoubleSpinBox()
        self.spn_alpha.setRange(3.0, 45.0); self.spn_alpha.setSingleStep(0.5); self.spn_alpha.setValue(10.0)
        self.spn_alpha.valueChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.spn_alpha)

        r2.addWidget(QtWidgets.QLabel("Nudge X (µm):"))
        self.spn_nx = QtWidgets.QDoubleSpinBox()
        self.spn_nx.setRange(-80.0, 80.0); self.spn_nx.setSingleStep(0.5); self.spn_nx.setValue(0.0)
        self.spn_nx.valueChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.spn_nx)

        r2.addWidget(QtWidgets.QLabel("Nudge Y (µm):"))
        self.spn_ny = QtWidgets.QDoubleSpinBox()
        self.spn_ny.setRange(-80.0, 80.0); self.spn_ny.setSingleStep(0.5); self.spn_ny.setValue(0.0)
        self.spn_ny.valueChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.spn_ny)

        r2.addWidget(QtWidgets.QLabel("Nudge Δz (µm):"))
        self.spn_dz = QtWidgets.QDoubleSpinBox()
        self.spn_dz.setRange(-25.0, 25.0); self.spn_dz.setSingleStep(0.5); self.spn_dz.setDecimals(1); self.spn_dz.setValue(0.0)
        self.spn_dz.valueChanged.connect(self.on_dz_changed)
        r2.addWidget(self.spn_dz)

        self.lbl_dz = QtWidgets.QLabel("(+0 px)")
        self.lbl_dz.setFixedWidth(65)
        r2.addWidget(self.lbl_dz)

        r2.addWidget(QtWidgets.QLabel("Rot (°):"))
        self.spn_rot = QtWidgets.QDoubleSpinBox()
        self.spn_rot.setRange(-180.0, 180.0); self.spn_rot.setSingleStep(0.5); self.spn_rot.setValue(0.0)
        self.spn_rot.valueChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.spn_rot)

        r2.addWidget(QtWidgets.QLabel("Roll (°):"))
        self.spn_roll = QtWidgets.QDoubleSpinBox()
        self.spn_roll.setRange(-15.0, 15.0); self.spn_roll.setSingleStep(0.2); self.spn_roll.setDecimals(2); self.spn_roll.setValue(0.0)
        self.spn_roll.setToolTip("3D local grid roll tilt (dz/dx) + station roll offset")
        self.spn_roll.valueChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.spn_roll)

        r2.addWidget(QtWidgets.QLabel("Scale:"))
        self.spn_scale = QtWidgets.QDoubleSpinBox()
        self.spn_scale.setRange(0.85, 1.15); self.spn_scale.setSingleStep(0.005); self.spn_scale.setDecimals(4); self.spn_scale.setValue(0.9545)
        self.spn_scale.setToolTip("Calibrated iFLM-vs-FIB magnification scale factor (0.9545 calibrated on Aquilos 2)")
        self.spn_scale.valueChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.spn_scale)

        self.chk_flip_y = QtWidgets.QCheckBox("Flip Y")
        self.chk_flip_y.stateChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.chk_flip_y)

        self.chk_flip_z = QtWidgets.QCheckBox("Flip Δz")
        self.chk_flip_z.stateChanged.connect(self.on_site_param_changed)
        r2.addWidget(self.chk_flip_z)

        r2.addSpacing(8)
        btn_save_site = QtWidgets.QPushButton("Save Site Nudges")
        btn_save_site.clicked.connect(self.save_site_nudges_explicit)
        r2.addWidget(btn_save_site)

        btn_dz0 = QtWidgets.QPushButton("Reset Site")
        btn_dz0.clicked.connect(self.reset_nudges)
        r2.addWidget(btn_dz0)
        r2.addStretch(1)
        t2_lay.addLayout(r2)

        self.fig2 = Figure(facecolor="#111111")
        self.can2 = FigureCanvas(self.fig2)
        gs = self.fig2.add_gridspec(3, 2, height_ratios=[3.8, 3.8, 1.45], hspace=0.18, wspace=0.06)
        self.ax2_iflm = self.fig2.add_subplot(gs[:2, 0])
        self.ax2_fib = self.fig2.add_subplot(gs[:2, 1])
        self.ax2_zprof = self.fig2.add_subplot(gs[2, :])
        self.can2.mpl_connect("button_press_event", self.on_click_tab2)
        t2_lay.addWidget(NavToolbar(self.can2, self))
        t2_lay.addWidget(self.can2, stretch=1)

        self.tabs.addTab(t2, "2. Crosshair iFLM → Pre-Milling FIB Targeting & 3D Parallax")
        self.status = self.statusBar()
        self.status.showMessage("Ready.")

    # ---------------- PROJECT DISCOVERY ----------------
    def on_browse_project(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Aquilos 2 / Maps Project Folder")
        if d:
            self.load_project(d)

    def _find_maps_xml(self, proj_dir):
        cands = [os.path.join(proj_dir, "MapsProject.xml")] + sorted(glob.glob(os.path.join(proj_dir, "*", "MapsProject.xml")))
        best, best_sz = None, 0
        for p in cands:
            if os.path.isfile(p) and os.path.getsize(p) > best_sz:
                best, best_sz = p, os.path.getsize(p)
        return best if best_sz >= 8000 else None

    def load_project(self, proj_dir):
        self.project_dir = proj_dir
        self.maps_data = None
        self.maps_mosaic = None
        self.standalone_iflm = None
        self.standalone_z_imgs = None
        self.sites.clear()
        self.site_stage_coords.clear()

        # 1. Discover AutoTEM Sites & extract exact 35°-tilt green crosshair coordinates from EucentricTiltImages + PreparationElectron.tif
        self.stage35_to_mip_mat = None
        reg_json = os.path.join(
            os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), "registrations"),
            f"{os.path.basename(proj_dir.rstrip('/'))}_sem35_to_iflm.json",
        )
        if os.path.exists(reg_json):
            try:
                rj = json.load(open(reg_json))
                if "stage35_to_mip_matrix" in rj:
                    self.stage35_to_mip_mat = np.asarray(rj["stage35_to_mip_matrix"], dtype=np.float64)
                if "aquilos_3d_cal" in rj:
                    self.aquilos_cal.update(rj["aquilos_3d_cal"])
            except Exception:
                pass

        site_dirs = (
            glob.glob(os.path.join(proj_dir, "Sites", "*"))
            + glob.glob(os.path.join(proj_dir, "*", "Sites", "*"))
        )
        if not site_dirs:
            parent = os.path.dirname(proj_dir.rstrip("/"))
            site_dirs = glob.glob(os.path.join(parent, "*", "Sites", "*"))
        for sd in sorted(site_dirs, key=lambda p: natkey(os.path.basename(p))):
            if os.path.isdir(os.path.join(sd, "SetupImages")):
                nm = os.path.basename(sd)
                self.sites[nm] = sd
                # Prefer exact 35°-tilt green crosshair on EucentricTiltImages[0] + PreparationElectron.tif!
                sx35, sy35 = self._extract_site_35deg_crosshair(sd)
                if sx35 is not None:
                    self.site_stage_coords[nm] = (sx35, sy35)
                else:
                    fp = resolve_site_fib_path(sd, FIB_VIEW_MODES[0])
                    if fp:
                        _, m = read_fei_image(fp)
                        if abs(m["stage_x"]) > 1.0 or abs(m["stage_y"]) > 1.0:
                            self.site_stage_coords[nm] = (m["stage_x"], m["stage_y"])

        maps_xml = self._find_maps_xml(proj_dir)
        self.cmb_group.blockSignals(True)
        self.cmb_site.blockSignals(True)
        self.cmb_group.clear()
        self.cmb_site.clear()

        if maps_xml is not None:
            self.status.showMessage("Parsing MapsProject.xml...")
            QtWidgets.QApplication.processEvents()
            md = MapsProjectData(maps_xml)
            if md.iflm_groups:
                self.maps_data = md
                for grp in sorted(md.iflm_groups.keys()):
                    self.cmb_group.addItem(f"{grp} ({len(md.iflm_groups[grp])} tiles)", grp)
                if md.active_group:
                    idx = self.cmb_group.findData(md.active_group)
                    if idx >= 0: self.cmb_group.setCurrentIndex(idx)
                all_names = sorted(set(md.crosshairs.keys()) | set(self.sites.keys()), key=natkey)
                for nm in all_names:
                    ch = md.crosshairs.get(nm)
                    has_fib = nm in self.sites
                    has_iflm = ch is not None and ch["tile"] is not None
                    if has_iflm or has_fib:
                        tag = " [iFLM+FIB]" if (has_iflm and has_fib) else (" [iFLM]" if has_iflm else " [FIB]")
                        self.cmb_site.addItem(nm + tag, nm)
                for i in range(self.cmb_site.count()):
                    nm = self.cmb_site.itemData(i)
                    if nm in self.sites and nm in md.crosshairs and md.crosshairs[nm]["tile"] is not None:
                        self.cmb_site.setCurrentIndex(i); break
                self.chk_use_mip.setChecked(False)

        if self.maps_data is None:
            mip_dirs = sorted(glob.glob(os.path.join(proj_dir, "iflm", "*_MIP")))
            for md_p in mip_dirs:
                self.cmb_group.addItem(os.path.basename(md_p), md_p)
            # Prefer toxoplasma_2_stack_81_MIP
            for i in range(self.cmb_group.count()):
                if "toxoplasma" in self.cmb_group.itemText(i).lower():
                    self.cmb_group.setCurrentIndex(i); break
            for nm in sorted(self.sites.keys(), key=natkey):
                has_pre = bool(glob.glob(os.path.join(self.sites[nm], "LoggedReferences", "*chunk-mill-pattern-reference-001.png")))
                tag = " [Pre-Mill FIB]" if has_pre else " [Setup only]"
                self.cmb_site.addItem(nm + tag, nm)
            for i in range(self.cmb_site.count()):
                if self.cmb_site.itemData(i) == "Lamella (2)":
                    self.cmb_site.setCurrentIndex(i); break
            self.chk_use_mip.setChecked(True)

        # Show global shift controls only in standalone mode (MapsProject.xml already has exact 0.00 px matrix)
        standalone_mode = (self.maps_data is None)
        for w in (self.lbl_goff, self.spn_gx, self.spn_gy, self.btn_snap_site):
            w.setVisible(standalone_mode)
        self.btn_build_mip.setVisible(not standalone_mode)

        self.cmb_group.blockSignals(False)
        self.cmb_site.blockSignals(False)

        self._load_project_nudges()
        self.on_select_group()
        self.on_select_site()
        self.tabs.setCurrentIndex(0)

    # ---------------- PER-SITE NUDGE PERSISTENCE ----------------
    def _nudges_json_path(self):
        if not self.project_dir:
            return None
        d = os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), "sessions")
        os.makedirs(d, exist_ok=True)
        proj_tag = os.path.basename(self.project_dir.rstrip("/"))
        return os.path.join(d, f"{proj_tag}_site_nudges.json")

    def _load_project_nudges(self):
        self.site_nudges = {}
        p = self._nudges_json_path()
        if p and os.path.exists(p):
            try:
                obj = json.load(open(p))
                self.site_nudges = obj.get("sites", {})
                gs = obj.get("global_shift_um")
                if gs and len(gs) == 2:
                    self.spn_gx.blockSignals(True); self.spn_gy.blockSignals(True)
                    self.spn_gx.setValue(float(gs[0])); self.spn_gy.setValue(float(gs[1]))
                    self.spn_gx.blockSignals(False); self.spn_gy.blockSignals(False)
                self._refresh_site_dropdown_badges()
            except Exception:
                pass

    def _write_project_nudges(self):
        p = self._nudges_json_path()
        if not p:
            return
        obj = {
            "project_dir": self.project_dir,
            "global_shift_um": [round(self.spn_gx.value(), 2), round(self.spn_gy.value(), 2)],
            "sites": self.site_nudges,
        }
        try:
            with open(p, "w") as f:
                json.dump(obj, f, indent=2)
        except Exception:
            pass

    def _capture_active_site_nudges(self):
        if self._restoring_site or not self.active_site_name:
            return
        self.site_nudges[self.active_site_name] = {
            "nx": round(self.spn_nx.value(), 2),
            "ny": round(self.spn_ny.value(), 2),
            "dz": round(self.spn_dz.value(), 2),
            "rot": round(self.spn_rot.value(), 2),
            "roll": round(self.spn_roll.value(), 2),
            "alpha": round(self.spn_alpha.value(), 2),
            "scale": round(self.spn_scale.value(), 4),
            "flip_y": bool(self.chk_flip_y.isChecked()),
            "flip_z": bool(self.chk_flip_z.isChecked()),
            "use_mip": bool(self.chk_use_mip.isChecked()),
            "z_slice": int(self.spn_zslice.value()),
            "pts_left": [list(pt) for pt in self.pts_left],
            "pts_fib": [list(pt) for pt in self.pts_fib],
        }
        self._write_project_nudges()
        self._refresh_site_dropdown_badges()

    def _refresh_site_dropdown_badges(self):
        for i in range(self.cmb_site.count()):
            nm = self.cmb_site.itemData(i)
            txt = self.cmb_site.itemText(i)
            base = txt.replace(" ✓", "")
            if nm in self.site_nudges:
                self.cmb_site.setItemText(i, base + " ✓")
            else:
                self.cmb_site.setItemText(i, base)

    def save_site_nudges_explicit(self):
        self._capture_active_site_nudges()
        p = self._nudges_json_path()
        self.status.showMessage(
            f"Saved per-site nudges for '{self.active_site_name}' "
            f"(X={self.spn_nx.value():+.1f}, Y={self.spn_ny.value():+.1f}, Δz={self.spn_dz.value():+.1f} µm, Rot={self.spn_rot.value():+.1f}°) -> {p}"
        )

    def on_site_param_changed(self):
        dz_um = self.spn_dz.value()
        self.lbl_dz.setText(f"({self.dz_to_fib_dy_px(dz_um):+.0f} px)")
        self._capture_active_site_nudges()
        self.refresh_tab2()

    def _extract_site_35deg_crosshair(self, site_dir):
        """
        Extract the exact 35°-tilt stage coordinate (sx35, sy35) of AutoTEM's placed site crosshair
        from EucentricTiltImages[0] (lime-green crosshair drawn on PreparationElectron.tif at T=35°).
        Eliminates the ~130 µm 35°->7° stage-tilt Y-shift completely!
        """
        eucs = sorted(glob.glob(os.path.join(site_dir, "EucentricTiltImages", "*.png")))
        sem_p = os.path.join(site_dir, "SetupImages", "PreparationElectron.tif")
        if not eucs or not os.path.exists(sem_p):
            return None, None
        try:
            im = np.asarray(Image.open(eucs[0]))
            if im.ndim != 3 or im.shape[0] < 512:
                return None, None
            green = (im[:, :, 1].astype(int) - im[:, :, 2].astype(int) > 150) & (im[:, :, 1] > 200)
            if green.sum() < 200:
                return None, None
            gx = float(np.argmax(green.sum(axis=0)))
            gy = float(np.argmax(green.sum(axis=1)))
            _, ms = read_fei_image(sem_p)
            H, W = im.shape[:2]
            px = ms["px_um"]
            cos_t = math.cos(math.radians(ms["stage_t_deg"]))
            sx35 = ms["stage_x"] - (gx - W * 0.5) * px
            sy35 = ms["stage_y"] + (gy - H * 0.5) * px * cos_t
            return float(sx35), float(sy35)
        except Exception:
            return None, None

    def _standalone_site_uv(self, site_name):
        """Map an AutoTEM site's 35° stage (X, Y) onto the standalone 3x3 iFLM MIP pixel (u, v)."""
        if self.standalone_iflm is None or site_name not in self.site_stage_coords:
            return None
        meta = self.standalone_iflm["meta"]
        sx, sy = self.site_stage_coords[site_name]
        px = max(meta["px_um"], 1e-4)
        if self.stage35_to_mip_mat is not None:
            u, v, _ = self.stage35_to_mip_mat @ np.array([sx, sy, 1.0], dtype=np.float64)
            u += self.spn_gx.value() / px
            v += self.spn_gy.value() / px
            return float(u), float(v)
        if not meta["has_stage"]:
            return None
        cos35 = math.cos(math.radians(35.0))
        u = ((meta["stage_x_um"] - sx) / meta["fov_w_um"] + 0.5) * meta["w_px"] + self.spn_gx.value() / px
        v = (((sy - meta["stage_y_um"]) / cos35) / meta["fov_h_um"] + 0.5) * meta["h_px"] + self.spn_gy.value() / px
        return float(u), float(v)

    def on_global_shift_changed(self):
        self._write_project_nudges()
        self.refresh_all_views()

    def on_select_group(self):
        data = self.cmb_group.currentData()
        if not data:
            return
        if self.maps_data is not None:
            self.status.showMessage(f"Stitching Maps iFLM mosaic '{data}'...")
            QtWidgets.QApplication.processEvents()
            self.maps_mosaic = self.maps_data.build_group_mosaic(data, mip_stride=None)
            n_m = sum(1 for c in self.maps_data.crosshairs.values() if c["group"] == data)
            self.lbl_t1.setText(
                f"MapsProject.xml: {n_m} Maps Lamella crosshairs mapped directly onto '{data}' (0.00 px Maps alignment). Click any crosshair!"
            )
        else:
            self.standalone_iflm = read_iflm_mip_dir(data)
            self.standalone_z_imgs = None
            n_s = len(self.site_stage_coords)
            if self.stage35_to_mip_mat is not None:
                self.lbl_t1.setText(
                    f"Toxo 3×3 MIP '{os.path.basename(data)}' + ALL {n_s} 35° AutoTEM crosshairs REGISTERED to fluorescence "
                    f"(stitched SEM↔iFLM affine, ~5 µm RMS; cyan = milled, yellow = setup only). Click any crosshair!"
                )
            else:
                self.lbl_t1.setText(
                    f"Toxo 3×3 MIP '{os.path.basename(data)}' + {n_s} AutoTEM sites via .tfs.xml stage coords "
                    f"(use Shift-Click or Global X/Y to snap all {n_s} crosshairs once)."
                )
        self.refresh_all_views()

    def on_build_full_mip(self):
        if self.maps_data is None: return
        grp = self.cmb_group.currentData()
        if not grp: return
        self.status.showMessage(f"Computing stride-4 full-Z MIP across all tiles in '{grp}' (~3–8s)...")
        QtWidgets.QApplication.processEvents()
        self.maps_mosaic = self.maps_data.build_group_mosaic(grp, mip_stride=4)
        self.status.showMessage(f"Full-Z MIP ready for '{grp}'.")
        self.refresh_tab1()

    def on_select_site(self):
        nm = self.cmb_site.currentData()
        if not nm: return
        self._restoring_site = True
        self.active_site_name = nm
        self.pts_left.clear(); self.pts_fib.clear()
        self.tform_lm_to_fib = None
        self.targets.clear()
        self.last_zprof = None
        self.fib_img = None; self.fib_meta = None; self.fib_path = None
        self.standalone_z_imgs = None
        self.active_crosshair = self.maps_data.crosshairs.get(nm) if self.maps_data else None
        self.active_tile_imgs = None

        alpha_default = 10.0
        self.fib_drift_um = (0.0, 0.0)
        sd = self.sites.get(nm)
        if sd:
            fib_mode = self.cmb_fib_type.currentText()
            fp = resolve_site_fib_path(sd, fib_mode)
            if fp:
                self.fib_path = fp
                self.fib_img, self.fib_meta = read_fei_image(fp)
                t_deg = self.fib_meta["stage_t_deg"]
                alpha_default = round(float(np.clip(t_deg + 3.0 if t_deg < 22.0 else max(8.0, 52.0 - t_deg), 5.0, 35.0)), 1)
                if fib_mode.startswith("Final:") or fib_mode.startswith("Post-Mill:"):
                    ck = (nm, fp)
                    if ck not in self._fib_drift_cache:
                        pre_p = resolve_site_fib_path(sd, FIB_VIEW_MODES[0])
                        if pre_p and pre_p != fp:
                            self.status.showMessage(f"Drift-locking final lamella FIB to pre-milling reference for '{nm}'...")
                            QtWidgets.QApplication.processEvents()
                            pre_im, pre_m = read_fei_image(pre_p)
                            self._fib_drift_cache[ck] = align_final_to_premill_fib(pre_im, pre_m, self.fib_img, self.fib_meta)
                        else:
                            self._fib_drift_cache[ck] = (0.0, 0.0, 0.0)
                    dx_d, dy_d, ncc_d = self._fib_drift_cache[ck]
                    self.fib_drift_um = (dx_d, dy_d)

        z_default = 40
        z_max = 80
        if self.active_crosshair and self.active_crosshair["tile"] is not None:
            t = self.active_crosshair["tile"]
            z_max, z_default = max(0, t["nz"] - 1), t["cz"]
        elif self.standalone_iflm is not None:
            nz = self.standalone_iflm["meta"]["n_z"]
            z_max, z_default = max(0, nz - 1), nz // 2

        # Restore saved per-site nudges if present (or auto-import pairs from aberration_studies!)
        saved = self.site_nudges.get(nm)
        ab_pairs = None
        if self.project_dir:
            tag = nm.replace(" ", "_").replace("(", "").replace(")", "")
            ab_p = os.path.join(os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), "aberration_studies"), f"{os.path.basename(self.project_dir.rstrip('/'))}_{tag}_pairs.json")
            if os.path.exists(ab_p):
                try:
                    ab_pairs = json.load(open(ab_p))
                except Exception:
                    pass
        for w in (self.spn_alpha, self.spn_nx, self.spn_ny, self.spn_dz, self.spn_rot, self.spn_roll, self.spn_scale,
                  self.chk_flip_y, self.chk_flip_z, self.chk_use_mip, self.spn_zslice):
            w.blockSignals(True)
        self.spn_zslice.setRange(0, z_max)
        sc_def = float(self.aquilos_cal.get("scale", 0.9545))
        if saved is not None:
            self.spn_alpha.setValue(float(saved.get("alpha", alpha_default)))
            self.spn_nx.setValue(float(saved.get("nx", 0.0)))
            self.spn_ny.setValue(float(saved.get("ny", 0.0)))
            self.spn_dz.setValue(float(saved.get("dz", 0.0)))
            self.spn_rot.setValue(float(saved.get("rot", self.aquilos_cal.get("rz_sys", 0.0))))
            self.spn_roll.setValue(float(saved.get("roll", self.aquilos_cal.get("roll_sys", 0.0))))
            self.spn_scale.setValue(float(saved.get("scale", sc_def)))
            self.chk_flip_y.setChecked(bool(saved.get("flip_y", False)))
            self.chk_flip_z.setChecked(bool(saved.get("flip_z", False)))
            self.chk_use_mip.setChecked(bool(saved.get("use_mip", self.maps_data is None)))
            self.spn_zslice.setValue(int(np.clip(saved.get("z_slice", z_default), 0, z_max)))
            self.pts_left = [tuple(p) for p in saved.get("pts_left", [])]
            self.pts_fib = [tuple(p) for p in saved.get("pts_fib", [])]
            if not self.pts_left and ab_pairs is not None:
                self.pts_left = [tuple(p) for p in ab_pairs.get("pts_iflm", [])]
                self.pts_fib = [tuple(p) for p in ab_pairs.get("pts_fib", [])]
            self.tform_lm_to_fib = None
            self.status.showMessage(
                f"Restored '{nm}' ({len(self.pts_fib)} pairs): X={self.spn_nx.value():+.1f}, Y={self.spn_ny.value():+.1f}, "
                f"Δz={self.spn_dz.value():+.1f} µm, Rot={self.spn_rot.value():+.1f}°, Roll={self.spn_roll.value():+.2f}°, α={self.spn_alpha.value():.1f}°, Sc={self.spn_scale.value():.4f}"
            )
        elif ab_pairs is not None:
            pp = ab_pairs.get("physics_params", {})
            self.spn_alpha.setValue(float(pp.get("alpha", alpha_default)))
            self.spn_nx.setValue(float(pp.get("nx", 0.0)))
            self.spn_ny.setValue(float(pp.get("ny", 0.0)))
            self.spn_dz.setValue(float(pp.get("dz", 0.0)))
            self.spn_rot.setValue(float(pp.get("rot", self.aquilos_cal.get("rz_sys", 0.0))))
            self.spn_roll.setValue(float(pp.get("roll", self.aquilos_cal.get("roll_sys", 0.0))))
            self.spn_scale.setValue(float(pp.get("scale", sc_def)))
            self.spn_zslice.setValue(z_default)
            self.pts_left = [tuple(p) for p in ab_pairs.get("pts_iflm", [])]
            self.pts_fib = [tuple(p) for p in ab_pairs.get("pts_fib", [])]
            self.tform_lm_to_fib = None
            self.status.showMessage(
                f"Auto-loaded {len(self.pts_fib)} correlated pairs for '{nm}' from aberration study "
                f"(X={self.spn_nx.value():+.1f}, Y={self.spn_ny.value():+.1f}, Rot={self.spn_rot.value():+.1f}°, α={self.spn_alpha.value():.1f}°)"
            )
        else:
            self.spn_alpha.setValue(round(alpha_default + self.aquilos_cal.get("dpitch_sys", 0.0) + 1.8, 2))
            self.spn_nx.setValue(0.0)
            self.spn_ny.setValue(0.0)
            self.spn_dz.setValue(0.0)
            self.spn_rot.setValue(float(self.aquilos_cal.get("rz_sys", 0.0)))
            self.spn_roll.setValue(float(self.aquilos_cal.get("roll_sys", 0.0)) + 1.7)
            self.spn_scale.setValue(sc_def)
            self.spn_zslice.setValue(z_default)
        for w in (self.spn_alpha, self.spn_nx, self.spn_ny, self.spn_dz, self.spn_rot, self.spn_roll, self.spn_scale,
                  self.chk_flip_y, self.chk_flip_z, self.chk_use_mip, self.spn_zslice):
            w.blockSignals(False)

        self.lbl_dz.setText(f"({self.dz_to_fib_dy_px(self.spn_dz.value()):+.0f} px)")
        self._load_active_tile_imgs()
        self._restoring_site = False

        self.ax2_iflm.clear(); self.ax2_fib.clear()
        self.refresh_all_views()

    def _load_active_tile_imgs(self):
        if self.maps_data is not None:
            if not self.active_crosshair or self.active_crosshair["tile"] is None: return
            t = self.active_crosshair["tile"]
            if self.chk_use_mip.isChecked():
                self.active_tile_imgs = self.maps_data.read_tile_plane(t, mip_stride=4)
            else:
                self.active_tile_imgs = self.maps_data.read_tile_plane(t, z_idx=self.spn_zslice.value())
        elif self.standalone_iflm is not None:
            if self.chk_use_mip.isChecked():
                self.standalone_z_imgs = None
            else:
                m = self.standalone_iflm["meta"]
                st_dir = m.get("stack_dir")
                uv = self._standalone_site_uv(self.active_site_name)
                if st_dir and uv is not None:
                    self.standalone_z_imgs = read_standalone_z_slice_crop(
                        st_dir, uv[0], uv[1], self.spn_zslice.value(),
                        full_shape=(m["h_px"], m["w_px"]),
                        n_z=m["n_z"], z_step_um=m["z_step_um"], px_um=m["px_um"],
                        chromatic_corr=self.chk_chrom.isChecked(),
                    )

    def _active_standalone_mip_dict(self):
        if self.standalone_iflm is None:
            return None
        if self.chk_chrom.isChecked():
            return {"refl": self.standalone_iflm["refl"], "ch0": self.standalone_iflm["ch0"], "ch1": self.standalone_iflm["ch1"]}
        return {"refl": self.standalone_iflm["refl"], "ch0": self.standalone_iflm["raw_ch0"], "ch1": self.standalone_iflm["raw_ch1"]}

    def on_chromatic_toggled(self):
        self._load_active_tile_imgs()
        state = "ON (3D PSF calibrated)" if self.chk_chrom.isChecked() else "OFF (raw iFLM)"
        self.status.showMessage(f"iFLM Chromatic Aberration Correction: {state}")
        self.refresh_all_views()

    def _get_active_iflm_context(self):
        """Unified helper returning (imgs_dict, u0, v0, px_um, w_px, h_px, label) for Tab 2."""
        if self.maps_data is not None and self.active_crosshair and self.active_crosshair["tile"] is not None and self.active_tile_imgs is not None:
            t = self.active_crosshair["tile"]
            imgs = self.active_tile_imgs
            if self.chk_chrom.isChecked():
                imgs = {
                    "refl": imgs["refl"],
                    "ch0": apply_chromatic_xy_shift(imgs["ch0"], IFLM_CHROMATIC_CAL["FL565"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL565"]["shift_y_um"], t["px_um"]),
                    "ch1": apply_chromatic_xy_shift(imgs["ch1"], IFLM_CHROMATIC_CAL["FL470"]["shift_x_um"], IFLM_CHROMATIC_CAL["FL470"]["shift_y_um"], t["px_um"]),
                }
            return imgs, self.active_crosshair["u_px"], self.active_crosshair["v_px"], t["px_um"], t["w_px"], t["h_px"], t["name"]
        if self.standalone_iflm is not None:
            uv = self._standalone_site_uv(self.active_site_name)
            if uv is not None:
                m = self.standalone_iflm["meta"]
                imgs = self.standalone_z_imgs if (not self.chk_use_mip.isChecked() and self.standalone_z_imgs is not None) else self._active_standalone_mip_dict()
                return imgs, uv[0], uv[1], m["px_um"], m["w_px"], m["h_px"], os.path.basename(self.cmb_group.currentText())
        return None

    def on_z_source_changed(self):
        self._load_active_tile_imgs()
        self._capture_active_site_nudges()
        self.refresh_tab2()

    def on_z_slider_changed(self):
        if self.chk_use_mip.isChecked():
            self.chk_use_mip.blockSignals(True)
            self.chk_use_mip.setChecked(False)
            self.chk_use_mip.blockSignals(False)
        self._load_active_tile_imgs()
        self._capture_active_site_nudges()
        self.refresh_tab2()

    # ---------------- COMPOSITING & PHYSICS FIB PROJECTION ----------------
    def make_iflm_rgb(self, ch0, ch1, refl, force_refl=False):
        h, w = ch0.shape
        r, g, b = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        if force_refl or self.chk_refl.isChecked():
            if refl is not None and refl.max() > 0:
                rn = norm_img(refl, 5, 99.0) * 0.55
                r += rn; g += rn; b += rn
        if self.chk_ch0.isChecked() and ch0 is not None and ch0.max() > 0:
            c0n = norm_img(ch0, 50, 99.7)
            r += c0n
            if self.maps_data is not None:
                b += c0n * 0.75
        if self.chk_ch1.isChecked() and ch1 is not None and ch1.max() > 0:
            g += norm_img(ch1, 50, 99.7)
        return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)

    def make_fib_overlay_rgb(self, fib_gray, wdict):
        bg = norm_img(fib_gray, 1, 99.5)
        rgb = np.stack([bg, bg, bg], axis=-1)
        if wdict is None:
            return rgb
        a = self.sld_alpha.value() / 100.0
        fl = np.zeros_like(rgb)
        if self.chk_ch0.isChecked() and wdict["ch0"].max() > 0:
            c0n = norm_img(wdict["ch0"], 55, 99.7)
            fl[:, :, 0] += c0n
            if self.maps_data is not None:
                fl[:, :, 2] += c0n * 0.75
        if self.chk_ch1.isChecked() and wdict["ch1"].max() > 0:
            fl[:, :, 1] += norm_img(wdict["ch1"], 55, 99.7)
        if self.chk_refl.isChecked() and wdict["refl"].max() > 0:
            rn = norm_img(wdict["refl"], 5, 99.0) * 0.55
            fl[:, :, 0] += rn; fl[:, :, 1] += rn; fl[:, :, 2] += rn
        if self.chk_holes.isChecked() and "holes" in wdict and wdict["holes"] is not None:
            hb = wdict["holes"]
            h_hi = float(np.percentile(np.abs(hb), 98))
            if h_hi > 1e-6:
                hn = np.clip(hb / h_hi, 0.0, 1.0) * 0.9
                # Cyan overlay for sharp Quantifoil carbon holes (z = 0 plane)
                fl[:, :, 1] += hn * 0.85
                fl[:, :, 2] += hn * 1.0
        fl = np.clip(fl, 0.0, 1.0)
        return np.clip(rgb * (1.0 - 0.35 * a) + fl * a, 0.0, 1.0)

    # ---------------- QUANTIFOIL CARBON-HOLE LATTICE (z=0) ENGINE ----------------
    def _ensure_carbon_hole_map(self):
        """
        Locate the sharpest single carbon-focus L385_refl Z-slice around the active crosshair,
        compute its Quantifoil hole-bandpass image, and measure its 2 orthogonal Bragg peaks.
        """
        nm = self.active_site_name
        if nm in self._carbon_hole_cache:
            return self._carbon_hole_cache[nm]
        ctx = self._get_active_iflm_context()
        if ctx is None:
            return None
        imgs, u0, v0, iflm_px, w_px, h_px, _ = ctx
        best_z = -1
        best_full = None

        if self.standalone_iflm is not None and self.standalone_iflm["meta"].get("stack_dir"):
            st_dir = self.standalone_iflm["meta"]["stack_dir"]
            col_t = int(np.clip(int(u0) // 1000, 0, 2))
            row_t = int(np.clip(int(v0) // 1000, 0, 2))
            lx = int(np.clip(int(round(u0)) - col_t * 1000, 50, 949))
            ly = int(np.clip(int(round(v0)) - row_t * 1000, 50, 949))
            t_tag = f"{row_t}x{col_t}"
            self.status.showMessage(f"Finding sharpest L385 carbon-hole Z-slice for {nm} (tile {t_tag})...")
            QtWidgets.QApplication.processEvents()
            best_s, best_im = -1.0, None
            for zi in range(12, 68, 2):
                fp = os.path.join(st_dir, f"stack_z{zi:03d}_{t_tag}_L385_refl.tif")
                if not os.path.exists(fp):
                    continue
                im = tifffile.imread(fp).astype(np.float32)
                p = im[max(0, ly - 45):min(1000, ly + 45), max(0, lx - 45):min(1000, lx + 45)]
                sc = float(np.var(gaussian_filter(p, 0.7) - gaussian_filter(p, 2.5)))
                if sc > best_s:
                    best_s, best_z, best_im = sc, zi, im
            if best_im is not None:
                best_full = np.zeros((h_px, w_px), dtype=np.float32)
                best_full[row_t * 1000:(row_t + 1) * 1000, col_t * 1000:(col_t + 1) * 1000] = best_im
        if best_full is None:
            best_full = imgs["refl"]

        # Hole-bandpass on local crop around (u0, v0)
        hole_bp = gaussian_filter(best_full, 0.75) - gaussian_filter(best_full, 2.8)
        # Measure 2 orthogonal Quantifoil Bragg peaks (pitch 2.0..5.0 um -> k in 0.20..0.50 cyc/um)
        cy, cx = int(round(v0)), int(round(u0))
        patch = best_full[max(0, cy - 90):min(h_px, cy + 90), max(0, cx - 90):min(w_px, cx + 90)]
        peaks = []
        if patch.shape[0] >= 64 and patch.shape[1] >= 64:
            p_hp = patch - gaussian_filter(patch, 5.0)
            win = np.outer(np.hanning(p_hp.shape[0]), np.hanning(p_hp.shape[1]))
            F = np.abs(np.fft.fftshift(np.fft.fft2(p_hp * win))) ** 2
            fx = np.fft.fftshift(np.fft.fftfreq(p_hp.shape[1], d=iflm_px))
            fy = np.fft.fftshift(np.fft.fftfreq(p_hp.shape[0], d=iflm_px))
            FX, FY = np.meshgrid(fx, fy)
            Rk = np.hypot(FX, FY)
            ring = (Rk >= 0.20) & (Rk <= 0.50) & (FY > 0)
            for idx in np.argsort((F * ring).ravel())[::-1][:40]:
                iy, ix = np.unravel_index(idx, F.shape)
                kx, ky = float(fx[ix]), float(fy[iy])
                if all(math.hypot(kx - px_, ky - py_) > 0.12 for px_, py_ in peaks):
                    peaks.append((kx, ky))
                    if len(peaks) >= 2:
                        break

        res = (best_z, hole_bp.astype(np.float32), peaks)
        self._carbon_hole_cache[nm] = res
        return res

    def on_toggle_carbon_holes(self):
        if self.chk_holes.isChecked():
            res = self._ensure_carbon_hole_map()
            if res is not None:
                bz, _, peaks = res
                p_str = ", ".join(f"{1.0/math.hypot(a,b):.2f}µm" for a, b in peaks) if peaks else "n/a"
                self.status.showMessage(f"Carbon-hole lattice overlay ON (sharp L385 Z={bz}, Quantifoil pitch={p_str})")
        self.refresh_tab2()

    def on_undo_hole_lock(self):
        if not self._prev_lock_params:
            self.status.showMessage("Nothing to undo.")
            return
        nx, ny, rot, al, roll = self._prev_lock_params
        self._restoring_site = True
        self.spn_nx.setValue(nx); self.spn_ny.setValue(ny)
        self.spn_rot.setValue(rot); self.spn_alpha.setValue(al)
        self.spn_roll.setValue(roll)
        self._restoring_site = False
        self._capture_active_site_nudges()
        self.status.showMessage(f"Restored pre-lock parameters: X={nx:+.2f}, Y={ny:+.2f}, Rot={rot:+.2f}°, α={al:.2f}°, Roll={roll:+.2f}°")
        self.refresh_tab2()

    def on_optimize_parasite_bump_cc(self):
        """
        5-Parameter 3D Tilted-Plane Optimization (X, Y, Rot, α, Roll) directly on the pre-milling FIB view!
        Maximizes:
          1. Ice-masked FIB Parasite Bump-Energy CC (local std peaks dead-center on domed parasites)
          2. Synthetic Top-Lit FIB Shading CC (-∂Fluo/∂y matches top-lit bright rim + bottom dark shadow)
          3. Gentle anchor regularization to your clicked correlated pairs (if any) so points stay pinned!
        """
        if self.fib_img is None:
            return
        ctx = self._get_active_iflm_context()
        if ctx is None:
            return
        imgs, u0, v0, iflm_px, _, _, _ = ctx
        nx0, ny0, rot0, al0, roll0 = (
            self.spn_nx.value(), self.spn_ny.value(), self.spn_rot.value(),
            self.spn_alpha.value(), self.spn_roll.value(),
        )
        dz0 = self.spn_dz.value()
        self._prev_lock_params = (nx0, ny0, rot0, al0, roll0)

        self.status.showMessage("Optimizing 5-parameter 3D Tilted-Plane (X, Y, Rot, α, Roll) via Parasite Bump-Energy + Top-Lit Shading CC...")
        QtWidgets.QApplication.processEvents()

        # Use dominant fluorescence channel (background-clipped to isolate parasite domes cleanly)
        if self.chk_ch0.isChecked() and self.chk_ch1.isChecked() and imgs["ch0"].max() > 0 and imgs["ch1"].max() > 0:
            fl_src = norm_img(imgs["ch0"], 50, 99.8) * 0.7 + norm_img(imgs["ch1"], 50, 99.8) * 0.3
        elif self.chk_ch0.isChecked() and imgs["ch0"].max() > 0:
            fl_src = norm_img(imgs["ch0"], 50, 99.8)
        else:
            fl_src = norm_img(imgs["ch1"], 50, 99.8)

        H, W = self.fib_img.shape
        fib_px = self.fib_meta["px_um"]
        y_flip = -1.0 if self.chk_flip_y.isChecked() else 1.0
        z_sign = -1.0 if self.chk_flip_z.isChecked() else 1.0

        # Focus on central 75% of FIB image (where target cluster sits, avoiding border artifacts)
        y0, y1 = int(H * 0.15), int(H * 0.88)
        x0, x1 = int(W * 0.10), int(W * 0.90)
        # Downsample 2x for fast, smooth Nelder-Mead (~1.5s total)
        fib_sub = self.fib_img[y0:y1:2, x0:x1:2]
        yy, xx = np.mgrid[y0:y1:2, x0:x1:2].astype(np.float64)

        fib_hp = gaussian_filter(fib_sub, 1.5) - gaussian_filter(fib_sub, 12.0)
        fib_hp = np.clip(fib_hp, -2.5 * fib_hp.std(), 2.5 * fib_hp.std())
        f_mean = gaussian_filter(fib_sub, 7.0)
        f_bump = np.sqrt(np.maximum(gaussian_filter((fib_sub - f_mean) ** 2, 7.0), 0.0))
        not_ice = fib_sub > np.percentile(fib_sub, 8)
        fb_v = f_bump[not_ice]; fb_v = (fb_v - fb_v.mean()) / (fb_v.std() + 1e-6)
        fh_v = fib_hp[not_ice]; fh_v = (fh_v - fh_v.mean()) / (fh_v.std() + 1e-6)

        n_pairs = min(len(self.pts_left), len(self.pts_fib))
        if n_pairs > 0:
            src_p = np.asarray(self.pts_left[:n_pairs], dtype=np.float64)
            dst_p = np.asarray(self.pts_fib[:n_pairs], dtype=np.float64)
            du_p = (src_p[:, 0] - u0) * iflm_px
            dv_p = (src_p[:, 1] - v0) * iflm_px

        def eval_5p(p):
            nx_, ny_, rot_, al_, roll_ = p
            if not (4.0 <= al_ <= 30.0 and -12.0 <= roll_ <= 12.0 and abs(rot_ - rot0) <= 6.0 and abs(nx_ - nx0) <= 4.0 and abs(ny_ - ny0) <= 2.5):
                return -10.0, 0.0, 0.0, 99.0
            sa = max(math.sin(math.radians(al_)), 0.05)
            ca = math.cos(math.radians(al_))
            tan_b = math.tan(math.radians(roll_))
            r = math.radians(rot_); cr, sr = math.cos(r), math.sin(r)
            xs = (xx - W * 0.5) * fib_px - nx_
            ys = y_flip * (((yy - H * 0.5) * fib_px - ny_ - z_sign * dz0 * ca - xs * tan_b * ca) / sa)
            uu = u0 + (cr * xs - sr * ys) / iflm_px
            vv = v0 + (sr * xs + cr * ys) / iflm_px
            w = map_coordinates(fl_src, [vv, uu], order=1, mode="constant", cval=0.0)
            wv = w[not_ice]
            if wv.std() < 1e-5:
                return -5.0, 0.0, 0.0, 99.0
            cc_bump = float(np.mean(((wv - wv.mean()) / wv.std()) * fb_v))
            # Top-lit shading: bright upper edge, dark bottom shadow -> -∂w/∂y correlates positively with FIB_hp!
            dw_dy = -gaussian_filter(w, (2.0, 3.0), order=(1, 0))
            dv = dw_dy[not_ice]
            cc_shade = float(np.mean(((dv - dv.mean()) / (dv.std() + 1e-6)) * fh_v)) if dv.std() > 1e-6 else 0.0

            pair_rms = 0.0
            pair_pen = 0.0
            if n_pairs > 0:
                rf = math.radians(-rot_); crf, srf = math.cos(rf), math.sin(rf)
                xp = crf * du_p - srf * dv_p
                yp = srf * du_p + crf * dv_p
                fx_p = W * 0.5 + (xp + nx_) / fib_px
                fy_p = H * 0.5 + (y_flip * yp * sa + xp * tan_b * ca + ny_ + z_sign * dz0 * ca) / fib_px
                pair_rms = float(np.sqrt(np.mean(((fx_p - dst_p[:, 0]) ** 2 + (fy_p - dst_p[:, 1]) ** 2)) * (fib_px ** 2)))
                pair_pen = 0.12 * (pair_rms ** 2)

            score = cc_bump + 0.85 * max(cc_shade, 0.0) - pair_pen
            return score, cc_bump, cc_shade, pair_rms

        sc0, b0, s0, pr0 = eval_5p((nx0, ny0, rot0, al0, roll0))
        # Try starting from both current roll0 and a gentle +1.2° grid-roll seed, pick winner
        best_res = None
        for r_seed in (roll0, roll0 + 1.2 if abs(roll0) < 0.2 else roll0):
            res = minimize(
                lambda p: -eval_5p(p)[0],
                x0=[nx0, ny0, rot0, al0, r_seed],
                method="Nelder-Mead",
                options={"maxiter": 220, "xatol": 0.04, "fatol": 1e-4},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        sc1, b1, s1, pr1 = eval_5p(best_res.x)
        nx1, ny1, rot1, al1, roll1 = [float(v) for v in best_res.x]

        self.tform_lm_to_fib = None
        self._restoring_site = True
        self.spn_nx.setValue(round(nx1, 2)); self.spn_ny.setValue(round(ny1, 2))
        self.spn_rot.setValue(round(rot1, 2)); self.spn_alpha.setValue(round(al1, 2))
        self.spn_roll.setValue(round(roll1, 2))
        self._restoring_site = False
        self._capture_active_site_nudges()
        p_txt = f" | Pairs RMS: {pr0:.2f}→{pr1:.2f}µm" if n_pairs > 0 else ""
        self.status.showMessage(
            f"5-Param Bump+Shading Opt: Bump-CC {b0:+.3f}→{b1:+.3f}, TopLit-CC {s0:+.3f}→{s1:+.3f}{p_txt} "
            f"| X={nx1:+.2f}, Y={ny1:+.2f}, Rot={rot1:+.2f}°, α={al1:.2f}°, Roll={roll1:+.2f}° (Undo Lock to revert)"
        )
        self.refresh_tab2()

    def on_lock_carbon_holes(self):
        """
        JOINT Anchored Carbon-Hole + Clicked-Pair Lock-In:
          - Uses your 3D chromatic-registered fluorescence AND your clicked correlated points
            as anchors so snapping onto the z=0 Quantifoil carbon-hole lattice NEVER shifts
            your fluorescence away from your selected correlated points!
          Stage 1: Jointly optimizes (Rot, α) from Quantifoil 2D FFT Bragg peaks + clicked-pair
                   geometry (analytically solving the zero-mean-error anchor (nx_anc, ny_anc)
                   at every candidate (Rot, α) so your clicked points stay pinned!).
          Stage 2: Fine sub-hole (X, Y) carbon-hole phase polish strictly around (nx_anc, ny_anc)
                   with a tight anchor prior so clicked-pair RMS stays sub-micron!
        """
        if self.fib_img is None:
            return
        ctx = self._get_active_iflm_context()
        res = self._ensure_carbon_hole_map()
        if ctx is None or res is None:
            return
        _, u0, v0, iflm_px, _, _, _ = ctx
        best_z, hole_bp, peaks = res
        nx0, ny0, rot0, al0 = self.spn_nx.value(), self.spn_ny.value(), self.spn_rot.value(), self.spn_alpha.value()
        dz0 = self.spn_dz.value()
        self._prev_lock_params = (nx0, ny0, rot0, al0, self.spn_roll.value())

        H, W = self.fib_img.shape
        fib_px = self.fib_meta["px_um"]
        y_flip = -1.0 if self.chk_flip_y.isChecked() else 1.0
        z_sign = -1.0 if self.chk_flip_z.isChecked() else 1.0

        # Prepare clicked correlated pairs (if any!) as joint anchors
        n_pairs = min(len(self.pts_left), len(self.pts_fib))
        if n_pairs > 0:
            src_p = np.asarray(self.pts_left[:n_pairs], dtype=np.float64)
            dst_p = np.asarray(self.pts_fib[:n_pairs], dtype=np.float64)
            du_p = (src_p[:, 0] - u0) * iflm_px
            dv_p = (src_p[:, 1] - v0) * iflm_px

        def pair_anchor_and_rms(rt_deg, al_deg, nx_override=None, ny_override=None):
            """Compute zero-mean anchor (nx_anc, ny_anc) & RMS (µm) of clicked pairs at (rt_deg, al_deg)."""
            if n_pairs == 0:
                return nx0, ny0, 0.0
            r = math.radians(-rt_deg); cr, sr = math.cos(r), math.sin(r)
            sa = max(math.sin(math.radians(al_deg)), 0.05)
            ca = math.cos(math.radians(al_deg))
            xs = cr * du_p - sr * dv_p
            ys = sr * du_p + cr * dv_p
            # Target FIB offsets in µm
            tx_um = (dst_p[:, 0] - W * 0.5) * fib_px
            ty_um = (dst_p[:, 1] - H * 0.5) * fib_px - z_sign * dz0 * ca
            nx_a = float(np.mean(tx_um - xs)) if nx_override is None else nx_override
            ny_a = float(np.mean(ty_um - y_flip * ys * sa)) if ny_override is None else ny_override
            ex = (xs + nx_a) - tx_um
            ey = (y_flip * ys * sa + ny_a) - ty_um
            rms = float(np.sqrt(np.mean(ex ** 2 + ey ** 2)))
            return nx_a, ny_a, rms

        _, _, pair_rms_before = pair_anchor_and_rms(rot0, al0, nx0, ny0)
        self.status.showMessage(
            f"Joint Carbon-Hole Lock ({n_pairs} anchored pairs): optimizing (Rot, α) + anchored sub-hole (X, Y)..."
        )
        QtWidgets.QApplication.processEvents()

        # Stage 1: Joint Bragg-Peak + Clicked-Pair Lock of (rot, alpha) within ±2.5° of current values
        rot_best, al_best = rot0, al0
        nx_anc, ny_anc = nx0, ny0
        if len(peaks) >= 2:
            fib_c = np.clip(self.fib_img, np.percentile(self.fib_img, 10), np.percentile(self.fib_img, 95))
            fib_hp = fib_c - gaussian_filter(fib_c, (6.0, 25.0))
            F_fib = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(fib_hp * np.outer(np.hanning(H), np.hanning(W))))) ** 2)
            F_sm = gaussian_filter(F_fib, 1.5)
            fx_f = np.fft.fftshift(np.fft.fftfreq(W, d=fib_px))
            fy_f = np.fft.fftshift(np.fft.fftfreq(H, d=fib_px))
            dfx, dfy = fx_f[1] - fx_f[0], fy_f[1] - fy_f[0]

            als = np.linspace(max(5.0, al0 - 2.5), min(30.0, al0 + 2.5), 21)
            rts = np.linspace(rot0 - 2.5, rot0 + 2.5, 21)
            b_grid = np.zeros((len(als), len(rts)), dtype=np.float64)
            for ia, al in enumerate(als):
                sa = math.sin(math.radians(al))
                for ir, rt in enumerate(rts):
                    r = math.radians(-rt); cr, sr = math.cos(r), math.sin(r)
                    tot = 0.0
                    for kx, ky in peaks[:2]:
                        for sgn in (1.0, -1.0):
                            ix = (sgn * (cr * kx - sr * ky) - fx_f[0]) / dfx
                            iy = (sgn * (sr * kx + cr * ky) / sa - fy_f[0]) / dfy
                            if 2 <= ix < W - 2 and 2 <= iy < H - 2:
                                tot += float(map_coordinates(F_sm, [[iy], [ix]], order=1)[0])
                    b_grid[ia, ir] = tot

            # Normalize Bragg score to [0, 1] and combine with clicked-pair RMS penalty!
            b_lo, b_hi = float(b_grid.min()), float(b_grid.max())
            b_norm = (b_grid - b_lo) / max(b_hi - b_lo, 1e-6)
            best_joint = -1e9
            for ia, al in enumerate(als):
                for ir, rt in enumerate(rts):
                    na_x, na_y, prms = pair_anchor_and_rms(float(rt), float(al))
                    # Strong anchor penalty keeps clicked pairs pinned while letting Bragg peaks refine Rot/α!
                    if n_pairs >= 2:
                        joint = b_norm[ia, ir] - 3.5 * (prms ** 2) - 0.015 * ((na_x - nx0) ** 2 + (na_y - ny0) ** 2)
                    elif n_pairs == 1:
                        joint = b_norm[ia, ir] - 0.05 * ((rt - rot0) ** 2 + (al - al0) ** 2)
                    else:
                        joint = b_norm[ia, ir] - 0.03 * ((rt - rot0) ** 2 + (al - al0) ** 2)
                    if joint > best_joint:
                        best_joint = joint
                        rot_best, al_best = float(rt), float(al)
                        nx_anc, ny_anc = na_x, na_y

        # Stage 2: Anchored sub-hole phase polish of (nx, ny) strictly around (nx_anc, ny_anc)
        sa_b = max(math.sin(math.radians(al_best)), 0.05)
        sig_x_lo, sig_x_hi = 0.35 / fib_px, 1.6 / fib_px
        sig_y_lo, sig_y_hi = max(1.0, 0.35 * sa_b / fib_px), max(2.2, 1.6 * sa_b / fib_px)
        fib_bp = gaussian_filter(self.fib_img, (sig_y_lo, sig_x_lo)) - gaussian_filter(self.fib_img, (sig_y_hi, sig_x_hi))
        p12, p92 = np.percentile(self.fib_img, [12, 92])
        bp_std = float(np.std(fib_bp))
        open_mask = (self.fib_img > p12) & (self.fib_img < p92) & (np.abs(fib_bp) < 2.0 * bp_std)

        yy, xx = np.mgrid[0:H:4, 0:W:4].astype(np.float64)
        fb_sub = fib_bp[::4, ::4]
        om_sub = open_mask[::4, ::4]
        if om_sub.sum() < 500:
            om_sub = np.ones_like(om_sub, dtype=bool)
        fv = fb_sub[om_sub]
        fv = (fv - fv.mean()) / (fv.std() + 1e-6)

        r_rad = math.radians(rot_best); cr, sr = math.cos(r_rad), math.sin(r_rad)

        def hole_ncc(nx_, ny_):
            xs = (xx - W * 0.5) * fib_px - nx_
            ys = y_flip * (((yy - H * 0.5) * fib_px - ny_) / sa_b)
            uu = u0 + (cr * xs - sr * ys) / iflm_px
            vv = v0 + (sr * xs + cr * ys) / iflm_px
            w = map_coordinates(hole_bp, [vv, uu], order=1, mode="constant", cval=0.0)
            wv = w[om_sub]
            if wv.std() < 1e-6:
                return 0.0
            return float(np.mean(((wv - wv.mean()) / wv.std()) * fv))

        ncc_before = abs(hole_ncc(nx0, ny0))
        # Keep search tightly anchored around clicked pairs (±0.6 µm when pairs exist, ±1.0/0.5 µm otherwise)
        rx_lim = 0.60 if n_pairs > 0 else 1.00
        ry_lim = 0.35 if n_pairs > 0 else 0.45
        anchor_wt = 0.08 if n_pairs > 0 else 0.02

        best_obj = -1e9
        best_ncc = abs(hole_ncc(nx_anc, ny_anc))
        nx_best, ny_best = nx_anc, ny_anc
        for dny in np.linspace(-ry_lim, ry_lim, 13):
            for dnx in np.linspace(-rx_lim, rx_lim, 17):
                c = abs(hole_ncc(nx_anc + dnx, ny_anc + dny))
                obj = c - anchor_wt * (dnx ** 2 + dny ** 2)
                if obj > best_obj:
                    best_obj, best_ncc = obj, c
                    nx_best, ny_best = nx_anc + dnx, ny_anc + dny

        _, _, pair_rms_after = pair_anchor_and_rms(rot_best, al_best, nx_best, ny_best)

        self.tform_lm_to_fib = None
        self._restoring_site = True
        self.spn_nx.setValue(round(nx_best, 2))
        self.spn_ny.setValue(round(ny_best, 2))
        self.spn_rot.setValue(round(rot_best, 2))
        self.spn_alpha.setValue(round(al_best, 2))
        self.chk_holes.setChecked(True)
        self._restoring_site = False
        self._capture_active_site_nudges()
        pair_msg = f" | Pairs RMS ({n_pairs} pts): {pair_rms_before:.2f}→{pair_rms_after:.2f}µm" if n_pairs > 0 else ""
        self.status.showMessage(
            f"Anchored Carbon-Hole Lock (Z={best_z}): Rot {rot0:+.1f}°→{rot_best:+.1f}°, α {al0:.1f}°→{al_best:.1f}°, "
            f"X {nx0:+.1f}→{nx_best:+.1f}µm, Y {ny0:+.1f}→{ny_best:+.1f}µm{pair_msg} | Hole |NCC| {ncc_before:.3f}→{best_ncc:.3f}"
        )
        self.refresh_tab2()

    def on_fit_physics_from_pairs(self):
        """Fit constrained Aquilos 2 physical tilt model (nx, ny, rot, alpha) from ≥2 clicked pairs."""
        n = min(len(self.pts_left), len(self.pts_fib))
        ctx = self._get_active_iflm_context()
        if n < 2 or self.fib_img is None or ctx is None:
            self.status.showMessage("Switch to 'Click Pairs (2–4 pts)' and click at least 2 shared pairs first.")
            return
        _, u0, v0, iflm_px, _, _, _ = ctx
        H, W = self.fib_img.shape
        fib_px = self.fib_meta["px_um"]
        src = np.asarray(self.pts_left[:n], dtype=np.float64)
        dst = np.asarray(self.pts_fib[:n], dtype=np.float64)
        du = (src[:, 0] - u0) * iflm_px
        dv = (src[:, 1] - v0) * iflm_px
        y_flip = -1.0 if self.chk_flip_y.isChecked() else 1.0

        def resid(p):
            if n >= 3:
                nx, ny, rot_deg, alpha_deg, roll_deg = p
            else:
                nx, ny, rot_deg, alpha_deg = p
                roll_deg = self.spn_roll.value()
            r = math.radians(-rot_deg); cr, sr = math.cos(r), math.sin(r)
            sa = math.sin(math.radians(alpha_deg))
            ca = math.cos(math.radians(alpha_deg))
            tan_b = math.tan(math.radians(roll_deg))
            xs = cr * du - sr * dv
            ys = sr * du + cr * dv
            fx = W * 0.5 + (xs + nx) / fib_px
            fy = H * 0.5 + (y_flip * ys * sa + xs * tan_b * ca + ny) / fib_px
            return np.column_stack([fx - dst[:, 0], fy - dst[:, 1]]).ravel()

        if n >= 3:
            res = least_squares(
                resid,
                x0=[self.spn_nx.value(), self.spn_ny.value(), self.spn_rot.value(), self.spn_alpha.value(), self.spn_roll.value()],
                bounds=([-60.0, -60.0, -45.0, 3.0, -10.0], [60.0, 60.0, 45.0, 45.0, 10.0]),
            )
            nx, ny, rot, al, roll = [float(v) for v in res.x]
        else:
            res = least_squares(
                resid,
                x0=[self.spn_nx.value(), self.spn_ny.value(), self.spn_rot.value(), self.spn_alpha.value()],
                bounds=([-60.0, -60.0, -45.0, 3.0], [60.0, 60.0, 45.0, 45.0]),
            )
            nx, ny, rot, al = [float(v) for v in res.x]
            roll = self.spn_roll.value()
        rms_um = float(np.sqrt(np.mean(resid(res.x).reshape(-1, 2) ** 2) * 2.0) * fib_px)
        self._prev_lock_params = (self.spn_nx.value(), self.spn_ny.value(), self.spn_rot.value(), self.spn_alpha.value(), self.spn_roll.value())
        self.tform_lm_to_fib = None
        self._restoring_site = True
        self.spn_nx.setValue(round(nx, 2)); self.spn_ny.setValue(round(ny, 2))
        self.spn_rot.setValue(round(rot, 2)); self.spn_alpha.setValue(round(al, 2))
        self.spn_roll.setValue(round(roll, 2))
        self._restoring_site = False
        self._capture_active_site_nudges()
        self.status.showMessage(f"5-Param Physics Fit ({n} pairs): X={nx:+.2f}µm, Y={ny:+.2f}µm, Rot={rot:+.2f}°, α={al:.2f}°, Roll={roll:+.2f}° (RMS={rms_um:.2f} µm)")
        self.refresh_tab2()

    def dz_to_fib_dy_px(self, dz_um):
        if self.fib_meta is None: return 0.0
        alpha_rad = math.radians(self.spn_alpha.value())
        sign = -1.0 if self.chk_flip_z.isChecked() else 1.0
        return sign * (dz_um * math.cos(alpha_rad)) / max(self.fib_meta["px_um"], 1e-4)

    def project_iflm_to_fib_physics(self):
        ctx = self._get_active_iflm_context()
        if self.fib_img is None or ctx is None:
            return None
        imgs, u0, v0, iflm_px, _, _, _ = ctx
        H, W = self.fib_img.shape
        dz_um = self.spn_dz.value()
        dy_dz_px = self.dz_to_fib_dy_px(dz_um)

        if self.tform_lm_to_fib is not None:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            src_coords = self.tform_lm_to_fib.inverse(np.column_stack([xx.ravel(), (yy - dy_dz_px).ravel()]))
            uu, vv = src_coords[:, 0].reshape(H, W), src_coords[:, 1].reshape(H, W)
        else:
            fib_px = self.fib_meta["px_um"]
            eff_iflm_px = iflm_px * self.spn_scale.value()
            sin_a = max(math.sin(math.radians(self.spn_alpha.value())), 0.05)
            cos_a = math.cos(math.radians(self.spn_alpha.value()))
            cos_r = max(math.cos(math.radians(self.spn_roll.value())), 0.1)
            sin_r = math.sin(math.radians(self.spn_roll.value()))
            rot_rad = math.radians(self.spn_rot.value())
            cr, sr = math.cos(rot_rad), math.sin(rot_rad)
            y_flip = -1.0 if self.chk_flip_y.isChecked() else 1.0
            z_sign = -1.0 if self.chk_flip_z.isChecked() else 1.0
            tz_um = z_sign * dz_um
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            dx_fib_um = (xx - W * 0.5) * fib_px - (self.spn_nx.value() - self.fib_drift_um[0])
            dy_fib_um = (yy - H * 0.5) * fib_px - (self.spn_ny.value() - self.fib_drift_um[1])
            xs_um = (dx_fib_um + sin_r * tz_um) / cos_r
            ys_um = y_flip * ((dy_fib_um - (sin_r * xs_um + cos_r * tz_um) * cos_a) / sin_a)
            uu = u0 + (cr * xs_um - sr * ys_um) / eff_iflm_px
            vv = v0 + (sr * xs_um + cr * ys_um) / eff_iflm_px

        out = {
            k: map_coordinates(imgs[k], [vv, uu], order=1, mode="constant", cval=0.0).astype(np.float32)
            for k in ("ch0", "ch1", "refl")
        }
        if self.chk_holes.isChecked():
            hres = self._carbon_hole_cache.get(self.active_site_name)
            if hres is not None:
                out["holes"] = map_coordinates(hres[1], [vv, uu], order=1, mode="constant", cval=0.0).astype(np.float32)
        return out

    def tile_uv_to_fib_xy0(self, u, v):
        if self.tform_lm_to_fib is not None:
            p = self.tform_lm_to_fib(np.array([[u, v]]))[0]
            return float(p[0]), float(p[1])
        ctx = self._get_active_iflm_context()
        if self.fib_img is None or ctx is None:
            return 0.0, 0.0
        _, u0, v0, iflm_px, _, _, _ = ctx
        H, W = self.fib_img.shape
        fib_px = self.fib_meta["px_um"]
        eff_iflm_px = iflm_px * self.spn_scale.value()
        sin_a = max(math.sin(math.radians(self.spn_alpha.value())), 0.05)
        cos_a = math.cos(math.radians(self.spn_alpha.value()))
        cos_r = max(math.cos(math.radians(self.spn_roll.value())), 0.1)
        sin_r = math.sin(math.radians(self.spn_roll.value()))
        rot_rad = -math.radians(self.spn_rot.value())
        cr, sr = math.cos(rot_rad), math.sin(rot_rad)
        y_flip = -1.0 if self.chk_flip_y.isChecked() else 1.0
        du_um, dv_um = (u - u0) * eff_iflm_px, (v - v0) * eff_iflm_px
        xs_um, ys_um = cr * du_um - sr * dv_um, sr * du_um + cr * dv_um
        fx = W * 0.5 + (cos_r * xs_um + self.spn_nx.value() - self.fib_drift_um[0]) / fib_px
        fy = H * 0.5 + (y_flip * ys_um * sin_a + sin_r * xs_um * cos_a + self.spn_ny.value() - self.fib_drift_um[1]) / fib_px
        return float(fx), float(fy)

    # ---------------- EVENTS ----------------
    def on_dz_changed(self):
        dz_um = self.spn_dz.value()
        self.lbl_dz.setText(f"({self.dz_to_fib_dy_px(dz_um):+.0f} px)")
        self._capture_active_site_nudges()
        self.refresh_tab2()

    def reset_nudges(self):
        self._restoring_site = True
        self.spn_nx.setValue(0.0); self.spn_ny.setValue(0.0)
        self.spn_rot.setValue(0.0); self.spn_roll.setValue(0.0); self.spn_dz.setValue(0.0)
        self._restoring_site = False
        if self.active_site_name in self.site_nudges:
            del self.site_nudges[self.active_site_name]
            self._write_project_nudges()
            self._refresh_site_dropdown_badges()
        self.lbl_dz.setText("(+0 px)")
        self.refresh_tab2()

    def clear_landmarks(self):
        self.pts_left.clear(); self.pts_fib.clear()
        self.tform_lm_to_fib = None; self.targets.clear()
        self._capture_active_site_nudges()
        self.refresh_tab2()

    def _extract_zprof_at(self, u, v, label):
        zp = None
        if self.maps_data is not None and self.active_crosshair and self.active_crosshair["tile"] is not None:
            self.status.showMessage(f"Extracting 81-slice Maps Z-focus profile at ({u:.0f},{v:.0f})...")
            QtWidgets.QApplication.processEvents()
            zp = self.maps_data.extract_z_profile_at_tile_uv(self.active_crosshair["tile"], u, v)
        elif self.standalone_iflm is not None and self.standalone_iflm["meta"].get("stack_dir"):
            m = self.standalone_iflm["meta"]
            self.status.showMessage(f"Extracting 81-slice Z-focus profile at MIP ({u:.0f},{v:.0f})...")
            QtWidgets.QApplication.processEvents()
            zp = extract_standalone_z_profile(
                m["stack_dir"], u, v, n_z=m["n_z"], z_step_um=m["z_step_um"],
                px_um=m["px_um"], chromatic_corr=self.chk_chrom.isChecked(),
            )
        if zp is None:
            self.status.showMessage("No companion Z-stack found for this iFLM dataset.")
            return
        self.last_zprof = zp
        self.spn_dz.setValue(float(np.clip(round(zp["dz_auto"], 1), -25.0, 25.0)))
        fx0, fy0 = self.tile_uv_to_fib_xy0(u, v) if self.fib_img is not None else (0.0, 0.0)
        self.targets.append({"uv": (u, v), "fib_xy0": (fx0, fy0), "dz_auto": zp["dz_auto"], "label": label})
        self.status.showMessage(
            f"Auto-3D Z-Height ({label}): Δz = {zp['dz_auto']:+.1f} µm "
            f"(carbon plane Z={zp['z_carbon_idx']}, {zp['dom_ch']} peak Z={zp['z_fl_idx']})"
        )
        self.refresh_tab2()

    def on_extract_crosshair_zprof(self):
        ctx = self._get_active_iflm_context()
        if ctx is None: return
        _, u0, v0, _, _, _, _ = ctx
        self.targets.clear()
        self._extract_zprof_at(u0, v0, self.active_site_name)

    def on_click_tab1(self, event):
        if event.inaxes != self.ax1 or event.xdata is None: return
        if self.can1.toolbar and self.can1.toolbar.mode != "": return
        if event.button != 1: return

        # Standalone Snap mode: Shift-click OR toggle button snaps active site crosshair to clicked position!
        if self.maps_data is None and self.standalone_iflm is not None and (self.btn_snap_site.isChecked() or event.key == "shift"):
            uv_cur = self._standalone_site_uv(self.active_site_name)
            if uv_cur is not None:
                px = self.standalone_iflm["meta"]["px_um"]
                dx_um = (event.xdata - uv_cur[0]) * px
                dy_um = (event.ydata - uv_cur[1]) * px
                self.spn_gx.blockSignals(True); self.spn_gy.blockSignals(True)
                self.spn_gx.setValue(round(self.spn_gx.value() + dx_um, 1))
                self.spn_gy.setValue(round(self.spn_gy.value() + dy_um, 1))
                self.spn_gx.blockSignals(False); self.spn_gy.blockSignals(False)
                self.btn_snap_site.setChecked(False)
                self._write_project_nudges()
                self.status.showMessage(f"Snapped all sites using {self.active_site_name} -> Global Shift ({self.spn_gx.value():+.1f}, {self.spn_gy.value():+.1f}) µm")
                self.refresh_all_views()
            return

        # Normal click: select nearest crosshair and jump to Tab 2!
        best_nm, best_d = None, 1e9
        if self.maps_data is not None:
            grp = self.cmb_group.currentData()
            for nm, ch in self.maps_data.crosshairs.items():
                if ch["group"] == grp and ch["mosaic_xy"] is not None:
                    d = math.hypot(ch["mosaic_xy"][0] - event.xdata, ch["mosaic_xy"][1] - event.ydata)
                    if d < best_d: best_d, best_nm = d, nm
        else:
            for nm in self.site_stage_coords:
                uv = self._standalone_site_uv(nm)
                if uv is not None:
                    d = math.hypot(uv[0] - event.xdata, uv[1] - event.ydata)
                    if d < best_d: best_d, best_nm = d, nm
        if best_nm and best_d < 140.0:
            idx = self.cmb_site.findData(best_nm)
            if idx >= 0:
                self.cmb_site.setCurrentIndex(idx)
                self.tabs.setCurrentIndex(1)

    def on_click_tab2(self, event):
        if event.inaxes not in (self.ax2_iflm, self.ax2_fib) or event.xdata is None: return
        if self.can2.toolbar and self.can2.toolbar.mode != "": return
        if event.button == 3:
            if self.rb_mode_lm.isChecked():
                if len(self.pts_left) > len(self.pts_fib): self.pts_left.pop()
                elif self.pts_fib: self.pts_left.pop(); self.pts_fib.pop()
                self.tform_lm_to_fib, _ = fit_transform(self.pts_left, self.pts_fib)
            elif self.targets:
                self.targets.pop()
            self.refresh_tab2()
            return
        if event.button != 1: return

        if self.rb_mode_lm.isChecked():
            if event.inaxes == self.ax2_iflm:
                if len(self.pts_left) <= len(self.pts_fib): self.pts_left.append((float(event.xdata), float(event.ydata)))
                else: self.pts_left[-1] = (float(event.xdata), float(event.ydata))
            else:
                if len(self.pts_fib) < len(self.pts_left): self.pts_fib.append((float(event.xdata), float(event.ydata)))
                elif len(self.pts_fib) == len(self.pts_left) and self.pts_fib: self.pts_fib[-1] = (float(event.xdata), float(event.ydata))
            # Automatically fit the constrained physical tilt model once ≥2 correlated pairs are placed!
            self.tform_lm_to_fib = None
            n_p = min(len(self.pts_left), len(self.pts_fib))
            if n_p >= 2:
                self.on_fit_physics_from_pairs()
            else:
                self._capture_active_site_nudges()
                self.refresh_tab2()
        else:
            if event.inaxes != self.ax2_iflm: return
            self._extract_zprof_at(float(event.xdata), float(event.ydata), f"T{len(self.targets)+1}")

    # ---------------- DRAWING ----------------
    def refresh_all_views(self):
        self.refresh_tab1()
        self.refresh_tab2()

    def refresh_tab1(self):
        xl, yl = (self.ax1.get_xlim(), self.ax1.get_ylim()) if self.ax1.images else (None, None)
        self.ax1.clear()
        self.ax1.set_facecolor("#111111")

        if self.maps_data is not None and self.maps_mosaic is not None:
            rgb = self.make_iflm_rgb(self.maps_mosaic["ch0"], self.maps_mosaic["ch1"], self.maps_mosaic["refl"], force_refl=True)
            self.ax1.imshow(rgb)
            grp = self.cmb_group.currentData()
            self.ax1.set_title(f"Stitched Maps iFLM '{grp}' ({rgb.shape[1]}×{rgb.shape[0]}) + ALL Maps Lamella Crosshairs", color="white", fontsize=10)
            for nm, ch in self.maps_data.crosshairs.items():
                if ch["group"] == grp and ch["mosaic_xy"] is not None:
                    mx, my = ch["mosaic_xy"]
                    is_sel = (nm == self.active_site_name)
                    col = "#00ff88" if is_sel else ("#00e5ff" if nm in self.sites else "#ffd600")
                    self.ax1.plot(mx, my, "+", color=col, ms=14 if is_sel else 9, mew=2.0 if is_sel else 1.4)
                    self.ax1.plot(mx, my, "o", mfc="none", mec=col, ms=(16 if is_sel else 11), mew=1.2)
                    self.ax1.text(mx + 18, my - 14, nm, color=col, fontsize=9 if is_sel else 8, fontweight="bold",
                                  bbox=dict(facecolor="#000000", alpha=0.55, edgecolor="none", pad=1.2))
        elif self.standalone_iflm is not None:
            d_mip = self._active_standalone_mip_dict()
            rgb = self.make_iflm_rgb(d_mip["ch0"], d_mip["ch1"], d_mip["refl"], force_refl=True)
            self.ax1.imshow(rgb)
            c_tag = " [3D Chromatic-Corrected]" if self.chk_chrom.isChecked() else " [RAW Uncorrected]"
            self.ax1.set_title(
                f"3×3 iFLM MIP '{self.cmb_group.currentText()}'{c_tag} + AutoTEM Lamella Sites (Global Shift: {self.spn_gx.value():+.0f}, {self.spn_gy.value():+.0f} µm)",
                color="white", fontsize=10,
            )
            for nm in sorted(self.site_stage_coords.keys(), key=natkey):
                uv = self._standalone_site_uv(nm)
                if uv is not None:
                    mx, my = uv
                    is_sel = (nm == self.active_site_name)
                    has_pre = bool(glob.glob(os.path.join(self.sites[nm], "LoggedReferences", "*chunk-mill-pattern-reference-001.png")))
                    col = "#00ff88" if is_sel else ("#00e5ff" if has_pre else "#ffd600")
                    self.ax1.plot(mx, my, "+", color=col, ms=15 if is_sel else 10, mew=2.0 if is_sel else 1.5)
                    self.ax1.plot(mx, my, "o", mfc="none", mec=col, ms=17 if is_sel else 12, mew=1.2)
                    self.ax1.text(mx + 20, my - 14, nm, color=col, fontsize=9.5 if is_sel else 8.5, fontweight="bold",
                                  bbox=dict(facecolor="#000000", alpha=0.6, edgecolor="none", pad=1.2))

        if xl is not None and xl != (0.0, 1.0):
            self.ax1.set_xlim(xl); self.ax1.set_ylim(yl)
        self.can1.draw_idle()

    def refresh_tab2(self):
        xl1, yl1 = (self.ax2_iflm.get_xlim(), self.ax2_iflm.get_ylim()) if self.ax2_iflm.images else (None, None)
        xl2, yl2 = (self.ax2_fib.get_xlim(), self.ax2_fib.get_ylim()) if self.ax2_fib.images else (None, None)
        self.ax2_iflm.clear(); self.ax2_fib.clear(); self.ax2_zprof.clear()
        for a in (self.ax2_iflm, self.ax2_fib, self.ax2_zprof):
            a.set_facecolor("#111111")

        ctx = self._get_active_iflm_context()
        if ctx is not None:
            imgs, u0, v0, iflm_px, w_px, h_px, lbl = ctx
            rgb = self.make_iflm_rgb(imgs["ch0"], imgs["ch1"], imgs["refl"])
            self.ax2_iflm.imshow(rgb)
            z_tag = "MIP" if self.chk_use_mip.isChecked() else f"Z={self.spn_zslice.value()}"
            self.ax2_iflm.set_title(f"iFLM {lbl} [{z_tag}] — {self.active_site_name}", color="white", fontsize=10)
            self.ax2_iflm.plot(u0, v0, "+", color="#00e5ff", ms=18, mew=1.8)
            self.ax2_iflm.plot(u0, v0, "o", mfc="none", mec="#00e5ff", ms=12, mew=1.2)
            if self.fib_img is not None and self.fib_meta is not None:
                H, W = self.fib_img.shape
                fw_px = (W * self.fib_meta["px_um"]) / iflm_px
                fh_px = (H * self.fib_meta["px_um"] / max(math.sin(math.radians(self.spn_alpha.value())), 0.05)) / iflm_px
                rx0, ry0 = u0 - fw_px / 2, v0 - fh_px / 2
                self.ax2_iflm.plot([rx0, rx0 + fw_px, rx0 + fw_px, rx0, rx0],
                                   [ry0, ry0, ry0 + fh_px, ry0 + fh_px, ry0],
                                   "--", color="#ffd600", lw=1.1, alpha=0.75)
            for i, (x, y) in enumerate(self.pts_left, 1):
                self.ax2_iflm.plot(x, y, "s", color="#ffd600", ms=7, mec="black")
                self.ax2_iflm.text(x + 3, y - 3, f"L{i}", color="#ffd600", fontsize=9, fontweight="bold")
            for tg in self.targets:
                tx, ty = tg["uv"]
                self.ax2_iflm.plot(tx, ty, "x", color="#00ff88", ms=10, mew=2)
                self.ax2_iflm.text(tx + 4, ty - 4, tg["label"], color="#00ff88", fontsize=9, fontweight="bold")
            if xl1 is None or xl1 == (0.0, 1.0):
                half_px = 60.0 / max(iflm_px, 1e-4)
                self.ax2_iflm.set_xlim(max(0, u0 - half_px), min(w_px, u0 + half_px))
                self.ax2_iflm.set_ylim(min(h_px, v0 + half_px), max(0, v0 - half_px))
            else:
                self.ax2_iflm.set_xlim(xl1); self.ax2_iflm.set_ylim(yl1)

        if self.fib_img is not None:
            warped = self.project_iflm_to_fib_physics()
            ov_fib = self.make_fib_overlay_rgb(self.fib_img, warped)
            self.ax2_fib.imshow(ov_fib)
            dz_now = self.spn_dz.value()
            f_base = os.path.basename(self.fib_path) if self.fib_path else self.cmb_fib_type.currentText()
            self.ax2_fib.set_title(
                f"FIB [{f_base[:42]}] (α={self.spn_alpha.value():.1f}°, Δz={dz_now:+.1f} µm)",
                color="white", fontsize=9.5,
            )
            if ctx is not None:
                fx0, fy0 = self.tile_uv_to_fib_xy0(ctx[1], ctx[2])
                zticks = [-4, -2, 0, 2, 4, 6, 8]
                ys_tick = [fy0 + self.dz_to_fib_dy_px(z) for z in zticks]
                self.ax2_fib.plot([fx0] * len(zticks), ys_tick, "-", color="#00e5ff", lw=1.4, alpha=0.85)
                for z, yt in zip(zticks, ys_tick):
                    self.ax2_fib.plot([fx0 - 5, fx0 + 5], [yt, yt], "-", color="#00e5ff", lw=1.1)
                    if z in (0, 4, 8):
                        self.ax2_fib.text(fx0 + 8, yt + 2, f"{z:+}µm", color="#00e5ff", fontsize=8)
                self.ax2_fib.plot(fx0, fy0 + self.dz_to_fib_dy_px(dz_now), "o", mfc="none", mec="#00ff88", ms=12, mew=2)

            for i, (x, y) in enumerate(self.pts_fib, 1):
                self.ax2_fib.plot(x, y, "s", color="#ffd600", ms=7, mec="black")
                self.ax2_fib.text(x + 5, y - 5, f"L{i}", color="#ffd600", fontsize=9, fontweight="bold")
            for tg in self.targets:
                fx0, fy0 = tg["fib_xy0"]
                if tg["dz_auto"] is not None:
                    fy_auto = fy0 + self.dz_to_fib_dy_px(tg["dz_auto"])
                    self.ax2_fib.plot(fx0, fy_auto, "*", color="#ff3d00", mec="white", ms=15, mew=0.9)
                    self.ax2_fib.text(fx0 + 10, fy_auto - 5, f"{tg['label']} AUTO-3D ({tg['dz_auto']:+.1f}µm)",
                                      color="#ff9e80", fontsize=8.5, fontweight="bold")
            if xl2 is not None and xl2 != (0.0, 1.0):
                self.ax2_fib.set_xlim(xl2); self.ax2_fib.set_ylim(yl2)
        else:
            self.ax2_fib.text(0.5, 0.5, f"No FIB image found for '{self.active_site_name}'",
                              color="#9ca3af", ha="center", va="center", transform=self.ax2_fib.transAxes, fontsize=10)

        if self.last_zprof is not None:
            zp = self.last_zprof
            if zp["refl"].max() > 0:
                self.ax2_zprof.plot(zp["z_um"], zp["refl"], color="#cbd5e1", lw=1.5, label="Refl (carbon plane = 0 µm)")
            if zp["ch0"].max() > 0:
                self.ax2_zprof.plot(zp["z_um"], zp["ch0"], color="#ff5252", lw=1.6, label=zp["ch0_lbl"])
            if zp["ch1"].max() > 0:
                self.ax2_zprof.plot(zp["z_um"], zp["ch1"], color="#69f0ae", lw=1.6, label=zp["ch1_lbl"])
            self.ax2_zprof.axvline(0.0, color="#cbd5e1", ls="--", lw=1.0)
            self.ax2_zprof.axvline(zp["dz_auto"], color="#ff9e80", ls="-", lw=1.6, label=f"Auto-3D Δz = {zp['dz_auto']:+.1f} µm ({zp['dom_ch']})")
            self.ax2_zprof.set_xlabel("Height Δz relative to local carbon plane (µm)", color="white", fontsize=8.5)
            self.ax2_zprof.tick_params(colors="white", labelsize=8)
            self.ax2_zprof.legend(loc="upper right", fontsize=8, facecolor="#222", labelcolor="white")
            self.ax2_zprof.set_title(f"81-Slice iFLM Z-Focus Profile ({zp['tile']})", color="white", fontsize=9)
        else:
            self.ax2_zprof.text(
                0.5, 0.5,
                "Click 'Extract 81-Slice Auto-3D Z-Height' (or click any parasite on the left iFLM crop) to compute Δz_auto & plot 3D Z-ruler on pre-milling FIB",
                color="#9ca3af", ha="center", va="center", transform=self.ax2_zprof.transAxes, fontsize=9,
            )
            self.ax2_zprof.set_xticks([]); self.ax2_zprof.set_yticks([])

        self.can2.draw_idle()

    def export_fib_png(self):
        site_tag = (self.active_site_name or "site").replace(" ", "_").replace("(", "").replace(")", "")
        out_p = os.path.join(os.environ.get("AQUILOS_GUI_HOME", os.path.expanduser("~/.aquilos_iflm_fib_gui")), f"FIB_premill_{site_tag}_dz{self.spn_dz.value():+.1f}um.png")
        self.fig2.savefig(out_p, dpi=180, facecolor="#111111")
        self.status.showMessage(f"Exported pre-milling FIB overlay -> {out_p}")


def main():
    app = QtWidgets.QApplication(sys.argv)
    default_proj = None
    proj = sys.argv[1] if len(sys.argv) > 1 else default_proj
    win = AquilosCorrelatorGUI(initial_project=proj)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
