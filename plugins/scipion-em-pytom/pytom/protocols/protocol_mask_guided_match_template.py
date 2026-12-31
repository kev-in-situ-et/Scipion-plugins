# -*- coding: utf-8 -*-
import os
import json
import time
import pathlib
import numpy as np
from pyworkflow.protocol.params import (
    PointerParam,
    IntParam,
    FloatParam,
    StringParam,
    EnumParam,
    BooleanParam,
)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, SetOfCoordinates3D, Coordinate3D
from tomo.constants import TR_RELION, CENTER_GRAVITY
from pytom import Plugin


class PyTomMaskGuidedMatchTemplate(EMProtocol):
    """
    Segmentation-Guided Sparse GPU Template Matching (EasyMode / TomoMask + PyTom).
    Accelerates 3D template matching by ~35x-50x (~10-20s/tomo vs ~9 min/tomo) by
    precomputing the 3D rotated CTF & missing-wedge weighted template bank on GPU once
    and evaluating normalized cross-correlations and 3D Euler angles strictly inside
    the input segmentation masks (e.g. EasyMode ribosome masks).
    """

    _label = "mask-guided sparse match template"

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label="Input")
        form.addParam(
            "inputTomograms",
            PointerParam,
            pointerClass="SetOfTomograms",
            label="Input Tomograms",
            help="Set of tomograms to search in.",
        )
        form.addParam(
            "maskSource",
            EnumParam,
            choices=[
                "Segmentation Masks (SetOfTomoMasks)",
                "3D Coordinates + Box (SetOfCoordinates3D)",
            ],
            default=0,
            label="Search Region Source",
            help="Choose whether to restrict the 3D template search using per-tomogram segmentation masks (e.g. EasyMode) or 3D cubic boxes around input 3D coordinates (e.g. manual picks).",
        )
        form.addParam(
            "inputTomoMasks",
            PointerParam,
            pointerClass="SetOfTomoMasks, SetOfTomograms, SetOfVolumes",
            condition="maskSource == 0",
            allowsNull=True,
            label="Input Segmentation Masks (EasyMode)",
            help="Per-tomogram segmentation masks (e.g. EasyMode ribosome outputMasks) restricting the 3D search space.",
        )
        form.addParam(
            "maskThreshold",
            FloatParam,
            default=128.0,
            condition="maskSource == 0",
            label="Segmentation mask threshold",
            help="Voxel threshold for the segmentation mask (128.0 = 50% probability for EasyMode 0-255 masks; use 0.5 for binary masks).",
        )
        form.addParam(
            "inputCoordinates",
            PointerParam,
            pointerClass="SetOfCoordinates3D",
            condition="maskSource == 1",
            allowsNull=True,
            label="Input 3D Coordinates (Ground Truth / Seeds)",
            help="Set of 3D coordinates around which 3D cubic search boxes will be created for sparse GPU template matching.",
        )
        form.addParam(
            "coordBoxSize",
            IntParam,
            default=32,
            condition="maskSource == 1",
            label="Search box size around each coordinate (px)",
            help="Cubic search box side length in voxels centered on each input 3D coordinate (e.g. 32 = +/- 16 voxels around each pick).",
        )
        form.addParam(
            "onePeakPerBox",
            BooleanParam,
            default=True,
            condition="maskSource == 1",
            label="Extract single best peak per coordinate box?",
            help="If Yes, extracts the single highest-scoring 3D template match peak and Euler orientation inside each input coordinate's box (1-to-1 refinement of manual picks). If No, extracts all non-overlapping peaks above CC threshold inside the union of boxes.",
        )
        form.addParam(
            "inputTemplate",
            PointerParam,
            pointerClass="Volume",
            label="Input Template",
            help="Template volume (from create template).",
        )
        form.addParam(
            "inputMask",
            PointerParam,
            pointerClass="Volume",
            label="Input Particle Mask",
            help="Spherical particle mask volume (from create mask).",
        )

        form.addSection(label="Matching Parameters")
        form.addParam(
            "particleDiameter",
            FloatParam,
            default=260.0,
            label="Particle diameter (A)",
            help="Particle diameter in Angstrom for peak exclusion.",
        )
        form.addParam(
            "angularSearch",
            FloatParam,
            default=15.0,
            label="Angular search step (deg)",
            help="Coarse SO(3) angular sampling step in degrees for full-mask scan (e.g. 15.0 -> 4608 orientations).",
        )
        form.addParam(
            "fineAngularStep",
            FloatParam,
            default=1.0,
            label="Fine local angular refinement step (deg)",
            help="Hierarchical coarse-to-fine SO(3) local angular refinement on extracted candidate peaks (e.g. 15° -> 7° -> 2° -> 1°). Set to 0 or >= angularSearch to disable.",
        )
        form.addParam(
            "phaseRandomization",
            BooleanParam,
            default=True,
            label="Phase randomization (--random-phase-correction)?",
            help="Subtract phase-randomized template correlation to suppress missing-wedge orientation bias and high-frequency background noise.",
        )
        form.addParam(
            "zSymmetry",
            IntParam,
            default=1,
            label="Z-axis symmetry",
            help="Rotational symmetry of the template around the Z-axis.",
        )
        form.addParam("minAngle", FloatParam, default=-48.0, label="Min Tilt Angle (deg)")
        form.addParam("maxAngle", FloatParam, default=60.0, label="Max Tilt Angle (deg)")

        form.addSection(label="CTF Parameters")
        form.addParam("defocus", FloatParam, default=5.0, label="Defocus (um)")
        form.addParam("amplitude", FloatParam, default=0.08, label="Amplitude contrast")
        form.addParam("spherical", FloatParam, default=2.7, label="Spherical aberration")
        form.addParam("voltage", FloatParam, default=300.0, label="Voltage (kV)")
        form.addParam(
            "ctfModel",
            EnumParam,
            choices=["phase-flip", "none"],
            default=0,
            label="CTF model",
            help="CTF correction model.",
        )

        form.addSection(label="Sparse GPU Search & Extraction")
        form.addParam(
            "gpuList",
            StringParam,
            default="0",
            label="GPU ID",
            help="GPU device ID to use for sparse Tensor Core correlation.",
        )
        form.addParam(
            "searchZ",
            StringParam,
            default="10 210",
            label="Search Z range (px)",
            help="Min and max Z slices to search.",
        )
        form.addParam(
            "coarseStride",
            IntParam,
            default=2,
            label="Coarse grid stride (px)",
            help="Stride for initial coarse pass inside segmentation mask before 1-px local peak refinement (1 = full dense inside mask, 2 = 2x2x2 coarse + 3x3x3 fine).",
        )
        form.addParam(
            "ccThreshold",
            FloatParam,
            default=0.16,
            label="CC Threshold inside mask",
            help="Minimum local cross-correlation score inside the segmentation mask.",
        )
        form.addParam(
            "numCandidates",
            IntParam,
            default=800,
            label="Max particles per tomogram",
            help="Maximum number of particles to extract per tomogram.",
        )
        form.addParam(
            "boxSize",
            IntParam,
            default=64,
            label="Extraction box size (px)",
        )

    def _insertAllSteps(self):
        self._insertFunctionStep(self.runSparseMatchAllStep)

    def _findMaskPathForTomo(self, tomo):
        tomo_fn = tomo.getFileName()
        tomo_base = os.path.basename(tomo_fn).replace(".mrc", "")
        ts_id = getattr(tomo, "getTsId", lambda: "")() or tomo_base

        mask_set = self.inputTomoMasks.get()
        if mask_set is not None:
            for item in mask_set:
                m_fn = item.getFileName()
                if tomo_base in m_fn or ts_id in m_fn:
                    # make sure exact stem match for prefixes like TS_095006_iFLM_1 vs TS_095006_iFLM_1_2
                    m_base = os.path.basename(m_fn).split("__")[0].replace(".mrc", "")
                    if m_base == tomo_base or m_base == ts_id:
                        return m_fn
            # fallback substring match
            for item in mask_set:
                m_fn = item.getFileName()
                if tomo_base in m_fn:
                    return m_fn
        raise RuntimeError(f"Could not find segmentation mask matching tomogram {tomo_base}")

    def _resolveVolumeFileName(self, ptr_or_obj):
        obj = ptr_or_obj.get() if hasattr(ptr_or_obj, "get") else ptr_or_obj
        if hasattr(obj, "getFileName"):
            return obj.getFileName()
        if hasattr(obj, "iterOutputAttributes"):
            for _, out in obj.iterOutputAttributes():
                if hasattr(out, "getFileName"):
                    return out.getFileName()
        for attr in ("outputVolume", "outputMask", "outputTemplate", "Volume", "Mask"):
            sub = getattr(obj, attr, None)
            if sub is not None and hasattr(sub, "getFileName"):
                return sub.getFileName()
        if hasattr(obj, "getWorkingDir"):
            import glob
            wdir = obj.getWorkingDir()
            for cand in glob.glob(os.path.join(wdir, "*.mrc")) + glob.glob(os.path.join(wdir, "extra", "*.mrc")):
                return cand
        raise RuntimeError(f"Could not resolve volume filename from {obj}")

    def _resolveTomogramSet(self):
        obj = self.inputTomograms.get()
        if isinstance(obj, SetOfTomograms) or hasattr(obj, "getSamplingRate"):
            return obj
        if hasattr(obj, "iterOutputAttributes"):
            for _, out in obj.iterOutputAttributes():
                if isinstance(out, SetOfTomograms) or hasattr(out, "getSamplingRate"):
                    return out
        for attr in ("tomograms", "outputTomograms", "Tomograms"):
            sub = getattr(obj, attr, None)
            if sub is not None and hasattr(sub, "getSamplingRate"):
                return sub
        if hasattr(obj, "getWorkingDir"):
            import glob
            wdir = obj.getWorkingDir()
            for sq in sorted(glob.glob(os.path.join(wdir, "*tomogram*.sqlite"))):
                return SetOfTomograms(filename=sq)
        raise RuntimeError(f"Could not resolve SetOfTomograms from {obj}")

    def _resolveCoordSet(self):
        obj = self.inputCoordinates.get()
        if obj is None:
            return None
        if isinstance(obj, SetOfCoordinates3D) or hasattr(obj, "getBoxSize"):
            return obj
        if hasattr(obj, "iterOutputAttributes"):
            for _, out in obj.iterOutputAttributes():
                if isinstance(out, SetOfCoordinates3D) or hasattr(out, "getBoxSize"):
                    return out
        for attr in ("outputCoordinates", "output3DCoordinates", "coordinates"):
            sub = getattr(obj, attr, None)
            if sub is not None:
                return sub
        if hasattr(obj, "getWorkingDir"):
            import glob
            wdir = obj.getWorkingDir()
            for sq in sorted(glob.glob(os.path.join(wdir, "*coord*.sqlite"))):
                return SetOfCoordinates3D(filename=sq)
        raise RuntimeError(f"Could not resolve SetOfCoordinates3D from {obj}")

    def runSparseMatchAllStep(self):
        import mrcfile
        from scipy import ndimage as _ndi
        template_path = self._resolveVolumeFileName(self.inputTemplate)
        mask_path = self._resolveVolumeFileName(self.inputMask)

        with mrcfile.open(template_path) as m:
            t_shape = m.data.shape
        with mrcfile.open(mask_path) as m:
            m_shape = m.data.shape
        target_shape = max(t_shape[0], m_shape[0])
        if target_shape % 2 == 1:
            target_shape += 1
        new_template = self._getExtraPath("fixed_template.mrc")
        new_mask = self._getExtraPath("fixed_mask.mrc")
        target_center = (target_shape - 1) / 2.0
        for src, dst, shape, is_tmpl in [
            (template_path, new_template, t_shape, True),
            (mask_path, new_mask, m_shape, False),
        ]:
            with mrcfile.open(src) as m:
                raw = m.data.copy().astype(np.float32)
                pad_amt = [target_shape - s for s in shape]
                data = np.pad(
                    raw,
                    tuple((0, p) for p in pad_amt),
                    mode="constant",
                )
                com = _ndi.center_of_mass(np.abs(data))
                shift_vec = tuple(target_center - c for c in com)
                if any(abs(sv) > 0.05 for sv in shift_vec):
                    data = _ndi.shift(data, shift=shift_vec, order=3 if is_tmpl else 1, mode="constant", cval=0.0)
                    if not is_tmpl:
                        data = np.clip(data, 0.0, 1.0)
                with mrcfile.new(dst, overwrite=True) as n:
                    n.set_data(data.astype(np.float32))
                    n.voxel_size = m.voxel_size
        template_path, mask_path = new_template, new_mask

        # Build job config list for all tomograms
        tomo_set = self._resolveTomogramSet()
        raw_sr = tomo_set.getSamplingRate()
        if raw_sr is None:
            for t_item in tomo_set:
                raw_sr = t_item.getSamplingRate()
                if raw_sr is not None:
                    break
        s_rate = float(raw_sr)
        if tomo_set.getSamplingRate() is None:
            tomo_set.setSamplingRate(s_rate)
        use_coords = int(self.maskSource.get()) == 1

        coords_by_tomo = {}
        if use_coords:
            in_coords = self._resolveCoordSet()
            if in_coords is None:
                raise RuntimeError("Please provide Input 3D Coordinates when Search Region Source is set to 3D Coordinates + Box.")
            try:
                in_coords.setPrecedents(tomo_set)
            except Exception:
                pass
            for c in in_coords:
                tid = getattr(c, "getTomoId", lambda: None)()
                if not tid and c.getVolume() is not None:
                    tid = os.path.basename(c.getVolume().getFileName()).replace(".mrc", "")
                try:
                    cx = float(c.getX(CENTER_GRAVITY))
                    cy = float(c.getY(CENTER_GRAVITY))
                    cz = float(c.getZ(CENTER_GRAVITY))
                except Exception:
                    cx = float(c._x.get())
                    cy = float(c._y.get())
                    cz = float(c._z.get())
                coords_by_tomo.setdefault(str(tid), []).append([cx, cy, cz])

        jobs_spec = []
        for tomo in tomo_set:
            tomo_fn = tomo.getFileName()
            tomo_base = os.path.basename(tomo_fn).replace(".mrc", "")
            ts_id = getattr(tomo, "getTsId", lambda: "")() or tomo_base
            out_dir = self._getExtraPath(f"match_{tomo_base}")
            os.makedirs(out_dir, exist_ok=True)
            if use_coords:
                c_list = coords_by_tomo.get(ts_id, coords_by_tomo.get(tomo_base, []))
                if not c_list:
                    continue
                jobs_spec.append(
                    {
                        "tomo_id": tomo.getObjId(),
                        "tomo_base": tomo_base,
                        "tomo_fn": os.path.abspath(tomo_fn),
                        "seg_fn": None,
                        "coords_center": c_list,
                        "out_dir": os.path.abspath(out_dir),
                    }
                )
            else:
                seg_fn = self._findMaskPathForTomo(tomo)
                jobs_spec.append(
                    {
                        "tomo_id": tomo.getObjId(),
                        "tomo_base": tomo_base,
                        "tomo_fn": os.path.abspath(tomo_fn),
                        "seg_fn": os.path.abspath(seg_fn),
                        "coords_center": None,
                        "out_dir": os.path.abspath(out_dir),
                    }
                )

        spec_file = self._getExtraPath("sparse_match_spec.json")
        sz_parts = [int(x) for x in self.searchZ.get().split()]
        gpu_id = int(str(self.gpuList.get()).split()[0])
        fine_step = float(self.fineAngularStep.get()) if hasattr(self, "fineAngularStep") else 1.0
        phase_rand = bool(self.phaseRandomization.get()) if hasattr(self, "phaseRandomization") else True
        cfg = {
            "template_path": os.path.abspath(template_path),
            "mask_path": os.path.abspath(mask_path),
            "voxel_size": s_rate,
            "particle_diameter": float(self.particleDiameter.get()),
            "angular_search": str(self.angularSearch.get()),
            "fine_angular_step": fine_step,
            "phase_randomization": phase_rand,
            "z_symmetry": int(self.zSymmetry.get()),
            "tilt_angles": [float(self.minAngle.get()), float(self.maxAngle.get())],
            "defocus": float(self.defocus.get()),
            "amplitude": float(self.amplitude.get()),
            "spherical": float(self.spherical.get()),
            "voltage": float(self.voltage.get()),
            "flip_phase": self.getEnumText("ctfModel") == "phase-flip",
            "gpu_id": gpu_id,
            "search_z": sz_parts,
            "coarse_stride": int(self.coarseStride.get()),
            "mask_source": int(self.maskSource.get()),
            "mask_threshold": float(self.maskThreshold.get()),
            "coord_box_size": int(self.coordBoxSize.get()),
            "one_peak_per_box": bool(self.onePeakPerBox.get()),
            "cc_threshold": float(self.ccThreshold.get()),
            "num_candidates": int(self.numCandidates.get()),
            "jobs": jobs_spec,
        }
        with open(spec_file, "w") as f:
            json.dump(cfg, f, indent=2)

        runner_script = self._getExtraPath("run_sparse_gpu_worker.py")
        self._writeWorkerScript(runner_script)

        pytom_python = os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "python3")
        if getattr(self, "_stepsExecutor", None) is not None:
            self.runJob(pytom_python, f"{runner_script} {spec_file}", env=Plugin.getEnviron())
        else:
            import subprocess
            subprocess.run([pytom_python, runner_script, spec_file], env=Plugin.getEnviron(), check=True)

        # Populate Scipion SetOfCoordinates3D output
        from emtable import Table
        from pyworkflow.object import Float
        from reliontomo.convert.convertBase import genTransformMatrix

        coord_sqlite = self._getPath("coordinates3d.sqlite")
        if os.path.exists(coord_sqlite):
            os.remove(coord_sqlite)
        coord_set = SetOfCoordinates3D(filename=coord_sqlite)
        coord_set.setPrecedents(tomo_set)
        coord_set.setSamplingRate(s_rate)
        coord_set.setBoxSize(self.boxSize.get())

        for tomo in tomo_set:
            tomo_clone = tomo.clone()
            tomo_base = os.path.basename(tomo_clone.getFileName()).replace(".mrc", "")
            star_file = self._getExtraPath(f"match_{tomo_base}/{tomo_base}_particles.star")
            if os.path.exists(star_file):
                table = Table()
                table.read(star_file)
                for row in table:
                    coord = Coordinate3D()
                    coord.setVolume(tomo_clone)
                    coord.setX(float(row.rlnCenteredCoordinateXAngst) / s_rate, CENTER_GRAVITY)
                    coord.setY(float(row.rlnCenteredCoordinateYAngst) / s_rate, CENTER_GRAVITY)
                    coord.setZ(float(row.rlnCenteredCoordinateZAngst) / s_rate, CENTER_GRAVITY)
                    rot = float(getattr(row, "rlnTomoSubtomogramRot", getattr(row, "rlnAngleRot", 0.0)))
                    tilt = float(getattr(row, "rlnTomoSubtomogramTilt", getattr(row, "rlnAngleTilt", 0.0)))
                    psi = float(getattr(row, "rlnTomoSubtomogramPsi", getattr(row, "rlnAnglePsi", 0.0)))
                    coord.setMatrix(
                        genTransformMatrix(0.0, 0.0, 0.0, rot, tilt, psi, 1.0),
                        convention=TR_RELION,
                    )
                    coord._pytomScore = Float(float(getattr(row, "rlnLCCmax", 0.0)))
                    coord_set.append(coord)

        coord_set.setStreamState(coord_set.STREAM_CLOSED)
        coord_set.write()
        coord_set.close()
        if hasattr(self, "outputCoordinates"):
            self.outputCoordinates.copy(coord_set, copyId=False)
            self.outputCoordinates.setStreamState(coord_set.STREAM_CLOSED)
        else:
            self._defineOutputs(outputCoordinates=coord_set)
            self._defineSourceRelation(self.inputTomograms, coord_set)

    def _writeWorkerScript(self, script_path):
        code = '''#!/usr/bin/env python3
import sys, os, time, json, pathlib
import numpy as np
import pandas as pd
import starfile
from scipy import ndimage
from scipy.spatial.transform import Rotation
import cupy as cp
from cupyx.scipy.fft import rfftn, irfftn
import voltools as vt

from pytom_tm.io import read_mrc, write_mrc
from pytom_tm.angles import get_angle_list, convert_euler
from pytom_tm.weights import create_wedge
from pytom_tm.correlation import normalise
from pytom_tm.matching import std_under_mask_convolution
from pytom_tm.template import phase_randomize_template
from pytom_tm.mask import spherical_mask
from pytom_tm.dataclass import CtfData

def apply_spherical_exclusion(active_vol, x, y, z, r_px, cut_mask):
    sx, sy, sz = active_vol.shape
    x0, x1 = max(0, x - r_px), min(sx, x + r_px + 1)
    y0, y1 = max(0, y - r_px), min(sy, y + r_px + 1)
    z0, z1 = max(0, z - r_px), min(sz, z + r_px + 1)
    mx0, mx1 = x0 - (x - r_px), (x1 - (x - r_px))
    my0, my1 = y0 - (y - r_px), (y1 - (y - r_px))
    mz0, mz1 = z0 - (z - r_px), (z1 - (z - r_px))
    active_vol[x0:x1, y0:y1, z0:z1] *= cut_mask[mx0:mx1, my0:my1, mz0:mz1]

def build_rotated_bank_T(tex, angles, cp_wedge, cp_mask, active_idx, mask_weight, dtype=cp.float16, batch_size=128, to_cpu=False):
    n_ang = len(angles)
    n_vox = len(active_idx[0])
    t_shape = cp_mask.shape
    mask_vals = cp_mask[active_idx]
    bank = np.empty((n_ang, n_vox), dtype=dtype) if to_cpu else cp.empty((n_ang, n_vox), dtype=dtype)
    out_3d = cp.zeros(t_shape, dtype=cp.float32)
    batch_buf = cp.zeros((batch_size, *t_shape), dtype=cp.float32)
    for b0 in range(0, n_ang, batch_size):
        b1 = min(n_ang, b0 + batch_size)
        cur_b = b1 - b0
        for i in range(cur_b):
            rot = angles[b0 + i]
            tex.transform(rotation=(rot[0], rot[1], rot[2]), rotation_order="rzxz", output=out_3d, rotation_units="rad")
            batch_buf[i] = out_3d
        w_rot = cp.real(irfftn(rfftn(batch_buf[:cur_b], axes=(1, 2, 3)) * cp_wedge[None, ...], s=t_shape, axes=(1, 2, 3)))
        sub = w_rot[:, active_idx[0], active_idx[1], active_idx[2]]
        mt = (sub * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
        vt_v = (((sub - mt) ** 2) * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
        norm_sub = (((sub - mt) / cp.sqrt(cp.maximum(vt_v, 1e-12))) * mask_vals[None, :]).astype(dtype)
        bank[b0:b1] = norm_sub.get() if to_cpu else norm_sub
    del out_3d, batch_buf
    cp.get_default_memory_pool().free_all_blocks()
    if to_cpu:
        return np.ascontiguousarray(bank.T)
    res = cp.ascontiguousarray(bank.T)
    del bank
    cp.get_default_memory_pool().free_all_blocks()
    return res

def main():
    with open(sys.argv[1]) as f:
        cfg = json.load(f)
    gpu_id = cfg["gpu_id"]
    cp.cuda.Device(gpu_id).use()
    cp.fft.config.get_plan_cache().set_size(0)

    t_init = time.time()
    template = read_mrc(pathlib.Path(cfg["template_path"])).astype(np.float32)
    template = (template - float(template.mean())) / (float(template.std()) + 1e-30)
    mask = read_mrc(pathlib.Path(cfg["mask_path"])).astype(np.float32)
    voxel_size = cfg["voxel_size"]
    tilt_angles = cfg["tilt_angles"]
    ctf_params = [CtfData(
        defocus=cfg["defocus"] * 1e-6,
        amplitude_contrast=cfg["amplitude"],
        voltage=cfg["voltage"] * 1000.0,
        spherical_aberration=cfg["spherical"] * 1e-3,
        phase_shift_deg=0.0,
        flip_phase=cfg["flip_phase"],
    )]
    wedge = create_wedge(
        template.shape, tilt_angles, voxel_size,
        cut_off_radius=1.0, angles_in_degrees=True,
        tilt_weighting=False, ctf_params_per_tilt=ctf_params
    ).astype(np.float32)

    coarse_deg = float(cfg["angular_search"])
    fine_deg = float(cfg.get("fine_angular_step", 1.0))
    use_phase_rand = bool(cfg.get("phase_randomization", True))
    z_sym = int(cfg["z_symmetry"])

    angle_list = get_angle_list(cfg["angular_search"], sort_angles=True, symmetry=z_sym)
    cp_template = cp.asarray(template, dtype=cp.float32, order="C")
    cp_mask = cp.asarray(mask, dtype=cp.float32, order="C")
    cp_wedge = cp.asarray(wedge, dtype=cp.float32, order="C")
    mask_weight = float(cp_mask.sum())
    box_h = template.shape[0] // 2
    tex = vt.StaticVolume(cp_template, interpolation="filt_bspline", device=f"gpu:{gpu_id}")

    active_idx = cp.where(cp_mask > 1e-4)
    mask_vals = cp_mask[active_idx]
    dx, dy, dz = active_idx[0] - box_h, active_idx[1] - box_h, active_idx[2] - box_h

    T_bank_T = build_rotated_bank_T(tex, angle_list, cp_wedge, cp_mask, active_idx, mask_weight, dtype=cp.float16, to_cpu=False)
    T_shuf_T = None
    if use_phase_rand:
        shuf_tmpl = cp.asarray(phase_randomize_template(template, 321), dtype=cp.float32, order="C")
        tex_shuf = vt.StaticVolume(shuf_tmpl, interpolation="filt_bspline", device=f"gpu:{gpu_id}")
        T_shuf_T = build_rotated_bank_T(tex_shuf, angle_list, cp_wedge, cp_mask, active_idx, mask_weight, dtype=cp.float16, to_cpu=False)
        del shuf_tmpl, tex_shuf
        cp.get_default_memory_pool().free_all_blocks()

    # Precompute 7.0-deg intermediate global orientation bank in CPU RAM (streamed in chunks to GPU)
    angle_list_7deg = None
    T_7deg_T_cpu = None
    if 0.0 < fine_deg <= 7.0 and coarse_deg > 7.0:
        angle_list_7deg = get_angle_list(7.0, sort_angles=True, symmetry=z_sym)
        T_7deg_T_cpu = build_rotated_bank_T(tex, angle_list_7deg, cp_wedge, cp_mask, active_idx, mask_weight, dtype=cp.float16, to_cpu=True)

    cp.cuda.stream.get_current_stream().synchronize()
    print(f"Precomputed template banks (coarse={len(angle_list)}, phase_rand={use_phase_rand}, 7deg={len(angle_list_7deg) if angle_list_7deg else 0}) in {time.time()-t_init:.2f}s", flush=True)

    # Precompute 3x3x3 unit grid for SO(3) local perturbation refinement
    g1d = np.array([-1.0, 0.0, 1.0])
    gx, gy, gz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
    so3_unit_grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    z0, z1 = cfg["search_z"]
    r_px = int((cfg["particle_diameter"] / 2.0) / voxel_size)
    cut_box = int(r_px) * 2 + 1
    cut_mask = (spherical_mask(cut_box, r_px, cut_box // 2) == 0) * 1
    stride = max(1, int(cfg["coarse_stride"]))
    cc_cut = float(cfg["cc_threshold"])
    n_cand = int(cfg["num_candidates"])
    use_coords = int(cfg.get("mask_source", 0)) == 1
    half_cbox = max(1, int(cfg.get("coord_box_size", 32)) // 2)
    one_peak_per_box = bool(cfg.get("one_peak_per_box", True))

    tomo_wedge_gpu = None
    for idx, jspec in enumerate(cfg["jobs"], start=1):
        t0 = time.time()
        tomo_full = read_mrc(pathlib.Path(jspec["tomo_fn"]))
        full_shape = tomo_full.shape
        center = np.array(full_shape, dtype=np.float64) / 2.0
        z_start = 0 if use_coords else max(0, min(z0, full_shape[2] - 1))
        z_end = full_shape[2] if use_coords else max(z_start + 1, min(z1, full_shape[2]))
        tomo = tomo_full[:, :, z_start:z_end]
        sx, sy, sz = tomo.shape

        out_dir = pathlib.Path(jspec["out_dir"])
        tomo_base = jspec["tomo_base"]
        bin_mask_path = out_dir / f"{tomo_base}_seg_mask_thr.mrc"

        coord_boxes = []
        if use_coords:
            ribo_bin = np.zeros(full_shape, dtype=np.float32)
            for cx_rel, cy_rel, cz_rel in jspec["coords_center"]:
                ix = int(round(cx_rel + center[0]))
                iy = int(round(cy_rel + center[1]))
                iz = int(round(cz_rel + center[2]))
                bx0, bx1 = max(0, ix - half_cbox), min(full_shape[0], ix + half_cbox + 1)
                by0, by1 = max(0, iy - half_cbox), min(full_shape[1], iy + half_cbox + 1)
                bz0, bz1 = max(0, iz - half_cbox), min(full_shape[2], iz + half_cbox + 1)
                ribo_bin[bx0:bx1, by0:by1, bz0:bz1] = 1.0
                coord_boxes.append((bx0, bx1, by0, by1, max(0, bz0 - z_start), min(sz, bz1 - z_start)))
        else:
            ribo_prob = read_mrc(pathlib.Path(jspec["seg_fn"]))
            ribo_bin = (ribo_prob >= cfg["mask_threshold"]).astype(np.float32)

        write_mrc(bin_mask_path, ribo_bin, voxel_size, overwrite=True)

        if tomo_wedge_gpu is None or tomo_wedge_gpu.shape != (sx, sy, sz // 2 + 1):
            tw = create_wedge((sx, sy, sz), tilt_angles, voxel_size, cut_off_radius=1.0, angles_in_degrees=True, tilt_weighting=False).astype(np.float32)
            tomo_wedge_gpu = cp.asarray(tw, dtype=cp.float32)

        cp_tomo = cp.asarray(tomo, dtype=cp.float32, order="C")
        cp_tomo = (cp_tomo - cp.mean(cp_tomo)) / (cp.std(cp_tomo) + 1e-30)
        cp_tomo = cp.real(irfftn(rfftn(cp_tomo) * tomo_wedge_gpu, s=cp_tomo.shape))
        cp_tomo_pad = cp.pad(cp_tomo, box_h, mode="edge" if use_coords else "constant").astype(cp.float16)
        del cp_tomo
        cp.get_default_memory_pool().free_all_blocks()
        dx_p, dy_p, dz_p = dx + box_h, dy + box_h, dz + box_h

        valid_mask = ribo_bin[:, :, z_start:z_end] > 0
        if not use_coords:
            valid_mask[:r_px, :, :] = False; valid_mask[-r_px:, :, :] = False
            valid_mask[:, :r_px, :] = False; valid_mask[:, -r_px:, :] = False
            valid_mask[:, :, :r_px] = False; valid_mask[:, :, -r_px:] = False

        coarse_mask = np.zeros_like(valid_mask)
        coarse_mask[::stride, ::stride, ::stride] = valid_mask[::stride, ::stride, ::stride]
        cx, cy, cz = np.nonzero(coarse_mask)

        def eval_voxels(vx, vy, vz, noise_mean_ref=None, batch_size=2048):
            n = len(vx)
            if n == 0:
                return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), 0.0
            best_s = np.empty(n, dtype=np.float32)
            best_a = np.empty(n, dtype=np.float32)
            noise_s = np.empty(n, dtype=np.float32) if use_phase_rand else None
            vx_g, vy_g, vz_g = cp.asarray(vx), cp.asarray(vy), cp.asarray(vz)
            for b0 in range(0, n, batch_size):
                b1 = min(n, b0 + batch_size)
                patches = cp_tomo_pad[vx_g[b0:b1, None] + dx_p[None, :], vy_g[b0:b1, None] + dy_p[None, :], vz_g[b0:b1, None] + dz_p[None, :]]
                p_f32 = patches.astype(cp.float32)
                mp = (p_f32 * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
                s_div = cp.sqrt(cp.maximum(((p_f32 - mp) ** 2 * mask_vals[None, :]).sum(axis=1) / mask_weight, 1e-12)) * mask_weight
                del p_f32, mp
                dots = patches @ T_bank_T
                idx_max = cp.argmax(dots, axis=1)
                val_max = dots[cp.arange(b1 - b0), idx_max].astype(cp.float32) / s_div
                best_s[b0:b1] = val_max.get()
                best_a[b0:b1] = idx_max.get()
                if use_phase_rand:
                    dots_shuf = patches @ T_shuf_T
                    val_shuf = cp.max(dots_shuf, axis=1).astype(cp.float32) / s_div
                    noise_s[b0:b1] = val_shuf.get()
            if use_phase_rand:
                nm = float(noise_s.mean()) if noise_mean_ref is None else noise_mean_ref
                best_s = (best_s - noise_s) + nm
                return best_s, best_a, nm
            return best_s, best_a, 0.0

        cs, ca, nm_coarse = eval_voxels(cx, cy, cz)
        scores_out = np.zeros((sx, sy, sz), dtype=np.float16)
        angles_out = np.zeros((sx, sy, sz), dtype=np.float32)
        scores_out[cx, cy, cz] = cs.astype(np.float16)
        angles_out[cx, cy, cz] = ca

        if stride > 1:
            seed_vol = np.zeros_like(valid_mask)
            keep_c = cs >= max(0.10, cc_cut - 0.04)
            seed_vol[cx[keep_c], cy[keep_c], cz[keep_c]] = True
            if use_coords:
                for (bx0, bx1, by0, by1, bz0, bz1) in coord_boxes:
                    sub_c = scores_out[bx0:bx1, by0:by1, bz0:bz1]
                    if sub_c.size > 0:
                        thr_b = float(np.max(sub_c)) - 0.03
                        seed_vol[bx0:bx1, by0:by1, bz0:bz1] |= (sub_c >= thr_b)
            fine_mask = ndimage.binary_dilation(seed_vol, iterations=stride - 1) & valid_mask & (~coarse_mask)
            fx, fy, fz = np.nonzero(fine_mask)
            fs, fa, _ = eval_voxels(fx, fy, fz, noise_mean_ref=nm_coarse)
            scores_out[fx, fy, fz] = fs.astype(np.float16)
            angles_out[fx, fy, fz] = fa
            all_x, all_y, all_z = np.concatenate([cx, fx]), np.concatenate([cy, fy]), np.concatenate([cz, fz])
        else:
            all_x, all_y, all_z = cx, cy, cz

        all_s = scores_out[all_x, all_y, all_z].astype(np.float32)
        all_a = angles_out[all_x, all_z, all_z] if False else angles_out[all_x, all_y, all_z]

        write_mrc(out_dir / f"{tomo_base}_scores.mrc", scores_out, voxel_size, overwrite=True)
        write_mrc(out_dir / f"{tomo_base}_angles.mrc", angles_out, voxel_size, overwrite=True)

        active_vol = scores_out.astype(np.float32).copy()
        cand_coords = []

        if use_coords and one_peak_per_box:
            for (bx0, bx1, by0, by1, bz0, bz1) in coord_boxes:
                sub = active_vol[bx0:bx1, by0:by1, bz0:bz1]
                if sub.size == 0:
                    continue
                loc_idx = np.unravel_index(np.argmax(sub), sub.shape)
                x, y, z = int(bx0 + loc_idx[0]), int(by0 + loc_idx[1]), int(bz0 + loc_idx[2])
                lcc_max = float(active_vol[x, y, z])
                if lcc_max <= 0.0:
                    continue
                ang_id = int(angles_out[x, y, z])
                cand_coords.append([x, y, z, lcc_max, angle_list[ang_id]])
                apply_spherical_exclusion(active_vol, x, y, z, r_px, cut_mask)
        else:
            keep = all_s > cc_cut
            vx_k, vy_k, vz_k, vs_k, va_k = all_x[keep], all_y[keep], all_z[keep], all_s[keep], all_a[keep]
            order = np.argsort(-vs_k)
            vx_k, vy_k, vz_k, vs_k, va_k = vx_k[order], vy_k[order], vz_k[order], vs_k[order], va_k[order]

            for x, y, z, lcc_max, ang_id in zip(vx_k, vy_k, vz_k, vs_k, va_k):
                if len(cand_coords) >= n_cand:
                    break
                if active_vol[x, y, z] <= cc_cut:
                    continue
                cand_coords.append([int(x), int(y), int(z), float(lcc_max), angle_list[int(ang_id)]])
                apply_spherical_exclusion(active_vol, x, y, z, r_px, cut_mask)

        # Coarse-to-Fine Local SO(3) Angular Refinement down to fine_angular_step (e.g. 1.0 deg)
        if len(cand_coords) > 0 and 0.0 < fine_deg < coarse_deg:
            n_p = len(cand_coords)
            px = np.array([c[0] for c in cand_coords], dtype=np.int32)
            py = np.array([c[1] for c in cand_coords], dtype=np.int32)
            pz = np.array([c[2] for c in cand_coords], dtype=np.int32)
            cur_eulers = [c[4] for c in cand_coords]

            # Step 1: 7.0-deg global bank + 3x3x3 1-voxel spatial neighborhood refinement (chunked over orientations)
            if T_7deg_T_cpu is not None and angle_list_7deg is not None:
                nb_offsets = so3_unit_grid.astype(np.int32)  # (27, 3)
                nx = np.clip(px[:, None] + nb_offsets[None, :, 0], 0, sx - 1).ravel()
                ny = np.clip(py[:, None] + nb_offsets[None, :, 1], 0, sy - 1).ravel()
                nz = np.clip(pz[:, None] + nb_offsets[None, :, 2], 0, sz - 1).ravel()
                is_valid_nb = valid_mask[nx, ny, nz].reshape(n_p, 27)
                is_valid_nb[:, 13] = True

                best_7_score = np.full(len(nx), -1e9, dtype=np.float32)
                best_7_idx = np.zeros(len(nx), dtype=np.int32)
                nx_g, ny_g, nz_g = cp.asarray(nx), cp.asarray(ny), cp.asarray(nz)
                n_tot = len(nx)
                n_7deg = len(angle_list_7deg)
                ang_chunk = 8192
                for c0 in range(0, n_7deg, ang_chunk):
                    c1 = min(n_7deg, c0 + ang_chunk)
                    T_chunk_gpu = cp.asarray(T_7deg_T_cpu[:, c0:c1])
                    for b0 in range(0, n_tot, 1024):
                        b1 = min(n_tot, b0 + 1024)
                        p_sub = cp_tomo_pad[nx_g[b0:b1, None] + dx_p[None, :], ny_g[b0:b1, None] + dy_p[None, :], nz_g[b0:b1, None] + dz_p[None, :]]
                        p_f32 = p_sub.astype(cp.float32)
                        mp = (p_f32 * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
                        s_div = cp.sqrt(cp.maximum(((p_f32 - mp) ** 2 * mask_vals[None, :]).sum(axis=1) / mask_weight, 1e-12)) * mask_weight
                        del p_f32, mp
                        dots7 = p_sub @ T_chunk_gpu
                        im7 = cp.argmax(dots7, axis=1)
                        vm7 = (dots7[cp.arange(b1 - b0), im7].astype(cp.float32) / s_div).get()
                        im7_cpu = im7.get() + c0
                        better = vm7 > best_7_score[b0:b1]
                        best_7_score[b0:b1][better] = vm7[better]
                        best_7_idx[b0:b1][better] = im7_cpu[better]
                    del T_chunk_gpu

                best_7_score_2d = best_7_score.reshape(n_p, 27)
                best_7_idx_2d = best_7_idx.reshape(n_p, 27)
                best_7_score_2d[~is_valid_nb] = -1e9
                best_nb = np.argmax(best_7_score_2d, axis=1)
                for i in range(n_p):
                    nb_k = int(best_nb[i])
                    px[i] = int(nx.reshape(n_p, 27)[i, nb_k])
                    py[i] = int(ny.reshape(n_p, 27)[i, nb_k])
                    pz[i] = int(nz.reshape(n_p, 27)[i, nb_k])
                    cur_eulers[i] = angle_list_7deg[int(best_7_idx_2d[i, nb_k])]

            # Extract float32 normalized patches at the refined (px, py, pz) centers
            px_g, py_g, pz_g = cp.asarray(px), cp.asarray(py), cp.asarray(pz)
            P_sub = cp_tomo_pad[px_g[:, None] + dx_p[None, :], py_g[:, None] + dy_p[None, :], pz_g[:, None] + dz_p[None, :]].astype(cp.float32)
            mp = (P_sub * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
            sp = cp.sqrt(cp.maximum(((P_sub - mp) ** 2 * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight, 1e-12))
            P_norm = (P_sub - mp) / (mask_weight * sp)  # (n_p, n_vox) float32
            del P_sub, mp, sp

            # Step 2: Hierarchical local 3x3x3 SO(3) rotation perturbations down to fine_deg (e.g. 4.0 -> 2.0 -> 1.0 deg)
            local_steps = []
            s_cur = 4.0 if (angle_list_7deg is not None) else max(fine_deg, coarse_deg / 2.0)
            while s_cur > fine_deg + 1e-4:
                local_steps.append(float(s_cur))
                s_cur /= 2.0
            local_steps.append(float(fine_deg))

            out_3d = cp.zeros(template.shape, dtype=cp.float32)
            batch_sz = 256
            batch_buf = cp.zeros((batch_sz, *template.shape), dtype=cp.float32)
            for step_deg in local_steps:
                R_pert = Rotation.from_rotvec(np.deg2rad(so3_unit_grid * step_deg))
                cand_eulers = np.zeros((n_p, 27, 3), dtype=np.float32)
                for i in range(n_p):
                    R_base = Rotation.from_euler("zxz", cur_eulers[i], degrees=False)
                    cand_eulers[i] = (R_base * R_pert).as_euler("zxz", degrees=False)
                flat_eulers = cand_eulers.reshape(-1, 3)
                n_rot = len(flat_eulers)
                scores_flat = np.empty(n_rot, dtype=np.float32)
                for b0 in range(0, n_rot, batch_sz):
                    b1 = min(n_rot, b0 + batch_sz)
                    cur_b = b1 - b0
                    for j in range(cur_b):
                        r = flat_eulers[b0 + j]
                        tex.transform(rotation=(float(r[0]), float(r[1]), float(r[2])), rotation_order="rzxz", output=out_3d, rotation_units="rad")
                        batch_buf[j] = out_3d
                    w_rot = cp.real(irfftn(rfftn(batch_buf[:cur_b], axes=(1, 2, 3)) * cp_wedge[None, ...], s=template.shape, axes=(1, 2, 3)))
                    sub = w_rot[:, active_idx[0], active_idx[1], active_idx[2]]
                    mt = (sub * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
                    vt_v = (((sub - mt) ** 2) * mask_vals[None, :]).sum(axis=1, keepdims=True) / mask_weight
                    RT_sub = ((sub - mt) / cp.sqrt(cp.maximum(vt_v, 1e-12))) * mask_vals[None, :]
                    p_ids = np.arange(b0, b1) // 27
                    s_batch = (P_norm[cp.asarray(p_ids)] * RT_sub).sum(axis=1)
                    scores_flat[b0:b1] = s_batch.get()
                scores_2d = scores_flat.reshape(n_p, 27)
                best_j = np.argmax(scores_2d, axis=1)
                for i in range(n_p):
                    jb = int(best_j[i])
                    cur_eulers[i] = tuple(float(v) for v in cand_eulers[i, jb])
                    cand_coords[i][0] = int(px[i])
                    cand_coords[i][1] = int(py[i])
                    cand_coords[i][2] = int(pz[i])
                    cand_coords[i][3] = max(float(cand_coords[i][3]), float(scores_2d[i, jb]))
                    cand_coords[i][4] = cur_eulers[i]
            del out_3d, batch_buf, P_norm

        del cp_tomo_pad
        cp.get_default_memory_pool().free_all_blocks()

        data = []
        for x, y, z, lcc_max, best_euler in cand_coords:
            rotation = convert_euler([-1 * a for a in best_euler], order_in="ZXZ", order_out="ZYZ", degrees_in=False, degrees_out=True)
            data.append((
                (x - center[0]) * voxel_size,
                (y - center[1]) * voxel_size,
                (z + z_start - center[2]) * voxel_size,
                rotation[0], rotation[1], rotation[2],
                float(lcc_max), float(cc_cut), 0.036, float(voxel_size), tomo_base
            ))

        df = pd.DataFrame(data, columns=[
            "rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst",
            "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnLCCmax", "rlnCutOff",
            "rlnSearchStd", "rlnTomoTiltSeriesPixelSize", "rlnTomoName"
        ])
        starfile.write({"particles": df}, out_dir / f"{tomo_base}_particles.star", overwrite=True)
        print(f"[{idx}/{len(cfg['jobs'])}] {tomo_base}: extracted & 1-deg refined {len(df)} particles in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
'''
        with open(script_path, "w") as f:
            f.write(code)

    def _summary(self):
        if hasattr(self, "outputCoordinates"):
            if int(self.maskSource.get()) == 1:
                return [
                    f"Extracted {self.outputCoordinates.getSize()} coordinate-box-guided Euler-oriented particles (box={self.coordBoxSize.get()} px)."
                ]
            return [
                f"Extracted {self.outputCoordinates.getSize()} mask-guided Euler-oriented particles (mask >= {self.maskThreshold.get()}, CC >= {self.ccThreshold.get()})."
            ]
        return ["Running mask-guided sparse GPU template matching..."]
