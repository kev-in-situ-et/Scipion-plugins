# **************************************************************************
#
# Authors:     Kevin
#
# Scipion - Molecular Modeling and Cryo-EM Reconstruction Platform
#
# **************************************************************************

import os
import sys
import glob
import numpy as np
import mrcfile
from scipy import ndimage

from pyworkflow.protocol.params import (PointerParam, IntParam, BooleanParam, StringParam, FloatParam)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, SetOfTomoMasks, TomoMask
from .. import Plugin


DEFAULT_CLASSES = [
    {"name": "membrane", "class_id": 1, "offset": 1000, "min_voxels": 500, "color": "dodgerblue", "is_membrane": True},
    {"name": "microtubule", "class_id": 2, "offset": 2000, "min_voxels": 50, "color": "springgreen", "is_filament": True},
    {"name": "intermediate_filament", "class_id": 3, "offset": 3000, "min_voxels": 40, "color": "coral", "is_filament": True},
    {"name": "actin", "class_id": 4, "offset": 4000, "min_voxels": 40, "color": "orchid", "is_filament": True},
    {"name": "ribosome", "class_id": 5, "offset": 5000, "min_voxels": 50, "color": "gold", "is_filament": False}
]


class ProtEasymodeSplitPieces(EMProtocol):
    """
    Protocol to split consolidated multi-label segmentation masks OR standalone
    single-class probability masks (intermediate filaments, microtubules, ribosomes, etc.)
    into discrete, density-separated pieces and generate interactive ChimeraX inspection scripts.

    Enables clicking and hiding false-positive segments directly in 3D.
    """
    _label = 'split multi-label mask into pieces'
    _possibleOutputs = {
        'splitPieces': SetOfTomoMasks
    }

    @classmethod
    def getClassLabel(cls, prependPackageName=True):
        label = cls.__dict__.get('_label', cls.__name__)
        return f"easymode - {label}" if prependPackageName else label

    def _defineParams(self, form):
        form.addSection('Input')
        form.addParam('inputMasks', PointerParam,
                      pointerClass='SetOfTomoMasks,SetOfTomograms,EMSet',
                      label='Segmentation Masks (Multi-Label or Single-Class)', important=True,
                      help='Select either consolidated multi-label masks (from easymode - merge multi-class masks) '
                           'OR a single-class segmentation mask set (e.g. from EasyMode intermediate filaments, microtubules, ribosomes, actin, or MemBrain).')

        form.addSection('Piece Splitting & ChimeraX')
        form.addParam('threshold', FloatParam, default=0.20,
                      label='Binarization Threshold (0.0 - 1.0)',
                      help='Probability cutoff for single-class masks (default 0.20 preserves thin filament bridges and faint polymers). '
                           'Ignored for pre-merged multi-label volumes.')
        form.addParam('maxPiecesPerClass', IntParam, default=300,
                      label='Max Tracked Pieces Per Class',
                      help='Maximum number of largest connected pieces to track individually per biological class.')
        form.addParam('exportChimeraX', BooleanParam, default=True,
                      label='Generate ChimeraX Inspection Script (.cxc)?',
                      help='Generates a .cxc script that loads split pieces as colored 3D submodels for clicking/hiding.')
        form.addParam('dropPieces', StringParam, default='',
                      label='Specific Piece IDs to Drop',
                      help='Optional: Comma-separated list of piece IDs to drop permanently (e.g. "2014, 3005").')

    def _insertAllSteps(self):
        self._insertFunctionStep('splitPiecesStep')
        self._insertFunctionStep('createOutputStep')

    def splitPiecesStep(self):
        in_obj = self.inputMasks.get()
        if isinstance(in_obj, EMProtocol):
            if hasattr(in_obj, 'mergedMultilabel') and in_obj.mergedMultilabel.hasValue():
                in_masks = in_obj.mergedMultilabel.get()
            elif hasattr(in_obj, 'outputMasks') and in_obj.outputMasks.hasValue():
                in_masks = in_obj.outputMasks.get()
            elif hasattr(in_obj, 'tomoMasks') and in_obj.tomoMasks.hasValue():
                in_masks = in_obj.tomoMasks.get()
            else:
                extra = in_obj._getExtraPath()
                mrc_files = sorted(glob.glob(os.path.join(extra, "**", "*_merged_multilabel.mrc"), recursive=True))
                class MockItem:
                    def __init__(self, fn): self._fn = fn
                    def getFileName(self): return self._fn
                in_masks = [MockItem(f) for f in mrc_files]
        else:
            in_masks = in_obj

        out_split_dir = self._getExtraPath('split_pieces')
        out_cxc_dir = self._getExtraPath('chimerax_scripts')
        os.makedirs(out_split_dir, exist_ok=True)
        os.makedirs(out_cxc_dir, exist_ok=True)

        max_pieces = self.maxPiecesPerClass.get()
        threshold = self.threshold.get() if hasattr(self, 'threshold') else 0.20
        drop_str = self.dropPieces.get().strip()
        drop_set = {int(x.strip()) for x in drop_str.split(',') if x.strip().isdigit()} if drop_str else set()

        struct_6 = ndimage.generate_binary_structure(3, 1)
        struct_18 = ndimage.generate_binary_structure(3, 2)

        total_masks = len(in_masks) if isinstance(in_masks, list) else in_masks.getSize()
        self.info(f"Splitting {total_masks} segmentation mask(s) into density pieces...")

        for idx, item in enumerate(in_masks, 1):
            mask_path = os.path.abspath(item.getFileName())
            fname = os.path.splitext(os.path.basename(mask_path))[0]

            feat = None
            if "__" in fname:
                parts = fname.split("__")
                tomo_name = parts[0]
                feat_raw = parts[1].lower()
                if "microtubule" in feat_raw: feat = "microtubule"
                elif "intermediate" in feat_raw or "filament" in feat_raw: feat = "intermediate_filament"
                elif "actin" in feat_raw: feat = "actin"
                elif "ribosome" in feat_raw: feat = "ribosome"
                else: feat = feat_raw
            elif "_segmented" in fname:
                tomo_name = fname.replace("_segmented", "")
                feat = "membrane"
            elif "_merged_multilabel" in fname:
                tomo_name = fname.replace("_merged_multilabel", "")
                feat = "multilabel"
            else:
                tomo_name = fname.replace("_cleaned", "")
                feat = "unknown"

            self.info(f"\n[{idx}/{total_masks}] Processing: {tomo_name}")

            with mrcfile.open(mask_path) as m:
                data = m.data.copy()
                shape = data.shape
                voxel_size = m.voxel_size

            dmax = float(data.max())
            is_single_class = (feat != "multilabel" and (dmax > 5.0 or feat in ["membrane", "microtubule", "intermediate_filament", "actin", "ribosome"]))

            pieces_vol = np.zeros(shape, dtype=np.int16)
            chimera_pieces = []

            if is_single_class:
                matched_spec = None
                for c_spec in DEFAULT_CLASSES:
                    if c_spec["name"] == feat:
                        matched_spec = c_spec
                        break
                if matched_spec is None:
                    matched_spec = DEFAULT_CLASSES[2] if "filament" in str(feat) else DEFAULT_CLASSES[0]

                cname = matched_spec["name"]
                cid = matched_spec["class_id"]
                coffset = matched_spec["offset"]
                min_vox = matched_spec["min_voxels"]
                col = matched_spec["color"]

                if dmax <= 1.5:
                    c_mask = (data > threshold)
                else:
                    th = (threshold * 255.0) if threshold <= 1.0 else threshold
                    c_mask = (data > th)

                struct = struct_18 if matched_spec.get("is_membrane", False) else struct_6
                labeled_c, num_c = ndimage.label(c_mask, structure=struct)
                c_counts = np.bincount(labeled_c.ravel())
                c_indices = np.argsort(c_counts[1:])[::-1] + 1
                c_objs = ndimage.find_objects(labeled_c)

                kept_count = 0
                for rank, lid in enumerate(c_indices[:max_pieces], 1):
                    vcount = c_counts[lid]
                    if vcount < min_vox:
                        continue
                    sl = c_objs[lid - 1]
                    if sl is None:
                        continue

                    pid = coffset + rank
                    if pid in drop_set:
                        continue

                    sub_lab = labeled_c[sl]
                    sub_pv = pieces_vol[sl]
                    sub_p = (sub_lab == lid)
                    sub_pv[sub_p] = pid
                    kept_count += 1
                    chimera_pieces.append((pid, cname, vcount, col))

                self.info(f"  • {cname:<22s}: {kept_count:3d} pieces labeled (IDs: {coffset+1} .. {coffset+kept_count}) [Single-Class Mode]")
            else:
                for c_spec in DEFAULT_CLASSES:
                    cname = c_spec["name"]
                    cid = c_spec["class_id"]
                    coffset = c_spec["offset"]
                    min_vox = c_spec["min_voxels"]
                    col = c_spec["color"]

                    c_mask = (data == cid)
                    if not np.any(c_mask):
                        continue

                    struct = struct_18 if cid == 1 else struct_6
                    labeled_c, num_c = ndimage.label(c_mask, structure=struct)
                    c_counts = np.bincount(labeled_c.ravel())
                    c_indices = np.argsort(c_counts[1:])[::-1] + 1
                    c_objs = ndimage.find_objects(labeled_c)

                    kept_count = 0
                    for rank, lid in enumerate(c_indices[:max_pieces], 1):
                        vcount = c_counts[lid]
                        if vcount < min_vox:
                            continue
                        sl = c_objs[lid - 1]
                        if sl is None:
                            continue

                        pid = coffset + rank
                        if pid in drop_set:
                            continue

                        sub_lab = labeled_c[sl]
                        sub_pv = pieces_vol[sl]
                        sub_p = (sub_lab == lid)
                        sub_pv[sub_p] = pid
                        kept_count += 1
                        chimera_pieces.append((pid, cname, vcount, col))

                    self.info(f"  • {cname:<22s}: {kept_count:3d} pieces labeled (IDs: {coffset+1} .. {coffset+kept_count})")

            # Save split pieces volume
            out_split_path = os.path.abspath(os.path.join(out_split_dir, f"{tomo_name}_merged_split_pieces.mrc"))
            with mrcfile.new(out_split_path, overwrite=True) as pout:
                pout.set_data(pieces_vol)
                pout.voxel_size = voxel_size

            # Save ChimeraX script with hierarchical parental grouping & interactive piece pruning
            if self.exportChimeraX.get():
                py_path = os.path.join(out_cxc_dir, f"{tomo_name}_inspect_grouped.py")
                cxc_path = os.path.join(out_cxc_dir, f"{tomo_name}_inspect_chimerax.cxc")
                vm_cxc_path = os.path.join(out_cxc_dir, f"{tomo_name}_view_masks.cxc")

                py_code = f"""# -*- coding: utf-8 -*-
# ChimeraX Hierarchical Model Inspection & Interactive Pruning Script
# Tomogram: {tomo_name}
# Groups discrete pieces under their parent biological channel AND allows clicking
# individual ribosomes, filaments, microtubules, or membrane pieces to drop & save.

import os
import struct
import numpy as np
from chimerax.core.commands import run, register, CmdDesc
from chimerax.core.models import Model

mrc_path = "{out_split_path}"
ml_mrc_path = "{mask_path}"

# 1. Open compact split pieces volume
run(session, f'open "{{mrc_path}}"')
run(session, "volume #1 hide")

# 2. Decompose into individual surface segments (1 surface per piece)
surfs = run(session, "segmentation surfaces #1 each segment step 1 smooth true")

session._easymode_piece_map = {{}}
session._easymode_dropped_stack = []
session._easymode_dropped_set = set()
session._easymode_parent_models = {{}}

if surfs:
    temp_container = surfs[0].parent

    groups = [
        ("Membranes", 1000, 1999, "dodgerblue"),
        ("Microtubules", 2000, 2999, "springgreen"),
        ("Intermediate_Filaments", 3000, 3999, "coral"),
        ("Actin", 4000, 4999, "orchid"),
        ("Ribosomes", 5000, 5999, "gold"),
    ]

    bucketed = {{g[0]: [] for g in groups}}
    for s in surfs:
        try:
            seg_id = int(s.name.split("segment")[-1].strip())
        except Exception:
            continue
        for gname, min_v, max_v, col in groups:
            if min_v <= seg_id <= max_v:
                bucketed[gname].append((seg_id, s))
                break

    for gname, min_v, max_v, col in groups:
        items = bucketed[gname]
        if not items:
            continue
        p = Model(gname, session)
        session.models.add([p])
        session._easymode_parent_models[gname] = p
        singular = gname[:-1] if gname.endswith("s") else gname
        for seg_id, s in items:
            session.models.add([s], parent=p)
            s.name = f"{{singular}} (Piece {{seg_id}})"
            session._easymode_piece_map[seg_id] = s

        pid = p.id[0]
        run(session, f"color #{{pid}} {{col}}")

    session.models.close([temp_container])
    run(session, "lighting soft")
    run(session, "graphics silhouettes true width 1.5")

def _get_selected_piece_ids(session):
    selected_ids = []
    for seg_id, s in list(session._easymode_piece_map.items()):
        if s.deleted:
            continue
        if getattr(s, "selected", False) or any(getattr(sp, "selected", False) for sp in getattr(s, "surfaces", [])):
            selected_ids.append(seg_id)
    return selected_ids

def _drop_cmd(session):
    sel_ids = _get_selected_piece_ids(session)
    if not sel_ids:
        session.logger.warning("No pieces selected! Ctrl+Click (or Ctrl+Shift+Click) on individual ribosomes, filaments, or membrane pieces in 3D first, then click Drop.")
        return
    batch = []
    for seg_id in sel_ids:
        s = session._easymode_piece_map.get(seg_id)
        if s is not None and not s.deleted:
            s.display = False
            for sp in getattr(s, "surfaces", []):
                sp.display = False
                sp.selected = False
            s.selected = False
            session._easymode_dropped_set.add(seg_id)
            batch.append(seg_id)
    if batch:
        session._easymode_dropped_stack.append(batch)
        session.logger.status(f"Dropped {{len(batch)}} piece(s): {{batch}}", log=True)

def _undo_drop_cmd(session):
    if not session._easymode_dropped_stack:
        session.logger.warning("Nothing to undo.")
        return
    batch = session._easymode_dropped_stack.pop()
    for seg_id in batch:
        session._easymode_dropped_set.discard(seg_id)
        s = session._easymode_piece_map.get(seg_id)
        if s is not None and not s.deleted:
            s.display = True
            for sp in getattr(s, "surfaces", []):
                sp.display = True
    session.logger.status(f"Restored {{len(batch)}} piece(s): {{batch}}", log=True)

def _update_mrc_inplace(path, modify_fn, dtype):
    with open(path, "rb") as f:
        header = f.read(1024)
        nsymbt = struct.unpack("<i", header[92:96])[0]
        ext_header = f.read(nsymbt) if nsymbt > 0 else b""
        raw = f.read()
    arr = np.frombuffer(raw, dtype=dtype).copy()
    arr = modify_fn(arr)
    with open(path, "wb") as f:
        f.write(header)
        if ext_header:
            f.write(ext_header)
        f.write(arr.tobytes())

def _save_clean_cmd(session):
    all_dropped = set(session._easymode_dropped_set)
    for seg_id, s in list(session._easymode_piece_map.items()):
        if s.deleted or (not s.display) or any(not sp.display for sp in getattr(s, "surfaces", [])):
            all_dropped.add(seg_id)

    if not all_dropped:
        session.logger.warning("No pieces have been dropped or hidden yet.")
        return

    drop_arr = np.array(sorted(list(all_dropped)), dtype=np.int16)
    session.logger.info(f"Saving cleaned MRC (removing {{len(drop_arr)}} piece(s): {{drop_arr.tolist()}})...")

    zeroed_mask = [None]
    def _clean_split(arr):
        m = np.isin(arr, drop_arr)
        zeroed_mask[0] = m
        arr[m] = 0
        return arr

    _update_mrc_inplace(mrc_path, _clean_split, np.int16)
    msg = f"Saved cleaned split-pieces MRC: {{mrc_path}} (removed {{len(drop_arr)}} pieces)."

    if os.path.isfile(ml_mrc_path) and ml_mrc_path.endswith("_merged_multilabel.mrc") and zeroed_mask[0] is not None:
        def _clean_ml(arr):
            if arr.size == zeroed_mask[0].size:
                arr[zeroed_mask[0]] = 0
            return arr
        _update_mrc_inplace(ml_mrc_path, _clean_ml, np.int8)
        msg += f" Also updated consolidated multi-label MRC: {{ml_mrc_path}}."

    session.logger.status(msg, log=True)

def _toggle_group(session, gname):
    p = session._easymode_parent_models.get(gname)
    if p is not None and not p.deleted:
        p.display = not p.display

register("drop", CmdDesc(synopsis="Hide/drop currently Ctrl+Clicked piece(s)"), _drop_cmd, logger=session.logger)
register("undo_drop", CmdDesc(synopsis="Undo last dropped piece(s)"), _undo_drop_cmd, logger=session.logger)
register("save_clean", CmdDesc(synopsis="Save cleaned MRC with dropped/hidden pieces removed"), _save_clean_cmd, logger=session.logger)
register("toggle_membranes", CmdDesc(synopsis="Toggle Membranes channel"), lambda session: _toggle_group(session, "Membranes"), logger=session.logger)
register("toggle_microtubules", CmdDesc(synopsis="Toggle Microtubules channel"), lambda session: _toggle_group(session, "Microtubules"), logger=session.logger)
register("toggle_filaments", CmdDesc(synopsis="Toggle Intermediate Filaments channel"), lambda session: _toggle_group(session, "Intermediate_Filaments"), logger=session.logger)
register("toggle_ribosomes", CmdDesc(synopsis="Toggle Ribosomes channel"), lambda session: _toggle_group(session, "Ribosomes"), logger=session.logger)

if session.ui.is_gui:
    try:
        run(session, 'buttonpanel "EasyMode Piece Pruner" rows 7 columns 1 '
                     'add "1. Drop Selected (Ctrl+Click piece first)" command "drop" '
                     'add "2. Undo Last Drop" command "undo_drop" '
                     'add "3. Save Cleaned MRC to Disk" command "save_clean" '
                     'add "Toggle Channel: Membranes" command "toggle_membranes" '
                     'add "Toggle Channel: Microtubules" command "toggle_microtubules" '
                     'add "Toggle Channel: Intermediate Filaments" command "toggle_filaments" '
                     'add "Toggle Channel: Ribosomes" command "toggle_ribosomes"')
    except Exception as e:
        session.logger.warning(f"Could not open buttonpanel: {{e}}")

session.logger.status("EasyMode Split Pieces ready: Ctrl+Click any ribosome/filament/membrane piece, then click 'Drop Selected' or type 'drop'.", log=True)
"""
                with open(py_path, 'w') as py_f:
                    py_f.write(py_code)

                cxc_content = f'# ChimeraX Hierarchical Inspection & Pruning Script\n# Tomogram: {tomo_name}\nopen "{os.path.abspath(py_path)}"\n'
                with open(cxc_path, 'w') as cxc_f:
                    cxc_f.write(cxc_content)
                with open(vm_cxc_path, 'w') as vmf:
                    vmf.write(cxc_content)

        self.info("All masks split into density pieces successfully.")

    def createOutputStep(self):
        out_split_dir = self._getExtraPath('split_pieces')
        out_set = SetOfTomoMasks.create(self._getPath(), prefix='tomomasks_split')
        for sf in sorted(glob.glob(os.path.join(out_split_dir, "*_merged_split_pieces.mrc"))):
            t_name = os.path.basename(sf).replace("_merged_split_pieces.mrc", "")
            m = TomoMask()
            m.setFileName(sf)
            m.setVolName(t_name)
            out_set.append(m)
        out_set.write()
        self._defineOutputs(splitPieces=out_set)
        self.info(f"Registered {out_set.getSize()} split pieces masks into Scipion.")
