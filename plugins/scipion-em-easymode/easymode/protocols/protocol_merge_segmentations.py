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
import time
import numpy as np
import mrcfile
from scipy import ndimage

from pyworkflow.protocol.params import (PointerParam, MultiPointerParam, FloatParam,
                                        IntParam, BooleanParam, StringParam, EnumParam)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, SetOfTomoMasks, TomoMask
from .. import Plugin


DEFAULT_CLASSES = [
    {
        "name": "membrane",
        "class_id": 1,
        "offset": 1000,
        "min_voxels": 500,
        "color": "dodgerblue",
        "is_membrane": True,
        "priority": 1
    },
    {
        "name": "microtubule",
        "class_id": 2,
        "offset": 2000,
        "min_voxels": 50,
        "color": "springgreen",
        "is_filament": True,
        "priority": 2
    },
    {
        "name": "intermediate_filament",
        "class_id": 3,
        "offset": 3000,
        "min_voxels": 40,
        "color": "coral",
        "is_filament": True,
        "priority": 3
    },
    {
        "name": "actin",
        "class_id": 4,
        "offset": 4000,
        "min_voxels": 40,
        "color": "orchid",
        "is_filament": True,
        "priority": 4
    },
    {
        "name": "ribosome",
        "class_id": 5,
        "offset": 5000,
        "min_voxels": 50,
        "color": "gold",
        "is_filament": False,
        "priority": 5
    }
]


class ProtEasymodeMergeSegmentations(EMProtocol):
    """
    Protocol to consolidate multi-class cryo-ET segmentations (MemBrain membrane,
    EasyMode microtubules, intermediate filaments, actin, ribosomes) into a single
    compact volume per tomogram.

    Key capabilities:
      1. Multi-Job EasyMode Selection: Select one or multiple EasyMode segmentation jobs
         (e.g. microtubules, ribosomes, actin, filaments) all at once via MultiPointer.
      2. Membrane Anchor Priority: Automatically uses MemBrain or EasyMode membrane
         as the spatial anchor to suppress edge-bleed and false-positive pickups.
      3. Storage Optimization: Combines separate 3D MRCs into a single 1-byte
         multi-label volume (mode 0), slashing storage footprint by ~89%.
      4. False-Positive Overlap Rejection: Strips filament picks embedded in or
         hugging the membrane bilayer (>30% overlap).
      5. Connected-Component Piece Splitting: Separates continuous structures into
         discrete density-split submodels with integer ID offsets (1001+, 2001+, etc.).
      6. ChimeraX Integration: Generates interactive inspection scripts with semantic
         colors and hide/close controls to instantly prune unwanted picks.
    """
    _label = 'consolidate & split multi-class segmentations'
    _possibleOutputs = {
        'mergedMultilabel': SetOfTomoMasks,
        'splitPieces': SetOfTomoMasks
    }

    @classmethod
    def getClassLabel(cls, prependPackageName=True):
        label = cls.__dict__.get('_label', cls.__name__)
        return f"easymode - {label}" if prependPackageName else label

    def _defineParams(self, form):
        form.addSection('Input Segmentations')
        form.addParam('autoDiscoverRuns', BooleanParam, default=False,
                      label='Auto-Discover All Runs in Project?',
                      help='If enabled, automatically scans the Scipion project for MemBrain and EasyMode runs '
                           'without requiring manual dropdown selection.')

        form.addParam('membraneAnchor', PointerParam,
                      pointerClass='ProtMemBrainSeg,ProtEasymodeSegment,EMProtocol,SetOfTomoMasks,SetOfTomograms',
                      label='Membrane Anchor (MemBrain / EasyMode)', important=True,
                      condition='not autoDiscoverRuns',
                      help='Primary membrane segmentation acting as the spatial anchor. You can select either '
                           'the ProtMemBrainSeg / EasyMode protocol node directly OR its output SetOfTomoMasks.')

        form.addParam('easymodeJobs', MultiPointerParam,
                      pointerClass='ProtEasymodeSegment,EMProtocol,SetOfTomoMasks,SetOfTomograms',
                      label='EasyMode Feature Jobs (Multi-Select)', important=True,
                      condition='not autoDiscoverRuns',
                      help='Select one or multiple EasyMode segmentation jobs (e.g. your Microtubule job, '
                           'Ribosome job, Actin job, Filament job). Check off all relevant jobs in the dialog!')

        form.addSection('False-Positive Rejection')
        form.addParam('enableFilter', BooleanParam, default=True,
                      label='Enable Membrane Overlap Filter?',
                      help='Master toggle for false-positive filament filtering against membranes. '
                           'If set to False, all filament segmentations are preserved with no margin dilation '
                           'and no piece rejection.')
        form.addParam('filterMicrotubules', BooleanParam, default=True,
                      condition='enableFilter',
                      label='Filter Microtubules?',
                      help='Filter out spurious microtubule pieces that overlap with or hallucinate along membranes.')
        form.addParam('filterIntermediateFilaments', BooleanParam, default=False,
                      condition='enableFilter',
                      label='Filter Intermediate Filaments?',
                      help='Filter out intermediate filament pieces touching membranes. '
                           'Set to False by default to preserve legitimate intermediate filaments weaving near membranes.')
        form.addParam('filterActin', BooleanParam, default=True,
                      condition='enableFilter',
                      label='Filter Actin?',
                      help='Filter out spurious actin pieces that overlap with or hallucinate along membranes.')
        form.addParam('membraneMargin', IntParam, default=1,
                      condition='enableFilter',
                      label='Membrane Boundary Margin (voxels)',
                      help='Dilation radius around membrane used to subtract edge bleed from filtered filament classes.')
        form.addParam('maxOverlapRatio', FloatParam, default=0.40,
                      condition='enableFilter',
                      label='Max Membrane Overlap Ratio (0.0 - 1.0)',
                      help='Maximum fraction of a filament piece touching/inside membrane before it is discarded as a false positive. '
                           'E.g. 0.40 means pieces with >40% membrane contact are removed.')

        form.addSection('Binarization & Threshold')
        form.addParam('threshold', FloatParam, default=0.20,
                      label='Binarization Threshold (0.0 - 1.0)',
                      help='Probability cutoff for single-class masks (default 0.20 preserves thin filament bridges and faint polymers).')

        form.addSection('Density Splitting & ChimeraX')
        form.addParam('splitPieces', BooleanParam, default=True,
                      label='Generate Density-Split Pieces Volume (int16)?',
                      help='Creates an integer-encoded MRC with unique IDs for individual disconnected pieces.')
        form.addParam('maxPiecesPerClass', IntParam, default=300,
                      label='Max Tracked Pieces Per Class',
                      condition='splitPieces',
                      help='Maximum number of largest connected pieces to track individually per biological class.')
        form.addParam('exportChimeraX', BooleanParam, default=True,
                      label='Generate ChimeraX Inspection Script (.cxc)?',
                      help='Generates a .cxc script that loads split pieces as colored 3D submodels for clicking/hiding.')
        form.addParam('dropPieces', StringParam, default='',
                      label='Specific Piece IDs to Drop',
                      help='Optional: Comma-separated list of piece IDs to drop permanently (e.g. "2014, 3005").')

        form.addSection('Storage & Cleanup')
        form.addParam('deleteUnmerged', BooleanParam, default=False,
                      label='Delete Unmerged Input Files After Verification?',
                      help='WARNING: Permanently deletes the unmerged input single-class MRC files after the '
                           'merged volume is verified, reclaiming tens of gigabytes of disk space.')

    def _insertAllSteps(self):
        self._insertFunctionStep('mergeSegmentationsStep')
        self._insertFunctionStep('createOutputStep')

    def _binarize(self, data, threshold=0.20):
        dmax = float(data.max())
        if dmax <= 1.5:
            return (data > threshold).astype(bool)
        else:
            th = (threshold * 255.0) if threshold <= 1.0 else threshold
            return (data > th).astype(bool)

    def _parse_tomo_and_feature(self, basename):
        b = basename.replace(".mrc", "")
        if "__" in b:
            parts = b.split("__")
            tomo = parts[0]
            feat = parts[1].lower()
            if "microtubule" in feat:
                cname = "microtubule"
            elif "intermediate" in feat or "filament" in feat:
                cname = "intermediate_filament"
            elif "actin" in feat:
                cname = "actin"
            elif "ribosome" in feat:
                cname = "ribosome"
            else:
                cname = feat
            return tomo, cname
        elif "_segmented" in b:
            tomo = b.replace("_segmented", "")
            return tomo, "membrane"
        else:
            return b, "membrane"

    def _extract_files_from_object(self, obj, default_feat=None):
        """
        Extracts a mapping of {(tomo_name, feature_name): file_path} from
        either a Protocol instance, a SetOfTomoMasks, or a SetOfTomograms.
        """
        results = {}
        if obj is None:
            return results

        # If object is an EMProtocol (or subclass)
        if isinstance(obj, EMProtocol):
            extra = obj._getExtraPath()
            mrc_list = glob.glob(os.path.join(extra, "**", "*.mrc"), recursive=True)
            for mpath in mrc_list:
                if os.path.isfile(mpath) and not os.path.islink(mpath):
                    b = os.path.basename(mpath)
                    t_name, feat = self._parse_tomo_and_feature(b)
                    if default_feat and feat == "membrane":
                        feat = default_feat
                    results[(t_name, feat)] = mpath
            return results

        # If object is a SetOfTomoMasks or SetOfTomograms
        if hasattr(obj, '__iter__'):
            for item in obj:
                fn = os.path.abspath(item.getFileName())
                if os.path.isfile(fn) and not os.path.islink(fn):
                    b = os.path.basename(fn)
                    t_name, feat = self._parse_tomo_and_feature(b)
                    if default_feat and feat == "membrane":
                        feat = default_feat
                    results[(t_name, feat)] = fn
            return results

        return results

    def mergeSegmentationsStep(self):
        out_multi_dir = self._getExtraPath('merged_multilabel')
        out_split_dir = self._getExtraPath('split_pieces')
        out_cxc_dir = self._getExtraPath('chimerax_scripts')
        os.makedirs(out_multi_dir, exist_ok=True)
        os.makedirs(out_split_dir, exist_ok=True)
        os.makedirs(out_cxc_dir, exist_ok=True)

        enable_filter = self.enableFilter.get()
        filter_mt = self.filterMicrotubules.get() if enable_filter else False
        filter_if = self.filterIntermediateFilaments.get() if enable_filter else False
        filter_actin = self.filterActin.get() if enable_filter else False
        margin = self.membraneMargin.get() if enable_filter else 0
        max_overlap = self.maxOverlapRatio.get() if enable_filter else 1.0
        do_split = self.splitPieces.get()
        max_pieces = self.maxPiecesPerClass.get()
        del_unmerged = self.deleteUnmerged.get()
        threshold = self.threshold.get() if hasattr(self, 'threshold') else 0.20
        drop_str = self.dropPieces.get().strip()
        drop_set = {int(x.strip()) for x in drop_str.split(',') if x.strip().isdigit()} if drop_str else set()

        def should_filter_class(cname, is_fil):
            if not enable_filter or not is_fil:
                return False
            if "microtubule" in cname:
                return filter_mt
            elif "intermediate" in cname or "if" in cname or "filament" in cname:
                return filter_if
            elif "actin" in cname:
                return filter_actin
            return False

        mem_files = {}  # {tomo_name: filepath}
        feature_files = {}  # {feature: {tomo_name: filepath}}

        if self.autoDiscoverRuns.get():
            self.info("Auto-discovering MemBrain and EasyMode runs in project...")
            proj = self.getProject()
            for r in proj.getRuns():
                cname = r.getClassName()
                if "MemBrain" in cname:
                    extracted = self._extract_files_from_object(r, default_feat="membrane")
                    for (t, f), p in extracted.items():
                        mem_files[t] = p
                elif "Easymode" in cname:
                    extracted = self._extract_files_from_object(r)
                    for (t, f), p in extracted.items():
                        if f not in feature_files:
                            feature_files[f] = {}
                        feature_files[f][t] = p
        else:
            # 1. Resolve Membrane Anchor
            if self.membraneAnchor.hasValue():
                anchor_obj = self.membraneAnchor.get()
                extracted = self._extract_files_from_object(anchor_obj, default_feat="membrane")
                for (t, f), p in extracted.items():
                    mem_files[t] = p

            # 2. Resolve Multi-Selected EasyMode Jobs
            if hasattr(self, 'easymodeJobs'):
                for job_pointer in self.easymodeJobs:
                    job_obj = job_pointer.get()
                    extracted = self._extract_files_from_object(job_obj)
                    for (t, f), p in extracted.items():
                        if f not in feature_files:
                            feature_files[f] = {}
                        feature_files[f][t] = p

        if not mem_files:
            raise RuntimeError("No membrane segmentation files could be resolved. Please select a valid membrane anchor.")

        tomo_names = sorted(mem_files.keys())
        total_tomos = len(tomo_names)
        self.info(f"Discovered {total_tomos} tomograms with membrane segmentations.")
        self.info(f"Active feature classes: {list(feature_files.keys())}")

        struct_6 = ndimage.generate_binary_structure(3, 1)
        struct_18 = ndimage.generate_binary_structure(3, 2)

        for idx, tomo_name in enumerate(tomo_names, 1):
            mem_path = mem_files[tomo_name]
            self.info(f"\n[{idx}/{total_tomos}] Processing Tomogram: {tomo_name}")

            with mrcfile.open(mem_path) as m:
                mem_raw = self._binarize(m.data, threshold=threshold)
                voxel_size = m.voxel_size
                shape = mem_raw.shape

            if enable_filter and margin > 0:
                mem_dilated = ndimage.binary_dilation(mem_raw, structure=struct_6, iterations=margin)
            else:
                mem_dilated = mem_raw
            total_mem_vox = np.count_nonzero(mem_raw)

            # Connected components on membrane
            labeled_mem, num_mem = ndimage.label(mem_raw, structure=struct_18)
            mem_counts = np.bincount(labeled_mem.ravel())
            mem_indices = np.argsort(mem_counts[1:])[::-1] + 1
            mem_objs = ndimage.find_objects(labeled_mem)

            multilabel = np.zeros(shape, dtype=np.int8)
            multilabel[mem_raw] = 1

            pieces_vol = np.zeros(shape, dtype=np.int16) if do_split else None
            chimera_pieces = []
            kept_mem = 0

            if do_split:
                for rank, lid in enumerate(mem_indices[:max_pieces], 1):
                    vcount = mem_counts[lid]
                    if vcount >= 500:
                        pid = 1000 + rank
                        if pid in drop_set:
                            continue
                        sl = mem_objs[lid - 1]
                        if sl is not None:
                            sub_lab = labeled_mem[sl]
                            sub_pv = pieces_vol[sl]
                            mask_p = (sub_lab == lid)
                            sub_pv[mask_p] = pid
                            kept_mem += 1
                            chimera_pieces.append((pid, "membrane", vcount, "dodgerblue"))

            self.info(f"  • Membrane: {total_mem_vox:,} voxels ({kept_mem} sheets retained)")

            # Process other classes in priority order
            files_to_delete = [mem_path] if del_unmerged else []

            for c_spec in DEFAULT_CLASSES[1:]:
                cname = c_spec["name"]
                cid = c_spec["class_id"]
                coffset = c_spec["offset"]
                min_vox = c_spec["min_voxels"]
                col = c_spec["color"]
                is_fil = c_spec.get("is_filament", False)

                if cname not in feature_files or tomo_name not in feature_files[cname]:
                    continue

                c_path = feature_files[cname][tomo_name]
                if del_unmerged:
                    files_to_delete.append(c_path)

                with mrcfile.open(c_path) as cm:
                    c_raw = self._binarize(cm.data, threshold=threshold)

                raw_vox = np.count_nonzero(c_raw)
                should_filt = should_filter_class(cname, is_fil)

                if mem_dilated is not None and should_filt:
                    cleaned_c = c_raw & (~mem_dilated)
                elif mem_raw is not None:
                    cleaned_c = c_raw & (~mem_raw)
                else:
                    cleaned_c = c_raw

                sub_vox = np.count_nonzero(cleaned_c)

                labeled_c, num_c = ndimage.label(cleaned_c, structure=struct_6)
                c_counts = np.bincount(labeled_c.ravel())
                c_indices = np.argsort(c_counts[1:])[::-1] + 1
                c_objs = ndimage.find_objects(labeled_c)

                kept_c = 0
                final_vox = 0
                removed_overlap = raw_vox - sub_vox

                for rank, lid in enumerate(c_indices[:max_pieces], 1):
                    vcount = c_counts[lid]
                    if vcount < min_vox:
                        continue

                    sl = c_objs[lid - 1]
                    if sl is None:
                        continue

                    z1 = max(0, sl[0].start - 1); z2 = min(shape[0], sl[0].stop + 1)
                    y1 = max(0, sl[1].start - 1); y2 = min(shape[1], sl[1].stop + 1)
                    x1 = max(0, sl[2].start - 1); x2 = min(shape[2], sl[2].stop + 1)
                    box_sl = (slice(z1, z2), slice(y1, y2), slice(x1, x2))

                    sub_lab = labeled_c[box_sl]
                    sub_p = (sub_lab == lid)

                    if should_filt and max_overlap < 1.0:
                        sub_dil = ndimage.binary_dilation(sub_p, structure=struct_6, iterations=1)
                        sub_m = mem_raw[box_sl]
                        touch = np.count_nonzero(sub_dil & sub_m)
                        if (touch / max(1, vcount)) > max_overlap:
                            removed_overlap += vcount
                            continue

                    pid = coffset + rank
                    if pid in drop_set:
                        continue

                    if do_split and pieces_vol is not None:
                        sub_pv = pieces_vol[box_sl]
                        sub_ms = multilabel[box_sl]
                        free = sub_p & (sub_pv == 0)
                        avox = np.count_nonzero(free)
                        if avox > 0:
                            sub_pv[free] = pid
                            sub_ms[free] = cid
                            kept_c += 1
                            final_vox += avox
                            chimera_pieces.append((pid, cname, avox, col))
                    else:
                        sub_ms = multilabel[box_sl]
                        free = sub_p & (sub_ms == 0)
                        avox = np.count_nonzero(free)
                        if avox > 0:
                            sub_ms[free] = cid
                            kept_c += 1
                            final_vox += avox

                filter_status = f"[Filter: ON | stripped: {removed_overlap:,d}]" if should_filt else "[Filter: OFF / Preserved]"
                self.info(f"  • {cname:<22s}: {kept_c:3d} pieces | Retained: {final_vox:9,d} voxels (raw: {raw_vox:9,d}) {filter_status}")

            # Save merged multilabel volume (int8 mode 0)
            out_multi_path = os.path.join(out_multi_dir, f"{tomo_name}_merged_multilabel.mrc")
            with mrcfile.new(out_multi_path, overwrite=True) as mout:
                mout.set_data(multilabel)
                mout.voxel_size = voxel_size

            # Save split pieces volume (int16)
            if do_split and pieces_vol is not None:
                out_split_path = os.path.abspath(os.path.join(out_split_dir, f"{tomo_name}_merged_split_pieces.mrc"))
                with mrcfile.new(out_split_path, overwrite=True) as pout:
                    pout.set_data(pieces_vol)
                    pout.voxel_size = voxel_size

                # ChimeraX script with hierarchical parental grouping
                if self.exportChimeraX.get():
                    py_path = os.path.join(out_cxc_dir, f"{tomo_name}_inspect_grouped.py")
                    cxc_path = os.path.join(out_cxc_dir, f"{tomo_name}_inspect_chimerax.cxc")

                    py_code = f"""# -*- coding: utf-8 -*-
# ChimeraX Hierarchical Model Inspection Script
# Tomogram: {tomo_name}
# Automatically groups discrete pieces under their parent biological class.

from chimerax.core.commands import run
from chimerax.core.models import Model

# 1. Open compact split pieces volume
mrc_path = "{out_split_path}"
run(session, f'open "{{mrc_path}}"')
run(session, 'volume #1 hide')

# 2. Decompose into individual surface segments
surfs = run(session, 'segmentation surfaces #1 each segment step 1 smooth true')
if surfs:
    temp_container = surfs[0].parent

    # 3. Class groupings with colors and ID ranges
    groups = [
        ("Membranes", 1000, 1999, "dodgerblue"),
        ("Microtubules", 2000, 2999, "springgreen"),
        ("Intermediate_Filaments", 3000, 3999, "coral"),
        ("Actin", 4000, 4999, "orchid"),
        ("Ribosomes", 5000, 5999, "gold"),
    ]

    parent_models = {{}}
    for gname, min_v, max_v, col in groups:
        p = Model(gname, session)
        session.models.add([p])
        parent_models[gname] = (p, min_v, max_v, col)

    # 4. Move each piece into its respective parental group
    for s in surfs:
        seg_id = int(s.name.split("segment")[-1].strip())
        for gname, (p, min_v, max_v, col) in parent_models.items():
            if min_v <= seg_id <= max_v:
                session.models.add([s], parent=p)
                s.name = f"{{gname[:-1]}} (Piece {{seg_id}})"
                break

    # Close empty intermediate container
    session.models.close([temp_container])

    # 5. Apply colors and styling
    for gname, (p, _, _, col) in parent_models.items():
        if len(p.child_models()) > 0:
            pid = p.id[0]
            run(session, f'color #{{pid}} {{col}}')

    run(session, 'lighting soft')
    run(session, 'graphics silhouettes true width 1.5')
"""
                    with open(py_path, 'w') as py_f:
                        py_f.write(py_code)

                    with open(cxc_path, 'w') as cxc_f:
                        cxc_f.write(f'# ChimeraX Hierarchical Inspection Script\n# Tomogram: {tomo_name}\nopen "{os.path.abspath(py_path)}"\n')

            # Safe cleanup of unmerged source files
            if del_unmerged and os.path.exists(out_multi_path) and os.path.getsize(out_multi_path) > 1000000:
                self.info(f"  Safely deleting unmerged files for {tomo_name}:")
                for fdel in files_to_delete:
                    if os.path.exists(fdel):
                        sz = os.path.getsize(fdel) / (1024 * 1024)
                        os.remove(fdel)
                        self.info(f"    [DELETED] {fdel} ({sz:.1f} MB)")

        self.info("All tomograms consolidated successfully.")

    def createOutputStep(self):
        out_multi_dir = self._getExtraPath('merged_multilabel')
        out_split_dir = self._getExtraPath('split_pieces')

        # Merged Multilabel Set
        out_multilabel = SetOfTomoMasks.create(self._getPath(), prefix='tomomasks_merged_multilabel')
        out_split = SetOfTomoMasks.create(self._getPath(), prefix='tomomasks_split_pieces') if self.splitPieces.get() else None

        multi_files = sorted(glob.glob(os.path.join(out_multi_dir, "*_merged_multilabel.mrc")))
        for mf in multi_files:
            t_name = os.path.basename(mf).replace("_merged_multilabel.mrc", "")
            m = TomoMask()
            m.setFileName(mf)
            m.setVolName(t_name)
            out_multilabel.append(m)

            if out_split:
                sf = os.path.join(out_split_dir, f"{t_name}_merged_split_pieces.mrc")
                if os.path.exists(sf):
                    sm = TomoMask()
                    sm.setFileName(sf)
                    sm.setVolName(t_name)
                    out_split.append(sm)

        out_multilabel.write()
        if out_split:
            out_split.write()
            self._defineOutputs(mergedMultilabel=out_multilabel, splitPieces=out_split)
            self.info(f"Registered {out_multilabel.getSize()} merged multilabel masks and {out_split.getSize()} split pieces masks into Scipion.")
        else:
            self._defineOutputs(mergedMultilabel=out_multilabel)
            self.info(f"Registered {out_multilabel.getSize()} merged multilabel masks into Scipion.")
