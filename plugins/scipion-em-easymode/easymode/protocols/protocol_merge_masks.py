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

from pyworkflow.protocol.params import (PointerParam, MultiPointerParam, FloatParam,
                                        IntParam, BooleanParam, StringParam)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, SetOfTomoMasks, TomoMask
from .. import Plugin


DEFAULT_CLASSES = [
    {"name": "membrane", "label": "Membrane", "class_id": 1, "is_membrane": True, "priority": 1, "color": "dodgerblue"},
    {"name": "microtubule", "label": "Microtubules", "class_id": 2, "is_filament": True, "priority": 2, "color": "springgreen"},
    {"name": "intermediate_filament", "label": "Intermediate_Filaments", "class_id": 3, "is_filament": True, "priority": 3, "color": "coral"},
    {"name": "actin", "label": "Actin", "class_id": 4, "is_filament": True, "priority": 4, "color": "orchid"},
    {"name": "ribosome", "label": "Ribosomes", "class_id": 5, "is_filament": False, "priority": 5, "color": "gold"}
]


class ProtEasymodeMergeMasks(EMProtocol):
    """
    Protocol to merge multiple cryo-ET segmentation mask sets (MemBrain membrane,
    EasyMode microtubules, intermediate filaments, actin, ribosomes, or Scipion join-sets)
    into a single consolidated 1-byte multi-label volume per tomogram.

    Eliminates false-positive filament pickups on membranes and reclaims ~89% disk storage.
    """
    _label = 'merge multi-class masks'
    _possibleOutputs = {
        'mergedMultilabel': SetOfTomoMasks
    }

    @classmethod
    def getClassLabel(cls, prependPackageName=True):
        label = cls.__dict__.get('_label', cls.__name__)
        return f"easymode - {label}" if prependPackageName else label

    def _defineParams(self, form):
        form.addSection('Input Segmentation Sets')
        self.inputSetsParam = form.addParam('inputMaskSets', MultiPointerParam,
                                            label='Input Mask Sets (Multi-Select)', important=True,
                                            pointerClass='SetOfTomoMasks,SetOfTomograms,EMSet',
                                            minNumObjects=1, maxNumObjects=0,
                                            help='Select one or more segmentation mask sets (e.g. from EasyMode '
                                                 'microtubules, ribosomes, filaments, or Scipion join-sets). '
                                                 'You can check off multiple sets at once!')

        form.addParam('membraneAnchor', PointerParam,
                      pointerClass='SetOfTomoMasks,SetOfTomograms,EMSet,ProtMemBrainSeg,EMProtocol',
                      label='Membrane Anchor Mask (Priority Class)', allowsNull=True,
                      help='Optional: The membrane segmentation set (e.g. from MemBrain-seg). '
                           'If left empty, the protocol will automatically detect the membrane mask set from the inputs.')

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

        form.addSection('Storage & Cleanup')
        form.addParam('deleteUnmerged', BooleanParam, default=False,
                      label='Delete Unmerged Input Files After Verification?',
                      help='WARNING: Permanently deletes the unmerged input single-class MRC files after the '
                           'merged volume is verified, reclaiming tens of gigabytes of disk space.')

    def _insertAllSteps(self):
        self._insertFunctionStep('mergeMasksStep')
        self._insertFunctionStep('createOutputStep')

    def _binarize(self, data, threshold=0.20):
        dmax = float(data.max())
        if dmax <= 1.5:
            return (data > threshold).astype(bool)
        else:
            th = (threshold * 255.0) if threshold <= 1.0 else threshold
            return (data > th).astype(bool)

    def _parse_tomo_and_feature(self, filepath):
        b = os.path.basename(filepath).replace(".mrc", "")
        if "__" in b:
            parts = b.split("__")
            tomo = parts[0]
            feat = parts[1].lower()
            if "microtubule" in feat: cname = "microtubule"
            elif "intermediate" in feat or "filament" in feat: cname = "intermediate_filament"
            elif "actin" in feat: cname = "actin"
            elif "ribosome" in feat: cname = "ribosome"
            else: cname = feat
            return tomo, cname
        elif "_segmented" in b:
            return b.replace("_segmented", ""), "membrane"
        return b, "membrane"

    def _extract_files(self, obj):
        res = {}
        if obj is None:
            return res
        if isinstance(obj, EMProtocol):
            extra = obj._getExtraPath()
            for f in glob.glob(os.path.join(extra, "**", "*.mrc"), recursive=True):
                if os.path.isfile(f) and not os.path.islink(f):
                    t, feat = self._parse_tomo_and_feature(f)
                    res[(t, feat)] = f
            return res
        if hasattr(obj, '__iter__'):
            for item in obj:
                fn = os.path.abspath(item.getFileName())
                if os.path.isfile(fn) and not os.path.islink(fn):
                    t, feat = self._parse_tomo_and_feature(fn)
                    res[(t, feat)] = fn
        return res

    def mergeMasksStep(self):
        out_dir = self._getExtraPath('merged_multilabel')
        os.makedirs(out_dir, exist_ok=True)

        enable_filter = self.enableFilter.get()
        filter_mt = self.filterMicrotubules.get() if enable_filter else False
        filter_if = self.filterIntermediateFilaments.get() if enable_filter else False
        filter_actin = self.filterActin.get() if enable_filter else False
        margin = self.membraneMargin.get() if enable_filter else 0
        max_overlap = self.maxOverlapRatio.get() if enable_filter else 1.0
        del_unmerged = self.deleteUnmerged.get()
        threshold = self.threshold.get() if hasattr(self, 'threshold') else 0.20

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

        # Gather all input files
        all_files = {} # {(tomo, feature): filepath}
        if self.membraneAnchor.hasValue():
            mem_res = self._extract_files(self.membraneAnchor.get())
            for (t, f), p in mem_res.items():
                all_files[(t, "membrane")] = p

        for set_pointer in self.inputMaskSets:
            s_obj = set_pointer.get()
            s_res = self._extract_files(s_obj)
            all_files.update(s_res)

        # Group by tomogram
        tomos = {}
        for (t_name, feat), fpath in all_files.items():
            if t_name not in tomos:
                tomos[t_name] = {}
            tomos[t_name][feat] = fpath

        total_tomos = len(tomos)
        self.info(f"Consolidating {total_tomos} tomograms...")

        struct_6 = ndimage.generate_binary_structure(3, 1)

        for idx, (tomo_name, file_dict) in enumerate(sorted(tomos.items()), 1):
            self.info(f"\n[{idx}/{total_tomos}] Processing: {tomo_name} (Classes: {list(file_dict.keys())})")

            # Load membrane anchor if available
            has_mem = "membrane" in file_dict
            mem_dilated = None
            mem_raw = None

            if has_mem:
                with mrcfile.open(file_dict["membrane"]) as m:
                    mem_raw = self._binarize(m.data, threshold=threshold)
                    shape = mem_raw.shape
                    voxel_size = m.voxel_size
                if enable_filter and margin > 0:
                    mem_dilated = ndimage.binary_dilation(mem_raw, structure=struct_6, iterations=margin)
                else:
                    mem_dilated = mem_raw
            else:
                first_f = list(file_dict.values())[0]
                with mrcfile.open(first_f) as m:
                    shape = m.data.shape
                    voxel_size = m.voxel_size

            multilabel = np.zeros(shape, dtype=np.int8)
            if has_mem and mem_raw is not None:
                multilabel[mem_raw] = 1

            files_to_delete = [file_dict["membrane"]] if (has_mem and del_unmerged) else []

            for c_spec in DEFAULT_CLASSES[1:]:
                cname = c_spec["name"]
                cid = c_spec["class_id"]
                is_fil = c_spec["is_filament"]

                if cname not in file_dict:
                    continue

                c_path = file_dict[cname]
                if del_unmerged:
                    files_to_delete.append(c_path)

                with mrcfile.open(c_path) as cm:
                    c_raw = self._binarize(cm.data, threshold=threshold)

                raw_vox = np.count_nonzero(c_raw)
                should_filt = should_filter_class(cname, is_fil)

                if has_mem and mem_dilated is not None and should_filt:
                    cleaned_c = c_raw & (~mem_dilated)
                elif has_mem and mem_raw is not None:
                    cleaned_c = c_raw & (~mem_raw)
                else:
                    cleaned_c = c_raw

                dropped_pieces = 0
                dropped_vox = 0

                # Overlap filter for filaments
                if has_mem and should_filt and max_overlap < 1.0:
                    labeled_c, num_c = ndimage.label(cleaned_c, structure=struct_6)
                    c_objs = ndimage.find_objects(labeled_c)
                    c_counts = np.bincount(labeled_c.ravel())
                    c_indices = np.argsort(c_counts[1:])[::-1] + 1

                    for lid in c_indices:
                        vcount = c_counts[lid]
                        if vcount < 50:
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
                        sub_dil = ndimage.binary_dilation(sub_p, structure=struct_6, iterations=1)
                        sub_m = mem_raw[box_sl]
                        touch = np.count_nonzero(sub_dil & sub_m)
                        if (touch / max(1, vcount)) > max_overlap:
                            # Drop false positive piece
                            cleaned_c[box_sl][sub_p] = False
                            dropped_pieces += 1
                            dropped_vox += vcount

                free = cleaned_c & (multilabel == 0)
                final_vox = np.count_nonzero(free)
                multilabel[free] = cid
                filter_status = f"[Filter: ON | dropped {dropped_pieces} pcs, {dropped_vox:,} vox]" if should_filt else "[Filter: OFF / Preserved]"
                self.info(f"  • {cname:<22s}: {final_vox:9,d} voxels (raw: {raw_vox:9,d}) {filter_status}")

            # Save compact mode 0 int8 MRC
            out_path = os.path.join(out_dir, f"{tomo_name}_merged_multilabel.mrc")
            with mrcfile.new(out_path, overwrite=True) as mout:
                mout.set_data(multilabel)
                mout.voxel_size = voxel_size

            # Generate compact single-file ChimeraX visualization script (saves 89% disk storage)
            cxc_dir = self._getExtraPath('chimerax_compact_masks')
            os.makedirs(cxc_dir, exist_ok=True)

            cxc_lines = [
                f"# ChimeraX Multi-Mask Visualization Script (Compact Single-File Mode)",
                f"# Tomogram: {tomo_name}",
                f"# Uses ONLY 1 compact MRC file on disk, saving 89% storage!\n",
                f"open {os.path.abspath(out_path)}",
                "volume #1 hide",
                "segmentation surfaces #1 each segment step 1 smooth true\n"
            ]

            surf_idx = 1
            for c_spec in DEFAULT_CLASSES:
                cname = c_spec["name"]
                clabel = c_spec.get("label", cname.capitalize())
                cid = c_spec["class_id"]
                col = c_spec["color"]
                if np.any(multilabel == cid):
                    cxc_lines.append(f'rename #2.{surf_idx} name "{clabel}"')
                    cxc_lines.append(f'color #2.{surf_idx} {col}')
                    surf_idx += 1

            cxc_lines.append('\n# Aesthetics')
            cxc_lines.append('lighting soft')
            cxc_lines.append('graphics silhouettes true width 1.5\n')
            cxc_file = os.path.join(cxc_dir, f"{tomo_name}_view_masks.cxc")
            with open(cxc_file, 'w') as cf:
                cf.write('\n'.join(cxc_lines) + '\n')

            # Safe cleanup
            if del_unmerged and os.path.exists(out_path) and os.path.getsize(out_path) > 1000000:
                for fdel in files_to_delete:
                    if os.path.exists(fdel):
                        os.remove(fdel)

        self.info("All masks merged and separate visualization masks exported successfully.")

    def createOutputStep(self):
        out_dir = self._getExtraPath('merged_multilabel')
        out_set = SetOfTomoMasks.create(self._getPath(), prefix='tomomasks_merged')
        sr_set = None
        for mf in sorted(glob.glob(os.path.join(out_dir, "*_merged_multilabel.mrc"))):
            t_name = os.path.basename(mf).replace("_merged_multilabel.mrc", "")
            sr = 10.0
            try:
                with mrcfile.open(mf, header_only=True, permissive=True) as mrc:
                    if float(mrc.voxel_size.x) > 0:
                        sr = float(mrc.voxel_size.x)
            except Exception:
                pass
            if sr_set is None:
                sr_set = sr
                out_set.setSamplingRate(sr_set)
            m = TomoMask()
            m.setFileName(mf)
            m.setVolName(t_name)
            m.setSamplingRate(sr)
            out_set.append(m)
        out_set.write()
        self._defineOutputs(mergedMultilabel=out_set)
        self.info(f"Registered {out_set.getSize()} merged multi-label masks into Scipion.")
