# **************************************************************************
#
# Authors:     Kevin
#
# Scipion - Molecular Modeling and Cryo-EM Reconstruction Platform
#
# **************************************************************************

import os
import subprocess
import numpy as np
import mrcfile
from scipy import ndimage

from pyworkflow.protocol.params import (PointerParam, FloatParam, IntParam,
                                        BooleanParam, StringParam, EnumParam)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, SetOfTomoMasks, TomoMask
from .. import Plugin


class ProtEasymodeCleanMembrane(EMProtocol):
    """
    Protocol to split continuous membrane segmentations (from MemBrain-seg, EasyMode,
    or other sources) into discrete disconnected pieces.

    Enables automatic and manual removal of false-positive structures:
      - Microtubules incorrectly segmented as multi-lamellar membranes
      - Vault complexes, actin filaments, and ice contaminants
      - Thin connecting bridges where filaments/vaults touch membrane surfaces
      - Automated dust / small debris filtering
      - Native ChimeraX inspection scripts with colored individual surface pieces
    """
    _label = 'clean / split membrane segmentation'
    _possibleOutputs = {
        'outputMasks': SetOfTomoMasks,
        'labeledMasks': SetOfTomoMasks
    }

    def _defineParams(self, form):
        form.addSection('Input')
        form.addParam('inputMasks', PointerParam, pointerClass='SetOfTomoMasks,SetOfTomograms',
                      label='Input Segmentation Masks', important=True,
                      help='Select the segmentation masks (e.g. from MemBrain-seg, EasyMode, or imported masks).')

        form.addSection('Bridge Breaking & Separation')
        form.addParam('breakBridges', BooleanParam, default=True,
                      label='Break Thin Connecting Bridges?',
                      help='Uses morphological opening to sever thin 1-2 voxel bridges where microtubules, '
                           'filaments, or vaults touch the membrane, cleanly detaching them into separate pieces.')
        form.addParam('bridgeRadius', IntParam, default=1,
                      label='Bridge Breaking Radius (voxels)',
                      condition='breakBridges',
                      help='Radius for bridge severing. Recommended: 1 for standard 10 Å/px tomograms.')

        form.addSection('Dust & Debris Filtering')
        form.addParam('minVoxels', IntParam, default=500,
                      label='Minimum Piece Volume (voxels)',
                      help='Disconnected pieces smaller than this volume are automatically removed as noise/dust.')
        form.addParam('keepTopN', IntParam, default=0,
                      label='Keep Only Top N Largest Pieces (0 = all)',
                      help='If > 0, retains only the N largest continuous membrane sheets (e.g. 5 or 10) '
                           'and automatically drops all smaller fragments.')

        form.addSection('Microtubule & Filament Auto-Filtering')
        form.addParam('filterFilaments', BooleanParam, default=False,
                      label='Auto-Filter Tubular Filaments / Microtubules?',
                      help='Computes the 3D inertia structure tensor for each piece. Pieces with high '
                           'linearity (tubularity) are classified as microtubules/filaments and automatically removed.')
        form.addParam('tubularityThreshold', FloatParam, default=0.75,
                      label='Tubularity Threshold (0.0 to 1.0)',
                      condition='filterFilaments',
                      help='Minimum linearity index (lambda1 - lambda2)/lambda1 to classify a piece as a tubular filament.')

        form.addSection('Targeted Manual Pruning')
        form.addParam('dropPieces', StringParam, default='',
                      label='Specific Piece IDs to Drop',
                      help='Comma-separated list of piece IDs to delete (e.g. "5, 7, 12"). '
                           'Piece IDs correspond to the size ranking seen in ChimeraX inspection.')
        form.addParam('keepPieces', StringParam, default='',
                      label='Specific Piece IDs to Keep Exclusively',
                      help='Optional: Comma-separated list of piece IDs to keep exclusively (e.g. "1, 2, 3").')

        form.addSection('Outputs & Visualization')
        form.addParam('outputFormat', EnumParam,
                      choices=['int8 (Standard Binary Mask)', 'float32', 'uint16'],
                      default=0, label='Cleaned Mask Data Format',
                      help='Format for output cleaned binary mask files.')
        form.addParam('exportChimeraX', BooleanParam, default=True,
                      label='Generate ChimeraX Inspection Script?',
                      help='Generates a .cxc script in the extra directory that automatically loads each '
                           'disconnected piece as an independent, colored 3D surface model in ChimeraX.')

    def _insertAllSteps(self):
        self._insertFunctionStep('cleanSegmentationStep')
        self._insertFunctionStep('createOutputStep')

    def _break_thin_bridges(self, binary_data, radius=1):
        struct = ndimage.generate_binary_structure(3, 1)
        if radius > 1:
            struct = ndimage.iterate_structure(struct, radius)
        eroded = ndimage.binary_erosion(binary_data, structure=struct)
        reconstructed = ndimage.binary_dilation(eroded, structure=struct, iterations=radius, mask=binary_data)
        return reconstructed

    def _calculate_linearity(self, coords):
        """
        Computes the linearity index from the inertia/covariance tensor:
        L = (lambda1 - lambda2) / lambda1
        Tubular filaments/microtubules have L close to 1.0, while flat membrane sheets have L close to 0.
        """
        if len(coords) < 10:
            return 0.0
        cov = np.cov(coords, rowvar=False)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # l1 >= l2 >= l3
        l1, l2, l3 = eigenvalues[0], eigenvalues[1], eigenvalues[2]
        if l1 <= 1e-7:
            return 0.0
        linearity = (l1 - l2) / l1
        return float(linearity)

    def cleanSegmentationStep(self):
        in_masks = self.inputMasks.get()
        out_dir = self._getExtraPath('cleaned_results')
        labeled_dir = self._getExtraPath('labeled_results')
        cxc_dir = self._getExtraPath('chimerax_scripts')
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(labeled_dir, exist_ok=True)
        os.makedirs(cxc_dir, exist_ok=True)

        min_vox = self.minVoxels.get()
        break_br = self.breakBridges.get()
        br_rad = self.bridgeRadius.get()
        filter_fil = self.filterFilaments.get()
        tub_thresh = self.tubularityThreshold.get()
        top_n = self.keepTopN.get()

        drop_str = self.dropPieces.get().strip()
        drop_ids = {int(x.strip()) for x in drop_str.split(',') if x.strip().isdigit()} if drop_str else set()

        keep_str = self.keepPieces.get().strip()
        keep_ids = {int(x.strip()) for x in keep_str.split(',') if x.strip().isdigit()} if keep_str else None

        palette = [
            "cornflower blue", "coral", "medium sea green", "orchid",
            "gold", "deep sky blue", "tomato", "medium purple",
            "khaki", "turquoise", "light salmon", "dark cyan"
        ]

        total_masks = in_masks.getSize()
        self.info(f"Processing {total_masks} segmentation mask(s)...")

        for idx, item in enumerate(in_masks, 1):
            mask_path = os.path.abspath(item.getFileName())
            base_name = os.path.splitext(os.path.basename(mask_path))[0]
            self.info(f"[{idx}/{total_masks}] Processing: {base_name}")

            with mrcfile.open(mask_path) as m:
                data = m.data.copy()
                voxel_size = m.voxel_size

            binary = (data > 0.5).astype(np.uint8)
            initial_count = np.count_nonzero(binary)

            if break_br:
                binary = self._break_thin_bridges(binary, radius=br_rad)

            struct = ndimage.generate_binary_structure(3, 2)
            labeled, num_features = ndimage.label(binary, structure=struct)

            if num_features == 0:
                self.warning(f"No features found in {base_name}.")
                continue

            sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
            sorted_order = np.argsort(sizes)[::-1]  # descending

            # Map ranked labels
            mapping = np.zeros(num_features + 1, dtype=np.int32)
            filament_dropped = set()
            ranked_sizes = []

            rank = 1
            for orig_idx in sorted_order:
                v_count = int(sizes[orig_idx])
                if v_count < min_vox:
                    continue

                if filter_fil:
                    coords = np.argwhere(labeled == (orig_idx + 1))
                    lin = self._calculate_linearity(coords)
                    if lin >= tub_thresh:
                        filament_dropped.add(rank)
                        self.info(f"  Piece {rank} classified as tubular filament (linearity={lin:.2f}) -> Auto-dropped")

                mapping[orig_idx + 1] = rank
                ranked_sizes.append((rank, v_count))
                rank += 1

            sorted_labeled = mapping[labeled]
            total_valid_pieces = len(ranked_sizes)

            self.info(f"  Found {num_features} total components: {total_valid_pieces} >= {min_vox} voxels, "
                      f"{num_features - total_valid_pieces} dust specks auto-removed.")

            # Print top pieces in log
            for r, sz in ranked_sizes[:10]:
                self.info(f"    Piece {r:2d}: {sz:9,d} voxels")

            # Construct clean binary mask
            final_binary = np.zeros_like(binary, dtype=np.uint8)
            for p_id, sz in ranked_sizes:
                if keep_ids is not None and p_id not in keep_ids:
                    continue
                if p_id in drop_ids or p_id in filament_dropped:
                    continue
                if top_n > 0 and p_id > top_n:
                    continue
                final_binary[sorted_labeled == p_id] = 1

            final_count = np.count_nonzero(final_binary)
            self.info(f"  Retained voxels: {final_count:,} / {initial_count:,} ({final_count / initial_count * 100:.1f}%)")

            # Save cleaned binary mask
            fmt_map = {0: np.int8, 1: np.float32, 2: np.uint16}
            out_dtype = fmt_map.get(self.outputFormat.get(), np.int8)
            clean_out = os.path.join(out_dir, f"{base_name}_cleaned.mrc")
            with mrcfile.new(clean_out, overwrite=True) as m_out:
                m_out.set_data(final_binary.astype(out_dtype))
                m_out.voxel_size = voxel_size

            # Save integer-labeled mask for ChimeraX
            labeled_out = os.path.join(labeled_dir, f"{base_name}_labeled.mrc")
            with mrcfile.new(labeled_out, overwrite=True) as m_lab:
                m_lab.set_data(sorted_labeled.astype(np.int16))
                m_lab.voxel_size = voxel_size

            # Generate ChimeraX inspection script
            if self.exportChimeraX.get():
                cxc_file = os.path.join(cxc_dir, f"{base_name}_inspect_chimerax.cxc")
                with open(cxc_file, 'w') as f:
                    f.write("# ChimeraX inspection script for disconnected membrane pieces\n")
                    f.write(f"# Tomogram: {base_name}\n\n")
                    f.write(f"open {labeled_out}\n")
                    f.write("volume #1 hide\n")
                    f.write("segmentation surfaces #1 each segment step 1 smooth true\n\n")
                    f.write("# Distinct colors for each individual piece:\n")
                    for i in range(1, min(total_valid_pieces + 1, 30)):
                        col = palette[(i - 1) % len(palette)]
                        f.write(f"color #2.{i} {col}\n")
                    f.write("\n# ===============================================================\n")
                    f.write("# TO REMOVE FALSE POSITIVES (MICROTUBULES / VAULTS / FILAMENTS):\n")
                    f.write("# 1. Click on the unwanted piece in the 3D window.\n")
                    f.write("# 2. ChimeraX highlights its sub-model ID (e.g. #2.5) in the Model Panel.\n")
                    f.write("# 3. Delete or hide it: close #2.5  or  hide #2.5\n")
                    f.write("# 4. Enter the piece ID (e.g. 5) into Scipion's 'Specific Piece IDs to Drop' parameter.\n")
                    f.write("# ===============================================================\n")
                self.info(f"  Generated ChimeraX inspection script: {cxc_file}")

        self.info("Clean segmentation step completed.")

    def createOutputStep(self):
        in_masks = self.inputMasks.get()
        out_dir = self._getExtraPath('cleaned_results')
        labeled_dir = self._getExtraPath('labeled_results')

        # Cleaned SetOfTomoMasks
        out_masks = SetOfTomoMasks.create(self._getPath(), prefix='tomomasks_cleaned')
        out_masks.copyInfo(in_masks)
        out_masks.setDim(in_masks.getDimensions())
        out_masks.setSamplingRate(in_masks.getSamplingRate())

        # Labeled SetOfTomoMasks
        out_labeled = SetOfTomoMasks.create(self._getPath(), prefix='tomomasks_labeled')
        out_labeled.copyInfo(in_masks)
        out_labeled.setDim(in_masks.getDimensions())
        out_labeled.setSamplingRate(in_masks.getSamplingRate())

        for item in in_masks:
            base_name = os.path.splitext(os.path.basename(item.getFileName()))[0]
            clean_file = os.path.join(out_dir, f"{base_name}_cleaned.mrc")
            labeled_file = os.path.join(labeled_dir, f"{base_name}_labeled.mrc")

            if os.path.exists(clean_file):
                mask = TomoMask()
                mask.copyInfo(item)
                mask.setFileName(clean_file)
                mask.setVolName(item.getVolName() if hasattr(item, 'getVolName') and item.getVolName() else item.getFileName())
                mask.setSamplingRate(item.getSamplingRate())
                out_masks.append(mask)

            if os.path.exists(labeled_file):
                lab_mask = TomoMask()
                lab_mask.copyInfo(item)
                lab_mask.setFileName(labeled_file)
                lab_mask.setVolName(item.getVolName() if hasattr(item, 'getVolName') and item.getVolName() else item.getFileName())
                lab_mask.setSamplingRate(item.getSamplingRate())
                out_labeled.append(lab_mask)

        out_masks.write()
        out_labeled.write()

        self._defineOutputs(outputMasks=out_masks, labeledMasks=out_labeled)
        self.info(f"Registered {out_masks.getSize()} cleaned mask(s) into Scipion.")
