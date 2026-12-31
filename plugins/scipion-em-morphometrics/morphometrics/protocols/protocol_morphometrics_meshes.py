# -*- coding: utf-8 -*-
import os
import shutil
import yaml
import numpy as np
import mrcfile
from pyworkflow.protocol.params import PointerParam, IntParam, FloatParam, StringParam
from pwem.protocols import EMProtocol
from morphometrics import Plugin


class MorphometricsMeshes(EMProtocol):
    """
    Wrapper for surface_morphometrics/segmentation_to_meshes.py.
    Converts segmented membrane volumes (SetOfTomoMasks or SetOfTomograms)
    into 3D Screened Poisson meshes (.ply and .surface.vtp).
    """
    _label = 'segmentation to meshes'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputTomograms', PointerParam,
                      pointerClass='SetOfTomoMasks, SetOfTomograms',
                      label='Input Segmentations',
                      help='SetOfTomoMasks (e.g. MemBrain, EasyMode) or SetOfTomograms containing integer membrane labels.')
        form.addParam('tomoFilter', StringParam, default='',
                      label='Tomogram name filter (optional)',
                      help='Optional comma-separated substring(s) to process only matching tomograms (e.g. "Position_10_4"). Leave empty to process all.')
        form.addParam('segmentationMapping', StringParam, default='Membrane:1',
                      label='Segmentation mapping',
                      help='Comma-separated list of Name:Value (e.g. Membrane:1 or OMM:1, IMM:2).')

        form.addSection(label='Mesh Parameters')
        form.addParam('downsampleFactor', IntParam, default=1,
                      label='Downsample factor (px)',
                      help='Integer binning factor applied before point-cloud extraction while preserving physical nm scale. '
                           'Use 1 for native resolution, or 2 for fast meshing on large K3 tomograms.')
        form.addParam('octreeDepth', IntParam, default=9,
                      label='Octree depth', help='Higher = more detail, Lower = smoother.')
        form.addParam('smoothingSteps', IntParam, default=1,
                      label='Smoothing iterations', help='Number of iterations for normal estimation.')
        form.addParam('pointWeight', FloatParam, default=0.7,
                      label='Point weight', help='Weight for fitting segmented points vs smoothing.')
        form.addParam('extrapolationDistance', FloatParam, default=0.0,
                      label='Extrapolation distance (nm, 0=auto)',
                      help='Max distance from segmentation points to retain Poisson faces. '
                           '0 (auto) uses max(1.8, 1.8 * effective_voxel_size_nm) so downsampled meshes have no grid holes.')
        form.addParam('maxTriangles', IntParam, default=100000,
                      label='Max triangles', help='Target maximum face count after quadric mesh simplification.')

    def _getSelectedItems(self):
        filt_raw = (self.tomoFilter.get() or '').strip()
        filters = [s.strip() for s in filt_raw.split(',') if s.strip()]
        selected = []
        for item in self.inputTomograms.get():
            fn = item.getFileName()
            ts_id = item.getTsId() if hasattr(item, 'getTsId') and item.getTsId() else os.path.basename(fn)
            if not filters or any(f in fn or f in str(ts_id) for f in filters):
                selected.append(item.getObjId())
        return selected

    def _insertAllSteps(self):
        for obj_id in self._getSelectedItems():
            self._insertFunctionStep(self.processStep, obj_id)

    def _stageInputMrc(self, input_path, out_dir, tomo_base, ds_factor, fallback_apix):
        """Stage a writable (and optionally binned) MRC copy for mrc2xyz.py; returns (path, eff_apix)."""
        staged = os.path.join(out_dir, f'{tomo_base}_input.mrc')
        if ds_factor <= 1:
            shutil.copy2(input_path, staged)
            # Ensure valid voxel size header if missing
            with mrcfile.open(staged, mode='r+', permissive=True) as m:
                apix = float(m.voxel_size.x)
                if apix <= 0 or apix == 1.0:
                    if fallback_apix and fallback_apix > 1.0:
                        apix = float(fallback_apix)
                        m.voxel_size = apix
                    else:
                        apix = 10.0
            return staged, apix

        with mrcfile.open(input_path, mode='r', permissive=True) as m:
            data = np.asarray(m.data)
            apix = float(m.voxel_size.x)
            if apix <= 0 or apix == 1.0:
                apix = float(fallback_apix or 10.0)
            origin = (float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z))
            # Strided max-pooling preserves thin 1-2 px membranes when binning integer labels
            nz, ny, nx = data.shape
            fz = (nz // ds_factor) * ds_factor
            fy = (ny // ds_factor) * ds_factor
            fx = (nx // ds_factor) * ds_factor
            cropped = data[:fz, :fy, :fx]
            binned = cropped.reshape(
                fz // ds_factor, ds_factor,
                fy // ds_factor, ds_factor,
                fx // ds_factor, ds_factor
            ).max(axis=(1, 3, 5))

        eff_apix = apix * ds_factor
        with mrcfile.new(staged, overwrite=True) as out_m:
            out_m.set_data(binned.astype(np.int8))
            out_m.voxel_size = eff_apix
            out_m.header.origin.x = origin[0]
            out_m.header.origin.y = origin[1]
            out_m.header.origin.z = origin[2]
            out_m.update_header_from_data()
            out_m.update_header_stats()
        self.info(f"Downsampled {tomo_base} by {ds_factor}x -> shape {binned.shape}, apix={eff_apix:.2f} A/px")
        return staged, eff_apix

    def processStep(self, tomoId):
        in_set = self.inputTomograms.get()
        tomo = in_set[tomoId]
        input_path = tomo.getFileName()
        tomo_base = os.path.splitext(os.path.basename(input_path))[0]
        fallback_apix = in_set.getSamplingRate() if hasattr(in_set, 'getSamplingRate') else None

        out_dir = self._getExtraPath(tomo_base)
        os.makedirs(out_dir, exist_ok=True)

        ds_factor = max(1, int(self.downsampleFactor.get()))
        staged_mrc, eff_apix = self._stageInputMrc(input_path, out_dir, tomo_base, ds_factor, fallback_apix)

        extrap = float(self.extrapolationDistance.get()) if hasattr(self, 'extrapolationDistance') else 0.0
        if extrap <= 0.0:
            extrap = max(1.8, round(1.8 * (eff_apix / 10.0), 2))
        self.info(f"Using extrapolation_distance={extrap:.2f} nm (effective voxel size={eff_apix / 10.0:.2f} nm)")

        mapping = {}
        for item in self.segmentationMapping.get().split(','):
            if ':' in item:
                k, v = item.split(':')
                mapping[k.strip()] = int(v.strip())

        config = {
            'data_dir': out_dir,
            'work_dir': out_dir,
            'exp_name': 'scipion',
            'segmentation_values': mapping,
            'cores': 1,
            'surface_generation': {
                'angstroms': False,
                'ultrafine': False,
                'extrapolation_distance': extrap,
                'isotropic_remesh': False,
                'target_area': 1.0,
                'simplify': True,
                'max_triangles': int(self.maxTriangles.get()),
                'octree_depth': int(self.octreeDepth.get()),
                'point_weight': float(self.pointWeight.get()),
                'neighbor_count': 400,
                'smoothing_iterations': int(self.smoothingSteps.get()),
            }
        }

        config_path = self._getExtraPath(f'{tomo_base}_config.yml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        morph_home = Plugin.getVar("MORPHOMETRICS_HOME")
        script = os.path.join(morph_home, "segmentation_to_meshes.py")
        python_bin = os.path.join(Plugin.getVar("MORPHOMETRICS_ENV_BIN"), "python")

        args = f'"{script}" "{config_path}" "{staged_mrc}"'
        self.runJob(python_bin, args, env=Plugin.getEnviron())

        # Remove staged input copy to save disk space
        if os.path.exists(staged_mrc):
            os.remove(staged_mrc)

    def _summary(self):
        return ["Converted segmentations to 3D meshes (.ply and .surface.vtp). Use 'Analyze Results' to view in 3D."]
