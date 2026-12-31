# -*- coding: utf-8 -*-
import os
import yaml
from pyworkflow.protocol.params import PointerParam, IntParam, FloatParam, StringParam
from pwem.protocols import EMProtocol
from morphometrics import Plugin

class MorphometricsMeshes(EMProtocol):
    """
    Wrapper for segmentation_to_meshes.py
    Converts segmented volumes into 3D meshes (PLY/STL).
    v2.0: Added YAML config generation.
    """
    _label = 'segmentation to meshes'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputTomograms', PointerParam, pointerClass='SetOfTomograms',
                      label='Input Tomograms', help='Set of tomograms with segmentations.')
        form.addParam('segmentationMapping', StringParam, default='Membrane:1',
                      label='Segmentation mapping', 
                      help='Comma-separated list of Name:Value (e.g. OMM:1, IMM:2).')
        
        form.addSection(label='Mesh Parameters')
        form.addParam('octreeDepth', IntParam, default=9,
                      label='Octree depth', help='Higher = more detail, Lower = smoother.')
        form.addParam('smoothingSteps', IntParam, default=1,
                      label='Smoothing iterations', help='Number of iterations for normal estimation.')
        form.addParam('pointWeight', FloatParam, default=0.7,
                      label='Point weight', help='Weight for fitting segmented points vs smoothing.')

    def _insertAllSteps(self):
        for tomo in self.inputTomograms.get():
            self._insertFunctionStep(self.processStep, tomo.getObjId())

    def processStep(self, tomoId):
        tomo = self.inputTomograms.get()[tomoId]
        input_path = tomo.getFileName()
        tomo_base = os.path.basename(input_path).replace('.mrc', '')
        
        # Create work dir
        out_dir = self._getExtraPath(tomo_base)
        if not os.path.exists(out_dir): os.makedirs(out_dir)
        
        # Generate YAML config
        mapping = {}
        for item in self.segmentationMapping.get().split(','):
            if ':' in item:
                k, v = item.split(':')
                mapping[k.strip()] = int(v.strip())

        config = {
            'data_dir': os.path.dirname(input_path),
            'work_dir': out_dir,
            'exp_name': 'scipion',
            'segmentation_values': mapping,
            'cores': 1,
            'surface_generation': {
                'angstroms': False,
                'ultrafine': False,
                'extrapolation_distance': 1.5,
                'isotropic_remesh': False,
                'target_area': 1.0,
                'simplify': True,
                'max_triangles': 100000,
                'octree_depth': self.octreeDepth.get(),
                'point_weight': self.pointWeight.get(),
                'neighbor_count': 400,
                'smoothing_iterations': self.smoothingSteps.get()
            }
        }
        
        config_path = self._getExtraPath(f'{tomo_base}_config.yml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        morph_home = Plugin.getVar("MORPHOMETRICS_HOME")
        script = os.path.join(morph_home, "segmentation_to_meshes.py")
        python_bin = os.path.join(Plugin.getVar("MORPHOMETRICS_ENV_BIN"), "python")
        
        # Script usage: python segmentation_to_meshes.py config.yml segmentation.mrc
        args = f"{script} {config_path} {input_path}"
        
        self.runJob(python_bin, args, env=Plugin.getEnviron())

    def _summary(self):
        return ["Converted segmentations to 3D meshes using YAML config."]
