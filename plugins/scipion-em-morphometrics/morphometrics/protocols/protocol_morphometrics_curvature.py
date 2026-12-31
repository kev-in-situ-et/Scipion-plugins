# -*- coding: utf-8 -*-
import os
import yaml
from pyworkflow.protocol.params import IntParam, FloatParam, PathParam
from pwem.protocols import EMProtocol
from morphometrics import Plugin

class MorphometricsCurvature(EMProtocol):
    """
    Wrapper for run_pycurv.py
    Performs surface curvature analysis on 3D meshes using a YAML config.
    v2.0: Added YAML generation and correct script wrapper.
    """
    _label = 'curvature calculation'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputDir', PathParam, label='Input directory or file (VTP)',
                      help='Path to the directory or specific .surface.vtp file.')
        
        form.addSection(label='Curvature Parameters')
        form.addParam('radiusHit', FloatParam, default=9.0,
                      label='Radius hit (nm)', help='Radius for neighborhood determination. 8-15 is standard.')
        form.addParam('minComponent', IntParam, default=30,
                      label='Min component size', help='Minimum number of triangles for a component.')
        form.addParam('excludeBorders', FloatParam, default=1.0,
                      label='Exclude borders (nm)', help='Distance from edges to exclude from calculation.')
        form.addParam('numberOfCores', IntParam, default=8,
                      label='Number of cores', help='Number of CPU cores to use.')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.processStep)

    def processStep(self):
        input_path = self.inputDir.get()
        if os.path.isfile(input_path):
            work_dir = os.path.dirname(input_path)
            input_file = os.path.basename(input_path)
        else:
            work_dir = input_path
            input_file = None

        # Generate YAML config for pycurv
        config = {
            'work_dir': work_dir,
            'cores': self.numberOfCores.get(),
            'curvature_measurements': {
                'radius_hit': self.radiusHit.get(),
                'min_component': self.minComponent.get(),
                'exclude_borders': self.excludeBorders.get()
            }
        }
        
        config_path = self._getExtraPath(f'pycurv_config.yml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        morph_home = Plugin.getVar("MORPHOMETRICS_HOME")
        script = os.path.join(morph_home, "run_pycurv.py")
        python_bin = os.path.join(Plugin.getVar("MORPHOMETRICS_ENV_BIN"), "python")
        
        # Usage: run_pycurv.py config.yml [filename]
        args = f"{script} {config_path}"
        if input_file:
            args += f" {input_file}"
        
        self.runJob(python_bin, args, env=Plugin.getEnviron())

    def _summary(self):
        return [f"Calculated curvature with radius {self.radiusHit.get()} nm."]
