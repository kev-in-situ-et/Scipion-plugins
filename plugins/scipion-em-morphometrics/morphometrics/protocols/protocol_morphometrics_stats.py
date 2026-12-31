# -*- coding: utf-8 -*-
import os
import yaml
from pyworkflow.protocol.params import PointerParam, StringParam, PathParam
from pwem.protocols import EMProtocol
from morphometrics import Plugin

class MorphometricsStats(EMProtocol):
    """
    Wrapper for morphometrics_stats.py
    Generates statistical reports from morphometrics data.
    """
    _label = 'morphometrics stats'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('workDir', PathParam, label='Working directory',
                      help='Path to the directory containing processed morphometrics data (from curvature job).')
        form.addParam('experimentName', StringParam, default='scipion_stats',
                      label='Experiment name', help='Name for the generated statistical report.')
        form.addParam('segmentationMapping', StringParam, default='Membrane:1',
                      label='Segmentation mapping', 
                      help='Must match the mapping used in the mesh generation step (e.g. OMM:1).')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.processStep)

    def processStep(self):
        work_dir = self.workDir.get()
        exp_name = self.experimentName.get()
        
        # Re-generate same mapping used in previous steps
        mapping = {}
        for item in self.segmentationMapping.get().split(','):
            if ':' in item:
                k, v = item.split(':')
                mapping[k.strip()] = int(v.strip())

        config = {
            'work_dir': work_dir,
            'exp_name': exp_name,
            'segmentation_values': mapping
        }
        
        config_path = self._getExtraPath('stats_config.yml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        morph_home = Plugin.getVar("MORPHOMETRICS_HOME")
        script = os.path.join(morph_home, "morphometrics_stats.py")
        python_bin = os.path.join(Plugin.getVar("MORPHOMETRICS_ENV_BIN"), "python")
        
        # Usage: python morphometrics_stats.py config.yml experiment_name
        args = f"{script} {config_path} {exp_name}"
        
        self.runJob(python_bin, args, env=Plugin.getEnviron())

    def _summary(self):
        return [f"Generated statistical report for experiment '{self.experimentName.get()}'."]
