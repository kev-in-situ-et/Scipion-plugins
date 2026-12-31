# -*- coding: utf-8 -*-
import os
from pyworkflow.protocol.params import IntParam, FloatParam, PathParam
from pwem.protocols import EMProtocol
from pwem.objects import Volume
from pytom import Plugin

class PyTomCreateMask(EMProtocol):
    """
    Wrapper for pytom_create_mask.py
    Creates a spherical mask for template matching.
    """
    _label = 'create mask'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('voxelSize', FloatParam, default=10.5,
                      label='Voxel Size (A)', help='Voxel size of the output mask.')
        form.addParam('boxSize', IntParam, default=64,
                      label='Box size (px)', help='Shape of square box for the mask. MUST match the template box size.')
        form.addParam('radius', FloatParam, default=12.0,
                      label='Radius (pixels)', help='Radius of the spherical mask in pixels.')
        form.addParam('sigma', FloatParam, default=1.0,
                      label='Sigma (pixels)', help='Smoothing sigma for the mask edge.')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.processStep)

    def processStep(self):
        output_path = self._getPath('mask.mrc')
        
        args = f"-o {output_path} "
        args += f"-b {self.boxSize.get()} --voxel-size {self.voxelSize.get()} "
        args += f"--radius {self.radius.get()} --sigma {self.sigma.get()} "
        
        program = os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "pytom_create_mask.py")
        self.runJob(program, args, env=Plugin.getEnviron())
        
        # Define outputs
        outputMask = Volume()
        outputMask.setFileName(output_path)
        outputMask.setSamplingRate(self.voxelSize.get())
        self._defineOutputs(outputMask=outputMask)

    def _summary(self):
        return [f"Created spherical mask (R={self.radius.get()})."]
