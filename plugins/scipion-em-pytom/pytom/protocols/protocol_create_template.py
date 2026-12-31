# -*- coding: utf-8 -*-
import os
from pyworkflow.protocol.params import PointerParam, PathParam, IntParam, FloatParam, BooleanParam
from pwem.protocols import EMProtocol
from pwem.objects import Volume
from pytom import Plugin

class PyTomCreateTemplate(EMProtocol):
    """
    Wrapper for pytom_create_template.py
    Prepares a template from an input MRC file.
    """
    _label = 'create template'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputVolume', PointerParam, pointerClass='Volume',
                      label='Input Volume', help='Volume to be used as template.')
        form.addParam('outputVoxelSize', FloatParam, default=10.5,
                      label='Output Voxel Size (A)', help='Voxel size of the output template. MUST match the voxel size of your tomograms.')
        form.addParam('boxSize', IntParam, default=64,
                      label='Box size (px)', help='Desired size for the output box of the template in pixels. MUST match the mask box size.')
        form.addParam('invert', BooleanParam, default=True,
                      label='Invert density?', help='Invert density (black particle on white background).')
        form.addParam('center', BooleanParam, default=True,
                      label='Center template?', help='Center the template in the box.')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.processStep)

    def processStep(self):
        input_path = self.inputVolume.get().getFileName()
        output_path = self._getPath('template.mrc')
        
        args = f"-i {input_path} -o {output_path} "
        args += f"-b {self.boxSize.get()} --output-voxel-size-angstrom {self.outputVoxelSize.get()} "
        if self.invert.get(): args += "--invert "
        if self.center.get(): args += "--center "
        
        program = os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "pytom_create_template.py")
        self.runJob(program, args, env=Plugin.getEnviron())
        
        # Define outputs after execution
        outputTemplate = Volume()
        outputTemplate.setFileName(output_path)
        outputTemplate.setSamplingRate(self.outputVoxelSize.get())
        self._defineOutputs(outputTemplate=outputTemplate)
        self._defineSourceRelation(self.inputVolume, outputTemplate)

    def _summary(self):
        return [f"Created template at {self.outputVoxelSize.get()} A/px."]
