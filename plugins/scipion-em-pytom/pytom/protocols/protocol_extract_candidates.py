# -*- coding: utf-8 -*-
import os
import starfile
from pyworkflow.protocol.params import PointerParam, IntParam, FloatParam, BooleanParam
from pwem.protocols import EMProtocol
from tomo.objects import SetOfCoordinates3D, Coordinate3D
from tomo.constants import CENTER_GRAVITY, TR_RELION
from pytom import Plugin

class PyTomExtractCandidates(EMProtocol):
    """
    Extract particles based on PyTom template matching results.
    Allows specifying a CC threshold (e.g., from the ROC estimation).
    """
    _label = 'extract candidates'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputMatchJob', PointerParam, pointerClass='PyTomMatchTemplate',
                      label='Match Template Job', help='Select the match template job to extract from.')
        
        form.addSection(label='Extraction Parameters')
        form.addParam('useAutoThreshold', BooleanParam, default=True,
                      label='Use ROC auto-threshold?', 
                      help='If enabled, use the optimal threshold calculated for each tomogram during the match job.')
        form.addParam('ccThreshold', FloatParam, default=0.44,
                      condition='not useAutoThreshold',
                      label='Manual CC Threshold', 
                      help='Only used if ROC auto-threshold is disabled.')
        form.addParam('numCandidates', IntParam, default=1000,
                      label='Max particles per tomo', help='Maximum number of particles to extract per tomogram.')
        form.addParam('particleDiameter', FloatParam, default=180.0,
                      label='Particle diameter (A)', help='Diameter for peak cleaning.')
        form.addParam('boxSize', IntParam, default=128,
                      label='Extraction box size (px)', help='Size of the extraction box.')
        form.addParam('relion5', BooleanParam, default=True,
                      label='Relion 5 compatible?', help='Write coordinates in Angstroms for Relion 5.')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.initStep)
        match_job = self.inputMatchJob.get()
        for tomo in match_job.inputTomograms.get():
            self._insertFunctionStep(self.extractStep, tomo.getObjId())
        self._insertFunctionStep(self.finishStep)

    def initStep(self):
        match_job = self.inputMatchJob.get()
        coord_set = SetOfCoordinates3D(filename=self._getPath('coordinates3d.sqlite'))
        coord_set.setPrecedents(match_job.inputTomograms.get())
        coord_set.setSamplingRate(match_job.inputTomograms.get().getSamplingRate())
        coord_set.setBoxSize(self.boxSize.get())
        self._defineOutputs(outputCoordinates=coord_set)
        self._defineSourceRelation(match_job.inputTomograms, coord_set)
        coord_set.write()
        coord_set.close()

    def extractStep(self, tomo_id):
        match_job = self.inputMatchJob.get()
        tomo = match_job.inputTomograms.get()[tomo_id]
        tomo_base = os.path.basename(tomo.getFileName()).replace('.mrc', '')
        
        # Path to the job.json from the MATCH job
        job_json = match_job._getExtraPath(f'match_{tomo_base}/{tomo_base}_job.json')
        
        # Determine CC threshold
        cc_thresh = self.ccThreshold.get()
        if self.useAutoThreshold.get():
            log_path = match_job._getExtraPath(f'match_{tomo_base}/roc_estimation.log')
            if os.path.exists(log_path):
                import re
                with open(log_path, 'r') as f:
                    content = f.read()
                    match = re.search(r"optimal correlation coefficient threshold is ([\d\.]+)", content)
                    if match:
                        cc_thresh = float(match.group(1))
                        self.info(f"Using auto-threshold for {tomo_base}: {cc_thresh}")
                    else:
                        self.info(f"WARNING: Could not find auto-threshold for {tomo_base}, falling back to manual: {cc_thresh}")
            else:
                self.info(f"WARNING: ROC log missing for {tomo_base}, falling back to manual: {cc_thresh}")

        args = f"-j {job_json} --particle-diameter {self.particleDiameter.get()} "
        args += f"-n {self.numCandidates.get()} -c {cc_thresh} "
        if self.relion5.get():
            args += "--relion5-compat "
            
        self.runJob(os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "pytom_extract_candidates.py"), 
                    args, env=Plugin.getEnviron())

        # Import into Scipion
        star_file = match_job._getExtraPath(f'match_{tomo_base}/{tomo_base}_particles.star')
        if os.path.exists(star_file):
            from emtable import Table
            from reliontomo.convert.convertBase import getTransformMatrixFromRow
            
            coord_set = self.outputCoordinates
            coord_set.enableAppend()
            table = Table(); table.read(star_file)
            for row in table:
                coord = Coordinate3D()
                coord.setVolume(tomo)
                sRate = tomo.getSamplingRate()
                coord.setX(float(row.rlnCenteredCoordinateXAngst) / sRate, CENTER_GRAVITY)
                coord.setY(float(row.rlnCenteredCoordinateYAngst) / sRate, CENTER_GRAVITY)
                coord.setZ(float(row.rlnCenteredCoordinateZAngst) / sRate, CENTER_GRAVITY)
                # Fix: PyTom uses rlnAngleRot instead of rlnTomoSubtomogramRot
                rot = row.get('rlnTomoSubtomogramRot', row.get('rlnAngleRot', 0.0))
                tilt = row.get('rlnTomoSubtomogramTilt', row.get('rlnAngleTilt', 0.0))
                psi = row.get('rlnTomoSubtomogramPsi', row.get('rlnAnglePsi', 0.0))
                
                from reliontomo.convert.convertBase import genTransformMatrix
                coord.setMatrix(genTransformMatrix(0.0, 0.0, 0.0, float(rot), float(tilt), float(psi), 1.0), convention=TR_RELION)
                coord_set.append(coord)
            coord_set.write()
            coord_set.close()

    def finishStep(self):
        pass

    def _summary(self):
        if hasattr(self, 'outputCoordinates'):
            thresh_str = "ROC auto-threshold" if self.useAutoThreshold.get() else f"CC threshold {self.ccThreshold.get()}"
            return [f"Extracted {self.outputCoordinates.getSize()} particles using {thresh_str}."]
        return ["Extracting candidates..."]
