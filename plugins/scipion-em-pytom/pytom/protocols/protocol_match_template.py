# -*- coding: utf-8 -*-
import os
import json
import numpy as np
from pyworkflow.protocol.params import PointerParam, IntParam, FloatParam, StringParam, EnumParam, BooleanParam
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, SetOfCoordinates3D, Coordinate3D
from tomo.constants import BOTTOM_LEFT_CORNER, SCIPION
from pytom import Plugin

class PyTomMatchTemplate(EMProtocol):
    """
    Wrapper for PyTom Template Matching workflow.
    Handles matching and ROC estimation to suggest an optimal CC threshold.
    Can optionally extract particles immediately using the ROC results.
    """
    _label = 'match template'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputTomograms', PointerParam, pointerClass='SetOfTomograms',
                      label='Input Tomograms', help='Set of tomograms to search in.')
        form.addParam('inputTemplate', PointerParam, pointerClass='Volume',
                      label='Input Template', help='Template volume (from create template).')
        form.addParam('inputMask', PointerParam, pointerClass='Volume',
                      label='Input Mask', help='Mask volume (from create mask).')
        form.addParam('useTomoMasks', BooleanParam, default=False,
                      label='Use per-tomogram masks?', help='If enabled, provide a set of masks matching your tomograms below.')
        form.addParam('inputTomoMasks', PointerParam, pointerClass='SetOfTomoMasks',
                      condition='useTomoMasks',
                      label='Input Tomogram Masks',
                      help='Optional set of masks, one per tomogram (e.g. from MemBrain).')
        
        form.addSection(label='Matching Parameters')
        form.addParam('particleDiameter', FloatParam, default=180.0,
                      label='Particle diameter (A)', help='Estimated diameter of the particle.')
        form.addParam('angularSearch', FloatParam, default=-1.0,
                      label='Angular search step (deg)', 
                      help='Override automatic angular sampling. Set to a positive value (e.g. 15.0) for speed.')
        form.addParam('zSymmetry', IntParam, default=1,
                      label='Z-axis symmetry', 
                      help='Rotational symmetry of the template around the Z-axis.')
        form.addParam('minAngle', FloatParam, default=-48.0,
                      label='Min Tilt Angle (deg)')
        form.addParam('maxAngle', FloatParam, default=60.0,
                      label='Max Tilt Angle (deg)')
        
        form.addSection(label='CTF Parameters')
        form.addParam('defocus', FloatParam, default=3.0,
                      label='Defocus (um)')
        form.addParam('amplitude', FloatParam, default=0.08,
                      label='Amplitude contrast')
        form.addParam('spherical', FloatParam, default=2.7,
                      label='Spherical aberration')
        form.addParam('voltage', FloatParam, default=300.0,
                      label='Voltage (kV)')
        form.addParam('ctfModel', EnumParam, choices=['phase-flip', 'none'], default=0,
                      label='CTF model', help='CTF correction model.')

        form.addSection(label='Performance & Search')
        form.addParam('halfPrecision', BooleanParam, default=True,
                      label='Use half precision?', help='Use float16 for faster computation.')
        form.addParam('volumeSplit', StringParam, default='1 1 1',
                      label='Volume split (X Y Z)',
                      help='Split tomogram into X Y Z subvolumes (e.g. "2 2 1") to reduce GPU memory usage. Large tomograms (>240M voxels, e.g. K3 1440x1022x260) automatically use "2 2 1" if left at "1 1 1".')
        form.addParam('randomPhaseCorrection', BooleanParam, default=False,
                      label='Random phase correction?', 
                      help='Estimate the score distribution by matching a phase-randomized version of the template and subtract it. Improves accuracy but doubles matching time.')
        form.addParam('gpuList', StringParam, default='0 1',
                      label='GPU IDs', help='Space-separated list of GPU IDs to use.')
        form.addParam('searchZ', StringParam, default='10 210',
                      label='Search Z range (px)', help='Min and max Z slices to search.')
        form.addParam('tomogramMask', PointerParam, pointerClass='SetOfTomoMasks, SetOfVolumes', allowsNull=True,
                      label='Tomogram Mask', help='Select SetOfTomogramMasks or SetOfVolumes to restrict search space.')
        form.addParam('numCandidates', IntParam, default=1000,
                      label='Candidates for ROC', help='Number of top candidates to use for ROC estimation.')

        form.addSection(label='Immediate Extraction (Optional)')
        form.addParam('doExtract', BooleanParam, default=True,
                      label='Extract particles immediately?', 
                      help='If enabled, particles will be extracted using the ROC auto-threshold as each tomogram finishes.')
        form.addParam('ccThresholdManual', FloatParam, default=0.44,
                      condition='not doExtract',
                      label='Manual CC Threshold', help='Only used if immediate extraction is enabled but ROC fails.')
        form.addParam('boxSize', IntParam, default=128,
                      condition='doExtract',
                      label='Extraction box size (px)')

    def _insertAllSteps(self):
        if self.doExtract.get():
            self._insertFunctionStep(self.initCoordStep)
        
        for tomo in self.inputTomograms.get():
            tomo_id = tomo.getObjId()
            self._insertFunctionStep(self.matchStep, tomo_id)
            self._insertFunctionStep(self.rocStep, tomo_id)
            if self.doExtract.get():
                self._insertFunctionStep(self.extractAndIncrementalStep, tomo_id)
        self._insertFunctionStep(self.finishStep)

    def initCoordStep(self):
        coord_set = SetOfCoordinates3D(filename=self._getPath('coordinates3d.sqlite'))
        coord_set.setPrecedents(self.inputTomograms.get())
        coord_set.setSamplingRate(self.inputTomograms.get().getSamplingRate())
        coord_set.setBoxSize(self.boxSize.get())
        self._defineOutputs(outputCoordinates=coord_set)
        self._defineSourceRelation(self.inputTomograms, coord_set)
        coord_set.write()
        coord_set.close()

    def matchStep(self, tomo_id):
        tomo = self.inputTomograms.get()[tomo_id]
        tomo_path = tomo.getFileName()
        tomo_base = os.path.basename(tomo_path).replace('.mrc', '')
        out_dir = self._getExtraPath(f'match_{tomo_base}')
        if not os.path.exists(out_dir): os.makedirs(out_dir)
        template_path = self.inputTemplate.get().getFileName()
        mask_path = self.inputMask.get().getFileName()
        
        # Per-tomogram mask logic
        active_tomo_mask = None
        if self.useTomoMasks.get() and self.inputTomoMasks.get():
            maskSet = self.inputTomoMasks.get()
            for mask in maskSet:
                if mask.getVolume().getObjId() == tomo_id:
                    active_tomo_mask = mask.getFileName()
                    break

        # Check shapes and pad if necessary
        import mrcfile
        with mrcfile.open(template_path) as m: t_shape = m.data.shape
        with mrcfile.open(mask_path) as m: m_shape = m.data.shape
        if t_shape != m_shape:
            target_shape = max(t_shape[0], m_shape[0])
            new_template = self._getExtraPath('fixed_template.mrc')
            new_mask = self._getExtraPath('fixed_mask.mrc')
            for src, dst, shape in [(template_path, new_template, t_shape), (mask_path, new_mask, m_shape)]:
                with mrcfile.open(src) as m:
                    data = np.pad(m.data.copy(), ((0, target_shape - shape[0]),) * 3, mode='constant')
                    with mrcfile.new(dst, overwrite=True) as n:
                        n.set_data(data); n.voxel_size = m.voxel_size
            template_path, mask_path = new_template, new_mask

        with mrcfile.open(tomo_path, header_only=True) as m:
            tomo_apix = float(m.voxel_size.x)
            tomo_nvox = int(m.header.nx) * int(m.header.ny) * int(m.header.nz)

        args = f"-t {template_path} -m {mask_path} -v {tomo_path} -d {out_dir} "
        if tomo_apix > 0:
            args += f"--voxel-size-angstrom {tomo_apix} "
        args += f"--particle-diameter {self.particleDiameter.get()} "
        if self.angularSearch.get() > 0: args += f"--angular-search {self.angularSearch.get()} "
        if self.zSymmetry.get() > 1: args += f"--z-axis-rotational-symmetry {self.zSymmetry.get()} "
        if self.halfPrecision.get(): args += "--half-precision "
        if self.randomPhaseCorrection.get(): args += "--random-phase-correction "
        vol_split = getattr(self, 'volumeSplit', None)
        split_str = vol_split.get().strip() if (vol_split is not None and vol_split.get()) else '1 1 1'
        if split_str in ('', '1 1 1') and tomo_nvox > 240000000:
            split_str = '2 2 1'
            self.info(f"Large tomogram detected ({tomo_nvox:,} voxels > 240M); auto-enabling --volume-split {split_str} to prevent GPU OOM.")
        if split_str not in ('', '1 1 1'):
            args += f"-s {split_str} "
        args += f"-a {self.minAngle.get()} {self.maxAngle.get()} --defocus {self.defocus.get()} --amplitude {self.amplitude.get()} "
        args += f"--spherical {self.spherical.get()} --voltage {self.voltage.get()} --tomogram-ctf-model {self.getEnumText('ctfModel')} -g {self.gpuList.get()} "
        if self.searchZ.get(): args += f"--search-z {self.searchZ.get()} "
        
        tomo_mask_path = None
        if self.tomogramMask.hasValue():
            mask_val = self.tomogramMask.get()
            if isinstance(mask_val, str):
                tomo_mask_path = mask_val
            elif hasattr(mask_val, 'iterItems') or hasattr(mask_val, '__iter__'):
                tomo_base = os.path.basename(tomo.getFileName()).replace('.mrc', '')
                tomo_ts_id = getattr(tomo, 'getTsId', lambda: '')() or tomo_base
                for mask_item in mask_val:
                    m_fn = mask_item.getFileName()
                    if tomo_base in m_fn or tomo_ts_id in m_fn:
                        tomo_mask_path = m_fn
                        break
        if tomo_mask_path: args += f"--tomogram-mask {tomo_mask_path} "
        
        self.runJob(os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "pytom_match_template.py"), args, env=Plugin.getEnviron())

    def rocStep(self, tomo_id):
        tomo = self.inputTomograms.get()[tomo_id]
        tomo_base = os.path.basename(tomo.getFileName()).replace('.mrc', '')
        job_json = self._getExtraPath(f'match_{tomo_base}/{tomo_base}_job.json')
        
        # Ensure job.json tomogram stem matches tomo_base to handle symlinks with hyphens
        if os.path.exists(job_json):
            try:
                import json
                with open(job_json, 'r') as f:
                    jdata = json.load(f)
                if jdata.get('tomogram') != tomo.getFileName() or jdata.get('tomo_id') != tomo_base:
                    jdata['tomogram'] = tomo.getFileName()
                    jdata['tomo_id'] = tomo_base
                    with open(job_json, 'w') as f:
                        json.dump(jdata, f, indent=4)
            except Exception:
                pass

        args = f"-j {job_json} -n {self.numCandidates.get()} --particle-diameter {self.particleDiameter.get()} --bins 16"
        
        log_path = self._getExtraPath(f'match_{tomo_base}/roc_estimation.log')
        args += f" > {log_path} 2>&1"
        self.runJob(os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "pytom_estimate_roc.py"), args, 
                    env=Plugin.getEnviron())
        
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                import re
                content = f.read()
                match = re.search(r"optimal correlation coefficient threshold is ([\d\.]+)", content)
                if match:
                    threshold = float(match.group(1))
                    self.info(f"Suggested threshold for {tomo_base}: {threshold}")
                    thresh_file = self._getExtraPath('suggested_thresholds.txt')
                    with open(thresh_file, 'a') as tf:
                        tf.write(f"{tomo_id}:{threshold}\n")

    def extractAndIncrementalStep(self, tomo_id):
        tomo = self.inputTomograms.get()[tomo_id]
        tomo_base = os.path.basename(tomo.getFileName()).replace('.mrc', '')
        job_json = self._getExtraPath(f'match_{tomo_base}/{tomo_base}_job.json')
        
        # Ensure job.json tomogram stem matches tomo_base
        if os.path.exists(job_json):
            try:
                import json
                with open(job_json, 'r') as f:
                    jdata = json.load(f)
                if jdata.get('tomogram') != tomo.getFileName() or jdata.get('tomo_id') != tomo_base:
                    jdata['tomogram'] = tomo.getFileName()
                    jdata['tomo_id'] = tomo_base
                    with open(job_json, 'w') as f:
                        json.dump(jdata, f, indent=4)
            except Exception:
                pass

        # Determine CC threshold from ROC log
        cc_thresh = self.ccThresholdManual.get()
        log_path = self._getExtraPath(f'match_{tomo_base}/roc_estimation.log')
        if os.path.exists(log_path):
            import re
            with open(log_path, 'r') as f:
                content = f.read()
                match = re.search(r"optimal correlation coefficient threshold is ([\d\.]+)", content)
                if match:
                    cc_thresh = float(match.group(1))
                    self.info(f"Auto-extracting {tomo_base} with CC: {cc_thresh}")

        args = f"-j {job_json} --particle-diameter {self.particleDiameter.get()} --relion5-compat -n {self.numCandidates.get()} -c {cc_thresh}"
        self.runJob(os.path.join(Plugin.getVar("PYTOM_ENV_BIN"), "pytom_extract_candidates.py"), args, env=Plugin.getEnviron())

        from emtable import Table
        from tomo.constants import TR_RELION, CENTER_GRAVITY
        
        star_file = self._getExtraPath(f'match_{tomo_base}/{tomo_base}_particles.star')
        if os.path.exists(star_file):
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
                rot = row.get('rlnTomoSubtomogramRot', row.get('rlnAngleRot', 0))
                tilt = row.get('rlnTomoSubtomogramTilt', row.get('rlnAngleTilt', 0))
                psi = row.get('rlnTomoSubtomogramPsi', row.get('rlnAnglePsi', 0))
                
                from reliontomo.convert.convertBase import genTransformMatrix
                coord.setMatrix(genTransformMatrix(0, 0, 0, rot, tilt, psi, 1), convention=TR_RELION)
                if 'rlnLCCmax' in row:
                    coord.setScore(float(row.rlnLCCmax))
                coord_set.append(coord)
            coord_set.write()
            coord_set.close()
            # Force project mapper to update to ensure GUI visibility
            self.getProject().mapper.update(coord_set)
            self.getProject().mapper.commit()

    def finishStep(self):
        thresh_file = self._getExtraPath('suggested_thresholds.txt')
        if os.path.exists(thresh_file):
            thresholds = []
            with open(thresh_file, 'r') as f:
                for line in f:
                    try:
                        _, val = line.strip().split(':')
                        thresholds.append(float(val))
                    except ValueError: pass
            
            if thresholds:
                avg_thresh = sum(thresholds) / len(thresholds)
                self.info(f"Average optimal CC threshold: {avg_thresh:.4f}")
                with open(self._getExtraPath('average_threshold.txt'), 'w') as af:
                    af.write(str(avg_thresh))
        
        self.info("Matching and ROC estimation completed.")

    def _summary(self):
        if self.doExtract.get() and hasattr(self, 'outputCoordinates'):
            return [f"Extracted {self.outputCoordinates.getSize()} particles using individual ROC thresholds."]
        
        thresh_file = self._getExtraPath('average_threshold.txt')
        if os.path.exists(thresh_file):
            with open(thresh_file, 'r') as f:
                avg = f.read().strip()
            return [f"Matching complete. Suggested CC: {avg}"]
        return ["Template matching and threshold estimation..."]
