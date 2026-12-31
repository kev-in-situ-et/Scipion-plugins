import os
import glob
import shutil
import mrcfile
import numpy as np

from pyworkflow.protocol.params import (
    StringParam, PointerParam, BooleanParam, FloatParam, EnumParam, FileParam
)
from tomo.objects import SetOfTomograms, Tomogram
from .protocol_train_restore import ProtIsoNet2TrainRestore, INPUT_MODES


class ProtIsoNet2Predict(ProtIsoNet2TrainRestore):
    """
    Apply a previously trained IsoNet2 model checkpoint (.pt) to a SetOfTomograms
    on a single GPU without retraining.
    """
    _label = 'predict with pretrained model'
    _possibleOutputs = {
        'outputTomograms': SetOfTomograms
    }

    def _defineParams(self, form):
        form.addSection('Input')
        form.addParam('inputMode', EnumParam,
                      choices=INPUT_MODES,
                      default=0,
                      label='Input tomogram format',
                      display=EnumParam.DISPLAY_COMBO,
                      help='Select how your input tomograms are organized.')

        form.addParam('inputTomograms', PointerParam, pointerClass='SetOfTomograms',
                      condition='inputMode != 1',
                      label='Input tomograms',
                      important=True,
                      allowsNull=True,
                      help='Select the SetOfTomograms to predict/restore.')

        form.addParam('evenTomograms', PointerParam, pointerClass='SetOfTomograms',
                      condition='inputMode == 1',
                      label='Even half-tomograms',
                      important=True,
                      allowsNull=True)

        form.addParam('oddTomograms', PointerParam, pointerClass='SetOfTomograms',
                      condition='inputMode == 1',
                      label='Odd half-tomograms',
                      important=True,
                      allowsNull=True)

        form.addParam('inputCtfTs', PointerParam, pointerClass='SetOfCTFTomoSeries',
                      label='Input CTF Tilt-Series (optional)',
                      allowsNull=True)

        form.addParam('defaultDefocusA', FloatParam, default=35000.0,
                      label='Default defocus (Å, positive underfocus)')

        form.addParam('tiltMin', FloatParam, default=-60.0,
                      label='Minimum tilt angle (deg)')

        form.addParam('tiltMax', FloatParam, default=60.0,
                      label='Maximum tilt angle (deg)')

        form.addSection('Trained IsoNet2 Model')
        form.addParam('trainedProtocol', PointerParam, pointerClass='ProtIsoNet2TrainRestore',
                      label='Trained IsoNet2 protocol (optional)',
                      allowsNull=True,
                      help='Select a completed IsoNet2 train & restore run to use its trained network checkpoint.')

        form.addParam('modelFile', FileParam, default='',
                      label='Or path to trained model (.pt)',
                      allowsNull=True,
                      help='Direct path to an IsoNet2 .pt checkpoint file (e.g., network_isonet2-n2n_unet-medium_64_full.pt).')

        form.addParam('isCTFflipped', BooleanParam, default=False,
                      label='Are input tomograms already phase-flipped?')

        form.addParam('paddingFactor', FloatParam, default=1.2,
                      label='Prediction tile padding factor',
                      help='Cubic padding factor during 3D tiled inference (default 1.2).')

        form.addParam('gpuList', StringParam, default='0',
                      label='GPU ID',
                      help='Single GPU ID (default "0").')

    def _insertAllSteps(self):
        self._insertFunctionStep('preparePredictStarStep')
        self._insertFunctionStep('runPredictStep')
        self._insertFunctionStep('createOutputStep')

    def _resolveModelCheckpoint(self):
        direct_pt = (self.modelFile.get() or "").strip()
        if direct_pt and os.path.exists(direct_pt):
            return os.path.abspath(direct_pt)

        prot_ptr = self.trainedProtocol.get()
        if prot_ptr is not None:
            cand = os.path.abspath(prot_ptr._getExtraPath("network_trained_best.pt"))
            if os.path.exists(cand):
                return cand
            pts = sorted(glob.glob(os.path.abspath(prot_ptr._getExtraPath("train_output/*.pt"))), key=os.path.getmtime)
            if pts:
                return pts[-1]

        raise RuntimeError("Could not locate a valid IsoNet2 .pt checkpoint from trainedProtocol or modelFile!")

    def preparePredictStarStep(self):
        tomos = self._getPrimaryTomoSet()
        extra_dir = os.path.abspath(self._getExtraPath())
        os.makedirs(extra_dir, exist_ok=True)

        odd_map = {}
        if self.inputMode.get() == 1 and self.oddTomograms.get():
            for ot in self.oddTomograms.get():
                odd_map[ot.getTsId()] = ot

        defocus_map = self._extractDefocusMap()
        acq = tomos.getAcquisition()
        voltage = float(acq.getVoltage()) if acq and acq.getVoltage() else 300.0
        cs = float(acq.getSphericalAberration()) if acq and acq.getSphericalAberration() else 2.7
        ac = float(acq.getAmplitudeContrast()) if acq and acq.getAmplitudeContrast() else 0.1
        apix_set = float(tomos.getSamplingRate())

        rows = []
        for idx, in_tomo in enumerate(tomos, start=1):
            ts_id = in_tomo.getTsId() or f"tomo_{idx:03d}"
            full_p, even_p, odd_p = self._resolveEvenOddPaths(in_tomo, odd_map)
            apix = float(in_tomo.getSamplingRate() or apix_set)
            defocus_val = defocus_map.get(ts_id, float(self.defaultDefocusA.get()))

            rows.append({
                'rlnIndex': idx,
                'tsId': ts_id,
                'rlnTomoName': full_p,
                'rlnTomoReconstructedTomogramHalf1': even_p,
                'rlnTomoReconstructedTomogramHalf2': odd_p,
                'rlnPixelSize': apix,
                'rlnDefocus': defocus_val,
                'rlnVoltage': voltage,
                'rlnSphericalAberration': cs,
                'rlnAmplitudeContrast': ac,
                'rlnDeconvTomoName': 'None',
                'rlnMaskBoundary': 'None',
                'rlnMaskName': 'None',
                'rlnTiltMin': float(self.tiltMin.get()),
                'rlnTiltMax': float(self.tiltMax.get()),
                'rlnBoxFile': 'None',
                'rlnNumberSubtomo': 30,
                'rlnCorrectedTomoName': 'None',
            })

        all_star_path = os.path.join(extra_dir, "tomograms_all.star")
        self._writeStarFile(rows, all_star_path)

    def runPredictStep(self):
        extra_dir = os.path.abspath(self._getExtraPath())
        all_star_path = os.path.join(extra_dir, "tomograms_all.star")
        pred_out_dir = os.path.join(extra_dir, "predicted_tomograms")
        os.makedirs(pred_out_dir, exist_ok=True)

        model_file = self._resolveModelCheckpoint()
        gpu_id = (self.gpuList.get() or "0").strip().replace(" ", ",")
        pad_fac = float(self.paddingFactor.get())
        is_flipped = bool(self.isCTFflipped.get())

        cmd_pred = (
            f'predict '
            f'--star_file "{all_star_path}" '
            f'--model "{model_file}" '
            f'--output_dir "{pred_out_dir}" '
            f'--gpuID {gpu_id} '
            f'--input_column rlnTomoName '
            f'--isCTFflipped {is_flipped} '
            f'--padding_factor {pad_fac} '
            f'--save_slices False'
        )
        self._runIsoNetCmd(cmd_pred, step_title="IsoNet2-PredictOnly")

    def _validate(self):
        errors = []
        if self.inputMode.get() == 1:
            if not self.evenTomograms.get() or not self.oddTomograms.get():
                errors.append("Please select both Even and Odd SetOfTomograms.")
        else:
            if not self.inputTomograms.get():
                errors.append("Please select an Input SetOfTomograms.")

        direct_pt = (self.modelFile.get() or "").strip()
        if not direct_pt and not self.trainedProtocol.get():
            errors.append("Please provide either a Trained IsoNet2 protocol or a path to a .pt model file.")
        return errors
