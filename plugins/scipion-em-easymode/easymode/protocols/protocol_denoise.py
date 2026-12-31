import os
import sys
import subprocess
import mrcfile
import numpy as np
import pyworkflow.protocol.params as params
from pyworkflow.protocol.params import (
    StringParam, PointerParam, BooleanParam, IntParam, FloatParam, EnumParam
)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, Tomogram
from easymode import Plugin

MODEL_OPTIONS = [
    ('iso_direct', 'Isotropic Missing Wedge Restorer (iso_direct - IsoNet style, 10 Å isotropic)'),
    ('ddw_direct', 'Deep DeWedge Restorer (ddw_direct)'),
    ('n2n_direct', 'Noise2Noise Contrast Denoiser (n2n_direct)')
]

MODEL_CHOICES = [opt[1] for opt in MODEL_OPTIONS]
MODEL_MAP = {i: opt[0] for i, opt in enumerate(MODEL_OPTIONS)}


class ProtEasymodeDenoise(EMProtocol):
    """
    Protocol to denoise tomograms and restore missing-wedge artifacts using EasyMode.
    Supports Deep DeWedge (IsoNet-style isotropic restoration) and Noise2Noise 3D denoising
    with GPU acceleration, generating standard Scipion SetOfTomograms outputs.
    """
    _label = 'denoise / iso restore'
    _possibleOutputs = {
        'outputTomograms': SetOfTomograms
    }

    def _defineParams(self, form):
        form.addSection('Input')
        form.addParam('inputTomograms', PointerParam, pointerClass='SetOfTomograms',
                      label='Input tomograms',
                      important=True,
                      help='Select the SetOfTomograms to denoise or restore.')

        form.addSection('Restoration Model')
        form.addParam('restorationModel', EnumParam,
                      choices=MODEL_CHOICES,
                      default=0,
                      label='Model / Algorithm',
                      display=EnumParam.DISPLAY_COMBO,
                      help='Select the neural network model:\n'
                           '- iso_direct: Direct isotropic restoration filling missing wedge artifacts (IsoNet-style, 10 Å isotropic resolution)\n'
                           '- ddw_direct: Deep DeWedge direct isotropic restorer\n'
                           '- n2n_direct: Noise2Noise 3D contrast enhancement and volume denoising')

        form.addSection('Execution Settings')
        form.addParam('batchSize', IntParam, default=2,
                      label='Batch size (subvolumes)',
                      help='Number of 128x128x128 3D subvolume tiles to process per inference call. Default is 2.')
        form.addParam('tta', IntParam, default=1,
                      label='Test-Time Augmentation (TTA)',
                      help='Test-Time Augmentation factor between 1 and 16 (default 1). Higher values average rotated '
                           'and flipped orientations for cleaner SNR and artifact suppression.')
        form.addParam('iterations', IntParam, default=1,
                      label='Iterations',
                      help='Number of restoration/denoising passes (default 1).')
        form.addParam('overrideApix', FloatParam, default=0.0,
                      label='Override pixel size (Å/px)',
                      help='If > 0.0, sets the physical sampling rate in the output MRC headers. Default is 0.0 '
                           '(inherits exact voxel size from the input tomograms).')
        form.addParam('gpuList', StringParam, default='0',
                      label='GPU Device(s)',
                      help='Comma-separated GPU IDs to use (e.g. 0).')

    def _insertAllSteps(self):
        self._insertFunctionStep('runDenoisingStep')
        self._insertFunctionStep('createOutputStep')

    def runDenoisingStep(self):
        tomos = self.inputTomograms.get()
        if not tomos or tomos.getSize() == 0:
            raise Exception("Input tomogram set is empty!")

        model_idx = self.restorationModel.get()
        model_name = MODEL_MAP.get(model_idx, 'iso_direct')
        self.info(f"Target restoration model: {model_name}")

        out_dir = self._getExtraPath('denoised_tomograms')
        os.makedirs(out_dir, exist_ok=True)

        tomo_paths = []
        for tomo in tomos:
            tomo_paths.append(os.path.abspath(tomo.getFileName()))

        # Write tomogram paths to list file
        tomo_list_file = self._getExtraPath('tomograms_input_list.txt')
        with open(tomo_list_file, 'w') as f:
            for p in tomo_paths:
                f.write(f"{p}\n")
        self.info(f"Wrote {len(tomo_paths)} tomogram paths to {tomo_list_file}")

        script_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'scripts', 'run_denoise.py')
        batch_size = self.batchSize.get()
        tta_val = self.tta.get()
        iter_val = self.iterations.get()
        gpu_str = self.gpuList.get().strip() or "0"
        apix_val = self.overrideApix.get()

        cmd = (
            f"python3 -u {script_path} "
            f"--model {model_name} "
            f"--input-list {tomo_list_file} "
            f"--output-dir {out_dir} "
            f"--batch {batch_size} "
            f"--tta {tta_val} "
            f"--iter {iter_val} "
            f"--gpu {gpu_str} "
            f"--apix {apix_val} "
            f"--overwrite"
        )

        run_env = os.environ.copy()
        for k in list(run_env.keys()):
            if k.startswith('PYTHON'):
                del run_env[k]
        easymode_lib = Plugin.getEnvLib()
        if easymode_lib and os.path.isdir(easymode_lib):
            current_ld = run_env.get('LD_LIBRARY_PATH', '')
            run_env['LD_LIBRARY_PATH'] = f"{easymode_lib}:{current_ld}" if current_ld else easymode_lib

        env_activation = Plugin.getEnvActivation()
        full_cmd = f"/bin/bash -c '{env_activation} && {cmd}'"

        self.info(f"Running EasyMode Denoiser: {full_cmd}")
        print(f"Executing EasyMode Denoiser command:\n{full_cmd}", flush=True)

        process = subprocess.Popen(
            full_cmd,
            shell=True,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        output_lines = []
        for line in iter(process.stdout.readline, ''):
            line_str = line.strip()
            if line_str:
                self.info(f"[EasyMode] {line_str}")
                print(f"[EasyMode] {line_str}", flush=True)
                output_lines.append(line_str)

        process.stdout.close()
        return_code = process.wait()

        if return_code != 0:
            err_msg = "\n".join(output_lines[-12:])
            raise Exception(f"EasyMode denoising failed with exit code {return_code}.\nRecent output:\n{err_msg}")

        self.info("EasyMode denoising step finished successfully.")

    def createOutputStep(self):
        tomos = self.inputTomograms.get()
        out_dir = self._getExtraPath('denoised_tomograms')

        self.info("Verifying and updating MRC headers for restored tomograms...")
        for tomo in tomos:
            orig_path = os.path.abspath(tomo.getFileName())
            tomo_base = os.path.splitext(os.path.basename(orig_path))[0]
            out_file = os.path.join(out_dir, f"{tomo_base}.mrc")
            sr = self.overrideApix.get() if self.overrideApix.get() > 0.0 else tomo.getSamplingRate()

            if os.path.exists(out_file):
                try:
                    with mrcfile.open(out_file, mode='r+') as mrc:
                        if sr and sr > 0:
                            mrc.voxel_size = (sr, sr, sr)
                        mrc.update_header_stats()
                except Exception as e:
                    self.warning(f"Could not update header for {out_file}: {e}")

        # Register SetOfTomograms
        out_tomos = SetOfTomograms.create(self._getPath(), prefix='tomograms_denoised')
        out_tomos.copyInfo(tomos)
        out_tomos.setDim(tomos.getDimensions())
        out_tomos.setSamplingRate(tomos.getSamplingRate())

        for in_tomo in tomos:
            orig_path = os.path.abspath(in_tomo.getFileName())
            tomo_base = os.path.splitext(os.path.basename(orig_path))[0]
            out_file = os.path.join(out_dir, f"{tomo_base}.mrc")

            if os.path.exists(out_file):
                tomo_obj = Tomogram()
                tomo_obj.copyInfo(in_tomo)
                tomo_obj.setLocation(out_file)
                tomo_obj.setSamplingRate(in_tomo.getSamplingRate())
                out_tomos.append(tomo_obj)

        if out_tomos.getSize() > 0:
            out_tomos.write()
            self._store(out_tomos)
            self._defineOutputs(outputTomograms=out_tomos)
            if getattr(self, 'mapper', None) is not None:
                self._defineSourceRelation(self.inputTomograms, out_tomos)
            self.info(f"Registered {out_tomos.getSize()} restored tomograms in outputTomograms.")
        else:
            raise Exception("No denoised tomograms were produced or found in output directory!")

    def _validate(self):
        errors = []
        if not self.inputTomograms.get():
            errors.append("Please select a SetOfTomograms as input.")
        if self.tta.get() < 1 or self.tta.get() > 16:
            errors.append("TTA must be between 1 and 16.")
        if self.batchSize.get() < 1:
            errors.append("Batch size must be at least 1.")
        return errors

    def _summary(self):
        summary = []
        out_tomos = getattr(self, 'outputTomograms', None)
        if out_tomos is not None:
            n_done = out_tomos.getSize()
            n_in = self.inputTomograms.get().getSize() if self.inputTomograms.get() else 0
            model_name = MODEL_MAP.get(self.restorationModel.get(), 'iso_direct')
            summary.append(f"Successfully restored/denoised {n_done}/{n_in} tomograms using EasyMode ({model_name}).")
        else:
            summary.append("Ready to restore/denoise tomograms with EasyMode.")
        return summary

    def _methods(self):
        methods = []
        out_tomos = getattr(self, 'outputTomograms', None)
        if out_tomos is not None:
            model_name = MODEL_MAP.get(self.restorationModel.get(), 'iso_direct')
            methods.append(
                f"Tomograms were restored/denoised using EasyMode {model_name} "
                f"(https://github.com/mgflast/easymode) with batch size {self.batchSize.get()}, "
                f"TTA factor {self.tta.get()}, and {self.iterations.get()} iteration(s)."
            )
        return methods
