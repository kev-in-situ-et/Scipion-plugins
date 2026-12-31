import os
import sys
import glob
import shutil
import subprocess
import mrcfile
import numpy as np

import pyworkflow.protocol.params as params
from pyworkflow.protocol.params import (
    StringParam, PointerParam, BooleanParam, IntParam, FloatParam, EnumParam, FileParam, LEVEL_ADVANCED
)
from pwem.protocols import EMProtocol
from tomo.objects import SetOfTomograms, Tomogram
from isonet2 import Plugin

INPUT_MODES = [
    'Even/Odd Half-Maps Linked in Tomograms (AreTomo2 / RelionTomo)',
    'Separate Even & Odd SetOfTomograms',
    'Single Full Tomograms Only (No Even/Odd Halves)'
]

PIPELINE_MODES = [
    ('isonet2-n2n', 'IsoNet2 Refine (isonet2-n2n: Noise2Noise + Missing-Wedge + CTF Restoration — Highest Quality)'),
    ('n2n', 'IsoNet2 Denoise Only (n2n: Fast Noise2Noise Denoising from Even/Odd Halves)'),
    ('isonet2', 'IsoNet2 Single-Map Refine (isonet2: Missing-Wedge + CTF Deconv + Synthetic Noise)')
]
PIPELINE_CHOICES = [p[1] for p in PIPELINE_MODES]
PIPELINE_MAP = {i: p[0] for i, p in enumerate(PIPELINE_MODES)}

ARCH_MODES = [
    ('unet-medium', 'unet-medium (Recommended Single-GPU High SNR, 32 base filters)'),
    ('unet-large', 'unet-large (Maximum Capacity, 64 base filters — use cube_size=64, batch_size=1-2)'),
    ('scunet-fast', 'scunet-fast (Swin-Conv-UNet Fast Transformer-CNN Hybrid)'),
    ('scunet-medium', 'scunet-medium (Swin-Conv-UNet Medium Transformer-CNN Hybrid)'),
    ('unet-small', 'unet-small (Lightweight / Fast Preview, 16 base filters)')
]
ARCH_CHOICES = [a[1] for a in ARCH_MODES]
ARCH_MAP = {i: a[0] for i, a in enumerate(ARCH_MODES)}

CTF_MODES = ['network', 'None', 'phase_only', 'wiener']
LOSS_FUNCS = ['L2', 'Huber', 'L1']


class ProtIsoNet2TrainRestore(EMProtocol):
    """
    Second-generation IsoNet2 protocol for Scipion 3, specifically engineered for
    single-GPU workstations (e.g., 20 GB VRAM, 64 GB system RAM).

    Performs end-to-end STAR preparation, optional CTF deconvolution, 3D specimen mask
    generation, high-SNR neural network training (isonet2-n2n, n2n, or isonet2), and
    full-dataset 3D tomogram prediction without multi-GPU DDP/NCCL deadlocks or RAM exhaustion.
    """
    _label = 'train & restore (Single-GPU HQ)'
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
                      help='Select how your input tomograms are organized:\n'
                           '- Linked Even/Odd Half-Maps: Standard output from AreTomo2 (doEvenOdd=True) or tomograms '
                           'with <name>_even.mrc / <name>_odd.mrc in the same directory.\n'
                           '- Separate Even & Odd Sets: Two separate SetOfTomograms objects.\n'
                           '- Single Full Tomograms Only: Standard full tomograms without half-maps.')

        form.addParam('inputTomograms', PointerParam, pointerClass='SetOfTomograms',
                      condition='inputMode != 1',
                      label='Input tomograms',
                      important=True,
                      allowsNull=True,
                      help='Select the SetOfTomograms to denoise and restore.')

        form.addParam('evenTomograms', PointerParam, pointerClass='SetOfTomograms',
                      condition='inputMode == 1',
                      label='Even half-tomograms',
                      important=True,
                      allowsNull=True,
                      help='Select the Even half-tomograms SetOfTomograms.')

        form.addParam('oddTomograms', PointerParam, pointerClass='SetOfTomograms',
                      condition='inputMode == 1',
                      label='Odd half-tomograms',
                      important=True,
                      allowsNull=True,
                      help='Select the Odd half-tomograms SetOfTomograms.')

        form.addParam('inputCtfTs', PointerParam, pointerClass='SetOfCTFTomoSeries',
                      label='Input CTF Tilt-Series (optional)',
                      allowsNull=True,
                      help='Optional: provide SetOfCTFTomoSeries to automatically populate per-tomogram '
                           'zero-tilt defocus (Å) in tomograms.star. If omitted, Default Defocus below is used.')

        form.addParam('defaultDefocusA', FloatParam, default=35000.0,
                      label='Default defocus (Å, positive underfocus)',
                      help='Fallback zero-tilt defocus in Angstroms (e.g., 35000 Å = 3.5 µm) if Input CTF is not set.')

        form.addParam('tiltMin', FloatParam, default=-60.0,
                      label='Minimum tilt angle (deg)',
                      help='Minimum tilt angle in degrees (used if not present in tomogram metadata).')

        form.addParam('tiltMax', FloatParam, default=60.0,
                      label='Maximum tilt angle (deg)',
                      help='Maximum tilt angle in degrees (used if not present in tomogram metadata).')

        form.addSection('IsoNet2 Architecture & Mode')
        form.addParam('pipelineMode', EnumParam,
                      choices=PIPELINE_CHOICES,
                      default=0,
                      label='IsoNet2 restoration mode',
                      display=EnumParam.DISPLAY_COMBO,
                      help='Select the IsoNet2 algorithm:\n'
                           '- isonet2-n2n (Recommended): Simultaneously corrects the missing wedge, deconvolves CTF, '
                           'and performs Noise2Noise denoising using even/odd half-tomograms.\n'
                           '- n2n: Fast Noise2Noise denoising from even/odd halves without missing-wedge rotation.\n'
                           '- isonet2: Single-map missing-wedge restoration + synthetic noise denoising.')

        form.addParam('arch', EnumParam,
                      choices=ARCH_CHOICES,
                      default=0,
                      label='Network architecture',
                      display=EnumParam.DISPLAY_COMBO,
                      help='unet-medium (32 base channels, ~29M params) provides the best balance of high SNR '
                           'and single-GPU (20 GB VRAM) stability.')

        form.addParam('pretrainedModel', FileParam, default='',
                      label='Pretrained model (.pt, optional)',
                      allowsNull=True,
                      help='Optional path to a previous IsoNet2 .pt checkpoint to continue/fine-tune training.')

        form.addSection('Masking & CTF Preprocessing')
        form.addParam('doMakeMask', BooleanParam, default=True,
                      label='Generate 3D specimen masks (make_mask)',
                      help='Recommended: runs isonet.py make_mask before training so subvolumes are sampled '
                           'strictly from cellular/specimen density rather than empty ice.')

        form.addParam('densityPercentage', IntParam, default=50,
                      condition='doMakeMask',
                      label='Mask density percentage (%)',
                      help='Percentage of voxels retained based on local density ranking (default 50).')

        form.addParam('stdPercentage', IntParam, default=50,
                      condition='doMakeMask',
                      label='Mask std-dev texture percentage (%)',
                      help='Percentage of voxels retained based on local standard-deviation ranking (default 50).')

        form.addParam('zCrop', FloatParam, default=0.2,
                      condition='doMakeMask',
                      label='Mask Z-edge crop fraction',
                      help='Fraction of Z slices cropped from top and bottom (0.2 = 10% top + 10% bottom) to avoid '
                           'reconstruction boundary artifacts.')

        form.addParam('doDeconv', BooleanParam, default=False,
                      label='Run pre-training Wiener CTF deconvolution (deconv)',
                      help='Optional: runs isonet.py deconv before mask/training. Usually set to No when using '
                           'CTF_mode="network" in isonet2-n2n, or Yes for single-map isonet2 mode.')

        form.addParam('snrFalloff', FloatParam, default=0.7,
                      condition='doDeconv',
                      label='Deconv SNR falloff',
                      help='Frequency-dependent SNR attenuation for Wiener deconvolution (default 0.7).')

        form.addParam('deconvStrength', FloatParam, default=1.0,
                      condition='doDeconv',
                      label='Deconv strength',
                      help='Scalar multiplier for deconvolution strength (default 1.0).')

        form.addSection('Single-GPU High-Quality Training')
        form.addParam('cubeSize', IntParam, default=64,
                      label='Training cube size (voxels)',
                      help='Subvolume side length in voxels (must be divisible by 16; 64 is recommended for 64 GB RAM '
                           'and 20 GB VRAM stability; 96 can be used with smaller datasets).')

        form.addParam('batchSize', IntParam, default=2,
                      label='Batch size (per step)',
                      help='Number of subtomograms per optimizer step. Default is 2 (safest for single 20 GB GPU '
                           'with unet-medium in isonet2-n2n mode).')

        form.addParam('epochs', IntParam, default=50,
                      label='Training epochs',
                      help='Number of training epochs (50-70 recommended for highest SNR).')

        form.addParam('subtomosPerTomo', IntParam, default=30,
                      label='Subtomograms extracted per tomogram',
                      help='Number of training cubes sampled per tomogram (e.g., 30 subtomos × 60 tomos = 1,800 '
                           'subtomos, preventing RAM exhaustion during Epoch 1 initialization).')

        form.addParam('trainSubsetCount', IntParam, default=0,
                      label='Max tomograms used for training (0 = all)',
                      help='If > 0 (e.g., 15 or 20), trains the network on that many representative tomograms for '
                           'faster training/lower RAM, and then predicts on ALL input tomograms.')

        form.addParam('ctfMode', EnumParam,
                      choices=CTF_MODES,
                      default=0,
                      label='Network CTF mode',
                      display=EnumParam.DISPLAY_COMBO,
                      help='"network" applies a 3D CTF filter inside the training loop (recommended for high SNR).')

        form.addParam('doPhaseFlipInput', BooleanParam, default=True,
                      label='Phase-flip input subtomograms in network',
                      help='Applies 3D sign(CTF) phase flipping to input subvolumes during training and prediction.')

        form.addParam('isCTFflipped', BooleanParam, default=False,
                      label='Are input tomograms already 2D/3D phase-flipped?',
                      help='Set to Yes only if your input tomograms were already phase-flipped prior to IsoNet2.')

        form.addParam('clipFirstPeakMode', IntParam, default=1,
                      expertLevel=LEVEL_ADVANCED,
                      label='Clip first CTF peak mode (0-3)',
                      help='Attenuates overrepresented very-low-frequency CTF peak (0: none, 1: constant clip, '
                           '2: negative sine, 3: cosine). Default 1.')

        form.addParam('bfactor', FloatParam, default=0.0,
                      expertLevel=LEVEL_ADVANCED,
                      label='B-factor sharpening (Å²)',
                      help='0 recommended for cellular tomograms; 150-250 for isolated macromolecules.')

        form.addParam('noiseLevel', FloatParam, default=0.0,
                      expertLevel=LEVEL_ADVANCED,
                      label='Synthetic noise level (single-map isonet2 only)',
                      help='Used only in single-map isonet2 mode (e.g., 0.1). Leave at 0.0 for isonet2-n2n / n2n.')

        form.addParam('lossFunc', EnumParam,
                      choices=LOSS_FUNCS,
                      default=0,
                      expertLevel=LEVEL_ADVANCED,
                      label='Loss function',
                      display=EnumParam.DISPLAY_COMBO,
                      help='Loss function for optimization (L2 recommended).')

        form.addParam('learningRate', FloatParam, default=0.0003,
                      expertLevel=LEVEL_ADVANCED,
                      label='Learning rate',
                      help='AdamW learning rate (default 3e-4).')

        form.addParam('mixedPrecision', BooleanParam, default=True,
                      label='Use FP16 Mixed Precision (TensorCores)',
                      help='Strongly recommended: cuts VRAM usage nearly in half and speeds up training on RTX Ada GPUs.')

        form.addParam('paddingFactor', FloatParam, default=1.2,
                      label='Prediction tile padding factor',
                      help='Overlap padding factor during final 3D map prediction (1.2 to 1.5; default 1.2).')

        form.addParam('ncpus', IntParam, default=4,
                      label='CPU DataLoader workers (ncpus)',
                      help='Keep at 4 on 64 GB RAM workstations to prevent memory spikes during Epoch 1 loading.')

        form.addParam('gpuList', StringParam, default='0',
                      label='GPU ID',
                      help='Single GPU ID (default "0").')

    def _insertAllSteps(self):
        self._insertFunctionStep('prepareStarAndPreprocessStep')
        self._insertFunctionStep('trainModelStep')
        self._insertFunctionStep('predictAllStep')
        self._insertFunctionStep('createOutputStep')

    # --------------------------- Helper Methods ---------------------------
    def _getPrimaryTomoSet(self):
        if self.inputMode.get() == 1:
            return self.evenTomograms.get()
        return self.inputTomograms.get()

    def _resolveEvenOddPaths(self, in_tomo, odd_map_by_tsid=None):
        """
        Resolve (full_path, even_path, odd_path) for a Scipion Tomogram object.
        """
        full_path = os.path.abspath(in_tomo.getFileName())
        mode = self.inputMode.get()

        if mode == 2:
            return full_path, "None", "None"

        if mode == 1 and odd_map_by_tsid is not None:
            ts_id = in_tomo.getTsId()
            odd_tomo = odd_map_by_tsid.get(ts_id)
            if odd_tomo is not None:
                even_path = full_path
                odd_path = os.path.abspath(odd_tomo.getFileName())
                return "None", even_path, odd_path

        # Mode 0: Check Scipion Tomogram.hasHalfMaps() first
        if hasattr(in_tomo, 'hasHalfMaps') and in_tomo.hasHalfMaps():
            try:
                halves = in_tomo.getHalfMaps(asList=True)
                if len(halves) >= 2:
                    h_paths = [os.path.abspath(str(h)) for h in halves]
                    # Identify which is even and which is odd by filename convention if possible
                    even_p, odd_p = h_paths[0], h_paths[1]
                    for hp in h_paths:
                        low = os.path.basename(hp).lower()
                        if 'even' in low or 'evn' in low or 'half1' in low:
                            even_p = hp
                        elif 'odd' in low or 'half2' in low:
                            odd_p = hp
                    if os.path.exists(even_p) and os.path.exists(odd_p):
                        return "None", even_p, odd_p
            except Exception as e:
                self.warning(f"Could not read getHalfMaps() for {full_path}: {e}")

        # Also check sibling files in the same directory (<base>_even.mrc / <base>_odd.mrc)
        parent_dir = os.path.dirname(full_path)
        base_no_ext = os.path.splitext(os.path.basename(full_path))[0]
        candidate_pairs = [
            (f"{base_no_ext}_even.mrc", f"{base_no_ext}_odd.mrc"),
            (f"{base_no_ext}_EVN.mrc", f"{base_no_ext}_ODD.mrc"),
            (f"{base_no_ext}_half1.mrc", f"{base_no_ext}_half2.mrc"),
        ]
        for ev_name, od_name in candidate_pairs:
            ev_p = os.path.join(parent_dir, ev_name)
            od_p = os.path.join(parent_dir, od_name)
            if os.path.exists(ev_p) and os.path.exists(od_p):
                return "None", ev_p, od_p

        # Fallback to full tomogram if no half-maps exist
        return full_path, "None", "None"

    def _extractDefocusMap(self):
        """
        Extract per-tsId zero-tilt defocus (in Angstroms) if inputCtfTs is provided.
        """
        defocus_by_ts = {}
        ctf_set = self.inputCtfTs.get() if hasattr(self, 'inputCtfTs') else None
        if not ctf_set:
            return defocus_by_ts
        try:
            for ctf_series in ctf_set:
                ts_id = ctf_series.getTsId()
                vals = []
                for item in ctf_series:
                    du = float(item.getDefocusU())
                    dv = float(item.getDefocusV())
                    vals.append(0.5 * (du + dv))
                if vals:
                    # Use median defocus across tilts (in Å)
                    defocus_by_ts[ts_id] = float(np.median(vals))
        except Exception as e:
            self.warning(f"Could not extract per-tomogram defocus from inputCtfTs: {e}")
        return defocus_by_ts

    def _runIsoNetCmd(self, cmd_args, step_title="IsoNet2"):
        env_activation = Plugin.getEnvActivation()
        isonet_home = Plugin.getIsoNetHome()
        isonet_bin = os.path.join(isonet_home, "IsoNet", "bin", "isonet.py")
        gpu_str = (self.gpuList.get() or "0").strip().replace(" ", ",")

        run_env = os.environ.copy()
        for k in list(run_env.keys()):
            if k.startswith("PYTHON"):
                del run_env[k]
        run_env["PYTHONNOUSERSITE"] = "1"
        run_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        run_env["CUDA_VISIBLE_DEVICES"] = gpu_str
        run_env["NCCL_P2P_DISABLE"] = "1"
        ncpu_val = self.ncpus.get() if hasattr(self, "ncpus") else 4
        run_env["OMP_NUM_THREADS"] = str(max(1, ncpu_val))

        full_cmd = (
            f'/bin/bash -c \'{env_activation} && '
            f'export PYTHONPATH="{isonet_home}:$PYTHONPATH" && '
            f'python3 -u "{isonet_bin}" {cmd_args}\''
        )
        self.info(f"[{step_title}] Executing: {full_cmd}")
        print(f"[{step_title}] Executing:\n{full_cmd}", flush=True)

        process = subprocess.Popen(
            full_cmd,
            shell=True,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        recent_lines = []
        for line in iter(process.stdout.readline, ''):
            line_s = line.rstrip()
            if line_s:
                self.info(f"[{step_title}] {line_s}")
                print(f"[{step_title}] {line_s}", flush=True)
                recent_lines.append(line_s)
                if len(recent_lines) > 40:
                    recent_lines.pop(0)

        process.stdout.close()
        ret = process.wait()
        if ret != 0:
            tail_err = "\n".join(recent_lines[-15:])
            raise RuntimeError(f"{step_title} failed with exit code {ret}.\nLast log lines:\n{tail_err}")

    # --------------------------- Protocol Steps ---------------------------
    def prepareStarAndPreprocessStep(self):
        tomos = self._getPrimaryTomoSet()
        if not tomos or tomos.getSize() == 0:
            raise RuntimeError("Input SetOfTomograms is empty!")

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
                'rlnNumberSubtomo': int(self.subtomosPerTomo.get()),
                'rlnCorrectedTomoName': 'None',
            })

        # Write full tomograms_all.star and optional subset tomograms_train.star
        all_star_path = os.path.join(extra_dir, "tomograms_all.star")
        train_star_path = os.path.join(extra_dir, "tomograms_train.star")
        self._writeStarFile(rows, all_star_path)

        subset_n = int(self.trainSubsetCount.get())
        if 0 < subset_n < len(rows):
            train_rows = [dict(r, rlnIndex=i + 1) for i, r in enumerate(rows[:subset_n])]
            self._writeStarFile(train_rows, train_star_path)
            self.info(f"Created training subset STAR ({subset_n}/{len(rows)} tomograms) -> {train_star_path}")
        else:
            shutil.copy(all_star_path, train_star_path)
            self.info(f"Created full training STAR ({len(rows)} tomograms) -> {train_star_path}")

        # Determine input column for optional deconv & make_mask
        has_halves = rows[0]['rlnTomoReconstructedTomogramHalf1'] != 'None'
        base_col = 'rlnTomoReconstructedTomogramHalf1' if has_halves else 'rlnTomoName'

        if self.doDeconv.get():
            deconv_dir = os.path.join(extra_dir, "deconv")
            os.makedirs(deconv_dir, exist_ok=True)
            cmd_deconv = (
                f'deconv "{train_star_path}" '
                f'--output_dir "{deconv_dir}" '
                f'--input_column {base_col} '
                f'--snrfalloff {self.snrFalloff.get()} '
                f'--deconvstrength {self.deconvStrength.get()} '
                f'--ncpus {max(1, self.ncpus.get())}'
            )
            self._runIsoNetCmd(cmd_deconv, step_title="IsoNet2-Deconv")
            mask_in_col = 'rlnDeconvTomoName'
        else:
            mask_in_col = base_col

        if self.doMakeMask.get():
            mask_dir = os.path.join(extra_dir, "mask")
            os.makedirs(mask_dir, exist_ok=True)
            cmd_mask = (
                f'make_mask "{train_star_path}" '
                f'--output_dir "{mask_dir}" '
                f'--input_column {mask_in_col} '
                f'--density_percentage {self.densityPercentage.get()} '
                f'--std_percentage {self.stdPercentage.get()} '
                f'--z_crop {self.zCrop.get()}'
            )
            self._runIsoNetCmd(cmd_mask, step_title="IsoNet2-MakeMask")

    def trainModelStep(self):
        extra_dir = os.path.abspath(self._getExtraPath())
        train_star_path = os.path.join(extra_dir, "tomograms_train.star")
        train_out_dir = os.path.join(extra_dir, "train_output")
        os.makedirs(train_out_dir, exist_ok=True)

        mode_str = PIPELINE_MAP.get(self.pipelineMode.get(), 'isonet2-n2n')
        arch_str = ARCH_MAP.get(self.arch.get(), 'unet-medium')
        ctf_mode = CTF_MODES[self.ctfMode.get()]
        loss_fn = LOSS_FUNCS[self.lossFunc.get()]
        gpu_id = (self.gpuList.get() or "0").strip().replace(" ", ",")
        ncpus = max(1, int(self.ncpus.get()))
        cube_sz = int(self.cubeSize.get())
        batch_sz = max(1, int(self.batchSize.get()))
        epochs = max(1, int(self.epochs.get()))
        save_int = min(10, epochs)
        lr = float(self.learningRate.get())
        mp_flag = bool(self.mixedPrecision.get())
        phase_flip_in = bool(self.doPhaseFlipInput.get())
        is_flipped = bool(self.isCTFflipped.get())
        clip_peak = int(self.clipFirstPeakMode.get())
        bfac = float(self.bfactor.get())
        pretrained = (self.pretrainedModel.get() or "").strip()
        pretrained_arg = f'--pretrained_model "{pretrained}" ' if pretrained and os.path.exists(pretrained) else ""

        if mode_str == 'n2n':
            cmd_train = (
                f'denoise '
                f'--star_file "{train_star_path}" '
                f'--output_dir "{train_out_dir}" '
                f'--gpuID {gpu_id} '
                f'--ncpus {ncpus} '
                f'--arch {arch_str} '
                f'{pretrained_arg}'
                f'--cube_size {cube_sz} '
                f'--epochs {epochs} '
                f'--batch_size {batch_sz} '
                f'--loss_func {loss_fn} '
                f'--save_interval {save_int} '
                f'--learning_rate {lr} '
                f'--learning_rate_min {lr} '
                f'--mixed_precision {mp_flag} '
                f'--CTF_mode {ctf_mode} '
                f'--isCTFflipped {is_flipped} '
                f'--do_phaseflip_input {phase_flip_in} '
                f'--bfactor {bfac} '
                f'--clip_first_peak_mode {clip_peak} '
                f'--with_preview False'
            )
        else:
            in_col = 'rlnDeconvTomoName' if self.doDeconv.get() else 'rlnTomoName'
            noise_lvl = float(self.noiseLevel.get()) if mode_str == 'isonet2' else 0.0
            cmd_train = (
                f'refine '
                f'--star_file "{train_star_path}" '
                f'--output_dir "{train_out_dir}" '
                f'--gpuID {gpu_id} '
                f'--ncpus {ncpus} '
                f'--method {mode_str} '
                f'--arch {arch_str} '
                f'{pretrained_arg}'
                f'--cube_size {cube_sz} '
                f'--epochs {epochs} '
                f'--input_column {in_col} '
                f'--batch_size {batch_sz} '
                f'--loss_func {loss_fn} '
                f'--save_interval {save_int} '
                f'--learning_rate {lr} '
                f'--learning_rate_min {lr} '
                f'--mixed_precision {mp_flag} '
                f'--CTF_mode {ctf_mode} '
                f'--isCTFflipped {is_flipped} '
                f'--do_phaseflip_input {phase_flip_in} '
                f'--bfactor {bfac} '
                f'--clip_first_peak_mode {clip_peak} '
                f'--noise_level {noise_lvl} '
                f'--with_preview False'
            )

        self._runIsoNetCmd(cmd_train, step_title=f"IsoNet2-Train({mode_str})")

    def predictAllStep(self):
        extra_dir = os.path.abspath(self._getExtraPath())
        all_star_path = os.path.join(extra_dir, "tomograms_all.star")
        train_out_dir = os.path.join(extra_dir, "train_output")
        pred_out_dir = os.path.join(extra_dir, "predicted_tomograms")
        os.makedirs(pred_out_dir, exist_ok=True)

        mode_str = PIPELINE_MAP.get(self.pipelineMode.get(), 'isonet2-n2n')
        arch_str = ARCH_MAP.get(self.arch.get(), 'unet-medium')
        cube_sz = int(self.cubeSize.get())

        model_file = os.path.join(train_out_dir, f"network_{mode_str}_{arch_str}_{cube_sz}_full.pt")
        if not os.path.exists(model_file):
            pts = sorted(glob.glob(os.path.join(train_out_dir, "*.pt")), key=os.path.getmtime)
            if not pts:
                raise RuntimeError(f"No trained IsoNet2 .pt model found in {train_out_dir}!")
            model_file = pts[-1]

        # Copy canonical model checkpoint to extra/network_trained_best.pt for easy downstream reuse
        best_pt = os.path.join(extra_dir, "network_trained_best.pt")
        shutil.copy(model_file, best_pt)
        self.info(f"Using trained IsoNet2 checkpoint: {model_file}")

        # If doDeconv was enabled for single-map isonet2 and we trained on a subset, ensure all_star is deconvolved
        in_col = 'rlnTomoName'
        if self.doDeconv.get() and mode_str == 'isonet2':
            deconv_all_dir = os.path.join(extra_dir, "deconv_all")
            os.makedirs(deconv_all_dir, exist_ok=True)
            cmd_deconv_all = (
                f'deconv "{all_star_path}" '
                f'--output_dir "{deconv_all_dir}" '
                f'--input_column rlnTomoName '
                f'--snrfalloff {self.snrFalloff.get()} '
                f'--deconvstrength {self.deconvStrength.get()} '
                f'--ncpus {max(1, self.ncpus.get())}'
            )
            self._runIsoNetCmd(cmd_deconv_all, step_title="IsoNet2-DeconvAll")
            in_col = 'rlnDeconvTomoName'

        gpu_id = (self.gpuList.get() or "0").strip().replace(" ", ",")
        pad_fac = float(self.paddingFactor.get())
        is_flipped = bool(self.isCTFflipped.get())

        cmd_pred = (
            f'predict '
            f'--star_file "{all_star_path}" '
            f'--model "{model_file}" '
            f'--output_dir "{pred_out_dir}" '
            f'--gpuID {gpu_id} '
            f'--input_column {in_col} '
            f'--isCTFflipped {is_flipped} '
            f'--padding_factor {pad_fac} '
            f'--save_slices False'
        )
        self._runIsoNetCmd(cmd_pred, step_title="IsoNet2-Predict")

    def createOutputStep(self):
        tomos = self._getPrimaryTomoSet()
        extra_dir = os.path.abspath(self._getExtraPath())
        pred_out_dir = os.path.join(extra_dir, "predicted_tomograms")
        final_dir = os.path.join(extra_dir, "restored_tomograms")
        os.makedirs(final_dir, exist_ok=True)

        odd_map = {}
        if self.inputMode.get() == 1 and self.oddTomograms.get():
            for ot in self.oddTomograms.get():
                odd_map[ot.getTsId()] = ot

        out_tomos = SetOfTomograms.create(self._getPath(), prefix='tomograms_isonet2')
        out_tomos.copyInfo(tomos)
        out_tomos.setSamplingRate(tomos.getSamplingRate())

        pred_files = sorted(glob.glob(os.path.join(pred_out_dir, "*.mrc")))
        for idx, in_tomo in enumerate(tomos, start=1):
            ts_id = in_tomo.getTsId() or f"tomo_{idx:03d}"
            full_p, even_p, _ = self._resolveEvenOddPaths(in_tomo, odd_map)
            ref_p = even_p if even_p != "None" else full_p
            ref_base = os.path.splitext(os.path.basename(ref_p))[0]

            matched_mrc = None
            for pf in pred_files:
                if pf.endswith(f"_{ref_base}.mrc") or ref_base in os.path.basename(pf):
                    matched_mrc = pf
                    break
            if matched_mrc is None and idx <= len(pred_files):
                matched_mrc = pred_files[idx - 1]

            if matched_mrc and os.path.exists(matched_mrc):
                clean_mrc = os.path.join(final_dir, f"{ts_id}.mrc")
                if os.path.abspath(matched_mrc) != os.path.abspath(clean_mrc):
                    shutil.move(matched_mrc, clean_mrc)

                sr = float(in_tomo.getSamplingRate() or tomos.getSamplingRate())
                try:
                    with mrcfile.open(clean_mrc, mode='r+', permissive=True) as mrc:
                        if sr > 0:
                            mrc.voxel_size = (sr, sr, sr)
                        mrc.update_header_stats()
                except Exception as e:
                    self.warning(f"Header update warning on {clean_mrc}: {e}")

                tomo_obj = Tomogram()
                tomo_obj.copyInfo(in_tomo)
                tomo_obj.setLocation(clean_mrc)
                tomo_obj.setSamplingRate(sr)
                out_tomos.append(tomo_obj)

        if out_tomos.getSize() == 0:
            raise RuntimeError(f"No predicted tomograms were found in {pred_out_dir}!")

        out_tomos.write()
        self._store(out_tomos)
        self._defineOutputs(outputTomograms=out_tomos)
        if getattr(self, 'mapper', None) is not None:
            self._defineSourceRelation(tomos, out_tomos)
        self.info(f"Registered {out_tomos.getSize()} IsoNet2 restored tomograms in outputTomograms.")

    @staticmethod
    def _writeStarFile(rows, out_path):
        cols = [
            'rlnIndex',
            'rlnTomoName',
            'rlnTomoReconstructedTomogramHalf1',
            'rlnTomoReconstructedTomogramHalf2',
            'rlnPixelSize',
            'rlnDefocus',
            'rlnVoltage',
            'rlnSphericalAberration',
            'rlnAmplitudeContrast',
            'rlnDeconvTomoName',
            'rlnMaskBoundary',
            'rlnMaskName',
            'rlnTiltMin',
            'rlnTiltMax',
            'rlnBoxFile',
            'rlnNumberSubtomo',
            'rlnCorrectedTomoName',
        ]
        with open(out_path, 'w') as f:
            f.write("\ndata_\n\nloop_\n")
            for i, c in enumerate(cols, start=1):
                f.write(f"_{c} #{i}\n")
            for r in rows:
                vals = [str(r[c]) for c in cols]
                f.write("  ".join(vals) + "\n")

    def _validate(self):
        errors = []
        mode = self.inputMode.get()
        if mode == 1:
            if not self.evenTomograms.get() or not self.oddTomograms.get():
                errors.append("Please select both Even and Odd SetOfTomograms.")
        else:
            if not self.inputTomograms.get():
                errors.append("Please select an Input SetOfTomograms.")

        cube_sz = int(self.cubeSize.get())
        if cube_sz % 16 != 0 or cube_sz < 32:
            errors.append("Cube size must be a multiple of 16 and >= 32 (e.g. 64 or 96).")
        return errors

    def _summary(self):
        summary = []
        mode_str = PIPELINE_MAP.get(self.pipelineMode.get(), 'isonet2-n2n')
        arch_str = ARCH_MAP.get(self.arch.get(), 'unet-medium')
        out_tomos = getattr(self, 'outputTomograms', None)
        if out_tomos is not None:
            summary.append(
                f"Restored {out_tomos.getSize()} tomograms with IsoNet2 ({mode_str}, {arch_str}, "
                f"cube={self.cubeSize.get()}, epochs={self.epochs.get()}, single-GPU)."
            )
        else:
            summary.append(
                f"Ready to train & restore with IsoNet2 ({mode_str}, {arch_str}, "
                f"cube={self.cubeSize.get()}, batch={self.batchSize.get()}, ncpus={self.ncpus.get()})."
            )
        return summary
