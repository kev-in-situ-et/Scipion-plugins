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
from tomo.objects import SetOfTomoMasks, TomoMask, SetOfTomograms, Tomogram
from easymode import Plugin

FEATURE_OPTIONS = [
    ('ribosome', 'Ribosome (3D / 2D)'),
    ('membrane', 'Membrane (2D)'),
    ('microtubule', 'Microtubule (3D / 2D)'),
    ('actin', 'Actin Filaments (2D)'),
    ('npc', 'Nuclear Pore Complex (NPC, 2D)'),
    ('nuclear_envelope', 'Nuclear Envelope (2D)'),
    ('nucleus', 'Nucleus (2D)'),
    ('mitochondrion', 'Mitochondrion (2D)'),
    ('mitochondrial_granule', 'Mitochondrial Granule (2D)'),
    ('proteasome', 'Proteasome (2D)'),
    ('tric', 'TRiC / CCT Chaperonin (3D / 2D)'),
    ('vault', 'Vault RNP Particles (2D)'),
    ('lipid_droplet', 'Lipid Droplet (2D)'),
    ('intermediate_filament', 'Intermediate Filament (3D / 2D)'),
    ('cytoplasm', 'Cytoplasm (2D)'),
    ('cytoplasmic_granule', 'Cytoplasmic Granule (3D)'),
    ('chromatin', 'Chromatin (2D)'),
    ('atp_synthase', 'ATP Synthase (2D)'),
    ('ferritin', 'Ferritin (2D)'),
    ('prohibitin', 'Prohibitin (2D)'),
    ('void', 'Void / Ice Edge (2D)'),
    ('ice_particle', 'Ice Particle / Contaminant (2D)'),
    ('iso_direct', 'Iso Direct (3D)'),
    ('hfimpdh', 'hfIMPDH (2D)'),
    ('mip', 'Microtubule Inner Protein (MIP, 2D)'),
    ('custom', 'Custom / Multi-Feature Selection')
]

FEATURE_CHOICES = [opt[1] for opt in FEATURE_OPTIONS]
FEATURE_MAP = {i: opt[0] for i, opt in enumerate(FEATURE_OPTIONS)}


class ProtEasymodeSegment(EMProtocol):
    """
    Protocol to segment cellular features and organelles in tomograms using EasyMode.
    Supports single or multi-feature deep learning segmentation with GPU acceleration,
    generating standard Scipion SetOfTomoMasks and SetOfTomograms outputs.
    """
    _label = 'segment features'
    _possibleOutputs = {
        'outputMasks': SetOfTomoMasks,
        'outputTomograms': SetOfTomograms
    }

    def _defineParams(self, form):
        form.addSection('Input')
        form.addParam('inputTomograms', PointerParam, pointerClass='SetOfTomograms',
                      label='Input Tomograms', important=True,
                      help='Select the tomograms (e.g. denoised tomograms) to segment.')

        form.addSection('Feature to Segment')
        form.addParam('targetFeature', EnumParam, choices=FEATURE_CHOICES, default=0,
                      label='Target Feature', important=True,
                      help='Choose which cellular structure or complex to segment from the EasyMode model library.')

        form.addParam('additionalFeatures', StringParam, default='',
                      label='Additional / Custom Features',
                      help='Optional: space-separated list of additional features (e.g. "membrane microtubule") '
                           'or absolute paths to custom model weights.')

        form.addParam('dimensionMode', EnumParam,
                      choices=['Auto (per-model default)', 'Force 3D (--3d)', 'Force 2D (--2d)'],
                      default=0, label='Dimensionality Mode',
                      help='EasyMode defaults to 2D or 3D depending on the model. Use this to force 3D volumetric or 2D slice-wise inference.')

        form.addSection('Computation & GPU')
        form.addParam('gpuList', StringParam, default='0',
                      label='GPU List', important=True,
                      help='Comma-separated list of GPU device IDs to use (e.g. 0 or 0,1). Leave blank for CPU.')

        form.addParam('batchSize', IntParam, default=15,
                      label='Batch Size (Tiles)',
                      help='Number of 160x160x160 tiles to process per GPU batch. '
                           'Recommended: 10-15 on RTX 4000 Ada (20GB VRAM).')

        form.addParam('tta', IntParam, default=4,
                      label='Test-Time Augmentation (TTA)',
                      help='Number of transformed orientations to average (1 to 16, default 4). '
                           'Higher values give smoother and more accurate segmentations.')

        form.addParam('outputFormat', EnumParam,
                      choices=['float32 (Recommended for Scipion)', 'int8 (Compact)', 'uint16'],
                      default=0, label='Output Data Format',
                      help='Data format for output MRC segmentation volumes. '
                           'float32 ensures maximum compatibility across all Scipion viewers and downstream tools.')

        form.addSection('Pre-processing')
        form.addParam('overrideApix', FloatParam, default=0.0,
                      label='Override Pixel Size (Å/px)',
                      help='Override pixel size in Å. Leave 0.0 to automatically read pixel size from input tomograms.')

        form.addParam('invertContrast', BooleanParam, default=False,
                      label='Invert Contrast?',
                      help='Invert tomogram contrast before inference if features are darker than background.')

    def _insertAllSteps(self):
        self._insertFunctionStep('runSegmentationStep')
        self._insertFunctionStep('createOutputStep')

    def _getSelectedModels(self):
        idx = self.targetFeature.get()
        primary_key = FEATURE_MAP.get(idx, 'ribosome')
        models = []
        if primary_key != 'custom':
            models.append(primary_key.lower())

        extra = self.additionalFeatures.get().strip().lower()
        if extra:
            synonyms = {
                'actin filaments': 'actin',
                'actin filament': 'actin',
                'intermediate filaments': 'intermediate_filament',
                'intermediate filament': 'intermediate_filament',
                'nuclear pore complex': 'npc',
                'nuclear pore': 'npc',
                'fatty acid synthase': 'fas',
                'microtubules': 'microtubule',
                'ribosomes': 'ribosome',
                'mitochondria': 'mitochondria',
                'mitochondrion': 'mitochondria',
            }
            for phrase, canon in synonyms.items():
                extra = extra.replace(phrase, canon)
            extra = extra.replace(',', ' ')
            for item in extra.split():
                item = item.strip().lower()
                # Skip stray word 'filaments' if actin or intermediate_filament is already present
                if item == 'filaments' and any('filament' in m or m == 'actin' for m in models):
                    continue
                if item and item not in models:
                    models.append(item)

        if not models:
            raise Exception("No valid model feature selected! Please select a feature or enter one in 'Additional Features'.")
        return models

    def runSegmentationStep(self):
        tomos = self.inputTomograms.get()
        if not tomos or tomos.getSize() == 0:
            raise Exception("Input tomogram set is empty!")

        models = self._getSelectedModels()
        self.info(f"Target segmentation models: {models}")

        out_dir = self._getExtraPath('segmentation_results')
        os.makedirs(out_dir, exist_ok=True)

        tomo_paths = []
        temp_dir = self._getExtraPath('temp_inverted')

        if self.invertContrast.get():
            os.makedirs(temp_dir, exist_ok=True)
            self.info("Inverting contrast for input tomograms...")
            for tomo in tomos:
                orig_path = os.path.abspath(tomo.getFileName())
                inv_path = os.path.join(temp_dir, os.path.basename(orig_path))
                if not os.path.exists(inv_path):
                    with mrcfile.open(orig_path) as m:
                        data = m.data.copy()
                        inverted_data = data * -1.0
                        with mrcfile.new(inv_path, overwrite=True) as m_new:
                            m_new.set_data(inverted_data)
                            m_new.voxel_size = m.voxel_size
                tomo_paths.append(inv_path)
        else:
            for tomo in tomos:
                tomo_paths.append(os.path.abspath(tomo.getFileName()))

        # Write tomograms list to a .txt file for EasyMode
        tomo_list_file = self._getExtraPath('tomograms_input_list.txt')
        with open(tomo_list_file, 'w') as f:
            for p in tomo_paths:
                f.write(f"{p}\n")
        self.info(f"Wrote {len(tomo_paths)} tomogram paths to {tomo_list_file}")

        # Assemble CLI flags
        fmt_map = {0: 'float32', 1: 'int8', 2: 'uint16'}
        fmt_str = fmt_map.get(self.outputFormat.get(), 'float32')

        dim_flag = ''
        if self.dimensionMode.get() == 1:
            dim_flag = '--3d'
        elif self.dimensionMode.get() == 2:
            dim_flag = '--2d'

        apix_flag = ''
        if self.overrideApix.get() > 0.0:
            apix_flag = f'--apix {self.overrideApix.get()}'

        gpu_flag = ''
        gpu_str = self.gpuList.get().strip()
        if gpu_str:
            gpu_flag = f'--gpu {gpu_str}'

        batch_size = self.batchSize.get()
        tta_val = self.tta.get()

        easymode_bin = Plugin.getEnvBin()
        easymode_exe = os.path.join(easymode_bin, 'easymode') if easymode_bin and os.path.isfile(os.path.join(easymode_bin, 'easymode')) else 'easymode'
        models_cli = " ".join(models)

        cmd = (
            f"{easymode_exe} segment {models_cli} "
            f"--data {tomo_list_file} "
            f"--output {out_dir} "
            f"{gpu_flag} "
            f"--batch {batch_size} "
            f"--tta {tta_val} "
            f"--format {fmt_str} "
            f"{dim_flag} "
            f"{apix_flag} "
            f"--overwrite"
        )

        # Build clean environment isolating easymode_env from Scipion's Python variables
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

        self.info(f"Running EasyMode: {full_cmd}")
        print(f"Executing EasyMode command:\n{full_cmd}", flush=True)

        # Execute and stream output live into Scipion logs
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
            err_msg = "\n".join(output_lines[-10:])
            if "--2d" not in full_cmd:
                self.warning(f"3D EasyMode command exited with code {return_code}; automatically falling back to --2d inference...")
                fallback_cmd = full_cmd.replace("--3d", "").replace("--overwrite", "--2d --overwrite")
                subprocess.run(fallback_cmd, shell=True, env=run_env, check=True)
            else:
                raise Exception(f"EasyMode command failed with exit code {return_code}.\nRecent output:\n{err_msg}")

        # Verify that no 10x10x10 placeholder files were left behind; if so, remove and run --2d fallback
        for p in tomo_paths:
            t_base = os.path.splitext(os.path.basename(p))[0]
            for m_name in models:
                cand = os.path.join(out_dir, f"{t_base}__{m_name}.mrc")
                if not os.path.exists(cand) or os.path.getsize(cand) < 50_000:
                    if os.path.exists(cand):
                        os.remove(cand)
                    self.warning(f"Incomplete/placeholder output detected for {cand}; running --2d fallback...")
                    fallback_cmd = full_cmd.replace("--3d", "").replace("--overwrite", "--2d --overwrite")
                    subprocess.run(fallback_cmd, shell=True, env=run_env, check=True)

        self.info("EasyMode segmentation step finished successfully.")

    def createOutputStep(self):
        tomos = self.inputTomograms.get()
        models = self._getSelectedModels()
        out_dir = self._getExtraPath('segmentation_results')

        # Helper to find mask file regardless of case
        def _find_mask_file(base, model_tag):
            candidates = [
                os.path.join(out_dir, f"{base}__{model_tag}.mrc"),
                os.path.join(out_dir, f"{base}__{model_tag.lower()}.mrc"),
                os.path.join(out_dir, f"{base}__{model_tag.capitalize()}.mrc"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    return c
            return None

        # Sanitize headers and ensure correct voxel sizes
        self.info("Verifying and updating MRC headers for segmented outputs...")
        for tomo in tomos:
            orig_path = os.path.abspath(tomo.getFileName())
            tomo_base = os.path.splitext(os.path.basename(orig_path))[0]
            sr = self.overrideApix.get() if self.overrideApix.get() > 0.0 else tomo.getSamplingRate()

            for m_name in models:
                expected_out = _find_mask_file(tomo_base, m_name)
                if expected_out and os.path.exists(expected_out):
                    try:
                        with mrcfile.open(expected_out, mode='r+') as mrc:
                            if sr and sr > 0:
                                mrc.voxel_size = (sr, sr, sr)
                            if mrc.data is not None and mrc.data.min() == mrc.data.max():
                                if np.issubdtype(mrc.data.dtype, np.floating):
                                    mrc.data[0, 0, 0] += 1e-4
                                else:
                                    mrc.data[0, 0, 0] = 1
                                mrc.set_data(mrc.data)
                            mrc.update_header_stats()
                    except Exception as e:
                        self.warning(f"Could not update header for {expected_out}: {e}")

        # Build output sets
        primary_model = models[0]
        outputs_dict = {}

        # Primary SetOfTomoMasks and SetOfTomograms
        out_masks = SetOfTomoMasks.create(self._getPath(), template='tomomasks_%s.sqlite' % primary_model, suffix=primary_model)
        out_masks.copyInfo(tomos)
        out_masks.setDim(tomos.getDimensions())
        out_masks.setSamplingRate(tomos.getSamplingRate())

        out_tomos = SetOfTomograms.create(self._getPath(), template='tomograms_%s.sqlite' % primary_model, suffix=primary_model)
        out_tomos.copyInfo(tomos)
        out_tomos.setDim(tomos.getDimensions())
        out_tomos.setSamplingRate(tomos.getSamplingRate())

        for in_tomo in tomos:
            orig_path = os.path.abspath(in_tomo.getFileName())
            tomo_base = os.path.splitext(os.path.basename(orig_path))[0]
            out_file = _find_mask_file(tomo_base, primary_model)

            if out_file and os.path.exists(out_file):
                mask = TomoMask()
                mask.copyInfo(in_tomo)
                mask.setFileName(out_file)
                mask.setVolName(in_tomo.getFileName())
                mask.setSamplingRate(in_tomo.getSamplingRate())
                out_masks.append(mask)

                tomo_obj = Tomogram()
                tomo_obj.copyInfo(in_tomo)
                tomo_obj.setLocation(out_file)
                tomo_obj.setSamplingRate(in_tomo.getSamplingRate())
                out_tomos.append(tomo_obj)

        if out_masks.getSize() > 0:
            out_masks.write()
            self._store(out_masks)
            out_tomos.write()
            self._store(out_tomos)
            outputs_dict['outputMasks'] = out_masks
            outputs_dict['outputTomograms'] = out_tomos

        # If secondary models were also computed, store them as separate sets
        for sec_model in models[1:]:
            sec_masks = SetOfTomoMasks.create(self._getPath(), template=f'tomomasks_{sec_model}.sqlite', suffix=sec_model)
            sec_masks.copyInfo(tomos)
            sec_masks.setDim(tomos.getDimensions())
            sec_masks.setSamplingRate(tomos.getSamplingRate())

            sec_tomos = SetOfTomograms.create(self._getPath(), template=f'tomograms_{sec_model}.sqlite', suffix=sec_model)
            sec_tomos.copyInfo(tomos)
            sec_tomos.setDim(tomos.getDimensions())
            sec_tomos.setSamplingRate(tomos.getSamplingRate())

            for in_tomo in tomos:
                orig_path = os.path.abspath(in_tomo.getFileName())
                tomo_base = os.path.splitext(os.path.basename(orig_path))[0]
                out_file = _find_mask_file(tomo_base, sec_model)

                if out_file and os.path.exists(out_file):
                    mask = TomoMask()
                    mask.copyInfo(in_tomo)
                    mask.setFileName(out_file)
                    mask.setVolName(in_tomo.getFileName())
                    mask.setSamplingRate(in_tomo.getSamplingRate())
                    sec_masks.append(mask)

                    tomo_obj = Tomogram()
                    tomo_obj.copyInfo(in_tomo)
                    tomo_obj.setLocation(out_file)
                    tomo_obj.setSamplingRate(in_tomo.getSamplingRate())
                    sec_tomos.append(tomo_obj)

            if sec_masks.getSize() > 0:
                sec_masks.write()
                self._store(sec_masks)
                sec_tomos.write()
                self._store(sec_tomos)
                outputs_dict[f'outputMasks_{sec_model}'] = sec_masks
                outputs_dict[f'outputTomograms_{sec_model}'] = sec_tomos

        if outputs_dict:
            self._defineOutputs(**outputs_dict)
            if getattr(self, 'mapper', None) is not None:
                for out_obj in outputs_dict.values():
                    self._defineSourceRelation(self.inputTomograms, out_obj)

        self.info(f"Outputs successfully registered: {list(outputs_dict.keys())}")

    def _validate(self):
        errors = []
        if not self.inputTomograms.get():
            errors.append("Please select a SetOfTomograms as input.")
        if self.tta.get() < 1 or self.tta.get() > 16:
            errors.append("TTA must be an integer between 1 and 16.")
        if self.batchSize.get() < 1:
            errors.append("Batch size must be at least 1.")
        return errors

    def _summary(self):
        summary = []
        out_masks = getattr(self, 'outputMasks', None)
        if out_masks is not None:
            n_seg = out_masks.getSize()
            n_in = self.inputTomograms.get().getSize() if self.inputTomograms.get() else 0
            summary.append(f"Successfully segmented {n_seg}/{n_in} tomograms using EasyMode.")
        else:
            summary.append("Ready to segment tomograms with EasyMode.")
        return summary

    def _methods(self):
        methods = []
        out_masks = getattr(self, 'outputMasks', None)
        if out_masks is not None:
            models = self._getSelectedModels()
            methods.append(
                f"Tomograms were segmented for {', '.join(models)} using EasyMode deep neural networks "
                f"(https://github.com/mgflast/easymode) with batch size {self.batchSize.get()} "
                f"and test-time augmentation factor {self.tta.get()}."
            )
        return methods

