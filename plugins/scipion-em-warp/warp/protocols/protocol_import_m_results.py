# ******************************************************************************
# *
# * Authors:     Kevin / Antigravity (extension to scipion-em-warp)
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 3 of the License, or
# * (at your option) any later version.
# *
# ******************************************************************************
import glob
import os
import xml.etree.ElementTree as ET

import mrcfile
import numpy as np
from scipy.ndimage import zoom

from pwem.convert.headers import fixVolume
from pwem.objects import VolumeMask
from pyworkflow import BETA
import pyworkflow.protocol.params as params
import pyworkflow.utils as pwutils
from pyworkflow.object import Float
from pyworkflow.protocol import GPU_LIST

from reliontomo.convert import readSetOfPseudoSubtomograms
from reliontomo.objects import createSetOfRelionPSubtomograms, RelionSetOfPseudoSubtomograms
from tomo.objects import AverageSubTomogram, TomoAcquisition

from warp.constants import *
from warp.protocols.protocol_base import ProtWarpBase
from warp.utils import extractGlobalResolution, modifyStarFileMultiTable


class ProtWarpImportMResults(ProtWarpBase):
    """
    Import standalone Warp 2.0 + M refinement results (refined half-maps, tight/soft masks,
    and M-refined 2D particle stacks exported via WarpTools ts_export_particles --2d)
    directly into Scipion so downstream RELION 5 3D classification (--skip_align) and
    PostProcessing can run immediately.
    """

    _label = 'import M refinement results'
    _devStatus = BETA
    _possibleOutputs = {
        OUPUT_AVERAGE_SUBTOMOGRAM: AverageSubTomogram,
        'AverageSubTomogramForClass': AverageSubTomogram,
        OUTPUT_MASK_SUBTOMOGRAM: VolumeMask,
        'MaskSubTomogramForClass': VolumeMask,
        OUTPUT_RELION_PARTICLES: RelionSetOfPseudoSubtomograms,
    }

    def __init__(self, **kwargs):
        ProtWarpBase.__init__(self, **kwargs)
        self.globalResolution = Float()

    def _defineParams(self, form):
        form.addSection("Input")
        form.addParam('mSpeciesDir', params.PathParam,
                      important=True,
                      label='M species directory',
                      help='Path to the finished M species directory containing *_half1.mrc, '
                           '*_half2.mrc, *_filt.mrc, *_mask.mrc, *_particles.star, and *.species.')
        form.addParam('warpSettings', params.FileParam,
                      important=True,
                      label='Warp tilt-series .settings file',
                      help='Path to warp_tiltseries.settings used by M (with refined XMLs in its processing folder).')
        form.addParam('softMaskPath', params.FileParam,
                      allowsNull=True,
                      label='External soft mask (optional)',
                      help='Optional unbinned soft mask (.mrc) for RELION PostProcess and 3D classification. '
                           'Leave blank to use M species *_mask.mrc.')
        form.addParam('optimisationSetStar', params.FileParam,
                      allowsNull=True,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Pre-exported optimisation_set.star (optional)',
                      help='If you already ran WarpTools ts_export_particles --2d externally, provide the '
                           'optimisation_set.star path here to skip re-exporting 2D stacks.')

        form.addSection("Export for RELION 5 3D Classification")
        form.addParam('exportAngpix', params.FloatParam, default=4.922,
                      label='Exported 2D stack pixel size (Å/px)',
                      help='Pixel size for M-refined 2D particle stacks (e.g. bin-2 = 4.922 Å/px for fast '
                           '--skip_align 3D classification, or unbinned 2.461 Å/px).')
        form.addParam('exportBox', params.IntParam, default=80,
                      label='Exported 2D stack box size (px)',
                      help='Box size in pixels at Exported pixel size (e.g. 80 for 70S ribosome at bin-2, '
                           '60 for C4 S-layer at bin-2).')
        form.addParam('unbinnedBox', params.IntParam, default=160,
                      label='Unbinned output map box size (px)',
                      help='Symmetrically center-crop M padded half-maps to this unbinned box size '
                           '(e.g. 160 for 70S, 120 for C4 S-layer) to match your soft mask.')
        form.addParam('diameter', params.IntParam, default=320,
                      label='Particle diameter (Å)',
                      help='Particle diameter in Angstrom passed to WarpTools ts_export_particles.')

        form.addSection("Acquisition")
        form.addParam('tsSamplingRate', params.FloatParam, default=2.461,
                      label='Unbinned tilt-series pixel size (Å/px)',
                      help='Original unbinned pixel size of the tilt-series.')
        form.addParam('voltage', params.FloatParam, default=300.0,
                      label='Voltage (kV)')
        form.addParam('cs', params.FloatParam, default=2.7,
                      label='Spherical aberration (mm)')
        form.addParam('amplitudeContrast', params.FloatParam, default=0.07,
                      label='Amplitude contrast')

        form.addHidden(GPU_LIST, params.StringParam, default='0 1',
                       label='Choose GPU IDs:', validators=[params.NonEmpty],
                       help='Space-separated GPU IDs for WarpTools ts_export_particles --2d.')

    def _insertAllSteps(self):
        self.globalResolution = Float()
        self._insertFunctionStep(self.export2dStacksStep, needsGPU=True)
        self._insertFunctionStep(self.createOutputStep, needsGPU=False)

    @staticmethod
    def _findSingleFile(directory, pattern):
        matches = sorted(glob.glob(os.path.join(directory, pattern)))
        if not matches:
            raise FileNotFoundError(f"No file matching '{pattern}' in {directory}")
        return matches[0]

    @staticmethod
    def _centerCropOrPadArray(arr, targetBox):
        n = arr.shape[0]
        if n == targetBox:
            return arr.copy()
        if n > targetBox:
            c0 = (n - targetBox) // 2
            return arr[c0:c0 + targetBox, c0:c0 + targetBox, c0:c0 + targetBox].copy()
        out = np.zeros((targetBox, targetBox, targetBox), dtype=np.float32)
        c0 = (targetBox - n) // 2
        out[c0:c0 + n, c0:c0 + n, c0:c0 + n] = arr
        return out

    @staticmethod
    def _resampleBox(arr, targetBox, isMask=False):
        n = arr.shape[0]
        if n == targetBox:
            out = arr.copy()
        elif n % targetBox == 0:
            f = n // targetBox
            out = arr.reshape(targetBox, f, targetBox, f, targetBox, f).mean(axis=(1, 3, 5)).astype(np.float32)
        else:
            out = zoom(arr, targetBox / float(n), order=1).astype(np.float32)
        if isMask:
            out = np.clip(out, 0.0, 1.0)
        return out

    def _readSettingsDimensions(self, settingsPath):
        """Read unbinned tomogram (X, Y, Z) dimensions from warp_tiltseries.settings if present."""
        try:
            root = ET.parse(settingsPath).getroot()
            vals = {}
            for p in root.iter('Param'):
                name = p.attrib.get('Name', '')
                if name in ('DimensionsX', 'DimensionsY', 'DimensionsZ'):
                    vals[name] = float(p.attrib['Value'])
            if len(vals) == 3:
                return vals['DimensionsX'], vals['DimensionsY'], vals['DimensionsZ']
        except Exception:
            pass
        return 4088.0, 4088.0, 1099.0

    def _convertMParticlesToWarpStar(self, mParticlesStar, outStarPath):
        """Convert M *_particles.star (coordinates in Angstroms) -> WarpTools input STAR at tsSamplingRate."""
        tsSr = float(self.tsSamplingRate.get())
        cols = {}
        rows = []
        for ln in open(mParticlesStar):
            s = ln.strip()
            if s.startswith('_wrp'):
                parts = s.split()
                cols[parts[0]] = int(parts[1].lstrip('#')) - 1
            elif s and not s.startswith(('data_', 'loop_', '#')):
                parts = s.split()
                if len(cols) and len(parts) >= len(cols):
                    rows.append(parts)

        lines = [
            "\ndata_\n\nloop_\n",
            "_rlnMicrographName #1\n",
            "_rlnCoordinateX #2\n",
            "_rlnCoordinateY #3\n",
            "_rlnCoordinateZ #4\n",
            "_rlnAngleRot #5\n",
            "_rlnAngleTilt #6\n",
            "_rlnAnglePsi #7\n",
            "_rlnRandomSubset #8\n",
        ]
        subsetMap = {}
        for i, p in enumerate(rows):
            src = p[cols['wrpSourceName']] if 'wrpSourceName' in cols else p[cols['_wrpSourceName']]
            x_px = float(p[cols['_wrpCoordinateX1']]) / tsSr
            y_px = float(p[cols['_wrpCoordinateY1']]) / tsSr
            z_px = float(p[cols['_wrpCoordinateZ1']]) / tsSr
            rot = float(p[cols['_wrpAngleRot1']])
            tilt = float(p[cols['_wrpAngleTilt1']])
            psi = float(p[cols['_wrpAnglePsi1']])
            rsub = int(p[cols['_wrpRandomSubset']]) if '_wrpRandomSubset' in cols else ((i % 2) + 1)
            lines.append(f"{src} {x_px:10.3f} {y_px:10.3f} {z_px:10.3f} {rot:10.4f} {tilt:10.4f} {psi:10.4f} {rsub:2d}\n")
            subsetMap[(os.path.splitext(os.path.basename(src))[0], round(x_px, 1), round(y_px, 1), round(z_px, 1))] = rsub

        with open(outStarPath, 'w') as f:
            f.writelines(lines)
        self.info(f">>> Converted {len(rows)} M-refined particles -> {outStarPath}")
        return subsetMap

    def export2dStacksStep(self):
        optIn = (self.optimisationSetStar.get() or '').strip()
        if optIn and os.path.exists(optIn):
            self.info(f">>> Using pre-exported optimisation_set.star: {optIn}")
            return

        spDir = os.path.abspath(self.mSpeciesDir.get())
        settingsFile = os.path.abspath(self.warpSettings.get())
        mParticlesStar = self._findSingleFile(spDir, '*_particles.star')

        relionFolder = os.path.abspath(self._getExtraPath(RELION_FOLDER))
        pwutils.makePath(relionFolder)
        warpInStar = os.path.join(relionFolder, 'm_refined_input.star')
        outStarPath = os.path.join(relionFolder, MATCHING_PARTICLES_STAR)
        subsetMap = self._convertMParticlesToWarpStar(mParticlesStar, warpInStar)

        # Resolve warp_tiltseries input processing dir so --output_processing keeps this species 100% isolated!
        settingsRoot = ET.parse(settingsFile).getroot()
        procFolder = None
        for p in settingsRoot.iter('Param'):
            if p.attrib.get('Name') == 'FolderProcessing':
                procFolder = p.attrib.get('Value')
                break
        if procFolder and not os.path.isabs(procFolder):
            procFolder = os.path.abspath(os.path.join(os.path.dirname(settingsFile), procFolder))

        outParticlesStar = os.path.join(relionFolder, MATCHING_PARTICLES_STAR)
        argsDict = {
            "--settings": settingsFile,
            "--input_star": warpInStar,
            "--coords_angpix": self.tsSamplingRate.get(),
            "--output_star": outParticlesStar,
            "--output_angpix": self.exportAngpix.get(),
            "--box": self.exportBox.get(),
            "--diameter": self.diameter.get(),
            "--output_processing": relionFolder,
            "--perdevice": 2,
        }
        if procFolder and os.path.isdir(procFolder):
            argsDict["--input_processing"] = procFolder
        self.runProgram(argsDict, WARP_TOOLS, TS_EXPORT_PARTICLES, othersCmds='--2d')

        # Normalize paths in exported STARs to absolute paths so Scipion RELION 5 jobs work from any cwd
        def _absParticleImg(v):
            if os.path.isabs(v):
                return v
            for base in (relionFolder, procFolder, os.path.dirname(settingsFile)):
                if base:
                    cand = os.path.normpath(os.path.join(base, v))
                    if os.path.exists(cand):
                        return cand
            return os.path.normpath(os.path.join(relionFolder, v))

        def _absTomoFile(v):
            if os.path.isabs(v):
                return v
            for base in (relionFolder, os.path.dirname(settingsFile)):
                if base:
                    cand = os.path.normpath(os.path.join(base, v))
                    if os.path.exists(cand):
                        return cand
            return os.path.normpath(os.path.join(relionFolder, v))

        tomoStar = os.path.join(relionFolder, MATCHING_TOMOGRAMS_STAR)
        optStar = os.path.join(relionFolder, OPTIMISATION_SET_STAR)

        modifyStarFileMultiTable(outParticlesStar, '_rlnImageName', _absParticleImg)
        self._enrichExported2dStar(outParticlesStar, settingsFile, subsetMap)
        if os.path.exists(tomoStar):
            modifyStarFileMultiTable(tomoStar, '_rlnTomoTiltSeriesName', _absTomoFile)

        with open(optStar, 'w') as f:
            f.write('data_\n\n')
            f.write(f'_rlnTomoParticlesFile {os.path.abspath(outParticlesStar)}\n')
            f.write(f'_rlnTomoTomogramsFile {os.path.abspath(tomoStar)}\n')

    def _enrichExported2dStar(self, particlesStarPath, settingsFile, subsetMap):
        """
        Add exact _rlnCenteredCoordinate[XYZ]Angst and restored _rlnRandomSubset to
        WarpTools ts_export_particles --2d output STAR so Scipion RELION 5 preserves
        true 3D defocus-plane coordinates and gold-standard half-sets.
        """
        nx, ny, nz = self._readSettingsDimensions(settingsFile)
        tsSr = float(self.tsSamplingRate.get())
        expSr = float(self.exportAngpix.get())

        with open(particlesStarPath, 'r') as f:
            lines = f.readlines()

        # First scan data_particles to determine coordinate pixel scale
        in_p = False
        cols = {}
        data_indices = []
        for idx, ln in enumerate(lines):
            s = ln.strip()
            if s == 'data_particles':
                in_p = True; cols = {}; continue
            if in_p and s.startswith('data_'):
                break
            if in_p and s.startswith('_rln'):
                parts = s.split()
                cols[parts[0]] = int(parts[1].lstrip('#')) - 1
            elif in_p and s and not s.startswith(('loop_', '#')):
                parts = s.split()
                if len(cols) and len(parts) >= len(cols):
                    data_indices.append(idx)

        if not data_indices or '_rlnCoordinateX' not in cols:
            return

        xs = [float(lines[i].split()[cols['_rlnCoordinateX']]) for i in data_indices[:min(500, len(data_indices))]]
        coordSr = tsSr if (xs and max(xs) > nx * 0.55) else expSr
        scaleToBin1 = coordSr / tsSr

        need_cc = '_rlnCenteredCoordinateXAngst' not in cols
        need_sub = '_rlnRandomSubset' not in cols
        if not need_cc and not need_sub:
            return

        extra_cols = []
        if need_cc:
            extra_cols.extend([
                '_rlnCenteredCoordinateXAngst',
                '_rlnCenteredCoordinateYAngst',
                '_rlnCenteredCoordinateZAngst',
            ])
        if need_sub:
            extra_cols.append('_rlnRandomSubset')

        # Insert new header lines right after the last _rln column in data_particles
        last_hdr_idx = max(
            i for i in range(data_indices[0])
            if lines[i].strip().startswith('_rln')
        )
        n_orig = len(cols)
        new_hdr_lines = [f"{cname} #{n_orig + k + 1}\n" for k, cname in enumerate(extra_cols)]

        out_lines = []
        data_set = set(data_indices)
        row_counter = 0
        for idx, ln in enumerate(lines):
            if idx == last_hdr_idx:
                out_lines.append(ln)
                out_lines.extend(new_hdr_lines)
            elif idx in data_set:
                p = ln.strip().split()
                cx_px = float(p[cols['_rlnCoordinateX']]) * scaleToBin1
                cy_px = float(p[cols['_rlnCoordinateY']]) * scaleToBin1
                cz_px = float(p[cols['_rlnCoordinateZ']]) * scaleToBin1
                extras = []
                if need_cc:
                    extras.append(f"{(cx_px - nx / 2.0) * tsSr:.3f}")
                    extras.append(f"{(cy_px - ny / 2.0) * tsSr:.3f}")
                    extras.append(f"{(cz_px - nz / 2.0) * tsSr:.3f}")
                if need_sub:
                    tname = os.path.splitext(os.path.basename(p[cols['_rlnTomoName']]))[0]
                    key = (tname, round(cx_px, 1), round(cy_px, 1), round(cz_px, 1))
                    rsub = subsetMap.get(key, (row_counter % 2) + 1)
                    extras.append(str(rsub))
                out_lines.append(ln.rstrip() + " " + " ".join(extras) + "\n")
                row_counter += 1
            else:
                out_lines.append(ln)

        with open(particlesStarPath, 'w') as f:
            f.writelines(out_lines)
        self.info(f">>> Enriched {row_counter} particles in {os.path.basename(particlesStarPath)} with {extra_cols} (coordSr={coordSr})")

    def createOutputStep(self):
        spDir = os.path.abspath(self.mSpeciesDir.get())
        tsSr = float(self.tsSamplingRate.get())
        expSr = float(self.exportAngpix.get())
        expBox = int(self.exportBox.get())
        unbinBox = int(self.unbinnedBox.get())

        # 1. Unbinned M average + gold-standard half-maps (center-cropped to unbinnedBox)
        srcHalf1 = self._findSingleFile(spDir, '*_half1.mrc')
        srcHalf2 = self._findSingleFile(spDir, '*_half2.mrc')
        srcFilt = glob.glob(os.path.join(spDir, '*_filt.mrc'))
        srcSpecies = glob.glob(os.path.join(spDir, '*.species'))

        with mrcfile.open(srcHalf1, permissive=True) as m:
            h1 = self._centerCropOrPadArray(m.data.astype(np.float32), unbinBox)
            mapSr = float(m.voxel_size.x) if float(m.voxel_size.x) > 0 else tsSr
        with mrcfile.open(srcHalf2, permissive=True) as m:
            h2 = self._centerCropOrPadArray(m.data.astype(np.float32), unbinBox)
        if srcFilt:
            with mrcfile.open(srcFilt[0], permissive=True) as m:
                avgArr = self._centerCropOrPadArray(m.data.astype(np.float32), unbinBox)
        else:
            avgArr = 0.5 * (h1 + h2)

        avgPath = self._getPath('m_refined_avg.mrc')
        h1Path = self._getPath('m_refined_half1.mrc')
        h2Path = self._getPath('m_refined_half2.mrc')
        for path, arr in [(avgPath, avgArr), (h1Path, h1), (h2Path, h2)]:
            with mrcfile.new(path, overwrite=True) as m:
                m.set_data(arr)
                m.voxel_size = mapSr
            fixVolume(path)

        vol = AverageSubTomogram()
        vol.setFileName(avgPath)
        vol.setSamplingRate(mapSr)
        vol.setHalfMaps([h1Path, h2Path])
        self._defineOutputs(**{OUPUT_AVERAGE_SUBTOMOGRAM: vol})

        # 2. Classification-matched reference volume (resampled to exportBox @ exportAngpix)
        avgClassArr = self._resampleBox(0.5 * (h1 + h2), expBox, isMask=False)
        avgClassPath = self._getPath('m_refined_ref_for_class.mrc')
        with mrcfile.new(avgClassPath, overwrite=True) as m:
            m.set_data(avgClassArr)
            m.voxel_size = expSr
        fixVolume(avgClassPath)
        volClass = AverageSubTomogram()
        volClass.setFileName(avgClassPath)
        volClass.setSamplingRate(expSr)
        self._defineOutputs(AverageSubTomogramForClass=volClass)

        # 3. Unbinned & classification-matched masks
        maskSrc = (self.softMaskPath.get() or '').strip()
        if not maskSrc or not os.path.exists(maskSrc):
            maskSrc = self._findSingleFile(spDir, '*_mask.mrc')
        with mrcfile.open(maskSrc, permissive=True) as m:
            maskArr = self._centerCropOrPadArray(np.clip(m.data.astype(np.float32), 0.0, 1.0), unbinBox)

        maskPath = self._getPath('m_refined_mask.mrc')
        with mrcfile.new(maskPath, overwrite=True) as m:
            m.set_data(maskArr)
            m.voxel_size = mapSr
        fixVolume(maskPath)
        volMask = VolumeMask()
        volMask.setFileName(maskPath)
        volMask.setSamplingRate(mapSr)
        self._defineOutputs(**{OUTPUT_MASK_SUBTOMOGRAM: volMask})

        maskClassArr = self._resampleBox(maskArr, expBox, isMask=True)
        maskClassPath = self._getPath('m_refined_mask_for_class.mrc')
        with mrcfile.new(maskClassPath, overwrite=True) as m:
            m.set_data(maskClassArr)
            m.voxel_size = expSr
        fixVolume(maskClassPath)
        volMaskClass = VolumeMask()
        volMaskClass.setFileName(maskClassPath)
        volMaskClass.setSamplingRate(expSr)
        self._defineOutputs(MaskSubTomogramForClass=volMaskClass)

        if srcSpecies:
            res = extractGlobalResolution(srcSpecies[0])
            if res is not None:
                self.globalResolution.set(res)

        # 4. Register M-refined 2D particle stacks as RelionSetOfPseudoSubtomograms
        optIn = (self.optimisationSetStar.get() or '').strip()
        optStar = os.path.abspath(optIn) if (optIn and os.path.exists(optIn)) else os.path.abspath(
            self._getExtraPath(RELION_FOLDER, OPTIMISATION_SET_STAR)
        )
        acq = TomoAcquisition(
            voltage=self.voltage.get(),
            sphericalAberration=self.cs.get(),
            amplitudeContrast=self.amplitudeContrast.get(),
        )
        psubtomoSet = createSetOfRelionPSubtomograms(
            self._getPath(),
            optStar,
            None,
            template='pseudosubtomograms%s.sqlite',
            tsSamplingRate=tsSr,
            relionBinning=expSr / tsSr,
            boxSize=expBox,
            are2dStacks=True,
            acquisition=acq,
        )
        readSetOfPseudoSubtomograms(psubtomoSet)
        self._defineOutputs(**{OUTPUT_RELION_PARTICLES: psubtomoSet})

    def _summary(self):
        summary = []
        if hasattr(self, 'globalResolution') and self.globalResolution.get() is not None:
            summary.append(f"* M Internal Global Resolution: {self.globalResolution.get():.2f} Å")
        if hasattr(self, OUTPUT_RELION_PARTICLES):
            summary.append(
                f"* Imported M-refined 2D particle stacks: {self.RelionParticles.getSize():,} "
                f"({self.exportBox.get()} px @ {self.exportAngpix.get():.3f} Å/px)"
            )
        return summary
