# ******************************************************************************
# *
# * Authors:     Yunior C. Fonseca Reyna
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 3 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# ******************************************************************************
import glob
import os
import shutil
import xml.etree.ElementTree as eTree
from collections import defaultdict

import emtools.metadata
import numpy as np

from pwem.convert.headers import fixVolume
from pwem.objects import VolumeMask, FSC, SetOfFSCs
from pyworkflow import BETA
import pyworkflow.protocol.params as params
import pyworkflow.utils as pwutils
from pyworkflow.object import Integer, Set, Float
from pyworkflow.protocol import GPU_LIST

from reliontomo.convert import convert50_tomo, readSetOfPseudoSubtomograms
from reliontomo.objects import createSetOfRelionPSubtomograms
from tomo.objects import CTFTomoSeries, CTFTomo, SetOfCTFTomoSeries, AverageSubTomogram

from warp.constants import *
from warp.protocols.protocol_base import ProtWarpBase
from warp.utils import updateCtFXMLFile, parseCtfXMLFile, extractGlobalResolution, modifyStarFileMultiTable


class ProtWarpMHigResolutionRefinement(ProtWarpBase):
    """
    High Resolution Refinements in M (supports single-species and multi-species
    cryo-ET refinement, staged chaining, volume warp, tilt-movie refinement,
    and automatic CTF/alignment setup).
    More info:
        https://warpem.github.io/warp/user_guide/warptools/quick_start_warptools_tilt_series/
    """

    _label = 'M high resolution refinement'
    _devStatus = BETA

    def __init__(self, **kwargs):
        ProtWarpBase.__init__(self, **kwargs)

    # --------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection("Input")
        form.addParam("inputFromMProtocol", params.BooleanParam, default=False,
                      label="Continue from previous M protocol?",
                      help='Continue refinement from a previous M high resolution refinement protocol '
                           '(copies metadata non-destructively while symlinking heavy image data).')
        form.addParam("inputToMProtocol", params.PointerParam, default=None,
                      pointerClass="ProtWarpMHigResolutionRefinement",
                      allowsNull=True,
                      label="Previous M protocol",
                      help='Previous M high resolution refinement protocol to continue from.',
                      condition='inputFromMProtocol')
        form.addParam('inputSet',
                      params.PointerParam,
                      pointerClass='SetOfTiltSeries',
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      label='Input set of tilt-series',
                      help='Aligned (non-interpolated) input set of tilt-series.')
        form.addParam('inputSetOfCtfTomoSeries',
                      params.PointerParam,
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      label="Input CTF estimation (optional)",
                      pointerClass='SetOfCTFTomoSeries',
                      help='Optional Scipion CTF estimation for the tilt-series. Leave blank (or disable '
                           '"Use input CTF values") to keep WarpTools ts_ctf estimation directly.')
        form.addParam('inReParticles', params.PointerParam,
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      pointerClass='RelionSetOfPseudoSubtomograms',
                      label='Relion pseudosubtomograms (Species 1)',
                      help='Relion set of pseudo-subtomograms for primary species.')
        form.addParam('averageSubtomogram', params.PointerParam, pointerClass='Volume',
                      pointerCondition='hasHalfMaps',
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      default=None,
                      label='Reference volume (Species 1)',
                      help='Average subtomogram with gold-standard half-maps for primary species.')
        form.addParam('refMask', params.PointerParam, pointerClass='VolumeMask, Volume',
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      default=None,
                      label='Mask (Species 1)',
                      help='Tight binary mask file for Species 1. M automatically expands and smooths it '
                           'based on current resolution.')

        ctfGroup = form.addGroup('Warp CTF & Alignment Preparation',
                                 condition='not inputFromMProtocol',
                                 expertLevel=params.LEVEL_ADVANCED)
        ctfGroup.addParam('use_input_ctf', params.BooleanParam, default=True,
                          label='Overwrite Warp CTF with input CTF?',
                          help='If an Input CTF estimation is provided, copy its per-tilt defocus values '
                               'into Warp XMLs after running WarpTools ts_ctf. Disable to use Warp '
                               'ts_ctf estimates directly.')
        ctfLine = ctfGroup.addLine('CTF resolution range (Å)',
                                   help='Low and high resolution limits (in Å) for WarpTools ts_ctf.')
        ctfLine.addParam('ctf_range_low', params.FloatParam, default=30.0, label='Low')
        ctfLine.addParam('ctf_range_high', params.FloatParam, default=5.0, label='High')
        defLine = ctfGroup.addLine('CTF defocus range (µm)',
                                   help='Minimum and maximum underfocus search range (in µm) for ts_ctf.')
        defLine.addParam('ctf_defocus_min', params.FloatParam, default=1.5, label='Min')
        defLine.addParam('ctf_defocus_max', params.FloatParam, default=7.0, label='Max')
        ctfGroup.addParam('ctf_auto_hand', params.IntParam, default=10,
                          allowsNull=True,
                          label='Auto-hand tilt-series count (0=off)',
                          help='Pass --auto_hand N to WarpTools ts_ctf to verify defocus handedness '
                               'automatically across N tilt-series before fitting CTF (0 = disable).')
        ctfGroup.addParam('invert_tilt_angles', params.BooleanParam, default=False,
                          label='Invert tilt angle sign (.tlt)?',
                          help='Negate tilt angles when writing .tlt and .tomostar files if your '
                               'IMOD/AreTomo alignment convention is inverted relative to Warp.')

        form.addSection("Species")
        form.addParam('diameter', params.IntParam, default=None,
                      allowsNull=True,
                      important=True,
                      condition='not inputFromMProtocol',
                      label='Molecule diameter (Å)',
                      help='Molecule diameter in Angstrom for Species 1.')
        form.addParam('symmetry', params.StringParam, default='C1',
                      condition='not inputFromMProtocol',
                      label='Symmetry',
                      help='Default: C1. Point symmetry of Species 1, e.g. C1, C4, D7, O.')
        form.addParam('temporal_samples', params.IntParam, default=1,
                      condition='not inputFromMProtocol',
                      label='Temporal samples',
                      help="Number of temporal samples in each particle pose's trajectory.")
        form.addParam('angpix_resample', params.FloatParam, default=None,
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      label='Angpix resample (Å/px)',
                      help="Optional pixel size to resample half-maps and mask to. "
                           "Leave blank to keep the reference volume's native sampling rate.")
        form.addParam('lowpass', params.FloatParam, default=None,
                      allowsNull=True,
                      condition='not inputFromMProtocol',
                      label='Gaussian low-pass filter (Å)',
                      help="Optional initial low-pass filter (in Å), applied to both half-maps.")
        form.addParam('angpix_coords', params.FloatParam, default=None,
                      allowsNull=True,
                      expertLevel=params.LEVEL_ADVANCED,
                      condition='not inputFromMProtocol',
                      label='Override coordinate pixel size (Å/px)',
                      help='Optional --angpix_coords override for MTools create_species.')
        form.addParam('angpix_shifts', params.FloatParam, default=None,
                      allowsNull=True,
                      expertLevel=params.LEVEL_ADVANCED,
                      condition='not inputFromMProtocol',
                      label='Override shift pixel size (Å/px)',
                      help='Optional --angpix_shifts override (use 1.0 when STAR has rlnOrigin*Angst).')
        form.addParam('ignore_unmatched', params.BooleanParam, default=True,
                      expertLevel=params.LEVEL_ADVANCED,
                      condition='not inputFromMProtocol',
                      label='Ignore unmatched particles?',
                      help='Pass --ignore_unmatched to MTools create_species so particles belonging '
                           'to excluded tomograms do not abort species creation.')

        form.addSection("Species 2 (Multi-Species)")
        form.addParam('enableSpecies2', params.BooleanParam, default=False,
                      condition='not inputFromMProtocol',
                      label='Add second species (multi-species M)?',
                      help='Jointly refine a second macromolecular species (e.g. S-layer alongside '
                           'ribosomes) in the same M population to constrain tilt geometry and CTF.')
        form.addParam('inReParticles2', params.PointerParam,
                      allowsNull=True,
                      condition='not inputFromMProtocol and enableSpecies2',
                      pointerClass='RelionSetOfPseudoSubtomograms',
                      label='Relion pseudosubtomograms (Species 2)',
                      help='Relion set of pseudo-subtomograms for Species 2.')
        form.addParam('averageSubtomogram2', params.PointerParam, pointerClass='Volume',
                      pointerCondition='hasHalfMaps',
                      allowsNull=True,
                      condition='not inputFromMProtocol and enableSpecies2',
                      default=None,
                      label='Reference volume (Species 2)',
                      help='Average subtomogram with gold-standard half-maps for Species 2.')
        form.addParam('refMask2', params.PointerParam, pointerClass='VolumeMask, Volume',
                      allowsNull=True,
                      condition='not inputFromMProtocol and enableSpecies2',
                      default=None,
                      label='Mask (Species 2)',
                      help='Tight binary mask file for Species 2.')
        form.addParam('diameter2', params.IntParam, default=None,
                      allowsNull=True,
                      condition='not inputFromMProtocol and enableSpecies2',
                      label='Molecule diameter (Å) (Species 2)',
                      help='Molecule diameter in Angstrom for Species 2.')
        form.addParam('symmetry2', params.StringParam, default='C1',
                      condition='not inputFromMProtocol and enableSpecies2',
                      label='Symmetry (Species 2)',
                      help='Point symmetry of Species 2, e.g. C1, C4, C6, D7.')
        form.addParam('temporal_samples2', params.IntParam, default=1,
                      condition='not inputFromMProtocol and enableSpecies2',
                      label='Temporal samples (Species 2)',
                      help="Number of temporal samples in each Species 2 particle pose's trajectory.")
        form.addParam('angpix_resample2', params.FloatParam, default=None,
                      allowsNull=True,
                      condition='not inputFromMProtocol and enableSpecies2',
                      label='Angpix resample (Å/px) (Species 2)',
                      help="Optional pixel size to resample Species 2 half-maps and mask to. "
                           "Leave blank to keep Species 2 reference volume's native sampling rate.")
        form.addParam('lowpass2', params.FloatParam, default=None,
                      allowsNull=True,
                      condition='not inputFromMProtocol and enableSpecies2',
                      label='Gaussian low-pass filter (Å) (Species 2)',
                      help='Optional initial low-pass filter (in Å) for Species 2 half-maps.')

        form.addSection("Refinement")
        form.addParam('iter', params.IntParam, default=3,
                      allowsNull=True,
                      label='Refinement sub-iterations',
                      help='Number of MCore refinement sub-iterations (default: 3).')

        form.addParam('refine_particles', params.BooleanParam, default=True,
                      label='Refine particle poses',
                      help="Refine particle poses (--refine_particles).")

        form.addParam('refine_imagewarp', params.StringParam, default='2x2',
                      allowsNull=True,
                      label='Image warp grid (XxY)',
                      help="Refine 2D image warp with a grid of XxY dimensions. "
                           "Examples: leave blank to disable, '1x1', '2x2', '3x3', '4x4'.")

        form.addParam('refine_volumewarp', params.StringParam, default=None,
                      allowsNull=True,
                      label='Volume warp grid (XxYxZxT)',
                      help="Refine 3D+time volume warp (tilt series only). "
                           "Examples: leave blank to disable, '2x2x1x20', '3x3x1x20'.")

        form.addParam('refine_stageangles', params.BooleanParam, default=True,
                      label='Refine stage angles',
                      help="Refine tilt-series stage angles (--refine_stageangles).")

        form.addParam('refine_tiltmovies', params.BooleanParam, default=False,
                      label='Refine tilt movie alignments',
                      help="Refine raw frame-series alignments within each tilt (--refine_tiltmovies). "
                           "Tip: enable 'Use CPU memory' below on <=24 GB GPUs to prevent cuFFT OOM.")

        form.addParam('refine_mag', params.BooleanParam, default=False,
                      label='Refine anisotropic magnification',
                      help="Refine anisotropic magnification (--refine_mag).")

        form.addParam('ctf_defocus', params.BooleanParam, default=True,
                      label='Refine defocus',
                      help="Refine defocus using a local search (--ctf_defocus).")

        form.addParam('ctf_defocusexhaustive', params.BooleanParam, default=False,
                      condition='ctf_defocus',
                      label='Refine defocus exhaustively (1st sub-iter)',
                      help="Exhaustive defocus grid search in the first sub-iteration "
                           "(--ctf_defocusexhaustive; requires Refine defocus).")

        form.addParam('ctf_minresolution', params.FloatParam, default=16.0,
                      allowsNull=True,
                      label='CTF min species resolution (Å)',
                      help="Only use species with at least this resolution (in Å) for CTF refinement "
                           "(--ctf_minresolution). M's built-in default is 8 Å, which silently skips "
                           "CTF refinement on 10–15 Å initial cryo-ET maps; 16–20 Å is recommended.")

        form.addParam('ctf_phase', params.BooleanParam, default=False,
                      label='Refine phase shift',
                      help="Refine phase shift (phase plate data only).")

        form.addParam('ctf_cs', params.BooleanParam, default=False,
                      label='Refine spherical aberration (Cs)',
                      help="Refine spherical aberration, which is also a proxy for pixel size.")

        form.addParam('ctf_zernike2', params.BooleanParam, default=False,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Refine Zernike polynomials (2nd order)',
                      help="Refine Zernike polynomials of 2nd order (slow).")

        form.addParam('ctf_zernike3', params.BooleanParam, default=False,
                      label='Refine Zernike polynomials (3rd order)',
                      help="Refine Zernike polynomials of 3rd order (beam tilt, trefoil – fast).")

        form.addParam('ctf_zernike4', params.BooleanParam, default=False,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Refine Zernike polynomials (4th order)',
                      help="Refine Zernike polynomials of 4th order (slow).")

        form.addParam('ctf_zernike5', params.BooleanParam, default=False,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Refine Zernike polynomials (5th order)',
                      help="Refine Zernike polynomials of 5th order (fast).")

        form.addParam('perdevice_refine', params.IntParam, default=1,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Worker processes per GPU',
                      help='Number of MCore worker processes per GPU (--perdevice_refine). '
                           'Increase to 2 if GPUs have plenty of free VRAM.')

        form.addParam('cpu_memory', params.BooleanParam, default=False,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Use CPU memory (--cpu_memory)',
                      help='Store particle images in host CPU RAM instead of GPU VRAM during '
                           'refinement. Recommended for --refine_tiltmovies or very large datasets '
                           'on 20–24 GB GPUs.')

        form.addParam('export_particles', params.BooleanParam, default=True,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Export refined particles to RELION?',
                      help='Run WarpTools ts_export_particles after MCore to create output '
                           'RelionParticles. Disable on intermediate M stages to save time and disk.')

        form.addHidden(GPU_LIST, params.StringParam, default='0',
                       label='Choose GPU IDs:', validators=[params.NonEmpty],
                       help='Space-separated list of GPU IDs to use for processing, e.g. "0 1".')

    # --------------------------- HELPER getters ------------------------------
    def getRootMProtocol(self):
        """Walk chained M protocols back to the root protocol that initialized the population."""
        prot = self
        visited = set()
        while prot is not None and prot.inputFromMProtocol.get():
            objId = prot.getObjId()
            if objId is not None and objId in visited:
                break
            visited.add(objId)
            prot = prot.inputToMProtocol.get()
        return prot if prot is not None else self

    def isSpecies2Enabled(self):
        rootProt = self.getRootMProtocol()
        return bool(hasattr(rootProt, 'enableSpecies2') and rootProt.enableSpecies2.get())

    def getInputSetTS(self):
        rootProt = self.getRootMProtocol()
        return rootProt.inputSet.get()

    def getInputSetOfCtfTomoSeries(self):
        if self.inputFromMProtocol.get():
            mPrevProt = self.inputToMProtocol.get()
            if mPrevProt is not None and hasattr(mPrevProt, OUTPUT_CTF_SERIE):
                return getattr(mPrevProt, OUTPUT_CTF_SERIE)
        return self.getRootMProtocol().inputSetOfCtfTomoSeries.get()

    def getInputSetOfReParticles(self, speciesIdx=1):
        if self.inputFromMProtocol.get():
            mPrevProt = self.inputToMProtocol.get()
            outAttr = OUTPUT_RELION_PARTICLES if speciesIdx == 1 else OUTPUT_RELION_PARTICLES_2
            if mPrevProt is not None and hasattr(mPrevProt, outAttr):
                val = getattr(mPrevProt, outAttr)
                if val is not None:
                    return val
        rootProt = self.getRootMProtocol()
        return rootProt.inReParticles.get() if speciesIdx == 1 else rootProt.inReParticles2.get()

    def getInputAverageSubtomogram(self, speciesIdx=1):
        if self.inputFromMProtocol.get():
            mPrevProt = self.inputToMProtocol.get()
            outAttr = OUPUT_AVERAGE_SUBTOMOGRAM if speciesIdx == 1 else OUTPUT_AVERAGE_SUBTOMOGRAM_2
            if mPrevProt is not None and hasattr(mPrevProt, outAttr):
                val = getattr(mPrevProt, outAttr)
                if val is not None:
                    return val
        rootProt = self.getRootMProtocol()
        return rootProt.averageSubtomogram.get() if speciesIdx == 1 else rootProt.averageSubtomogram2.get()

    def getRefMask(self, speciesIdx=1):
        if self.inputFromMProtocol.get():
            mPrevProt = self.inputToMProtocol.get()
            outAttr = OUTPUT_MASK_SUBTOMOGRAM if speciesIdx == 1 else OUTPUT_MASK_SUBTOMOGRAM_2
            if mPrevProt is not None and hasattr(mPrevProt, outAttr):
                val = getattr(mPrevProt, outAttr)
                if val is not None:
                    return val
        rootProt = self.getRootMProtocol()
        return rootProt.refMask.get() if speciesIdx == 1 else rootProt.refMask2.get()

    def getSpeciesDiameter(self, speciesIdx=1):
        rootProt = self.getRootMProtocol()
        return rootProt.diameter.get() if speciesIdx == 1 else rootProt.diameter2.get()

    def getSpeciesSamplingRate(self, speciesIdx=1):
        rootProt = self.getRootMProtocol()
        resample = rootProt.angpix_resample.get() if speciesIdx == 1 else rootProt.angpix_resample2.get()
        if resample is not None:
            return float(resample)
        avgVol = self.getInputAverageSubtomogram(speciesIdx)
        if avgVol is not None and avgVol.getSamplingRate() is not None:
            return float(avgVol.getSamplingRate())
        inputTs = self.getInputSetTS()
        return float(inputTs.getSamplingRate()) if inputTs is not None else 1.0

    @staticmethod
    def _getSamplingRateFloat(obj):
        val = obj.getSamplingRate() if hasattr(obj, 'getSamplingRate') else obj
        if hasattr(val, 'get'):
            val = val.get()
        return float(val)

    @staticmethod
    def _getCoordSetSafe(inReParticles):
        if hasattr(inReParticles, 'getCoordinates3D') and callable(getattr(inReParticles, 'getCoordinates3D')):
            coordSet = inReParticles.getCoordinates3D()
            if coordSet is not None:
                return coordSet
        return inReParticles

    # --------------------------- STEPS functions -----------------------------
    def _insertAllSteps(self):
        self.globalResolution = Float()
        self.globalResolution2 = Float()
        inReParticles = self.getInputSetOfReParticles(1)
        inputTs = self.getInputSetTS()

        tsSr = self._getSamplingRateFloat(inputTs)
        coordSet = self._getCoordSetSafe(inReParticles)
        coordSr = self._getSamplingRateFloat(coordSet)

        tomoDim = None
        if hasattr(coordSet, 'getPrecedents') and callable(getattr(coordSet, 'getPrecedents')):
            precedents = coordSet.getPrecedents()
            if precedents and hasattr(precedents, 'getDim'):
                tomoDim = precedents.getDim()
        if tomoDim is None and hasattr(inReParticles, 'getPrecedents') and callable(getattr(inReParticles, 'getPrecedents')):
            precedents = inReParticles.getPrecedents()
            if precedents and hasattr(precedents, 'getDim'):
                tomoDim = precedents.getDim()
        if tomoDim is None and hasattr(inReParticles, 'getDim'):
            tomoDim = inReParticles.getDim()
        if tomoDim is None:
            tsDim = inputTs.getDim() if hasattr(inputTs, 'getDim') else None
            tomoDim = (tsDim[0], tsDim[1], 1000) if tsDim else (4096, 4096, 1000)

        scaleFactor = coordSr / tsSr if tsSr > 0 else 1.0
        self.tomo_thickness = Integer(round(tomoDim[2] * scaleFactor))
        self.x_dimension = Integer(round(tomoDim[0] * scaleFactor))
        self.y_dimension = Integer(round(tomoDim[1] * scaleFactor))

        if not self.inputFromMProtocol.get():
            self._insertFunctionStep(self.prepareDataStep, needsGPU=True)
            self._insertFunctionStep(self.createPopulationStep, needsGPU=False)
            self._insertFunctionStep(self.createSourcesStep, needsGPU=False)
            self._insertFunctionStep(self.createSpeciesStep, needsGPU=True)
            self._insertFunctionStep(self.checkSetup, needsGPU=True)
        else:
            self._insertFunctionStep(self.prepareMDataStep, needsGPU=False)
        self._insertFunctionStep(self.refinementStep, needsGPU=True)
        self._insertFunctionStep(self.createOutputStep, needsGPU=False)
        self._insertFunctionStep(self.closeOutputStep, needsGPU=False)

    def prepareMDataStep(self):
        """
        Copy lightweight M population/species/XML metadata from the previous M protocol
        while symlinking heavy read-only image directories so the previous stage is
        never mutated in place.
        """
        mPrevProt = self.inputToMProtocol.get()
        prevExtra = os.path.abspath(mPrevProt._getExtraPath())
        currExtra = os.path.abspath(self._getExtraPath())
        pwutils.cleanPath(currExtra)
        pwutils.makePath(currExtra)

        # 1. Symlink heavy read-only directories
        for roDir in (TILTIMAGES_FOLDER, TOMOSTAR_FOLDER, FRAMESERIES_FOLDER):
            src = os.path.join(prevExtra, roDir)
            dst = os.path.join(currExtra, roDir)
            if os.path.exists(src):
                os.symlink(os.path.realpath(src), dst)

        # 2. Copy warp_tiltseries XML/source metadata and symlink read-only subdirs
        prevTsDir = os.path.join(prevExtra, TILTSERIES_FOLDER)
        currTsDir = os.path.join(currExtra, TILTSERIES_FOLDER)
        pwutils.makePath(currTsDir)
        if os.path.isdir(prevTsDir):
            for entry in os.listdir(prevTsDir):
                src = os.path.join(prevTsDir, entry)
                dst = os.path.join(currTsDir, entry)
                if os.path.isdir(src):
                    if entry in (POWERSPECTRUM_FOLDER, 'tiltstack', RECONSTRUCTION_FOLDER, 'subtomo'):
                        os.symlink(os.path.realpath(src), dst)
                elif entry.endswith('.xml') or entry.endswith('.source'):
                    shutil.copy2(src, dst)

        # 3. Copy warp_tiltseries.settings and point FolderProcessing to this run's warp_tiltseries
        prevSettings = os.path.join(prevExtra, TILTSERIE_SETTINGS)
        currSettings = os.path.join(currExtra, TILTSERIE_SETTINGS)
        if os.path.exists(prevSettings):
            shutil.copy2(prevSettings, currSettings)
            try:
                tree = eTree.parse(currSettings)
                root = tree.getroot()
                for param in root.iter('Param'):
                    if param.attrib.get('Name') in ('FolderProcessing', 'ProcessingFolder'):
                        param.set('Value', currTsDir)
                tree.write(currSettings, encoding='utf-8', xml_declaration=True)
            except Exception as ex:
                self.warning(f"Could not update FolderProcessing in {currSettings}: {ex}")

        # 4. Copy M population/species directory (excluding heavy scratch/version dirs)
        prevMDir = os.path.join(prevExtra, M_RESULT_FOLDER)
        currMDir = os.path.join(currExtra, M_RESULT_FOLDER)
        if os.path.isdir(prevMDir):
            shutil.copytree(
                prevMDir,
                currMDir,
                ignore=shutil.ignore_patterns('refinement_temp', 'versions')
            )

    @staticmethod
    def _relionEulerToMatrix(rot, tilt, psi):
        """RELION ZYZ Euler angles (degrees) -> 3x3 rotation matrix A."""
        a, b, g = np.radians([float(rot), float(tilt), float(psi)])
        ca, sa = np.cos(a), np.sin(a)
        cb, sb = np.cos(b), np.sin(b)
        cg, sg = np.cos(g), np.sin(g)
        return np.array([
            [ cg * cb * ca - sg * sa,  cg * cb * sa + sg * ca, -cg * sb],
            [-sg * cb * ca - cg * sa, -sg * cb * sa + cg * ca,  sg * sb],
            [ sb * ca,                 sb * sa,                 cb     ],
        ], dtype=np.float64)

    @staticmethod
    def _relionMatrixToEuler(A):
        """3x3 rotation matrix A -> RELION ZYZ Euler angles (rot, tilt, psi) in degrees."""
        cb = float(np.clip(A[2, 2], -1.0, 1.0))
        tilt = float(np.degrees(np.arccos(cb)))
        if abs(1.0 - abs(cb)) < 1e-10:
            psi = 0.0
            rot = float(np.degrees(np.arctan2(A[0, 1], A[0, 0])))
        else:
            rot = float(np.degrees(np.arctan2(A[2, 1], A[2, 0])))
            psi = float(np.degrees(np.arctan2(A[1, 2], -A[0, 2])))
        return rot, tilt, psi

    def _readTomoDimsFromStar(self, inReParticles):
        """Read per-tomogram unbinned (NX, NY, NZ) from RELION 5 tomograms.star if available."""
        tomoDims = {}
        tomoStar = inReParticles.getTomogramsStar() if hasattr(inReParticles, 'getTomogramsStar') else None
        if not tomoStar or not os.path.exists(tomoStar):
            return tomoDims
        try:
            tbl = emtools.metadata.StarFile(tomoStar).getTable('global')
            for row in tbl:
                name = getattr(row, 'rlnTomoName', None)
                sx = getattr(row, 'rlnTomoSizeX', None)
                sy = getattr(row, 'rlnTomoSizeY', None)
                sz = getattr(row, 'rlnTomoSizeZ', None)
                if name and sx is not None and sy is not None and sz is not None:
                    tomoDims[str(name)] = (float(sx), float(sy), float(sz))
        except Exception as ex:
            self.warning(f"Could not parse tomogram sizes from {tomoStar}: {ex}")
        return tomoDims

    def _exportRelionParticlesForM(self, inReParticles, outStarPath):
        """
        Export a RELION 5 RelionSetOfPseudoSubtomograms into a clean Warp/M STAR file:
          - Composes RELION 5 total orientation: A_tot = A(SubtomogramRot/Tilt/Psi) @ A(AngleRot/Tilt/Psi)
          - Absorbs RELION 5 OriginX/Y/ZAngst into tomogram coordinates via shift_tomo = A_sub @ origin
          - Converts centered coordinates (Angstrom) to unbinned Warp pixel coordinates (at tsSr)
            using per-tomogram (NX, NY, NZ) from tomograms.star (or self.x_dimension/y_dimension/tomo_thickness)
          - Writes _rlnMicrographName ({tsId}.tomostar), _rlnCoordinateX/Y/Z, _rlnAngleRot/Tilt/Psi,
            and _rlnRandomSubset so MTools create_species locks every particle to sub-pixel accuracy.
        Returns True if RELION 5 centered coordinates were exported (coords at tsSr), else False.
        """
        firstItem = inReParticles.getFirstItem()
        if firstItem is None or firstItem.getXInImg() is None:
            return False

        tsSr = self._getSamplingRateFloat(self.getInputSetTS())
        pSr = float(inReParticles.getSamplingRate())
        defaultDims = (
            float(self.x_dimension.get()),
            float(self.y_dimension.get()),
            float(self.tomo_thickness.get()),
        )
        tomoDims = self._readTomoDimsFromStar(inReParticles)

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
        nExported = 0
        for pSubtomo in inReParticles.iterSubtomos():
            tsId = pSubtomo.getTsId()
            if not tsId:
                continue
            nx, ny, nz = tomoDims.get(tsId, defaultDims)
            subAng, originAngst = convert50_tomo.getTransformInfoFromCoordOrSubtomo(pSubtomo, pSr)
            As = self._relionEulerToMatrix(subAng[0], subAng[1], subAng[2])
            Aa = self._relionEulerToMatrix(
                pSubtomo.getRot() or 0.0,
                pSubtomo.getTilt() or 0.0,
                pSubtomo.getPsi() or 0.0,
            )
            rot, tilt, psi = self._relionMatrixToEuler(As @ Aa)
            shiftTomo = As @ np.array(
                [originAngst[0] or 0.0, originAngst[1] or 0.0, originAngst[2] or 0.0],
                dtype=np.float64,
            )
            cx = float(pSubtomo.getXInImg() or 0.0)
            cy = float(pSubtomo.getYInImg() or 0.0)
            cz = float(pSubtomo.getZInImg() or 0.0)
            px = (cx - shiftTomo[0]) / tsSr + nx / 2.0
            py = (cy - shiftTomo[1]) / tsSr + ny / 2.0
            pz = (cz - shiftTomo[2]) / tsSr + nz / 2.0
            rsub = int(pSubtomo.getRdnSubset() or ((nExported % 2) + 1))
            lines.append(
                f"{tsId}.tomostar {px:10.3f} {py:10.3f} {pz:10.3f} "
                f"{rot:10.4f} {tilt:10.4f} {psi:10.4f} {rsub:2d}\n"
            )
            nExported += 1

        with open(outStarPath, 'w') as f:
            f.writelines(lines)
        self.info(
            f"Exported {nExported} RELION 5 particles -> {outStarPath} "
            f"(composed A_sub@A_ang, coords at {tsSr:.4f} A/px, dims={defaultDims})"
        )
        return nExported > 0

    def prepareDataStep(self):
        outPath = self._getExtraPath()
        writer = convert50_tomo.Writer()

        # Export Species 1 input particles (prefer exact RELION 5 pose/coord composition for M)
        inReParticles = self.getInputSetOfReParticles(1)
        sp1Star = os.path.join(outPath, IN_PARTICLES_STAR)
        if not self._exportRelionParticlesForM(inReParticles, sp1Star):
            writer.pseudoSubtomograms2Star(inReParticles, outPath, isWarp=True)

        # Export Species 2 input particles (if multi-species enabled)
        if self.isSpecies2Enabled():
            inReParticles2 = self.getInputSetOfReParticles(2)
            sp2Star = os.path.join(outPath, IN_PARTICLES_SPECIES2_STAR)
            if not self._exportRelionParticlesForM(inReParticles2, sp2Star):
                sp2TmpDir = self._getExtraPath('species2_tmp')
                pwutils.makePath(sp2TmpDir)
                writer.pseudoSubtomograms2Star(inReParticles2, sp2TmpDir, isWarp=True)
                shutil.move(os.path.join(sp2TmpDir, IN_PARTICLES_STAR), sp2Star)
                pwutils.cleanPath(sp2TmpDir)

        inputTs = self.getInputSetTS()
        tsSr = self._getSamplingRateFloat(inputTs)

        self.createTiltSeriesSetting(None)
        for ts in inputTs.iterItems(iterate=False):
            self.tsDataPrepare(ts)
            self.createImodFiles(ts)

        # IMPORTANT: Import alignments BEFORE ts_ctf so Warp knows tilt geometry & shifts!
        self.tsImportAligments()
        self.tsCtfEstimation(tsSr)

        if self.use_input_ctf.get() and self.inputSetOfCtfTomoSeries.get() is not None:
            self.updateCTFValues()

    def createPopulationStep(self):
        self.info(">>> Creating population...")
        tsResults = os.path.join(self._getExtraPath(), M_RESULT_FOLDER)
        argsDict = {
            "--directory": tsResults,
            "--name": 'processing'
        }
        self.runProgram(argsDict, MTOOLS, CREATE_POPULATION)

    def createSourcesStep(self):
        self.info(">>> Creating sources...")
        populationPath = os.path.join(self._getExtraPath(M_RESULT_FOLDER))
        settingFile = self._getExtraPath(TILTSERIE_SETTINGS)
        argsDict = {
            "--name": 'processing',
            "--population": os.path.join(populationPath, 'processing.population'),
            "--processing_settings": os.path.abspath(settingFile)
        }
        self.runProgram(argsDict, MTOOLS, CREATE_SOURCES)

    def _createSingleSpecies(self, name, avgVol, refMask, particlesStar, diameter,
                             symmetry, temporalSamples, angpixResample, lowpass):
        populationPath = os.path.join(self._getExtraPath(M_RESULT_FOLDER))
        halfMaps = avgVol.getHalfMaps(asList=True)
        voxelSize = avgVol.getSamplingRate()

        argsDict = {
            "--population": os.path.join(populationPath, 'processing.population'),
            "--name": name,
            "--diameter": diameter,
            "--sym": symmetry,
            "--temporal_samples": temporalSamples,
            "--half1": halfMaps[0],
            "--half2": halfMaps[1],
            "--mask": refMask.getFileName(),
            "--particles_relion": particlesStar,
            "--angpix": voxelSize,
        }
        if lowpass is not None:
            argsDict["--lowpass"] = lowpass
        if angpixResample is not None:
            argsDict["--angpix_resample"] = angpixResample
        if self.angpix_coords.get() is not None:
            argsDict["--angpix_coords"] = self.angpix_coords.get()
        else:
            # Our RELION 5 M exporter writes unbinned coordinates at tilt-series sampling rate
            tsSr = self._getSamplingRateFloat(self.getInputSetTS())
            if tsSr > 0 and abs(tsSr - float(voxelSize)) > 1e-4:
                argsDict["--angpix_coords"] = tsSr
        if self.angpix_shifts.get() is not None:
            argsDict["--angpix_shifts"] = self.angpix_shifts.get()
        else:
            argsDict["--angpix_shifts"] = 1.0

        othersCmds = '--ignore_unmatched' if self.ignore_unmatched.get() else None
        self.runProgram(argsDict, MTOOLS, CREATE_SPECIES, othersCmds=othersCmds)

        spDirPattern = os.path.join(populationPath, 'species', f'{name}_*', '*.species')
        if not glob.glob(spDirPattern):
            raise RuntimeError(
                f"MTools create_species did not produce any .species file matching {spDirPattern}. "
                f"Check run.stderr for MTools parsing errors."
            )

    def createSpeciesStep(self):
        extraPath = self._getExtraPath()
        self.info(">>> Creating Species 1...")
        self._createSingleSpecies(
            name=SPECIES1_NAME,
            avgVol=self.averageSubtomogram.get(),
            refMask=self.refMask.get(),
            particlesStar=os.path.join(extraPath, IN_PARTICLES_STAR),
            diameter=self.diameter.get(),
            symmetry=self.symmetry.get(),
            temporalSamples=self.temporal_samples.get(),
            angpixResample=self.angpix_resample.get(),
            lowpass=self.lowpass.get(),
        )
        if self.isSpecies2Enabled():
            self.info(">>> Creating Species 2 (Multi-Species)...")
            self._createSingleSpecies(
                name=SPECIES2_NAME,
                avgVol=self.averageSubtomogram2.get(),
                refMask=self.refMask2.get(),
                particlesStar=os.path.join(extraPath, IN_PARTICLES_SPECIES2_STAR),
                diameter=self.diameter2.get(),
                symmetry=self.symmetry2.get(),
                temporalSamples=self.temporal_samples2.get(),
                angpixResample=self.angpix_resample2.get(),
                lowpass=self.lowpass2.get(),
            )

    def checkSetup(self):
        populationPath = os.path.join(self._getExtraPath(M_RESULT_FOLDER))
        self.info(">>> Running MCore --iter 0 to verify population setup...")
        argsDict = {
            "--population": os.path.join(populationPath, 'processing.population'),
            "--iter": 0,
            "--port": -1,
        }
        if self.perdevice_refine.get():
            argsDict["--perdevice_refine"] = self.perdevice_refine.get()
        othersCmds = '--cpu_memory' if self.cpu_memory.get() else None
        self.runProgram(argsDict, MCORE, None, othersCmds=othersCmds)

    def refinementStep(self):
        populationPath = os.path.join(self._getExtraPath(M_RESULT_FOLDER))
        self.info(">>> Running MCore refinement...")
        self.refinement(populationPath)

    def buildRefinementCommand(self, populationPath):
        """Build MCore (argsDict, othersCmds, summaryMsg) cleanly for execution and testing."""
        msg = ">>> MCore Refinement Options:\n"
        argsDict = {
            "--population": os.path.join(populationPath, 'processing.population'),
            "--port": -1,
        }
        flags = []

        if self.iter.get() is not None:
            argsDict["--iter"] = self.iter.get()

        if self.perdevice_refine.get() is not None:
            argsDict["--perdevice_refine"] = self.perdevice_refine.get()

        if self.cpu_memory.get():
            msg += "* Use host CPU memory (--cpu_memory)\n"
            flags.append('--cpu_memory')

        imgWarp = (self.refine_imagewarp.get() or '').strip()
        if imgWarp:
            msg += f"* Refine 2D image warp ({imgWarp})\n"
            argsDict["--refine_imagewarp"] = imgWarp

        volWarp = (self.refine_volumewarp.get() or '').strip()
        if volWarp:
            msg += f"* Refine 3D+time volume warp ({volWarp})\n"
            argsDict["--refine_volumewarp"] = volWarp

        if self.refine_particles.get():
            msg += "* Refine particle poses\n"
            flags.append('--refine_particles')

        if self.refine_mag.get():
            msg += "* Refine anisotropic magnification\n"
            flags.append('--refine_mag')

        if self.refine_stageangles.get():
            msg += "* Refine stage angles\n"
            flags.append('--refine_stageangles')

        if self.refine_tiltmovies.get():
            msg += "* Refine tilt movie alignments\n"
            flags.append('--refine_tiltmovies')

        anyCtf = any([
            self.ctf_defocus.get(), self.ctf_phase.get(), self.ctf_cs.get(),
            self.ctf_zernike2.get(), self.ctf_zernike3.get(),
            self.ctf_zernike4.get(), self.ctf_zernike5.get()
        ])
        if anyCtf and self.ctf_minresolution.get() is not None:
            msg += f"* CTF minimum species resolution: {self.ctf_minresolution.get()} Å\n"
            argsDict["--ctf_minresolution"] = self.ctf_minresolution.get()

        if self.ctf_defocus.get():
            msg += "* Refine defocus (local search)\n"
            flags.append('--ctf_defocus')
            if self.ctf_defocusexhaustive.get():
                msg += "* Exhaustive defocus search (1st sub-iteration)\n"
                flags.append('--ctf_defocusexhaustive')

        if self.ctf_phase.get():
            msg += "* Refine phase shift\n"
            flags.append('--ctf_phase')

        if self.ctf_cs.get():
            msg += "* Refine spherical aberration (Cs)\n"
            flags.append('--ctf_cs')

        if self.ctf_zernike2.get():
            msg += "* Refine Zernike 2nd order\n"
            flags.append('--ctf_zernike2')

        if self.ctf_zernike3.get():
            msg += "* Refine Zernike 3rd order (beam tilt / trefoil)\n"
            flags.append('--ctf_zernike3')

        if self.ctf_zernike4.get():
            msg += "* Refine Zernike 4th order\n"
            flags.append('--ctf_zernike4')

        if self.ctf_zernike5.get():
            msg += "* Refine Zernike 5th order\n"
            flags.append('--ctf_zernike5')

        return argsDict, ' '.join(flags), msg

    def refinement(self, populationPath):
        argsDict, cmd, msg = self.buildRefinementCommand(populationPath)
        self.info(msg)
        self.runProgram(argsDict, MCORE, None, othersCmds=cmd)

    def tsCtfEstimation(self, tsSr):
        """2D per-tilt fs_ctf (2x2x1) followed by 3D WarpTools ts_ctf (with auto_hand)."""
        settingFile = self._getExtraPath(TILTSERIE_SETTINGS)
        inputTs = self.getInputSetTS()
        acq = inputTs.getAcquisition() if inputTs is not None else None

        rangeLow = self.ctf_range_low.get() if self.ctf_range_low.get() else 30.0
        nyquistSafe = round(tsSr * 2.15, 2)
        rangeHigh = max(self.ctf_range_high.get() or 5.0, nyquistSafe)
        if rangeLow <= rangeHigh:
            rangeLow = max(rangeHigh * 3.0, 30.0)
        defMin = self.ctf_defocus_min.get() or 1.5
        defMax = self.ctf_defocus_max.get() or 7.0

        # Warp 2.0 ts_ctf requires per-tilt 2D movie XMLs (fs_ctf --grid 2x2x1) in tiltimages/
        # both to seed accurate defocus and to enable --auto_hand defocus handedness checks.
        tiltImagesDir = os.path.abspath(self._getExtraPath(TILTIMAGES_FOLDER))
        fsSettings = os.path.abspath(self._getExtraPath(FRAMESERIES_SETTINGS))
        self.info(">>> Creating frame-series settings for per-tilt 2D fs_ctf...")
        self.runProgram({
            "--folder_data": tiltImagesDir,
            "--extension": "*.mrc",
            "--folder_processing": tiltImagesDir,
            "--angpix": tsSr,
            "--output": fsSettings,
        }, WARP_TOOLS, CREATE_SETTINGS)

        fsCtfArgs = {
            "--settings": fsSettings,
            "--grid": "2x2x1",
            "--range_min": rangeLow,
            "--range_max": rangeHigh,
            "--defocus_min": defMin,
            "--defocus_max": defMax,
        }
        if acq is not None:
            if acq.getVoltage():
                fsCtfArgs["--voltage"] = int(acq.getVoltage())
            if acq.getSphericalAberration() is not None:
                fsCtfArgs["--cs"] = acq.getSphericalAberration()
            if acq.getAmplitudeContrast() is not None:
                fsCtfArgs["--amplitude"] = acq.getAmplitudeContrast()
        self.info(">>> Running WarpTools fs_ctf (--grid 2x2x1) on extracted tilt images...")
        self.runProgram(fsCtfArgs, WARP_TOOLS, FS_CTF)

        self.info(">>> Running WarpTools ts_ctf...")
        argsDict = {
            "--settings": os.path.abspath(settingFile),
            "--range_low": rangeLow,
            "--range_high": rangeHigh,
            "--defocus_min": defMin,
            "--defocus_max": defMax,
        }
        if acq is not None:
            if acq.getVoltage():
                argsDict["--voltage"] = int(acq.getVoltage())
            if acq.getSphericalAberration() is not None:
                argsDict["--cs"] = acq.getSphericalAberration()
            if acq.getAmplitudeContrast() is not None:
                argsDict["--amplitude"] = acq.getAmplitudeContrast()

        autoHand = self.ctf_auto_hand.get()
        if autoHand and autoHand > 0:
            nTs = inputTs.getSize() if inputTs is not None else autoHand
            argsDict["--auto_hand"] = min(autoHand, max(1, nTs))

        self.runProgram(argsDict, WARP_TOOLS, TS_CTF)

    def updateCTFValues(self):
        inputTs = self.getInputSetTS()
        ctfSet = self.getInputSetOfCtfTomoSeries()
        if ctfSet is None:
            return
        for ts in inputTs.iterItems():
            ctfTomoSeries = ctfSet.getItem('_tsId', ts.getTsId())
            if ctfTomoSeries is None:
                self.warning(f"No input CTFTomoSeries found for {ts.getTsId()}; keeping Warp ts_ctf fit.")
                continue
            processingFolder = os.path.abspath(self._getExtraPath(TILTSERIES_FOLDER))
            defocusFilePath = os.path.join(processingFolder, ts.getTsId() + '.xml')
            updateCtFXMLFile(defocusFilePath, ctfTomoSeries)

    def tsImportAligments(self):
        self.info(">>> Importing tilt-series alignments...")
        processingFolder = os.path.abspath(self._getExtraPath(TILTSERIES_FOLDER))
        tiltstackFolder = os.path.join(processingFolder, 'tiltstack')
        angpix = self.getInputSetTS().getSamplingRate()
        settingFile = self._getExtraPath(TILTSERIE_SETTINGS)
        argsDict = {
            "--settings": os.path.abspath(settingFile),
            '--alignments': os.path.abspath(tiltstackFolder),
            "--alignment_angpix": angpix
        }
        cmd = ' '.join(['%s %s' % (k, v) for k, v in argsDict.items()])
        self.runJob(self.getPlugin().getProgram(WARP_TOOLS, TS_IMPORT_ALIGNMENTS), cmd, executable='/bin/bash')

    def createImodFiles(self, ts):
        """
        Write clean IMOD alignment files (.xf, .tlt, .xtilt) strictly for enabled tilt views,
        sorted in the exact same ascending raw tilt-angle order as tsDataPrepare()'s .tomostar.
        This guarantees 1-to-1 row correspondence with .tomostar even when excluded views exist
        or invert_tilt_angles is enabled.
        """
        processingFolder = os.path.abspath(self._getExtraPath(TILTSERIES_FOLDER))
        tsId = ts.getTsId()
        tiltstackFolder = os.path.join(processingFolder, 'tiltstack', tsId)
        pwutils.makePath(tiltstackFolder)

        invertSign = -1.0 if (hasattr(self, 'invert_tilt_angles') and self.invert_tilt_angles.get()) else 1.0
        enabledItems = [ti for ti in ts.iterItems(iterate=False) if ti.isEnabled()]
        if not enabledItems:
            ts.writeImodFiles(tiltstackFolder, delimiter=' ')
            return

        enabledItems.sort(key=lambda ti: (ti.getTiltAngle(), ti.getAcquisitionOrder(), ti.getIndex()))

        tltPath = os.path.join(tiltstackFolder, f"{tsId}.tlt")
        xfPath = os.path.join(tiltstackFolder, f"{tsId}.xf")
        xtiltPath = os.path.join(tiltstackFolder, f"{tsId}.xtilt")

        with open(tltPath, 'w') as ftlt, open(xfPath, 'w') as fxf, open(xtiltPath, 'w') as fxt:
            for ti in enabledItems:
                ftlt.write(f"{ti.getTiltAngle() * invertSign:.4f}\n")
                fxt.write("0.00\n")
                tr = ti.getTransform()
                if tr is not None:
                    m = tr.getMatrix().flatten()
                    fxf.write(
                        f"{m[0]:.7f} {m[1]:.7f} {m[3]:.7f} {m[4]:.7f} "
                        f"{float(m[2]):.3f} {float(m[5]):.3f}\n"
                    )
                else:
                    fxf.write("1.0000000 0.0000000 0.0000000 1.0000000 0.000 0.000\n")

    def createOutputStep(self):
        self.info(">>> Creating outputs...")
        inputTs = self.getInputSetTS()
        for ts in inputTs.iterItems(iterate=False):
            self.createOutputCTF(ts)

        # Species 1 outputs
        self.createOutputAverage(speciesIdx=1)
        self.createOutputMask(speciesIdx=1)
        self.createOutputFSC(speciesIdx=1)
        if self.export_particles.get():
            self.createOutputParticles(speciesIdx=1)

        # Species 2 outputs (multi-species)
        if self.isSpecies2Enabled():
            self.createOutputAverage(speciesIdx=2)
            self.createOutputMask(speciesIdx=2)
            self.createOutputFSC(speciesIdx=2)
            if self.export_particles.get():
                self.createOutputParticles(speciesIdx=2)

    def _speciesConfig(self, speciesIdx=1):
        if speciesIdx == 1:
            return {
                'pattern': MATCHING_PROCESSING_SPECIES_PATTERN,
                'avgFile': PROCESSING_SPECIES_AVERAGE,
                'half1File': PROCESSING_SPECIES_HALF1,
                'half2File': PROCESSING_SPECIES_HALF2,
                'maskFile': PROCESSING_SPECIES_MASK,
                'particlesFile': PROCESSING_SPECIES_PARTICLES,
                'speciesFile': PROCESSING_SPECIES_SPECIES,
                'fscFile': PROCESSING_SPECIES_FSC,
                'outAvg': OUPUT_AVERAGE_SUBTOMOGRAM,
                'outMask': OUTPUT_MASK_SUBTOMOGRAM,
                'outParticles': OUTPUT_RELION_PARTICLES,
                'outFsc': OUTPUT_FSC,
                'fscSqlite': 'fscs.sqlite',
                'matchingFolder': MATCHING_FOLDER,
                'relionFolder': RELION_FOLDER,
                'sqliteTemplate': 'pseudosubtomograms%s.sqlite',
            }
        return {
            'pattern': MATCHING_PROCESSING_SPECIES2_PATTERN,
            'avgFile': PROCESSING_SPECIES2_AVERAGE,
            'half1File': PROCESSING_SPECIES2_HALF1,
            'half2File': PROCESSING_SPECIES2_HALF2,
            'maskFile': PROCESSING_SPECIES2_MASK,
            'particlesFile': PROCESSING_SPECIES2_PARTICLES,
            'speciesFile': PROCESSING_SPECIES2_SPECIES,
            'fscFile': PROCESSING_SPECIES2_FSC,
            'outAvg': OUTPUT_AVERAGE_SUBTOMOGRAM_2,
            'outMask': OUTPUT_MASK_SUBTOMOGRAM_2,
            'outParticles': OUTPUT_RELION_PARTICLES_2,
            'outFsc': OUTPUT_FSC_2,
            'fscSqlite': 'fscs_species2.sqlite',
            'matchingFolder': MATCHING_FOLDER_2,
            'relionFolder': RELION_FOLDER_2,
            'sqliteTemplate': 'pseudosubtomograms_species2%s.sqlite',
        }

    def createOutputParticles(self, speciesIdx=1):
        cfg = self._speciesConfig(speciesIdx)
        processingFolder = self.getProcessingFolder(speciesIdx)
        if not processingFolder:
            raise FileNotFoundError(f"No folder found matching the pattern: {cfg['pattern']}")

        particlesPath = os.path.join(processingFolder, cfg['particlesFile'])
        sourceTable = emtools.metadata.StarFile(particlesPath).getTable('')
        outputFolder = self._getExtraPath(cfg['matchingFolder'])
        pwutils.cleanPath(outputFolder)
        pwutils.makePath(outputFolder)

        groupedRows = defaultdict(list)
        for row in sourceTable:
            groupedRows[row.wrpSourceName].append(row)

        tsSet = self.getInputSetTS()
        tsSr = self._getSamplingRateFloat(tsSet)
        angpix = self.getSpeciesSamplingRate(speciesIdx)
        physX = tsSr * self.x_dimension.get()
        physY = tsSr * self.y_dimension.get()
        physZ = tsSr * self.tomo_thickness.get()

        for micrographName, rows in groupedRows.items():
            cleanName = os.path.splitext(os.path.basename(micrographName))[0]
            outputFilePath = os.path.join(outputFolder, f"{cleanName}.star")

            columnNames = [
                RLN_COORDINATE_X,
                RLN_COORDINATE_Y,
                RLN_COORDINATE_Z,
                RLN_ANGLE_ROT,
                RLN_ANGLE_TILT,
                RLN_ANGLE_PSI,
                RLN_RANDOM_SUBSET,
                RLN_MICROGRAPH_NAME,
                RLN_SOURCE_HASH
            ]

            outputTable = emtools.metadata.Table(columns=columnNames)
            outputStar = emtools.metadata.StarFile(outputFilePath, 'w')
            outputStar.writeHeader('', outputTable)
            for row in rows:
                rowValues = [
                    float(row.wrpCoordinateX1) / physX,
                    float(row.wrpCoordinateY1) / physY,
                    float(row.wrpCoordinateZ1) / physZ,
                    float(row.wrpAngleRot1),
                    float(row.wrpAngleTilt1),
                    float(row.wrpAnglePsi1),
                    int(row.wrpRandomSubset),
                    row.wrpSourceName,
                    row.wrpSourceHash,
                ]
                outputStar._writeRowValues(rowValues)
            outputStar.close()

        self.exportParticles(speciesIdx=speciesIdx)

        # Output Relion particles
        inReParticles = self.getInputSetOfReParticles(speciesIdx)
        coordSet = self._getCoordSetSafe(inReParticles)
        avgVol = getattr(self, cfg['outAvg'])
        boxSize = avgVol.getDim()[0]
        acq = tsSet.getAcquisition()
        relionFolder = self._getExtraPath(cfg['relionFolder'])
        are2dStacks = True

        psubtomoSet = createSetOfRelionPSubtomograms(
            self._getPath(),
            os.path.join(relionFolder, OPTIMISATION_SET_STAR),
            coordSet,
            template=cfg['sqliteTemplate'],
            tsSamplingRate=tsSr,
            relionBinning=angpix / tsSr,
            boxSize=boxSize,
            are2dStacks=are2dStacks,
            acquisition=acq
        )

        modifyStarFileMultiTable(
            os.path.join(relionFolder, MATCHING_PARTICLES_STAR),
            '_rlnImageName',
            lambda v: self.normalizeParticlesPath(v)
        )
        modifyStarFileMultiTable(
            os.path.join(relionFolder, MATCHING_TOMOGRAMS_STAR),
            '_rlnTomoTiltSeriesName',
            lambda v: os.path.join(relionFolder, v) if not os.path.exists(v) else v
        )
        readSetOfPseudoSubtomograms(psubtomoSet)
        self._defineOutputs(**{cfg['outParticles']: psubtomoSet})

    def exportParticles(self, speciesIdx=1):
        cfg = self._speciesConfig(speciesIdx)
        self.info(f">>> Exporting Species {speciesIdx} particles...")
        settingFile = self._getExtraPath(TILTSERIE_SETTINGS)
        matchingFolder = self._getExtraPath(cfg['matchingFolder'])
        output = self._getExtraPath(cfg['relionFolder'])
        pwutils.makePath(output)
        avgVol = getattr(self, cfg['outAvg'])
        boxSize = avgVol.getDim()[0]
        argsDict = {
            "--settings": os.path.abspath(settingFile),
            "--input_directory": matchingFolder,
            "--input_pattern": "*.star",
            "--output_star": os.path.join(output, MATCHING_PARTICLES_STAR),
            "--output_angpix": self.getSpeciesSamplingRate(speciesIdx),
            "--box": boxSize,
            "--diameter": self.getSpeciesDiameter(speciesIdx),
        }
        cmd = '--relative_output_paths --normalized_coords --2d'
        self.runProgram(argsDict, WARP_TOOLS, TS_EXPORT_PARTICLES, othersCmds=cmd)

    def createOutputAverage(self, speciesIdx=1):
        cfg = self._speciesConfig(speciesIdx)
        processingFolder = self.getProcessingFolder(speciesIdx)
        if not processingFolder:
            raise FileNotFoundError(f"No folder found matching the pattern: {cfg['pattern']}")

        vol = AverageSubTomogram()
        sourceVolName = os.path.join(processingFolder, cfg['avgFile'])
        sourceHalf1 = os.path.join(processingFolder, cfg['half1File'])
        sourceHalf2 = os.path.join(processingFolder, cfg['half2File'])
        volName = self._getPath(cfg['avgFile'])
        half1 = self._getPath(cfg['half1File'])
        half2 = self._getPath(cfg['half2File'])

        pwutils.copyFile(sourceVolName, volName)
        pwutils.copyFile(sourceHalf1, half1)
        pwutils.copyFile(sourceHalf2, half2)

        fixVolume(volName)
        fixVolume(half1)
        fixVolume(half2)
        vol.setFileName(volName)
        sr = self.getSpeciesSamplingRate(speciesIdx)
        vol.setSamplingRate(sr)
        vol.setHalfMaps([half1, half2])
        self._defineOutputs(**{cfg['outAvg']: vol})

        speciesFile = os.path.join(processingFolder, cfg['speciesFile'])
        res = extractGlobalResolution(speciesFile)
        if res is not None:
            if speciesIdx == 1:
                self.globalResolution.set(res)
            else:
                self.globalResolution2.set(res)

    def createOutputMask(self, speciesIdx=1):
        cfg = self._speciesConfig(speciesIdx)
        processingFolder = self.getProcessingFolder(speciesIdx)
        if not processingFolder:
            raise FileNotFoundError(f"No folder found matching the pattern: {cfg['pattern']}")

        volMask = VolumeMask()
        sourceMaskFilePath = os.path.join(processingFolder, cfg['maskFile'])
        maskFilePath = self._getPath(cfg['maskFile'])
        pwutils.copyFile(sourceMaskFilePath, maskFilePath)
        fixVolume(maskFilePath)
        volMask.setFileName(maskFilePath)
        sr = self.getSpeciesSamplingRate(speciesIdx)
        volMask.setSamplingRate(sr)
        self._defineOutputs(**{cfg['outMask']: volMask})

    def createOutputFSC(self, speciesIdx=1):
        """Parse M's *_fsc.star into a native Scipion SetOfFSCs output for interactive plotting."""
        cfg = self._speciesConfig(speciesIdx)
        processingFolder = self.getProcessingFolder(speciesIdx)
        if not processingFolder:
            return
        fscStarPath = os.path.join(processingFolder, cfg['fscFile'])
        if not os.path.exists(fscStarPath):
            self.warning(f"M FSC STAR file not found: {fscStarPath}")
            return

        cols = {}
        freqs = []
        curves = {
            '_wrpFSCCorrected': [],
            '_wrpFSCMasked': [],
            '_wrpFSCUnmasked': [],
            '_wrpFSCRandomized': [],
        }
        with open(fscStarPath) as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith('data_') or s.startswith('loop_') or s.startswith('#'):
                    continue
                if s.startswith('_'):
                    p = s.split()
                    if len(p) >= 2:
                        cols[p[0]] = int(p[1].lstrip('#')) - 1
                    continue
                w = s.split()
                if '_wrpResolution' not in cols or len(w) <= cols['_wrpResolution']:
                    continue
                resTok = w[cols['_wrpResolution']]
                if resTok.lower() in ('infinity', 'inf', '+inf'):
                    freq = 0.0
                else:
                    try:
                        resVal = float(resTok)
                        freq = 1.0 / resVal if resVal > 0 else 0.0
                    except ValueError:
                        continue
                freqs.append(freq)
                for key in curves:
                    if key in cols and len(w) > cols[key]:
                        try:
                            curves[key].append(float(w[cols[key]]))
                        except ValueError:
                            curves[key].append(0.0)

        if not freqs:
            return

        fscSqlite = self._getPath(cfg['fscSqlite'])
        if os.path.exists(fscSqlite):
            os.remove(fscSqlite)
        fscSet = SetOfFSCs(filename=fscSqlite)

        resObj = self.globalResolution if speciesIdx == 1 else self.globalResolution2
        resVal = resObj.get() if resObj is not None else None
        resTag = f" ({resVal:.2f} Å)" if resVal else ""

        labelMap = [
            ('_wrpFSCCorrected', f"M FSC Corrected{resTag}"),
            ('_wrpFSCMasked', "M FSC Masked"),
            ('_wrpFSCUnmasked', "M FSC Unmasked"),
            ('_wrpFSCRandomized', "M FSC Phase-Randomized"),
        ]
        for key, lbl in labelMap:
            yVals = curves[key]
            if len(yVals) == len(freqs):
                fscObj = FSC(objLabel=lbl)
                fscObj.setData(freqs, yVals)
                fscSet.append(fscObj)

        fscSet.write()
        self._defineOutputs(**{cfg['outFsc']: fscSet})

    def getProcessingFolder(self, speciesIdx=1):
        cfg = self._speciesConfig(speciesIdx)
        mFolder = self._getExtraPath(M_RESULT_FOLDER)
        speciesFolder = os.path.join(mFolder, SPECIES_FOLDER)
        if os.path.exists(speciesFolder):
            folderPattern = os.path.join(speciesFolder, cfg['pattern'])
            matches = sorted(glob.glob(folderPattern))
            if matches:
                return matches[0]
        return ''

    def createOutputCTF(self, ts):
        tsId = ts.getTsId()
        processingFolder = os.path.abspath(self._getExtraPath(TILTSERIES_FOLDER))
        psdStack = os.path.join(processingFolder, POWERSPECTRUM_FOLDER, tsId + '.mrc')
        if ts.isEnabled():
            defocusFilePath = os.path.join(processingFolder, ts.getTsId() + '.xml')
            if not os.path.exists(defocusFilePath):
                self.warning(f"Missing XML file for {tsId}: {defocusFilePath}")
                return
            outputSetOfCTFTomoSeries = self.getOutputSetOfCTFTomoSeries(OUTPUT_CTF_SERIE)
            newCTFTomoSeries = CTFTomoSeries(tsId=tsId)
            newCTFTomoSeries.copyInfo(ts)
            newCTFTomoSeries.setTiltSeries(ts)
            outputSetOfCTFTomoSeries.append(newCTFTomoSeries)

            ctfData, gridCtfData = parseCtfXMLFile(defocusFilePath)
            defocusDelta = float(ctfData.get('DefocusDelta', 0.0)) * 1e4
            defocusAngle = float(ctfData.get('DefocusAngle', 0.0))

            index = 0
            for ti in ts.iterItems():
                if ti.isEnabled():
                    newCTFTomo = CTFTomo()
                    newCTFTomo.setAcquisitionOrder(ti.getAcquisitionOrder())
                    newCTFTomo.setIndex(index)
                    newCTFTomo.setObjId(index)
                    defocusU = 0.0
                    defocusV = 0.0
                    if index in gridCtfData["Nodes"]:
                        meanDef = gridCtfData["Nodes"][index]
                        defocusU = meanDef + defocusDelta
                        defocusV = meanDef - defocusDelta
                    newCTFTomo.setDefocusU(defocusU)
                    newCTFTomo.setDefocusV(defocusV)
                    newCTFTomo.setDefocusAngle(defocusAngle)
                    newCTFTomo.setResolution(0)
                    newCTFTomo.setFitQuality(0)
                    newCTFTomo.standardize()
                    newCTFTomo.setPsdFile(f"{index}@" + psdStack)
                    newCTFTomoSeries.append(newCTFTomo)
                    index += 1

            outputSetOfCTFTomoSeries.update(newCTFTomoSeries)
            outputSetOfCTFTomoSeries.write()
            self._store(outputSetOfCTFTomoSeries)

    def getOutputSetOfCTFTomoSeries(self, outputSetName):
        outputSetOfCTFTomoSeries = getattr(self, outputSetName, None)

        if outputSetOfCTFTomoSeries:
            outputSetOfCTFTomoSeries.enableAppend()
        else:
            outputSetOfCTFTomoSeries = SetOfCTFTomoSeries.create(self._getPath(),
                                                                 template='CTFmodels%s.sqlite')
            tsSetPtr = self.getRootMProtocol().inputSet
            outputSetOfCTFTomoSeries.setSetOfTiltSeries(tsSetPtr)
            outputSetOfCTFTomoSeries.setStreamState(Set.STREAM_OPEN)
            self._defineOutputs(**{outputSetName: outputSetOfCTFTomoSeries})
            self._defineCtfRelation(outputSetOfCTFTomoSeries, tsSetPtr)

        return outputSetOfCTFTomoSeries

    def closeOutputStep(self):
        """Finalizes and closes the output sets. """
        self._closeOutputSet()

    def allowsDelete(self, obj):
        return True

    def _validate(self):
        errors = []
        if self.inputFromMProtocol.get():
            if self.inputToMProtocol.get() is None:
                errors.append("Please select a previous M protocol to continue from.")
        else:
            if self.inputSet.get() is None:
                errors.append("Please provide an input SetOfTiltSeries.")
            if self.inReParticles.get() is None:
                errors.append("Please provide Relion pseudosubtomograms for Species 1.")
            if self.averageSubtomogram.get() is None:
                errors.append("Please provide a reference volume with half-maps for Species 1.")
            elif not self.averageSubtomogram.get().hasHalfMaps():
                errors.append("Species 1 reference volume must contain half-maps.")
            if self.refMask.get() is None:
                errors.append("Please provide a tight binary mask for Species 1.")
            if self.diameter.get() is None or self.diameter.get() <= 0:
                errors.append("Please provide a positive molecule diameter (Å) for Species 1.")

            if self.enableSpecies2.get():
                if self.inReParticles2.get() is None:
                    errors.append("Species 2 enabled: please provide Relion pseudosubtomograms (Species 2).")
                if self.averageSubtomogram2.get() is None:
                    errors.append("Species 2 enabled: please provide a reference volume (Species 2).")
                elif not self.averageSubtomogram2.get().hasHalfMaps():
                    errors.append("Species 2 reference volume must contain half-maps.")
                if self.refMask2.get() is None:
                    errors.append("Species 2 enabled: please provide a tight binary mask (Species 2).")
                if self.diameter2.get() is None or self.diameter2.get() <= 0:
                    errors.append("Species 2 enabled: please provide a positive molecule diameter (Å).")

        imgWarp = (self.refine_imagewarp.get() or '').strip()
        if imgWarp:
            parts = imgWarp.lower().split('x')
            if len(parts) != 2 or not all(p.isdigit() and int(p) > 0 for p in parts):
                errors.append(f"Invalid Image warp grid '{imgWarp}'. Expected format 'XxY', e.g. '2x2'.")

        volWarp = (self.refine_volumewarp.get() or '').strip()
        if volWarp:
            parts = volWarp.lower().split('x')
            if len(parts) != 4 or not all(p.isdigit() and int(p) > 0 for p in parts):
                errors.append(f"Invalid Volume warp grid '{volWarp}'. Expected format 'XxYxZxT', e.g. '2x2x1x20'.")

        return errors

    def _summary(self):
        summary = []
        if hasattr(self, 'globalResolution') and self.globalResolution.get() is not None:
            summary.append(f"* Species 1 Global Resolution: {self.globalResolution.get():.2f} Å")
        if hasattr(self, 'globalResolution2') and self.globalResolution2.get() is not None:
            summary.append(f"* Species 2 Global Resolution: {self.globalResolution2.get():.2f} Å")
        return summary

    def _cleanExtraFiles(self):
        for idx in (1, 2):
            folder = self.getProcessingFolder(idx)
            if folder:
                versionsFolder = os.path.join(folder, 'versions')
                pwutils.cleanPath(versionsFolder)
