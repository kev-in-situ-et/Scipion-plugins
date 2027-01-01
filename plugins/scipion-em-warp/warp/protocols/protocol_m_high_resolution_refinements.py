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
import json
import os
import re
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
from pyworkflow.object import Integer, Set, Float, String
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

        form.addSection("Multi-Species (2–8)")
        form.addParam('enableSpecies2', params.BooleanParam, default=False,
                      condition='not inputFromMProtocol',
                      label='Add second species (multi-species M)?',
                      help='Jointly refine a second macromolecular species (e.g. S-layer alongside '
                           'ribosomes) in the same M population to constrain tilt geometry and CTF.')
        form.addParam('extraSpeciesCount', params.IntParam, default=0,
                      condition='not inputFromMProtocol',
                      label='Additional species count (0–7, for up to 8 total species)',
                      help='Set > 1 to reveal Species 3 through Species 8 slots for co-refining '
                           'more than 2 distinct macromolecular species or states simultaneously in M.')

        sp2Cond = 'not inputFromMProtocol and (enableSpecies2 or extraSpeciesCount >= 1)'
        sp2Grp = form.addGroup('Species 2', condition=sp2Cond)
        sp2Grp.addParam('inReParticles2', params.PointerParam,
                        allowsNull=True,
                        pointerClass='RelionSetOfPseudoSubtomograms',
                        label='Relion pseudosubtomograms (Species 2)',
                        help='Relion set of pseudo-subtomograms for Species 2.')
        sp2Grp.addParam('averageSubtomogram2', params.PointerParam, pointerClass='Volume',
                        pointerCondition='hasHalfMaps',
                        allowsNull=True,
                        default=None,
                        label='Reference volume (Species 2)',
                        help='Average subtomogram with gold-standard half-maps for Species 2.')
        sp2Grp.addParam('refMask2', params.PointerParam, pointerClass='VolumeMask, Volume',
                        allowsNull=True,
                        default=None,
                        label='Mask (Species 2)',
                        help='Tight binary mask file for Species 2.')
        sp2Grp.addParam('diameter2', params.IntParam, default=None,
                        allowsNull=True,
                        label='Molecule diameter (Å) (Species 2)',
                        help='Molecule diameter in Angstrom for Species 2.')
        sp2Grp.addParam('symmetry2', params.StringParam, default='C1',
                        label='Symmetry (Species 2)',
                        help='Point symmetry of Species 2, e.g. C1, C4, C6, D7.')
        sp2Grp.addParam('temporal_samples2', params.IntParam, default=1,
                        label='Temporal samples (Species 2)',
                        help="Number of temporal samples in each Species 2 particle pose's trajectory.")
        sp2Grp.addParam('angpix_resample2', params.FloatParam, default=None,
                        allowsNull=True,
                        label='Angpix resample (Å/px) (Species 2)',
                        help="Optional pixel size to resample Species 2 half-maps and mask to. "
                             "Leave blank to keep Species 2 reference volume's native sampling rate.")
        sp2Grp.addParam('lowpass2', params.FloatParam, default=None,
                        allowsNull=True,
                        label='Gaussian low-pass filter (Å) (Species 2)',
                        help='Optional initial low-pass filter (in Å) for Species 2 half-maps.')

        for spIdx in range(3, 9):
            spCond = f'not inputFromMProtocol and extraSpeciesCount >= {spIdx - 1}'
            spGrp = form.addGroup(f'Species {spIdx}', condition=spCond)
            spGrp.addParam(f'inReParticles{spIdx}', params.PointerParam,
                           allowsNull=True,
                           pointerClass='RelionSetOfPseudoSubtomograms',
                           label=f'Relion pseudosubtomograms (Species {spIdx})',
                           help=f'Relion set of pseudo-subtomograms for Species {spIdx}.')
            spGrp.addParam(f'averageSubtomogram{spIdx}', params.PointerParam, pointerClass='Volume',
                           pointerCondition='hasHalfMaps',
                           allowsNull=True,
                           default=None,
                           label=f'Reference volume (Species {spIdx})',
                           help=f'Average subtomogram with gold-standard half-maps for Species {spIdx}.')
            spGrp.addParam(f'refMask{spIdx}', params.PointerParam, pointerClass='VolumeMask, Volume',
                           allowsNull=True,
                           default=None,
                           label=f'Mask (Species {spIdx})',
                           help=f'Tight binary mask file for Species {spIdx}.')
            spGrp.addParam(f'diameter{spIdx}', params.IntParam, default=None,
                           allowsNull=True,
                           label=f'Molecule diameter (Å) (Species {spIdx})',
                           help=f'Molecule diameter in Angstrom for Species {spIdx}.')
            spGrp.addParam(f'symmetry{spIdx}', params.StringParam, default='C1',
                           label=f'Symmetry (Species {spIdx})',
                           help=f'Point symmetry of Species {spIdx}, e.g. C1, C4, C6, D7.')
            spGrp.addParam(f'temporal_samples{spIdx}', params.IntParam, default=1,
                           label=f'Temporal samples (Species {spIdx})',
                           help=f"Number of temporal samples in each Species {spIdx} particle pose's trajectory.")
            spGrp.addParam(f'angpix_resample{spIdx}', params.FloatParam, default=None,
                           allowsNull=True,
                           label=f'Angpix resample (Å/px) (Species {spIdx})',
                           help=f"Optional pixel size to resample Species {spIdx} half-maps and mask to.")
            spGrp.addParam(f'lowpass{spIdx}', params.FloatParam, default=None,
                           allowsNull=True,
                           label=f'Gaussian low-pass filter (Å) (Species {spIdx})',
                           help=f'Optional initial low-pass filter (in Å) for Species {spIdx} half-maps.')

        msGrp = form.addGroup('Multi-State Refinement from 3D Classification',
                              condition='inputFromMProtocol')
        msGrp.addParam('multiStateFromClass3D', params.BooleanParam, default=False,
                       label='Auto-split into multi-species from 3D Classification?',
                       help='Automatically split a RELION 5 3D classification run into one M species per '
                            'populated class (>= Min particles) and jointly co-refine all states together '
                            'using the tilt-series metadata from the previous M protocol.')
        msGrp.addParam('class3DProtocol', params.PointerParam,
                       pointerClass='ProtRelion3DClassifySubtomograms',
                       allowsNull=True,
                       condition='inputFromMProtocol and multiStateFromClass3D',
                       label='RELION 5 3D Classification protocol',
                       help='Finished ProtRelion3DClassifySubtomograms protocol whose final _it*_data.star '
                            'assigns each particle to a conformational/translational state.')
        msGrp.addParam('minParticlesPerState', params.IntParam, default=500,
                       condition='inputFromMProtocol and multiStateFromClass3D',
                       label='Minimum particles per state',
                       help='Only classes with at least this many particles become M species.')
        msGrp.addParam('stateMask', params.PointerParam, pointerClass='VolumeMask, Volume',
                       allowsNull=True,
                       default=None,
                       condition='inputFromMProtocol and multiStateFromClass3D',
                       label='Shared binary mask override (optional)',
                       help='Optional binary mask for all state species (e.g. tight ribosome mask unioned '
                            'with focused ligand/factor mask so bound ligands are never clipped). '
                            'Leave blank to reuse the parent M species mask.')
        msGrp.addParam('stateLowpass', params.FloatParam, default=18.0,
                       allowsNull=True,
                       condition='inputFromMProtocol and multiStateFromClass3D',
                       label='Initial state low-pass filter (Å)',
                       help='Low-pass filter applied to parent half-maps when seeding each state species.')
        msGrp.addParam('adoptPrecomputedMDir', params.PathParam,
                       allowsNull=True,
                       default='',
                       expertLevel=params.LEVEL_ADVANCED,
                       condition='inputFromMProtocol and multiStateFromClass3D',
                       label='Adopt pre-computed M directory (optional)',
                       help='Advanced: path to an already-finished multi-species M directory containing '
                            'species/*/*.species (skips re-running MTools/MCore and registers all refined '
                            'state volumes, half-maps, masks, and FSCs directly in this Scipion protocol).')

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

    def isMultiStateFromClass3D(self):
        return bool(
            self.inputFromMProtocol.get()
            and hasattr(self, 'multiStateFromClass3D')
            and self.multiStateFromClass3D.get()
        )

    def _getAdoptMDir(self):
        if not self.isMultiStateFromClass3D():
            return ''
        val = getattr(self, 'adoptPrecomputedMDir', None)
        return (val.get() or '').strip() if val is not None else ''

    def getNumSpecies(self):
        rootProt = self.getRootMProtocol()
        extra = 0
        if hasattr(rootProt, 'extraSpeciesCount') and rootProt.extraSpeciesCount.get() is not None:
            extra = max(0, min(7, int(rootProt.extraSpeciesCount.get())))
        n = 1 + extra
        if hasattr(rootProt, 'enableSpecies2') and rootProt.enableSpecies2.get():
            n = max(n, 2)
        return n

    def isSpecies2Enabled(self):
        return self.getNumSpecies() >= 2

    def _getSpeciesAttr(self, rootProt, baseName, speciesIdx):
        attr = baseName if speciesIdx == 1 else f"{baseName}{speciesIdx}"
        param = getattr(rootProt, attr, None)
        return param.get() if param is not None else None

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
            outAttr = OUTPUT_RELION_PARTICLES if speciesIdx == 1 else f"{OUTPUT_RELION_PARTICLES}{speciesIdx}"
            if mPrevProt is not None and hasattr(mPrevProt, outAttr):
                val = getattr(mPrevProt, outAttr)
                if val is not None:
                    return val
        rootProt = self.getRootMProtocol()
        return self._getSpeciesAttr(rootProt, 'inReParticles', speciesIdx)

    def getInputAverageSubtomogram(self, speciesIdx=1):
        if self.inputFromMProtocol.get():
            mPrevProt = self.inputToMProtocol.get()
            outAttr = OUPUT_AVERAGE_SUBTOMOGRAM if speciesIdx == 1 else f"{OUPUT_AVERAGE_SUBTOMOGRAM}{speciesIdx}"
            if mPrevProt is not None and hasattr(mPrevProt, outAttr):
                val = getattr(mPrevProt, outAttr)
                if val is not None:
                    return val
        rootProt = self.getRootMProtocol()
        return self._getSpeciesAttr(rootProt, 'averageSubtomogram', speciesIdx)

    def getRefMask(self, speciesIdx=1):
        if self.inputFromMProtocol.get():
            mPrevProt = self.inputToMProtocol.get()
            outAttr = OUTPUT_MASK_SUBTOMOGRAM if speciesIdx == 1 else f"{OUTPUT_MASK_SUBTOMOGRAM}{speciesIdx}"
            if mPrevProt is not None and hasattr(mPrevProt, outAttr):
                val = getattr(mPrevProt, outAttr)
                if val is not None:
                    return val
        rootProt = self.getRootMProtocol()
        return self._getSpeciesAttr(rootProt, 'refMask', speciesIdx)

    def getSpeciesDiameter(self, speciesIdx=1):
        rootProt = self.getRootMProtocol()
        return self._getSpeciesAttr(rootProt, 'diameter', speciesIdx)

    def getSpeciesSamplingRate(self, speciesIdx=1):
        rootProt = self.getRootMProtocol()
        resample = self._getSpeciesAttr(rootProt, 'angpix_resample', speciesIdx)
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
        self.multiSpeciesSummary = String("")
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
            self._insertFunctionStep(self.refinementStep, needsGPU=True)
        elif self.isMultiStateFromClass3D():
            self._insertFunctionStep(self.prepareMDataStep, needsGPU=False)
            if not self._getAdoptMDir():
                self._insertFunctionStep(self.createMultiStateSpeciesStep, needsGPU=True)
                self._insertFunctionStep(self.checkSetup, needsGPU=True)
                self._insertFunctionStep(self.refinementStep, needsGPU=True)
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
        adoptMDir = self._getAdoptMDir()
        currMDir = os.path.join(currExtra, M_RESULT_FOLDER)
        if adoptMDir and os.path.isdir(adoptMDir):
            self.info(f">>> Adopting pre-computed Multi-Species M directory: {adoptMDir}")
            shutil.copytree(
                adoptMDir,
                currMDir,
                ignore=shutil.ignore_patterns('refinement_temp', 'versions')
            )
            # Also refresh tilt-series XMLs if sibling warp_tiltseries exists alongside adopted m/
            adoptTsDir = os.path.join(os.path.dirname(os.path.abspath(adoptMDir)), TILTSERIES_FOLDER)
            if os.path.isdir(adoptTsDir):
                for entry in os.listdir(adoptTsDir):
                    if entry.endswith('.xml') or entry.endswith('.source'):
                        shutil.copy2(os.path.join(adoptTsDir, entry), os.path.join(currTsDir, entry))
        elif self.isMultiStateFromClass3D():
            # Fresh population will be created by createMultiStateSpeciesStep from Class3D
            for fn in os.listdir(currTsDir):
                if fn.endswith('.source'):
                    os.remove(os.path.join(currTsDir, fn))
            pwutils.makePath(currMDir)
        else:
            prevMDir = os.path.join(prevExtra, M_RESULT_FOLDER)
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

        # Export input particles for Species 1..N (prefer exact RELION 5 pose/coord composition for M)
        nSpecies = self.getNumSpecies()
        for spIdx in range(1, nSpecies + 1):
            inRe = self.getInputSetOfReParticles(spIdx)
            starName = IN_PARTICLES_STAR if spIdx == 1 else f"inParticles_species{spIdx}.star"
            spStar = os.path.join(outPath, starName)
            if not self._exportRelionParticlesForM(inRe, spStar):
                if spIdx == 1:
                    writer.pseudoSubtomograms2Star(inRe, outPath, isWarp=True)
                else:
                    tmpDir = self._getExtraPath(f'species{spIdx}_tmp')
                    pwutils.makePath(tmpDir)
                    writer.pseudoSubtomograms2Star(inRe, tmpDir, isWarp=True)
                    shutil.move(os.path.join(tmpDir, IN_PARTICLES_STAR), spStar)
                    pwutils.cleanPath(tmpDir)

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
        nSpecies = self.getNumSpecies()
        for spIdx in range(1, nSpecies + 1):
            spName = SPECIES1_NAME if spIdx == 1 else f"processing_species{spIdx}"
            starName = IN_PARTICLES_STAR if spIdx == 1 else f"inParticles_species{spIdx}.star"
            self.info(f">>> Creating Species {spIdx}/{nSpecies} ({spName})...")
            self._createSingleSpecies(
                name=spName,
                avgVol=self._getSpeciesAttr(self, 'averageSubtomogram', spIdx),
                refMask=self._getSpeciesAttr(self, 'refMask', spIdx),
                particlesStar=os.path.join(extraPath, starName),
                diameter=self._getSpeciesAttr(self, 'diameter', spIdx),
                symmetry=self._getSpeciesAttr(self, 'symmetry', spIdx) or 'C1',
                temporalSamples=self._getSpeciesAttr(self, 'temporal_samples', spIdx) or 1,
                angpixResample=self._getSpeciesAttr(self, 'angpix_resample', spIdx),
                lowpass=self._getSpeciesAttr(self, 'lowpass', spIdx),
            )

    def createMultiStateSpeciesStep(self):
        """
        Split particles from class3DProtocol (_it*_data.star) into N populated classes
        (>= minParticlesPerState), match each class to exact parent M particles via 3D
        coordinate KD-tree, and create one M species per state in a shared population.
        """
        import starfile
        import pandas as pd
        from scipy.spatial import cKDTree

        currExtra = os.path.abspath(self._getExtraPath())
        mDir = os.path.join(currExtra, M_RESULT_FOLDER)
        popPath = os.path.join(mDir, 'processing.population')
        settingFile = os.path.join(currExtra, TILTSERIE_SETTINGS)

        # Create clean population + source pointing to this run's cloned warp_tiltseries
        self.runProgram({"--directory": mDir, "--name": "processing"}, MTOOLS, CREATE_POPULATION)
        self.runProgram({
            "--name": "processing",
            "--population": popPath,
            "--processing_settings": settingFile,
        }, MTOOLS, CREATE_SOURCES)

        # Locate parent M species files (half1, half2, mask, particles.star)
        mPrevProt = self.inputToMProtocol.get()
        prevSpFolder = mPrevProt.getProcessingFolder(1)
        parentH1 = sorted(glob.glob(os.path.join(prevSpFolder, '*_half1.mrc')))[0]
        parentH2 = sorted(glob.glob(os.path.join(prevSpFolder, '*_half2.mrc')))[0]
        parentMask = sorted(glob.glob(os.path.join(prevSpFolder, '*_mask.mrc')))[0]
        parentPStar = sorted(glob.glob(os.path.join(prevSpFolder, '*_particles.star')))[0]
        if self.stateMask.get() is not None:
            parentMask = self.stateMask.get().getFileName()

        # Locate final _it*_data.star in class3DProtocol
        clsProt = self.class3DProtocol.get()
        clsExtra = os.path.abspath(clsProt._getExtraPath())
        dataStars = sorted(glob.glob(os.path.join(clsExtra, '_it*_data.star')))
        if not dataStars:
            raise FileNotFoundError(f"No _it*_data.star found in {clsExtra}")
        dataStar = dataStars[-1]
        self.info(f">>> Splitting multi-state classes from: {dataStar}")

        dRel = starfile.read(dataStar)
        pRel = dRel['particles'] if isinstance(dRel, dict) else dRel
        dM = starfile.read(parentPStar)
        pM = list(dM.values())[0] if isinstance(dM, dict) else dM
        pM = pM.copy()

        colSrc = 'wrpSourceName' if 'wrpSourceName' in pM.columns else '_wrpSourceName'
        colX = 'wrpCoordinateX1' if 'wrpCoordinateX1' in pM.columns else '_wrpCoordinateX1'
        colY = 'wrpCoordinateY1' if 'wrpCoordinateY1' in pM.columns else '_wrpCoordinateY1'
        colZ = 'wrpCoordinateZ1' if 'wrpCoordinateZ1' in pM.columns else '_wrpCoordinateZ1'
        colRot = 'wrpAngleRot1' if 'wrpAngleRot1' in pM.columns else '_wrpAngleRot1'
        colTilt = 'wrpAngleTilt1' if 'wrpAngleTilt1' in pM.columns else '_wrpAngleTilt1'
        colPsi = 'wrpAnglePsi1' if 'wrpAnglePsi1' in pM.columns else '_wrpAnglePsi1'
        colSub = 'wrpRandomSubset' if 'wrpRandomSubset' in pM.columns else '_wrpRandomSubset'
        pM['_tomo_base'] = pM[colSrc].astype(str).str.replace('.tomostar', '', regex=False)

        tsSr = self._getSamplingRateFloat(self.getInputSetTS())
        spSr = self.getSpeciesSamplingRate(1)
        nx, ny, nz = float(self.x_dimension.get()), float(self.y_dimension.get()), float(self.tomo_thickness.get())
        minN = int(self.minParticlesPerState.get() or 500)
        rootProt = self.getRootMProtocol()
        diam = rootProt.diameter.get() or 320
        sym = rootProt.symmetry.get() or 'C1'
        lp = self.stateLowpass.get() if self.stateLowpass.get() is not None else 18.0

        counts = pRel['rlnClassNumber'].astype(int).value_counts().sort_index()
        created = 0
        for clsId, nPart in counts.items():
            if int(nPart) < minN:
                self.info(f"  Skipping Class {clsId}: N={int(nPart)} < {minN}")
                continue
            pSel = pRel[pRel['rlnClassNumber'].astype(int) == int(clsId)]
            matched = []
            for tName, grp in pSel.groupby('rlnTomoName'):
                tBase = str(tName).replace('.tomostar', '')
                mSub = pM[pM['_tomo_base'] == tBase]
                if len(mSub) == 0:
                    continue
                tree = cKDTree(mSub[[colX, colY, colZ]].to_numpy(dtype=np.float64))
                rx = grp['rlnCenteredCoordinateXAngst'].to_numpy(dtype=np.float64) + (nx * tsSr) / 2.0
                ry = grp['rlnCenteredCoordinateYAngst'].to_numpy(dtype=np.float64) + (ny * tsSr) / 2.0
                rz = grp['rlnCenteredCoordinateZAngst'].to_numpy(dtype=np.float64) + (nz * tsSr) / 2.0
                _, idxs = tree.query(np.column_stack([rx, ry, rz]), k=1)
                matched.append(mSub.iloc[idxs])
            if not matched:
                continue
            mKeep = pd.concat(matched, ignore_index=True)
            spName = f"state_class{int(clsId):02d}"
            outStar = os.path.join(currExtra, f"{spName}_for_m.star")
            starfile.write(pd.DataFrame({
                'rlnMicrographName': mKeep[colSrc].astype(str),
                'rlnCoordinateX': mKeep[colX].astype(float) / tsSr,
                'rlnCoordinateY': mKeep[colY].astype(float) / tsSr,
                'rlnCoordinateZ': mKeep[colZ].astype(float) / tsSr,
                'rlnAngleRot': mKeep[colRot].astype(float),
                'rlnAngleTilt': mKeep[colTilt].astype(float),
                'rlnAnglePsi': mKeep[colPsi].astype(float),
                'rlnRandomSubset': mKeep[colSub].astype(int),
            }), outStar, overwrite=True)

            self.info(f">>> Creating Multi-State Species {spName} (Class {clsId}, N={len(mKeep)})...")
            argsDict = {
                "--population": popPath,
                "--name": spName,
                "--diameter": diam,
                "--sym": sym,
                "--temporal_samples": 1,
                "--half1": parentH1,
                "--half2": parentH2,
                "--mask": parentMask,
                "--angpix_resample": spSr,
                "--lowpass": lp,
                "--particles_relion": outStar,
                "--angpix_coords": tsSr,
                "--angpix_shifts": tsSr,
            }
            self.runProgram(argsDict, MTOOLS, CREATE_SPECIES, othersCmds='--ignore_unmatched')
            if not glob.glob(os.path.join(mDir, 'species', f'{spName}_*', '*.species')):
                raise RuntimeError(f"MTools create_species failed for {spName}")
            created += 1

        if created == 0:
            raise RuntimeError(f"No classes had >= {minN} particles in {dataStar}")
        self.info(f">>> Created {created} multi-state M species for joint refinement!")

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

        if self.isMultiStateFromClass3D():
            self.createDynamicSpeciesOutputs()
            return

        nSpecies = self.getNumSpecies()
        resList = []
        for spIdx in range(1, nSpecies + 1):
            res = self.createOutputAverage(speciesIdx=spIdx)
            self.createOutputMask(speciesIdx=spIdx)
            self.createOutputFSC(speciesIdx=spIdx)
            if self.export_particles.get():
                self.createOutputParticles(speciesIdx=spIdx)
            if res is not None:
                resList.append({"name": f"Species {spIdx}", "res": float(res)})
        if len(resList) > 2:
            self.multiSpeciesSummary.set(json.dumps(resList))

    def createDynamicSpeciesOutputs(self):
        """Register every refined species found under extra/m/species/*/*.species in Scipion."""
        mFolder = self._getExtraPath(M_RESULT_FOLDER)
        speciesRoot = os.path.join(mFolder, SPECIES_FOLDER)
        spFiles = sorted(glob.glob(os.path.join(speciesRoot, '*', '*.species')))
        if not spFiles:
            raise FileNotFoundError(f"No .species files found under {speciesRoot}")

        sr = self.getSpeciesSamplingRate(1)
        summaryEntries = []
        for idx, spXml in enumerate(spFiles, start=1):
            spDir = os.path.dirname(spXml)
            baseName = os.path.splitext(os.path.basename(spXml))[0]
            cleanTag = re.sub(r'[^A-Za-z0-9_]+', '_', baseName).strip('_') or f"species{idx}"

            filtSrc = os.path.join(spDir, f"{baseName}_filt.mrc")
            h1Src = os.path.join(spDir, f"{baseName}_half1.mrc")
            h2Src = os.path.join(spDir, f"{baseName}_half2.mrc")
            maskSrc = os.path.join(spDir, f"{baseName}_mask.mrc")
            fscSrc = os.path.join(spDir, f"{baseName}_fsc.star")

            volName = self._getPath(f"{cleanTag}_filt.mrc")
            h1Name = self._getPath(f"{cleanTag}_half1.mrc")
            h2Name = self._getPath(f"{cleanTag}_half2.mrc")
            pwutils.copyFile(filtSrc, volName)
            pwutils.copyFile(h1Src, h1Name)
            pwutils.copyFile(h2Src, h2Name)
            fixVolume(volName)
            fixVolume(h1Name)
            fixVolume(h2Name)

            vol = AverageSubTomogram()
            vol.setFileName(volName)
            vol.setSamplingRate(sr)
            vol.setHalfMaps([h1Name, h2Name])
            outAvgName = f"{OUPUT_AVERAGE_SUBTOMOGRAM}_{cleanTag}"
            self._defineOutputs(**{outAvgName: vol})

            if os.path.exists(maskSrc):
                maskName = self._getPath(f"{cleanTag}_mask.mrc")
                pwutils.copyFile(maskSrc, maskName)
                fixVolume(maskName)
                volMask = VolumeMask()
                volMask.setFileName(maskName)
                volMask.setSamplingRate(sr)
                self._defineOutputs(**{f"{OUTPUT_MASK_SUBTOMOGRAM}_{cleanTag}": volMask})

            res = extractGlobalResolution(spXml)
            if idx == 1 and res is not None:
                self.globalResolution.set(res)
            elif idx == 2 and res is not None:
                self.globalResolution2.set(res)
            if res is not None:
                summaryEntries.append({"name": baseName, "res": float(res)})

            if os.path.exists(fscSrc):
                self._writeFSCOutput(
                    fscSrc,
                    fscSqlite=self._getPath(f"fscs_{cleanTag}.sqlite"),
                    outName=f"{OUTPUT_FSC}_{cleanTag}",
                    resVal=res,
                )

        if summaryEntries:
            self.multiSpeciesSummary.set(json.dumps(summaryEntries))
            self._store(self)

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
        spName = f"processing_species{speciesIdx}"
        return {
            'pattern': f"{spName}_*",
            'avgFile': f"{spName}_filt.mrc",
            'half1File': f"{spName}_half1.mrc",
            'half2File': f"{spName}_half2.mrc",
            'maskFile': f"{spName}_mask.mrc",
            'particlesFile': f"{spName}_particles.star",
            'speciesFile': f"{spName}.species",
            'fscFile': f"{spName}_fsc.star",
            'outAvg': f"{OUPUT_AVERAGE_SUBTOMOGRAM}{speciesIdx}",
            'outMask': f"{OUTPUT_MASK_SUBTOMOGRAM}{speciesIdx}",
            'outParticles': f"{OUTPUT_RELION_PARTICLES}{speciesIdx}",
            'outFsc': f"{OUTPUT_FSC}{speciesIdx}",
            'fscSqlite': f"fscs_species{speciesIdx}.sqlite",
            'matchingFolder': f"matching_species{speciesIdx}",
            'relionFolder': f"relion_species{speciesIdx}",
            'sqliteTemplate': f"pseudosubtomograms_species{speciesIdx}%s.sqlite",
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
            elif speciesIdx == 2:
                self.globalResolution2.set(res)
        return res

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
        resObj = self.globalResolution if speciesIdx == 1 else (self.globalResolution2 if speciesIdx == 2 else None)
        resVal = resObj.get() if resObj is not None else None
        self._writeFSCOutput(fscStarPath, self._getPath(cfg['fscSqlite']), cfg['outFsc'], resVal)

    def _writeFSCOutput(self, fscStarPath, fscSqlite, outName, resVal=None):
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
                        resValF = float(resTok)
                        freq = 1.0 / resValF if resValF > 0 else 0.0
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

        if os.path.exists(fscSqlite):
            os.remove(fscSqlite)
        fscSet = SetOfFSCs(filename=fscSqlite)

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
        self._defineOutputs(**{outName: fscSet})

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
            if self.isMultiStateFromClass3D():
                if not self._getAdoptMDir() and self.class3DProtocol.get() is None:
                    errors.append("Multi-State mode: please select a RELION 5 3D Classification protocol.")
        else:
            if self.inputSet.get() is None:
                errors.append("Please provide an input SetOfTiltSeries.")
            nSpecies = self.getNumSpecies()
            for spIdx in range(1, nSpecies + 1):
                tag = f"Species {spIdx}"
                if self._getSpeciesAttr(self, 'inReParticles', spIdx) is None:
                    errors.append(f"{tag}: please provide Relion pseudosubtomograms.")
                avg = self._getSpeciesAttr(self, 'averageSubtomogram', spIdx)
                if avg is None:
                    errors.append(f"{tag}: please provide a reference volume with half-maps.")
                elif not avg.hasHalfMaps():
                    errors.append(f"{tag}: reference volume must contain half-maps.")
                if self._getSpeciesAttr(self, 'refMask', spIdx) is None:
                    errors.append(f"{tag}: please provide a tight binary mask.")
                diam = self._getSpeciesAttr(self, 'diameter', spIdx)
                if diam is None or diam <= 0:
                    errors.append(f"{tag}: please provide a positive molecule diameter (Å).")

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
        msJson = getattr(self, 'multiSpeciesSummary', None)
        msTxt = (msJson.get() or '').strip() if msJson is not None else ''
        if msTxt:
            try:
                entries = json.loads(msTxt)
                for e in entries:
                    summary.append(f"* {e['name']} Global Resolution: {e['res']:.2f} Å")
                return summary
            except Exception:
                pass
        if hasattr(self, 'globalResolution') and self.globalResolution.get() is not None:
            summary.append(f"* Species 1 Global Resolution: {self.globalResolution.get():.2f} Å")
        if hasattr(self, 'globalResolution2') and self.globalResolution2.get() is not None:
            summary.append(f"* Species 2 Global Resolution: {self.globalResolution2.get():.2f} Å")
        return summary

    def _cleanExtraFiles(self):
        speciesRoot = os.path.join(self._getExtraPath(M_RESULT_FOLDER), SPECIES_FOLDER)
        if os.path.isdir(speciesRoot):
            for spDir in glob.glob(os.path.join(speciesRoot, '*')):
                versionsFolder = os.path.join(spDir, 'versions')
                if os.path.exists(versionsFolder):
                    pwutils.cleanPath(versionsFolder)
