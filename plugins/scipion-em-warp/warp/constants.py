# **************************************************************************
# *
# * Authors:     Grigory Sharov (gsharov@mrc-lmb.cam.ac.uk)
# *
# * MRC Laboratory of Molecular Biology (MRC-LMB)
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
# **************************************************************************


def getWarpEnvName(version):
    return "warp-%s" % version


V2_0_0 = "2.0.0"

VERSIONS = [V2_0_0]
WARP_DEFAULT_VER_NUM = V2_0_0

DEFAULT_ENV_NAME = getWarpEnvName(WARP_DEFAULT_VER_NUM)
DEFAULT_ACTIVATION_CMD = 'conda activate ' + DEFAULT_ENV_NAME
WARP_ENV_ACTIVATION = 'WARP_ENV_ACTIVATION'
WARP_LOADER = 'WARP_LOADER'
WARP_FORCE_MRC_FLOAT32 = 'WARP_FORCE_MRC_FLOAT32'


OUTPUT_CTF_SERIE = "CTFTomoSeries"
OUPUT_AVERAGE_SUBTOMOGRAM = "AverageSubTomogram"
OUTPUT_MASK_SUBTOMOGRAM = "MaskSubTomogram"
OUTPUT_RELION_PARTICLES = "RelionParticles"
OUTPUT_FSC = "outputFSC"
OUTPUT_AVERAGE_SUBTOMOGRAM_2 = "AverageSubTomogram2"
OUTPUT_MASK_SUBTOMOGRAM_2 = "MaskSubTomogram2"
OUTPUT_RELION_PARTICLES_2 = "RelionParticles2"
OUTPUT_FSC_2 = "outputFSC2"
OUTPUT_TOMOGRAMS_NAME = "Tomograms"
OUTPUT_TILTSERIES = 'TiltSeries'
OUTPUT_HANDEDNESS = 'Handedness_OK'
EXT_MRC_EVEN_NAME = "even.mrc"
EXT_MRC_ODD_NAME = "odd.mrc"
EVEN = 'even'
ODD = 'odd'
MRC_EXT = 'mrc'


# --------- [WARPPTOOLS PROGRAMS] ---------------
WARP_TOOLS = 'WarpTools'
CREATE_SETTINGS = 'create_settings'
FS_MOTION = 'fs_motion'
TS_CTF = 'ts_ctf'
FS_CTF = 'fs_ctf'
FS_MOTION = 'fs_motion'
FS_MOTION_AND_CTF = 'fs_motion_and_ctf'
TS_RECONSTRUCTION = 'ts_reconstruct'
TS_DEFOCUS_HAND = 'ts_defocus_hand'
TS_TEMPLATE_MATCH = 'ts_template_match'
TS_THRESHOLD_PICKS = 'threshold_picks'
TS_IMPORT_ALIGNMENTS = 'ts_import_alignments'
TS_EXPORT_PARTICLES = 'ts_export_particles'

WARP_TOOLS_GPU_ALGORITHMS = [FS_MOTION, FS_CTF, TS_CTF, FS_MOTION_AND_CTF, TS_RECONSTRUCTION, TS_TEMPLATE_MATCH,
                             TS_THRESHOLD_PICKS, TS_EXPORT_PARTICLES]

# ---------[MTOOLS PROGRAMS]-------------------
MTOOLS = 'MTools'
CREATE_POPULATION = 'create_population'
CREATE_SOURCES = 'create_source'
CREATE_SPECIES = 'create_species'
MCORE = 'MCore'


# -------------[LABELS]----------------
TOMOSTAR_FOLDER = 'tomostar'
TILTIMAGES_FOLDER = 'tiltimages'
FRAMES_FOLDER = 'frames'
AVERAGE_FOLDER = 'average'
SETTINGS_FOLDER = 'settings'
TILTSERIES_FOLDER = 'warp_tiltseries'
TILTSERIE_SETTINGS = "warp_tiltseries.settings"
POWERSPECTRUM_FOLDER = 'powerspectrum'
FRAMESERIES_FOLDER = 'warp_frameseries'
FRAMESERIES_SETTINGS = "warp_frameseries.settings"
RECONSTRUCTION_FOLDER = 'reconstruction'
RECONSTRUCTION_ODD_FOLDER = 'odd'
RECONSTRUCTION_EVEN_FOLDER = 'even'
MATCHING_FOLDER = 'matching'
MATCHING_FOLDER_2 = 'matching_species2'
RELION_FOLDER = 'relion'
RELION_FOLDER_2 = 'relion_species2'
M_RESULT_FOLDER = 'm'
SPECIES_FOLDER = 'species'
OPTIMISATION_SET_STAR = 'matching_optimisation_set.star'
MATCHING_PARTICLES_STAR = 'matching.star'
IN_PARTICLES_STAR = 'inParticles.star'
IN_PARTICLES_SPECIES2_STAR = 'inParticles_species2.star'
MATCHING_TOMOGRAMS_STAR = 'matching_tomograms.star'
SPECIES1_NAME = 'processing_species'
SPECIES2_NAME = 'processing_species2'
MATCHING_PROCESSING_SPECIES_PATTERN = 'processing_species_*'
MATCHING_PROCESSING_SPECIES2_PATTERN = 'processing_species2_*'
PROCESSING_SPECIES_AVERAGE = 'processing_species_filt.mrc'
PROCESSING_SPECIES_HALF1 = 'processing_species_half1.mrc'
PROCESSING_SPECIES_HALF2 = 'processing_species_half2.mrc'
PROCESSING_SPECIES_PARTICLES = 'processing_species_particles.star'
PROCESSING_SPECIES_MASK = 'processing_species_mask.mrc'
PROCESSING_SPECIES_SPECIES = 'processing_species.species'
PROCESSING_SPECIES_FSC = 'processing_species_fsc.star'
PROCESSING_SPECIES2_AVERAGE = 'processing_species2_filt.mrc'
PROCESSING_SPECIES2_HALF1 = 'processing_species2_half1.mrc'
PROCESSING_SPECIES2_HALF2 = 'processing_species2_half2.mrc'
PROCESSING_SPECIES2_PARTICLES = 'processing_species2_particles.star'
PROCESSING_SPECIES2_MASK = 'processing_species2_mask.mrc'
PROCESSING_SPECIES2_SPECIES = 'processing_species2.species'
PROCESSING_SPECIES2_FSC = 'processing_species2_fsc.star'

# RELION LABELS
RLN_COORDINATE_X = 'rlnCoordinateX'
RLN_COORDINATE_Y = 'rlnCoordinateY'
RLN_COORDINATE_Z = 'rlnCoordinateZ'
RLN_ANGLE_ROT = 'rlnAngleRot'
RLN_ANGLE_TILT = 'rlnAngleTilt'
RLN_ANGLE_PSI = 'rlnAnglePsi'
RLN_AUTOPICK_FIGURE_OF_MERIT = 'rlnAutopickFigureOfMerit'
RLN_MICROGRAPH_NAME = 'rlnMicrographName'
RLN_TOMO_NAME = 'rlnTomoName'
RLN_SOURCE_HASH = 'rlnSourceHash'
RLN_RANDOM_SUBSET = 'rlnRandomSubset'
RLN_RAMDOM_SUBSET = RLN_RANDOM_SUBSET  # Backwards-compatibility alias

# WARP_LABELS
WRP_COORDINATE_X = 'wrpCoordinateX1'
WRP_COORDINATE_Y = 'wrpCoordinateY1'
WRP_COORDINATE_Z = 'wrpCoordinateZ1'
WRP_ANGLE_ROT = 'wrpAngleRot1'
WRP_ANGLE_TILT = 'wrpAngleTilt1'
WRP_ANGLE_PSI = 'wrpAnglePsi1'
WRP_RAMDOM_SUBSET = 'wrpRandomSubset'
WRP_SOURCE_NAME = 'wrpSourceName'
WRP_SOURCE_HASH = 'wrpSourceHash'

tomoStarFields = [
    RLN_COORDINATE_X,
    RLN_COORDINATE_Y,
    RLN_COORDINATE_Z,
    RLN_ANGLE_ROT,
    RLN_ANGLE_TILT,
    RLN_ANGLE_PSI,
    RLN_MICROGRAPH_NAME,
    RLN_AUTOPICK_FIGURE_OF_MERIT,
]