# -*- coding: utf-8 -*-
import os
import pwem
import pyworkflow.utils as pwutils
from warp.constants import *

__version__ = "2.0.0"
_logo = "warp_logo.png"

def _find_conda_base():
    """Auto-discover the local conda/mamba base directory."""
    import shutil
    for env_var in ("CONDA_ROOT", "MAMBA_ROOT_PREFIX"):
        val = os.environ.get(env_var)
        if val and os.path.isdir(val):
            return val
    conda_exe = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
    if conda_exe:
        real = os.path.realpath(conda_exe)
        # .../condabin/conda or .../bin/conda -> base
        parent = os.path.dirname(real)
        if os.path.basename(parent) in ("bin", "condabin"):
            return os.path.dirname(parent)
    for candidate in ("miniconda3", "miniforge3", "mambaforge", "anaconda3"):
        p = os.path.expanduser(f"~/{candidate}")
        if os.path.isdir(p):
            return p
    return os.path.expanduser("~/miniconda3")


def _find_conda_env_bin(env_name):
    """Return <conda_base>/envs/<env_name>/bin if present, else best-effort default."""
    base = _find_conda_base()
    candidate = os.path.join(base, "envs", env_name, "bin")
    if os.path.isdir(candidate):
        return candidate
    for root in ("miniconda3", "miniforge3", "mambaforge", "anaconda3"):
        alt = os.path.expanduser(f"~/{root}/envs/{env_name}/bin")
        if os.path.isdir(alt):
            return alt
    return candidate


def _default_conda_activation(env_name):
    """Build a portable bash activation snippet for a named conda environment."""
    base = _find_conda_base()
    conda_sh = os.path.join(base, "etc", "profile.d", "conda.sh")
    if os.path.isfile(conda_sh):
        return f'source "{conda_sh}" && conda activate {env_name}'
    return f'eval "$(conda shell.bash hook)" && conda activate {env_name}'

DEFAULT_WARP_ENV_BIN = _find_conda_env_bin(DEFAULT_ENV_NAME)


class Plugin(pwem.Plugin):
    _homeVar = "WARP_HOME"
    _url = "https://github.com/kev-in-situ-et/Scipion-plugins"

    @classmethod
    def _defineVariables(cls):
        cls._defineEmVar("WARP_HOME", "warp")
        cls._defineVar("WARP_ENV_BIN", DEFAULT_WARP_ENV_BIN)

    @classmethod
    def getEnviron(cls):
        """Setup environment variables so WarpTools, MTools, MCore, and WarpWorker resolve cleanly."""
        environ = pwutils.Environ(os.environ)
        bin_dir = cls.getVar("WARP_ENV_BIN", DEFAULT_WARP_ENV_BIN)
        if bin_dir and os.path.isdir(bin_dir):
            env_root = os.path.dirname(bin_dir)
            lib_dir = os.path.join(env_root, "lib")
            updates = {'PATH': bin_dir}
            if os.path.isdir(lib_dir):
                updates['LD_LIBRARY_PATH'] = lib_dir
            environ.update(updates, position=pwutils.Environ.BEGIN)
        return environ

    @classmethod
    def getProgram(cls, program, command=''):
        bin_dir = cls.getVar("WARP_ENV_BIN", DEFAULT_WARP_ENV_BIN)
        prog_path = os.path.join(bin_dir, program) if bin_dir else program
        if not os.path.exists(prog_path):
            prog_path = program
        if command:
            return f"{prog_path} {command}"
        return prog_path
