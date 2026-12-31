# -*- coding: utf-8 -*-
import os
import pwem
from pyworkflow.utils import Environ

__version__ = "1.0.0"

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

DEFAULT_MORPHOMETRICS_ENV_BIN = _find_conda_env_bin("morphometrics")
DEFAULT_MORPHOMETRICS_HOME = os.path.expanduser("~/surface_morphometrics")


class Plugin(pwem.Plugin):
    _homeVar = "MORPHOMETRICS_HOME"
    _url = "https://github.com/kev-in-situ-et/Scipion-plugins"

    @classmethod
    def _defineVariables(cls):
        cls._defineVar("MORPHOMETRICS_ENV_BIN", DEFAULT_MORPHOMETRICS_ENV_BIN)
        cls._defineVar("MORPHOMETRICS_HOME", DEFAULT_MORPHOMETRICS_HOME)
        cls._defineVar("PARAVIEW_BIN", "paraview")

    @classmethod
    def getEnviron(cls, env_type=None):
        env = Environ(os.environ)
        morph_bin = cls.getVar("MORPHOMETRICS_ENV_BIN", DEFAULT_MORPHOMETRICS_ENV_BIN)
        if morph_bin and os.path.isdir(morph_bin):
            updates = {"PATH": morph_bin}
            lib_dir = os.path.join(os.path.dirname(morph_bin), "lib")
            if os.path.isdir(lib_dir):
                updates["LD_LIBRARY_PATH"] = lib_dir
            env.update(updates, position=Environ.BEGIN)
        return env

    @classmethod
    def getParaViewBin(cls):
        return cls.getVar("PARAVIEW_BIN", "paraview")

    @classmethod
    def registerViewers(cls, viewer_list):
        from morphometrics.viewers import MorphometricsViewer
        viewer_list.registerViewer(MorphometricsViewer)
