# -*- coding: utf-8 -*-
import os
import pyworkflow.utils as pwutils
import pyworkflow.plugin as pwplugin

__version__ = "0.2.0"
_logo = "easymode_logo.png"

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

DEFAULT_EASYMODE_ACTIVATION = _default_conda_activation("easymode_env")
DEFAULT_EASYMODE_ENV_BIN = _find_conda_env_bin("easymode_env")


class Plugin(pwplugin.Plugin):
    _supportedVersions = ["0.2.0"]
    _url = "https://github.com/kev-in-situ-et/Scipion-plugins"

    @classmethod
    def _defineVariables(cls):
        cls._defineVar("EASYMODE_ENV_ACTIVATION", DEFAULT_EASYMODE_ACTIVATION)
        cls._defineVar("EASYMODE_ENV_BIN", DEFAULT_EASYMODE_ENV_BIN)
        cls._defineVar("EASYMODE_HOME", os.path.expanduser("~/easymode"))

    @classmethod
    def getEnvActivation(cls):
        return cls.getVar("EASYMODE_ENV_ACTIVATION", DEFAULT_EASYMODE_ACTIVATION)

    @classmethod
    def getEnvBin(cls):
        return cls.getVar("EASYMODE_ENV_BIN", DEFAULT_EASYMODE_ENV_BIN)

    @classmethod
    def getEnvLib(cls):
        bin_dir = cls.getEnvBin()
        return os.path.join(os.path.dirname(bin_dir), "lib") if bin_dir else ""

    @classmethod
    def getEnviron(cls):
        environ = pwutils.Environ(os.environ)
        return environ

    @classmethod
    def registerViewers(cls, viewer_list):
        from easymode.viewers import EasymodeSplitPiecesViewer, EasymodeMergeMasksViewer
        viewer_list.registerViewer(EasymodeSplitPiecesViewer)
        viewer_list.registerViewer(EasymodeMergeMasksViewer)
