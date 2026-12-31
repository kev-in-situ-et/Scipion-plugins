# -*- coding: utf-8 -*-
import os
import pyworkflow.utils as pwutils
import pyworkflow.plugin as pwplugin

__version__ = "2.0.0"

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

DEFAULT_ISONET2_ACTIVATION = f"export PYTHONNOUSERSITE=1 && {_default_conda_activation('isonet2')}"
DEFAULT_ISONET2_HOME = os.path.expanduser("~/IsoNet2")


class Plugin(pwplugin.Plugin):
    _supportedVersions = ["2.0.0"]
    _url = "https://github.com/kev-in-situ-et/Scipion-plugins"

    @classmethod
    def _defineVariables(cls):
        cls._defineVar("ISONET2_ENV_ACTIVATION", DEFAULT_ISONET2_ACTIVATION)
        cls._defineVar("ISONET2_HOME", DEFAULT_ISONET2_HOME)

    @classmethod
    def getEnvActivation(cls):
        return cls.getVar("ISONET2_ENV_ACTIVATION", DEFAULT_ISONET2_ACTIVATION)

    @classmethod
    def getIsoNetHome(cls):
        return cls.getVar("ISONET2_HOME", DEFAULT_ISONET2_HOME)

    @classmethod
    def getEnviron(cls):
        environ = pwutils.Environ(os.environ)
        return environ
