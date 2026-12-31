# -*- coding: utf-8 -*-
import glob
import os
import yaml
from pyworkflow.protocol.params import IntParam, FloatParam, PathParam, PointerParam
from pwem.protocols import EMProtocol
from morphometrics import Plugin


class MorphometricsCurvature(EMProtocol):
    """
    Wrapper for surface_morphometrics/run_pycurv.py.
    Performs vector-voting surface curvature analysis (AVV) on .surface.vtp meshes.
    Accepts either a MorphometricsMeshes protocol directly or a manual directory/file path.
    """
    _label = 'curvature calculation'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputMeshes', PointerParam,
                      pointerClass='MorphometricsMeshes',
                      allowsNull=True,
                      label='Input Meshes job (optional)',
                      help='Select a completed MorphometricsMeshes protocol to process all its .surface.vtp files.')
        form.addParam('inputDir', PathParam, default='',
                      allowsNull=True,
                      label='Or input directory / .surface.vtp file',
                      help='Fallback path to a directory or specific .surface.vtp file if Input Meshes job is not set.')

        form.addSection(label='Curvature Parameters')
        form.addParam('radiusHit', FloatParam, default=9.0,
                      label='Radius hit (nm)', help='Radius for neighborhood determination. 8-15 nm is standard.')
        form.addParam('minComponent', IntParam, default=30,
                      label='Min component size', help='Minimum number of triangles for a connected component.')
        form.addParam('excludeBorders', FloatParam, default=1.0,
                      label='Exclude borders (nm)', help='Distance from mesh edges to exclude from curvature calculation.')
        form.addParam('numberOfCores', IntParam, default=4,
                      label='Number of cores', help='Number of CPU cores to use for pycurv.')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.processStep)

    def _discoverVtpFiles(self):
        if self.inputMeshes.get() is not None:
            mesh_root = self.inputMeshes.get()._getExtraPath()
            return sorted(glob.glob(os.path.join(mesh_root, '**', '*.surface.vtp'), recursive=True))
        input_path = (self.inputDir.get() or '').strip()
        if not input_path:
            raise RuntimeError("Please provide either an Input Meshes job or an input directory / .surface.vtp path.")
        if os.path.isfile(input_path):
            return [input_path]
        return sorted(glob.glob(os.path.join(input_path, '**', '*.surface.vtp'), recursive=True))

    def processStep(self):
        vtp_files = self._discoverVtpFiles()
        if not vtp_files:
            raise RuntimeError("No .surface.vtp files found to compute curvature on.")

        morph_home = Plugin.getVar("MORPHOMETRICS_HOME")
        script = os.path.join(morph_home, "run_pycurv.py")
        python_bin = os.path.join(Plugin.getVar("MORPHOMETRICS_ENV_BIN"), "python")

        for idx, vtp_path in enumerate(vtp_files):
            mesh_name = os.path.basename(vtp_path)
            stem = mesh_name.replace('.surface.vtp', '')
            out_dir = self._getExtraPath(stem)
            os.makedirs(out_dir, exist_ok=True)

            # Link source .surface.vtp into this protocol's extra/ so outputs stay self-contained
            local_vtp = os.path.join(out_dir, mesh_name)
            if not os.path.exists(local_vtp):
                os.symlink(os.path.abspath(vtp_path), local_vtp)

            config = {
                'work_dir': out_dir,
                'cores': int(self.numberOfCores.get()),
                'curvature_measurements': {
                    'radius_hit': float(self.radiusHit.get()),
                    'min_component': int(self.minComponent.get()),
                    'exclude_borders': float(self.excludeBorders.get()),
                }
            }
            config_path = self._getExtraPath(f'pycurv_config_{idx}.yml')
            with open(config_path, 'w') as f:
                yaml.dump(config, f)

            # Always pass -f so run_pycurv.py never blocks on interactive prompts
            args = f'"{script}" -f "{config_path}" "{mesh_name}"'
            self.info(f"Running pycurv on {mesh_name} -> {out_dir}")
            self.runJob(python_bin, args, env=Plugin.getEnviron())

    def _summary(self):
        return [f"Calculated AVV surface curvature (radius_hit={self.radiusHit.get()} nm). Use 'Analyze Results' to view in 3D."]
