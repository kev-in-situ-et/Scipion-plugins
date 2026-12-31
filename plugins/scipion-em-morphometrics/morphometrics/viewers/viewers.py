# -*- coding: utf-8 -*-
import glob
import os
import shutil
import subprocess

from pyworkflow.protocol.params import BooleanParam, EnumParam, IntParam, LabelParam, StringParam
from pyworkflow.viewer import DESKTOP_TKINTER, ProtocolViewer, TextView

from morphometrics import Plugin
from morphometrics.protocols import (
    MorphometricsCurvature,
    MorphometricsMeshes,
    MorphometricsStats,
)

SCALAR_PRESETS = [
    "auto",
    "curvedness_VV",
    "kappa_1",
    "kappa_2",
    "mean_curvature_VV",
    "gauss_curvature_VV",
    "shape_index_VV",
    "mean_curvature",
    "gauss_curvature",
]

COLORMAPS = ["viridis", "plasma", "magma", "coolwarm", "turbo"]
BG_CHOICES = ["white", "dark", "black"]


def _collect_files(protocol, patterns):
    """Search protocol extra/ and any configured input/work directories for matching outputs."""
    search_roots = []
    extra_dir = protocol._getExtraPath()
    if extra_dir and os.path.isdir(extra_dir):
        search_roots.append(extra_dir)
    for attr in ("inputDir", "workDir"):
        param = getattr(protocol, attr, None)
        if param is not None and param.get():
            p = param.get()
            if os.path.isfile(p):
                p = os.path.dirname(p)
            if os.path.isdir(p) and p not in search_roots:
                search_roots.append(p)

    found = []
    seen = set()
    for root in search_roots:
        for pat in patterns:
            matches = sorted(glob.glob(os.path.join(root, "**", pat), recursive=True))
            for m in matches:
                real = os.path.realpath(m)
                if real not in seen:
                    seen.add(real)
                    found.append(m)
    return found


class MorphometricsViewer(ProtocolViewer):
    """
    Viewer for Surface Morphometrics outputs (.vtp curved meshes, .ply meshes,
    and morphometrics_stats plots/tables).

    Built-in 3D VTK viewer features:
    - Opens with a clean figure-ready white background by default (no dark box).
    - Press 's' at any orientation to export a publication-grade transparent-background
      RGBA PNG straight to the protocol's extra/figures/ folder.
    - Hotkeys: 'n'/'p' cycle curvature arrays, 'm' cycle colormaps, 'b' cycle background,
      'c' toggle colorbar, 'h' toggle HUD text.
    """
    _label = "morphometrics viewer"
    _targets = [MorphometricsMeshes, MorphometricsCurvature, MorphometricsStats]
    _environments = [DESKTOP_TKINTER]

    def _defineParams(self, form):
        form.addSection(label="Mesh Visualization (.vtp / .ply)")
        form.addParam(
            "meshIndex",
            IntParam,
            default=0,
            label="Mesh index (0-based)",
            help="Index of the mesh file to open when multiple .vtp/.ply meshes exist.",
        )
        form.addParam(
            "scalarField",
            EnumParam,
            choices=SCALAR_PRESETS,
            default=0,
            label="Curvature / scalar array",
            help="Scalar array used for coloring in the built-in VTK viewer and ChimeraX export. "
                 "'auto' selects curvedness_VV (or the first available curvature field).",
        )
        form.addParam(
            "customScalar",
            StringParam,
            default="",
            label="Custom scalar name (optional)",
            help="Override the dropdown above with any exact VTP array name (e.g. dist_min).",
        )
        form.addParam(
            "colormap",
            EnumParam,
            choices=COLORMAPS,
            default=0,
            label="Colormap",
            help="Colormap for built-in VTK viewer and ChimeraX vertex-colored export.",
        )
        form.addParam(
            "bgStyle",
            EnumParam,
            choices=["White (figure-ready)", "Dark", "Black"],
            default=0,
            label="Viewport background",
            help="Background shown while rotating in VTK. Pressing 's' always exports a "
                 "100% transparent-background RGBA PNG regardless of viewport background.",
        )
        form.addParam(
            "showColorbar",
            BooleanParam,
            default=True,
            label="Include colorbar?",
            help="Show scalar colorbar in the VTK window and transparent PNG exports (can also toggle live with 'c').",
        )
        form.addParam(
            "exportScale",
            IntParam,
            default=3,
            label="PNG export resolution multiplier",
            help="Supersampling factor when pressing 's' to save a transparent PNG (3 = ~3300x2460 px).",
        )
        form.addParam(
            "viewVTK",
            LabelParam,
            label="View 3D Mesh (Built-in VTK Viewer — press 's' for transparent PNG)",
            help="Open the selected .vtp/.ply mesh directly from Scipion using VTK. "
                 "Hotkeys: [s] Save transparent PNG, [n/p] Cycle scalars, [m] Colormap, [b] Background, [c] Colorbar, [h] Hide HUD.",
        )
        form.addParam(
            "viewParaView",
            LabelParam,
            label="Open in ParaView",
            help="Launch ParaView on the selected .vtp/.ply mesh (requires ParaView installed; "
                 "configure PARAVIEW_BIN in scipion.conf if not on PATH).",
        )
        form.addParam(
            "viewChimeraX",
            LabelParam,
            label="Open in ChimeraX (Color-Mapped PLY)",
            help="For .vtp meshes, bakes the selected curvature scalar into a vertex-colored "
                 ".ply file and opens it in ChimeraX. Raw .ply meshes open directly.",
        )
        form.addParam(
            "listOutputs",
            LabelParam,
            label="List Available Meshes, Figures & Stats Files",
            help="Display all discovered .vtp, .ply, .csv, and exported transparent .png files with indices.",
        )

    def _getVisualizeDict(self):
        return {
            "viewVTK": self._showVTK,
            "viewParaView": self._showParaView,
            "viewChimeraX": self._showChimeraX,
            "listOutputs": self._showList,
        }

    def _getMeshes(self):
        return _collect_files(
            self.protocol,
            ["*.AVV*.vtp", "*.surface.vtp", "*.vtp", "*.ply"],
        )

    def _pickMesh(self):
        meshes = self._getMeshes()
        if not meshes:
            return None, "No .vtp or .ply mesh files found in protocol outputs."
        idx = self.meshIndex.get()
        if idx < 0 or idx >= len(meshes):
            return None, f"Mesh index {idx} out of range (found {len(meshes)} meshes: 0..{len(meshes)-1})."
        return meshes[idx], None

    def _getScalarName(self):
        custom = (self.customScalar.get() or "").strip()
        if custom:
            return custom
        return SCALAR_PRESETS[self.scalarField.get()]

    def _getCmap(self):
        return COLORMAPS[self.colormap.get()]

    def _getBg(self):
        return BG_CHOICES[self.bgStyle.get()]

    def _getMorphPython(self):
        morph_bin = Plugin.getVar("MORPHOMETRICS_ENV_BIN")
        py = os.path.join(morph_bin, "python") if morph_bin else "python"
        return py if os.path.isfile(py) else (shutil.which("python3") or "python")

    def _getHelperScript(self):
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "scripts",
            "view_vtp.py",
        )

    def _showVTK(self, param=None):
        mesh_path, err = self._pickMesh()
        if err:
            return [self.errorMessage(err)]
        py_bin = self._getMorphPython()
        script = self._getHelperScript()
        fig_dir = self.protocol._getExtraPath("figures")
        os.makedirs(fig_dir, exist_ok=True)
        cmd = [
            py_bin,
            script,
            mesh_path,
            "--mode", "vtk",
            "--array", self._getScalarName(),
            "--cmap", self._getCmap(),
            "--bg", self._getBg(),
            "--export-dir", fig_dir,
            "--export-scale", str(max(1, int(self.exportScale.get()))),
        ]
        if not self.showColorbar.get():
            cmd.append("--no-colorbar")
        subprocess.Popen(cmd, env=Plugin.getEnviron())
        return []

    def _showParaView(self, param=None):
        mesh_path, err = self._pickMesh()
        if err:
            return [self.errorMessage(err)]
        pv = Plugin.getParaViewBin()
        if not (os.path.isfile(pv) or shutil.which(pv)):
            return [
                self.errorMessage(
                    f"ParaView executable '{pv}' was not found.\n"
                    "Install ParaView (https://www.paraview.org/download/) and ensure 'paraview' "
                    "is on your PATH or set PARAVIEW_BIN in ~/.config/scipion/scipion.conf.\n"
                    "Tip: You can also use 'View 3D Mesh (Built-in VTK Viewer)' without ParaView!"
                )
            ]
        subprocess.Popen([pv, mesh_path])
        return []

    def _showChimeraX(self, param=None):
        mesh_path, err = self._pickMesh()
        if err:
            return [self.errorMessage(err)]
        cx = shutil.which("chimerax") or "chimerax"
        if not (os.path.isfile(cx) or shutil.which(cx)):
            return [self.errorMessage("ChimeraX ('chimerax') was not found on PATH.")]

        target_ply = mesh_path
        if mesh_path.lower().endswith(".vtp"):
            tmp_dir = self.protocol._getTmpPath()
            os.makedirs(tmp_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(mesh_path))[0]
            scalar = self._getScalarName().replace("/", "_")
            target_ply = os.path.join(tmp_dir, f"{base}_{scalar}_{self._getCmap()}.ply")
            py_bin = self._getMorphPython()
            script = self._getHelperScript()
            res = subprocess.run(
                [
                    py_bin,
                    script,
                    mesh_path,
                    "--mode", "ply",
                    "--array", self._getScalarName(),
                    "--cmap", self._getCmap(),
                    "--out", target_ply,
                ],
                env=Plugin.getEnviron(),
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                return [self.errorMessage(f"Failed to convert VTP to vertex-colored PLY:\n{res.stderr}")]

        subprocess.Popen([cx, target_ply])
        return []

    def _showList(self, param=None):
        meshes = self._getMeshes()
        csvs = _collect_files(self.protocol, ["*.csv"])
        pngs = _collect_files(self.protocol, ["*.png", "*.pdf"])
        tmp_dir = self.protocol._getTmpPath()
        os.makedirs(tmp_dir, exist_ok=True)
        out_txt = os.path.join(tmp_dir, "morphometrics_outputs.txt")
        with open(out_txt, "w") as f:
            f.write("=== Meshes (.vtp / .ply) ===\n")
            if meshes:
                for i, p in enumerate(meshes):
                    f.write(f"  [{i}] {p}\n")
            else:
                f.write("  (none found)\n")
            f.write("\n=== Statistics CSVs ===\n")
            for p in csvs or ["(none found)"]:
                f.write(f"  {p}\n")
            f.write("\n=== Exported Figures & Plots (.png / .pdf) ===\n")
            for p in pngs or ["(none found)"]:
                f.write(f"  {p}\n")
        return [TextView([out_txt], "Surface Morphometrics Outputs")]
