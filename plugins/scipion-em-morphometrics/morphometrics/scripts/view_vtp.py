#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper script for scipion-em-morphometrics:
- Inspect .vtp / .ply meshes in an interactive 3D VTK window (with scalar colorbar
  and 'n' hotkey to cycle through curvature/distance arrays), OR
- Convert a .vtp curvature mesh to a vertex-colored .ply file for ChimeraX.

Runs inside the `morphometrics` conda environment (which includes VTK).
"""
import argparse
import os
import sys
import numpy as np
import vtk
from vtk.util import numpy_support


PREFERRED_ARRAYS = [
    "curvedness_VV",
    "curvedness",
    "mean_curvature",
    "gauss_curvature",
    "kappa_1",
    "kappa_2",
    "max_curvature",
    "min_curvature",
    "dist_min",
]


def load_mesh(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".vtp":
        reader = vtk.vtkXMLPolyDataReader()
    elif ext == ".ply":
        reader = vtk.vtkPLYReader()
    elif ext == ".stl":
        reader = vtk.vtkSTLReader()
    else:
        raise ValueError(f"Unsupported mesh extension: {ext}")
    reader.SetFileName(path)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Loaded mesh has 0 points: {path}")
    return poly


def list_scalar_arrays(poly):
    arrays = []
    for loc, data in (("cell", poly.GetCellData()), ("point", poly.GetPointData())):
        for i in range(data.GetNumberOfArrays()):
            arr = data.GetArray(i)
            if arr is not None and arr.GetNumberOfComponents() == 1:
                arrays.append((loc, arr.GetName()))
    return arrays


def choose_array(arrays, requested=None):
    if not arrays:
        return None
    if requested and requested != "auto":
        for loc, name in arrays:
            if name == requested:
                return (loc, name)
    by_name = {name: (loc, name) for loc, name in arrays}
    for pref in PREFERRED_ARRAYS:
        if pref in by_name:
            return by_name[pref]
    return arrays[0]


def get_colormap_rgb(cmap_name="viridis", n=256):
    try:
        import matplotlib
        cmap = matplotlib.colormaps.get_cmap(cmap_name)
        rgba = cmap(np.linspace(0.0, 1.0, n))
        return rgba[:, :3]
    except Exception:
        # Built-in fallback blue -> cyan -> yellow -> red gradient
        t = np.linspace(0.0, 1.0, n)
        r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
        return np.stack([r, g, b], axis=1)


def make_vtk_lut(cmap_name="viridis", vmin=0.0, vmax=1.0):
    rgb = get_colormap_rgb(cmap_name, 256)
    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(len(rgb))
    lut.SetTableRange(float(vmin), float(vmax))
    for i, (r, g, b) in enumerate(rgb):
        lut.SetTableValue(i, float(r), float(g), float(b), 1.0)
    lut.Build()
    return lut


def robust_range(vtk_arr):
    np_arr = numpy_support.vtk_to_numpy(vtk_arr)
    finite = np_arr[np.isfinite(np_arr)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [2.0, 98.0])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        hi = lo + 1e-6
    return float(lo), float(hi)


def export_colored_ply(poly, out_ply, requested_array="auto", cmap_name="viridis"):
    arrays = list_scalar_arrays(poly)
    chosen = choose_array(arrays, requested_array)

    out_poly = poly
    if chosen is not None:
        loc, name = chosen
        if loc == "cell":
            c2p = vtk.vtkCellDataToPointData()
            c2p.SetInputData(poly)
            c2p.PassCellDataOff()
            c2p.Update()
            out_poly = c2p.GetPolyDataOutput()
        arr = out_poly.GetPointData().GetArray(name)
        if arr is not None:
            lo, hi = robust_range(arr)
            np_vals = numpy_support.vtk_to_numpy(arr).astype(np.float64)
            norm = np.clip((np_vals - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
            norm = np.nan_to_num(norm, nan=0.0)
            rgb_lut = get_colormap_rgb(cmap_name, 256)
            idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
            rgb_u8 = np.clip(rgb_lut[idx] * 255.0, 0, 255).astype(np.uint8)
            vtk_colors = numpy_support.numpy_to_vtk(rgb_u8, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
            vtk_colors.SetNumberOfComponents(3)
            vtk_colors.SetName("Colors")
            out_poly.GetPointData().SetScalars(vtk_colors)
            print(f"Baked scalar '{name}' [{lo:.4g}, {hi:.4g}] ({cmap_name}) -> {out_ply}")

    writer = vtk.vtkPLYWriter()
    writer.SetFileName(out_ply)
    writer.SetInputData(out_poly)
    writer.SetFileTypeToBinary()
    if out_poly.GetPointData().GetScalars("Colors") is not None:
        writer.SetArrayName("Colors")
    writer.Write()


def show_vtk_window(poly, mesh_path, requested_array="auto", cmap_name="viridis"):
    arrays = list_scalar_arrays(poly)
    chosen = choose_array(arrays, requested_array)
    state = {"idx": arrays.index(chosen) if chosen in arrays else 0}

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)

    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetNumberOfLabels(5)
    scalar_bar.SetWidth(0.08)
    scalar_bar.SetHeight(0.55)
    scalar_bar.SetPosition(0.89, 0.22)

    title_actor = vtk.vtkTextActor()
    title_actor.GetTextProperty().SetFontSize(16)
    title_actor.GetTextProperty().SetColor(0.95, 0.95, 0.95)
    title_actor.SetPosition(16, 16)

    def apply_current_array():
        if not arrays:
            mapper.ScalarVisibilityOff()
            scalar_bar.VisibilityOff()
            title_actor.SetInput(f"{os.path.basename(mesh_path)}  (no scalar arrays)")
            return
        loc, name = arrays[state["idx"] % len(arrays)]
        arr = poly.GetCellData().GetArray(name) if loc == "cell" else poly.GetPointData().GetArray(name)
        lo, hi = robust_range(arr)
        lut = make_vtk_lut(cmap_name, lo, hi)
        if loc == "cell":
            poly.GetCellData().SetActiveScalars(name)
            mapper.SetScalarModeToUseCellData()
        else:
            poly.GetPointData().SetActiveScalars(name)
            mapper.SetScalarModeToUsePointData()
        mapper.ScalarVisibilityOn()
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(lo, hi)
        scalar_bar.SetLookupTable(lut)
        scalar_bar.SetTitle(name)
        scalar_bar.VisibilityOn()
        title_actor.SetInput(
            f"{os.path.basename(mesh_path)}  |  {name} [{lo:.3g}, {hi:.3g}]  (press 'n' to cycle arrays)"
        )

    apply_current_array()

    renderer = vtk.vtkRenderer()
    renderer.AddActor(actor)
    renderer.AddActor2D(scalar_bar)
    renderer.AddActor2D(title_actor)
    renderer.SetBackground(0.10, 0.11, 0.14)
    renderer.ResetCamera()

    ren_win = vtk.vtkRenderWindow()
    ren_win.AddRenderer(renderer)
    ren_win.SetSize(1100, 820)
    ren_win.SetWindowName(f"Surface Morphometrics Viewer - {os.path.basename(mesh_path)}")

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(ren_win)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

    def on_keypress(obj, event):
        key = obj.GetKeySym()
        if key in ("n", "N", "Right") and arrays:
            state["idx"] = (state["idx"] + 1) % len(arrays)
            apply_current_array()
            ren_win.Render()
        elif key in ("p", "P", "Left") and arrays:
            state["idx"] = (state["idx"] - 1) % len(arrays)
            apply_current_array()
            ren_win.Render()

    interactor.AddObserver("KeyPressEvent", on_keypress)
    interactor.Initialize()
    ren_win.Render()
    interactor.Start()


def main():
    parser = argparse.ArgumentParser(description="View or convert Surface Morphometrics VTP/PLY meshes.")
    parser.add_argument("mesh", help="Path to .vtp, .ply, or .stl mesh file")
    parser.add_argument("--mode", choices=["vtk", "ply", "list"], default="vtk")
    parser.add_argument("--array", default="auto", help="Scalar array name to color by (default: auto)")
    parser.add_argument("--cmap", default="viridis", help="Colormap name (default: viridis)")
    parser.add_argument("--out", default="", help="Output .ply path (required for --mode ply)")
    args = parser.parse_args()

    poly = load_mesh(args.mesh)
    if args.mode == "list":
        for loc, name in list_scalar_arrays(poly):
            print(f"{loc}:{name}")
        return
    if args.mode == "ply":
        if not args.out:
            sys.exit("--out is required for --mode ply")
        export_colored_ply(poly, args.out, args.array, args.cmap)
        return
    show_vtk_window(poly, args.mesh, args.array, args.cmap)


if __name__ == "__main__":
    main()
