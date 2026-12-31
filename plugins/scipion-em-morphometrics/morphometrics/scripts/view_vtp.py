#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive 3D viewer & figure exporter for Surface Morphometrics (.vtp / .ply).

Interactive hotkeys inside the 3D window:
  n / p (or Right / Left) : Cycle curvature / scalar arrays
  m                       : Cycle colormaps (viridis, plasma, magma, coolwarm, turbo)
  b                       : Cycle background (White -> Dark -> Black)
  c                       : Toggle scalar colorbar on/off
  h                       : Toggle top/bottom HUD text on/off
  s                       : Export publication-grade transparent-background PNG (3x res)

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
    "mean_curvature_VV",
    "mean_curvature",
    "gauss_curvature_VV",
    "gauss_curvature",
    "shape_index_VV",
    "kappa_1",
    "kappa_2",
    "max_curvature",
    "min_curvature",
    "dist_min",
]

COLORMAP_CYCLE = ["viridis", "plasma", "magma", "coolwarm", "turbo"]

BACKGROUNDS = {
    "white": ((1.0, 1.0, 1.0), (0.10, 0.10, 0.10)),
    "dark": ((0.10, 0.11, 0.14), (0.95, 0.95, 0.95)),
    "black": ((0.0, 0.0, 0.0), (0.95, 0.95, 0.95)),
}
BG_ORDER = ["white", "dark", "black"]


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


def _grab_rgb_array(ren_win, scale=2):
    """Capture the current VTK render window as an (H, W, 3) float32 array in [0, 1]."""
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(ren_win)
    w2i.SetScale(max(1, int(scale)))
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.Update()
    vtk_img = w2i.GetOutput()
    w, h, _ = vtk_img.GetDimensions()
    arr = numpy_support.vtk_to_numpy(vtk_img.GetPointData().GetScalars())
    arr = arr.reshape(h, w, 3).astype(np.float32) / 255.0
    # VTK origin is bottom-left; keep bottom-left for vtkPNGWriter or flip as needed
    return arr, w, h


def _write_rgba_png(rgba_u8_bottom_up, out_path):
    h, w, _ = rgba_u8_bottom_up.shape
    vtk_img = vtk.vtkImageData()
    vtk_img.SetDimensions(w, h, 1)
    flat = np.ascontiguousarray(rgba_u8_bottom_up).reshape(-1, 4)
    vtk_arr = numpy_support.numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_arr.SetNumberOfComponents(4)
    vtk_img.GetPointData().SetScalars(vtk_arr)
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(out_path)
    writer.SetInputData(vtk_img)
    writer.Write()


def capture_transparent_png(ren_win, renderer, title_actor, out_path, scale=3):
    """
    Export a crisp, anti-aliased RGBA PNG with 100% transparent background using
    exact black/white difference matting (works reliably across all OpenGL drivers,
    even without hardware alpha bitplanes).
    """
    orig_bg = renderer.GetBackground()
    orig_hud_vis = title_actor.GetVisibility()
    title_actor.VisibilityOff()

    try:
        renderer.SetBackground(0.0, 0.0, 0.0)
        ren_win.Render()
        img_b, w, h = _grab_rgb_array(ren_win, scale=scale)

        renderer.SetBackground(1.0, 1.0, 1.0)
        ren_win.Render()
        img_w, _, _ = _grab_rgb_array(ren_win, scale=scale)

        # Difference matting: alpha = 1 - mean(img_w - img_b), rgb = img_b / alpha
        diff = np.clip(img_w - img_b, 0.0, 1.0)
        alpha = np.clip(1.0 - diff.mean(axis=2), 0.0, 1.0)
        rgb = np.zeros_like(img_b)
        mask = alpha > 1e-4
        rgb[mask] = np.clip(img_b[mask] / alpha[mask, None], 0.0, 1.0)

        rgba = np.dstack([rgb, alpha])
        rgba_u8 = np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)
        _write_rgba_png(rgba_u8, out_path)
    finally:
        renderer.SetBackground(*orig_bg)
        title_actor.SetVisibility(orig_hud_vis)
        ren_win.Render()


def _build_scene(poly, mesh_path, requested_array="auto", cmap_name="viridis", bg_name="white", show_colorbar=True, show_hud=True):
    arrays = list_scalar_arrays(poly)
    chosen = choose_array(arrays, requested_array)
    cmap_idx = COLORMAP_CYCLE.index(cmap_name) if cmap_name in COLORMAP_CYCLE else 0
    bg_idx = BG_ORDER.index(bg_name) if bg_name in BG_ORDER else 0

    state = {
        "arr_idx": arrays.index(chosen) if chosen in arrays else 0,
        "cmap_idx": cmap_idx,
        "bg_idx": bg_idx,
        "show_cb": bool(show_colorbar),
        "show_hud": bool(show_hud),
        "status_msg": "",
    }

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)

    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetNumberOfLabels(5)
    scalar_bar.SetWidth(0.08)
    scalar_bar.SetHeight(0.55)
    scalar_bar.SetPosition(0.89, 0.22)
    scalar_bar.SetVerticalTitleSeparation(12)
    scalar_bar.GetTitleTextProperty().BoldOn()
    scalar_bar.GetTitleTextProperty().ShadowOff()
    scalar_bar.GetLabelTextProperty().ShadowOff()

    title_actor = vtk.vtkTextActor()
    title_actor.GetTextProperty().SetFontSize(15)
    title_actor.GetTextProperty().ShadowOff()
    title_actor.SetPosition(16, 16)

    renderer = vtk.vtkRenderer()
    renderer.AddActor(actor)
    renderer.AddViewProp(scalar_bar)
    renderer.AddViewProp(title_actor)

    def apply_style():
        bg_key = BG_ORDER[state["bg_idx"] % len(BG_ORDER)]
        bg_rgb, fg_rgb = BACKGROUNDS[bg_key]
        renderer.SetBackground(*bg_rgb)
        title_actor.GetTextProperty().SetColor(*fg_rgb)
        scalar_bar.GetTitleTextProperty().SetColor(*fg_rgb)
        scalar_bar.GetLabelTextProperty().SetColor(*fg_rgb)

        cmap = COLORMAP_CYCLE[state["cmap_idx"] % len(COLORMAP_CYCLE)]
        if not arrays:
            mapper.ScalarVisibilityOff()
            scalar_bar.VisibilityOff()
            arr_label = "no scalars"
        else:
            loc, name = arrays[state["arr_idx"] % len(arrays)]
            arr = poly.GetCellData().GetArray(name) if loc == "cell" else poly.GetPointData().GetArray(name)
            lo, hi = robust_range(arr)
            lut = make_vtk_lut(cmap, lo, hi)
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
            scalar_bar.SetVisibility(1 if state["show_cb"] else 0)
            arr_label = f"{name} [{lo:.3g}, {hi:.3g}] ({cmap})"

        hud = (
            f"{os.path.basename(mesh_path)} | {arr_label}\n"
            f"[s] Save transparent PNG  [n/p] Array  [m] Colormap  [b] BG:{bg_key}  [c] Colorbar  [h] Hide HUD"
        )
        if state["status_msg"]:
            hud += f"\n{state['status_msg']}"
        title_actor.SetInput(hud)
        title_actor.SetVisibility(1 if state["show_hud"] else 0)

    apply_style()
    renderer.ResetCamera()
    return renderer, title_actor, scalar_bar, arrays, state, apply_style


def show_vtk_window(poly, mesh_path, requested_array="auto", cmap_name="viridis", bg_name="white",
                    export_dir="", export_scale=3, show_colorbar=True, show_hud=True):
    renderer, title_actor, scalar_bar, arrays, state, apply_style = _build_scene(
        poly, mesh_path, requested_array, cmap_name, bg_name, show_colorbar, show_hud
    )

    ren_win = vtk.vtkRenderWindow()
    ren_win.AddRenderer(renderer)
    ren_win.SetSize(1100, 820)
    ren_win.SetWindowName(f"Surface Morphometrics Viewer - {os.path.basename(mesh_path)}")

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(ren_win)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

    out_dir = export_dir if export_dir else os.path.dirname(os.path.abspath(mesh_path))
    os.makedirs(out_dir, exist_ok=True)
    export_counter = {"n": 0}

    def on_keypress(obj, event):
        key = obj.GetKeySym()
        if key in ("n", "N", "Right") and arrays:
            state["arr_idx"] = (state["arr_idx"] + 1) % len(arrays)
            state["status_msg"] = ""
            apply_style()
            ren_win.Render()
        elif key in ("p", "P", "Left") and arrays:
            state["arr_idx"] = (state["arr_idx"] - 1) % len(arrays)
            state["status_msg"] = ""
            apply_style()
            ren_win.Render()
        elif key in ("m", "M"):
            state["cmap_idx"] = (state["cmap_idx"] + 1) % len(COLORMAP_CYCLE)
            state["status_msg"] = ""
            apply_style()
            ren_win.Render()
        elif key in ("b", "B"):
            state["bg_idx"] = (state["bg_idx"] + 1) % len(BG_ORDER)
            state["status_msg"] = ""
            apply_style()
            ren_win.Render()
        elif key in ("c", "C"):
            state["show_cb"] = not state["show_cb"]
            apply_style()
            ren_win.Render()
        elif key in ("h", "H"):
            state["show_hud"] = not state["show_hud"]
            apply_style()
            ren_win.Render()
        elif key in ("s", "S"):
            export_counter["n"] += 1
            base = os.path.splitext(os.path.basename(mesh_path))[0]
            arr_name = arrays[state["arr_idx"] % len(arrays)][1] if arrays else "mesh"
            cmap = COLORMAP_CYCLE[state["cmap_idx"] % len(COLORMAP_CYCLE)]
            out_png = os.path.join(
                out_dir, f"{base}_{arr_name}_{cmap}_transparent_{export_counter['n']:02d}.png"
            )
            capture_transparent_png(ren_win, renderer, title_actor, out_png, scale=export_scale)
            print(f"[Exported transparent PNG] {out_png}", flush=True)
            state["status_msg"] = f"Saved transparent PNG -> {out_png}"
            apply_style()
            ren_win.Render()

    interactor.AddObserver("KeyPressEvent", on_keypress)
    interactor.Initialize()
    ren_win.Render()
    interactor.Start()


def render_headless_png(poly, mesh_path, out_png, requested_array="auto", cmap_name="viridis",
                        export_scale=2, show_colorbar=True):
    renderer, title_actor, scalar_bar, arrays, state, apply_style = _build_scene(
        poly, mesh_path, requested_array, cmap_name, "white", show_colorbar, show_hud=False
    )
    ren_win = vtk.vtkRenderWindow()
    ren_win.SetOffScreenRendering(1)
    ren_win.AddRenderer(renderer)
    ren_win.SetSize(1100, 820)
    capture_transparent_png(ren_win, renderer, title_actor, out_png, scale=export_scale)
    print(f"Exported transparent PNG -> {out_png}")


def main():
    parser = argparse.ArgumentParser(description="View or export Surface Morphometrics VTP/PLY meshes.")
    parser.add_argument("mesh", help="Path to .vtp, .ply, or .stl mesh file")
    parser.add_argument("--mode", choices=["vtk", "ply", "png", "list"], default="vtk")
    parser.add_argument("--array", default="auto", help="Scalar array name to color by (default: auto)")
    parser.add_argument("--cmap", default="viridis", help="Colormap name (default: viridis)")
    parser.add_argument("--bg", choices=["white", "dark", "black"], default="white",
                        help="Initial interactive viewport background (default: white; 's' always saves transparent PNG)")
    parser.add_argument("--no-colorbar", action="store_true", help="Start with scalar colorbar hidden")
    parser.add_argument("--no-hud", action="store_true", help="Start with HUD text hidden")
    parser.add_argument("--export-dir", default="", help="Directory for transparent PNG exports when pressing 's'")
    parser.add_argument("--export-scale", type=int, default=3, help="Resolution multiplier for PNG exports (default: 3)")
    parser.add_argument("--out", default="", help="Output path (required for --mode ply or --mode png)")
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
    if args.mode == "png":
        if not args.out:
            sys.exit("--out is required for --mode png")
        render_headless_png(
            poly, args.mesh, args.out, args.array, args.cmap,
            export_scale=args.export_scale, show_colorbar=not args.no_colorbar
        )
        return
    show_vtk_window(
        poly, args.mesh, args.array, args.cmap, bg_name=args.bg,
        export_dir=args.export_dir, export_scale=args.export_scale,
        show_colorbar=not args.no_colorbar, show_hud=not args.no_hud,
    )


if __name__ == "__main__":
    main()
