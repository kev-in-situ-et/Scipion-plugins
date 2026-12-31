#!/usr/bin/env python3
"""
EasyMode Iso Denoiser & Noise2Noise Tomogram Restorer
Supports:
  - iso_direct: Deep DeWedge / IsoNet-style isotropic missing wedge restoration (10 A isotropic)
  - ddw_direct: Deep DeWedge direct isotropic restoration
  - n2n_direct: Noise2Noise 3D contrast enhancement and denoising

Runs each tomogram in an isolated worker subprocess so 100% of TensorFlow/C++ heap
and GPU memory is reclaimed by the OS after every single tomogram, preventing OOM kills
on large multi-tomogram datasets.
"""

import os
import sys
import time
import argparse
import subprocess
import numpy as np
import mrcfile

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def parse_args():
    parser = argparse.ArgumentParser(description="EasyMode Iso Denoiser & Tomogram Restorer")
    parser.add_argument("--model", type=str, default="iso_direct",
                        choices=["iso_direct", "ddw_direct", "n2n_direct"],
                        help="Denoising / restoration model to use (default: iso_direct)")
    parser.add_argument("--input-list", type=str, default="",
                        help="Path to .txt file listing input tomogram paths (one per line)")
    parser.add_argument("--single-tomo", type=str, default="",
                        help="Internal worker flag: process a single tomogram path and exit")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory to save restored/denoised MRC volumes")
    parser.add_argument("--batch", type=int, default=2,
                        help="Batch size for 128x128x128 subvolume patches (default: 2)")
    parser.add_argument("--tta", type=int, default=1,
                        help="Test-time augmentation factor (1-16, default: 1)")
    parser.add_argument("--iter", type=int, default=1,
                        help="Number of restoration/denoising iterations (default: 1)")
    parser.add_argument("--gpu", type=str, default="0",
                        help="GPU device ID (e.g. '0')")
    parser.add_argument("--apix", type=float, default=0.0,
                        help="Override output voxel size in Angstrom (0.0 keeps input voxel size)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing output files")
    return parser.parse_args()


def setup_gpu(gpu_id):
    gpu_str = str(gpu_id).strip() if gpu_id is not None else ""
    if gpu_str.lower() in ("-1", "cpu", "none", ""):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str
    import tensorflow as tf
    for device in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except Exception:
            pass
    return tf


def _denoise_volume_streaming(volume, model, batch_size=2, patch_size=128, overlap=16, chunk_tiles=16):
    """
    Memory-safe streaming equivalent of easymode.n2n.inference._denoise_tomogram_instance.
    Mathematically identical to tile_volume -> model.predict -> detile_volume, but processes
    tiles in small chunks directly into the output array (~8 GB peak RAM on Bin 3 instead of ~55 GB).
    """
    import gc
    import tensorflow as tf

    d, h, w = volume.shape
    stride = patch_size - 2 * overlap
    z_boxes = max(1, (d + stride - 1) // stride)
    y_boxes = max(1, (h + stride - 1) // stride)
    x_boxes = max(1, (w + stride - 1) // stride)
    total_tiles = z_boxes * y_boxes * x_boxes

    output_volume = np.zeros((d, h, w), dtype=np.float32)

    coords = []
    for z_idx in range(z_boxes):
        for y_idx in range(y_boxes):
            for x_idx in range(x_boxes):
                coords.append((z_idx * stride, y_idx * stride, x_idx * stride))

    t_start = time.time()
    for start in range(0, total_tiles, chunk_tiles):
        batch_coords = coords[start:start + chunk_tiles]
        k = len(batch_coords)
        buf = np.zeros((k, patch_size, patch_size, patch_size, 1), dtype=np.float32)

        for bi, (z_pos, y_pos, x_pos) in enumerate(batch_coords):
            z_start = z_pos - overlap
            y_start = y_pos - overlap
            x_start = x_pos - overlap

            vz0, vz1 = max(0, z_start), min(d, z_start + patch_size)
            vy0, vy1 = max(0, y_start), min(h, y_start + patch_size)
            vx0, vx1 = max(0, x_start), min(w, x_start + patch_size)

            tz0, ty0, tx0 = vz0 - z_start, vy0 - y_start, vx0 - x_start
            ext = volume[vz0:vz1, vy0:vy1, vx0:vx1]
            buf[bi, tz0:tz0 + ext.shape[0], ty0:ty0 + ext.shape[1], tx0:tx0 + ext.shape[2], 0] = ext

        # Run inference in micro-batches directly to avoid Keras predict() host RAM buildup
        preds = np.empty_like(buf)
        cur_bs = max(1, int(batch_size))
        for mb in range(0, k, cur_bs):
            sub = buf[mb:mb + cur_bs]
            try:
                preds[mb:mb + cur_bs] = model(sub, training=False).numpy()
            except tf.errors.ResourceExhaustedError:
                cur_bs = 1
                for j in range(sub.shape[0]):
                    preds[mb + j:mb + j + 1] = model(sub[j:j + 1], training=False).numpy()

        for bi, (z_pos, y_pos, x_pos) in enumerate(batch_coords):
            center = preds[bi, overlap:overlap + stride, overlap:overlap + stride, overlap:overlap + stride, 0]
            z_end = min(z_pos + stride, d)
            y_end = min(y_pos + stride, h)
            x_end = min(x_pos + stride, w)
            output_volume[z_pos:z_end, y_pos:y_end, x_pos:x_end] = center[:z_end - z_pos, :y_end - y_pos, :x_end - x_pos]

        del buf, preds
        done = start + k
        if done == total_tiles or (done % max(chunk_tiles * 8, 128) == 0):
            dt = time.time() - t_start
            eta = dt / done * (total_tiles - done)
            print(f"    Streaming tiles: {done}/{total_tiles} ({100.0*done/total_tiles:.1f}%) | elapsed={dt:.0f}s | ETA={eta:.0f}s", flush=True)

    gc.collect()
    return output_volume


def denoise_tomogram_streaming(model, tomogram_path, tta=1, batch_size=2, iterations=1):
    """Low-RAM drop-in replacement for easymode.n2n.inference.denoise_tomogram."""
    import gc
    with mrcfile.open(tomogram_path, mode='r', permissive=True) as m_in:
        raw = np.array(m_in.data, dtype=np.float32)
    volume = np.pad(raw, pad_width=16, mode='reflect')
    del raw
    gc.collect()

    k_xy = [0, 2, 2, 0, 1, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 3]
    k_fx = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    k_yz = [0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1]

    for _ in range(iterations):
        mean_v = float(np.mean(volume))
        std_v = float(np.std(volume)) + 1e-6
        volume -= mean_v
        volume /= std_v

        if tta == 1:
            out = _denoise_volume_streaming(volume, model, batch_size=batch_size)
            del volume
            gc.collect()
            volume = out
        else:
            acc = np.zeros_like(volume, dtype=np.float32)
            for j in range(tta):
                tta_vol = np.rot90(volume, k=k_xy[j], axes=(1, 2))
                if k_fx[j]:
                    tta_vol = np.flip(tta_vol, axis=1)
                tta_vol = np.rot90(tta_vol, k=2 * k_yz[j], axes=(0, 1))
                den = _denoise_volume_streaming(np.ascontiguousarray(tta_vol), model, batch_size=batch_size)
                del tta_vol
                den = np.rot90(den, k=-2 * k_yz[j], axes=(0, 1))
                if k_fx[j]:
                    den = np.flip(den, axis=1)
                den = np.rot90(den, k=-k_xy[j], axes=(1, 2))
                acc += den
                del den
                gc.collect()
            acc /= float(tta)
            del volume
            gc.collect()
            volume = acc

    result = np.ascontiguousarray(volume[16:-16, 16:-16, 16:-16])
    del volume
    gc.collect()
    return result


def run_single_tomo_worker(args):
    """Isolated worker process: loads model, denoises 1 tomogram with streaming RAM safety, writes MRC, and exits cleanly."""
    tomo_path = args.single_tomo
    tomo_base = os.path.splitext(os.path.basename(tomo_path))[0]
    out_file = os.path.join(args.output_dir, f"{tomo_base}.mrc")
    tmp_file = os.path.join(args.output_dir, f".{tomo_base}.mrc.tmp")

    tf = setup_gpu(args.gpu)
    from easymode.core.distribution import get_model
    model_path, _ = get_model(args.model)
    if model_path is None or not os.path.exists(model_path):
        print(f"Error: Could not retrieve weights for model '{args.model}'.", file=sys.stderr, flush=True)
        sys.exit(1)

    from easymode.n2n.model import create
    model = create()
    _ = model(tf.zeros((1, 128, 128, 128, 1)))
    model.load_weights(model_path)

    orig_voxel_size = (10.0, 10.0, 10.0)
    try:
        with mrcfile.open(tomo_path, mode='r', permissive=True) as m_in:
            if m_in.voxel_size is not None:
                orig_voxel_size = (float(m_in.voxel_size.z), float(m_in.voxel_size.y), float(m_in.voxel_size.x))
    except Exception as e:
        print(f"Warning: Could not read voxel size from {tomo_path}: {e}", flush=True)

    out_voxel_size = (args.apix, args.apix, args.apix) if args.apix > 0.0 else orig_voxel_size

    restored_data = denoise_tomogram_streaming(
        model=model,
        tomogram_path=tomo_path,
        tta=args.tta,
        batch_size=args.batch,
        iterations=args.iter
    )

    with mrcfile.new(tmp_file, overwrite=True) as m_out:
        m_out.set_data(restored_data.astype(np.float32))
        m_out.voxel_size = out_voxel_size
        m_out.update_header_stats()

    os.replace(tmp_file, out_file)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # If invoked as a single-tomogram worker subprocess, run and exit immediately to release all RAM
    if args.single_tomo:
        run_single_tomo_worker(args)
        return

    print(f"=== EasyMode Iso Denoiser / Restorer (Isolated Memory-Safe Mode) ===", flush=True)
    print(f"Model: {args.model}", flush=True)
    print(f"GPU: {args.gpu} | Batch: {args.batch} | TTA: {args.tta} | Iterations: {args.iter}", flush=True)
    print(f"Output Directory: {args.output_dir}", flush=True)

    if not os.path.exists(args.input_list):
        print(f"Error: Input list file not found: {args.input_list}", file=sys.stderr, flush=True)
        sys.exit(1)

    with open(args.input_list, 'r') as f:
        tomo_paths = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]

    if not tomo_paths:
        print("Error: No tomogram paths found in input list file.", file=sys.stderr, flush=True)
        sys.exit(1)

    total_tomos = len(tomo_paths)
    print(f"Found {total_tomos} tomogram(s) in input list.", flush=True)

    start_all = time.time()
    processed_count = 0

    for idx, tomo_path in enumerate(tomo_paths, start=1):
        tomo_base = os.path.splitext(os.path.basename(tomo_path))[0]
        out_file = os.path.join(args.output_dir, f"{tomo_base}.mrc")

        # Always preserve valid completed tomograms (> 500 MB) so resumable runs never redo finished work
        if os.path.exists(out_file) and os.path.getsize(out_file) > 500 * 1024 * 1024:
            print(f"[{idx}/{total_tomos}] Completed output already exists, skipping: {os.path.basename(out_file)}", flush=True)
            continue

        print(f"[{idx}/{total_tomos}] Processing: {os.path.basename(tomo_path)}...", flush=True)
        t0 = time.time()

        worker_cmd = [
            sys.executable, "-u", os.path.abspath(__file__),
            "--model", str(args.model),
            "--single-tomo", tomo_path,
            "--output-dir", args.output_dir,
            "--batch", str(args.batch),
            "--tta", str(args.tta),
            "--iter", str(args.iter),
            "--gpu", str(args.gpu),
            "--apix", str(args.apix),
        ]

        ret = subprocess.run(worker_cmd)
        if ret.returncode != 0:
            print(f"[{idx}/{total_tomos}] ERROR: Worker exited with code {ret.returncode} on {tomo_path}", file=sys.stderr, flush=True)
            sys.exit(ret.returncode)

        processed_count += 1
        elapsed = time.time() - t0
        avg_time = (time.time() - start_all) / max(1, processed_count)
        rem_tomos = sum(
            1 for p in tomo_paths[idx:]
            if not (os.path.exists(os.path.join(args.output_dir, f"{os.path.splitext(os.path.basename(p))[0]}.mrc"))
                    and os.path.getsize(os.path.join(args.output_dir, f"{os.path.splitext(os.path.basename(p))[0]}.mrc")) > 500 * 1024 * 1024)
        )
        rem_sec = int(avg_time * rem_tomos)
        eta_str = f"{rem_sec // 3600:02d}:{(rem_sec % 3600) // 60:02d}:{rem_sec % 60:02d}"
        print(f"[{idx}/{total_tomos}] Finished: {os.path.basename(out_file)} ({elapsed:.1f}s, Remaining: {rem_tomos}, ETA: {eta_str})", flush=True)

    total_time = time.time() - start_all
    print(f"=== EasyMode Iso Denoiser / Restorer completed all {total_tomos} tomograms in {total_time:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
