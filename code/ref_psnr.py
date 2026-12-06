#!/usr/bin/env python3
"""Measure the three numbers that matter, on the HELD-OUT TEST cameras:

    gt_psnr    : student render vs the real photograph      (what I have been reporting)
    ref_psnr   : student render vs the UNCOMPRESSED teacher's render   <-- the real deficit
    oracle     : teacher render vs the real photograph      (the ceiling for compression)

Rendering is done with the repo's render.py so the poses/intrinsics are the real
ones.  Both renders come out of the same camera list, so they are pixel aligned.
"""
import glob
import os
import subprocess
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image

W = "/mnt/home1/wyq/3dgs/gaussian-splatting-original"
EV = "/mnt/home1/wyq/nanogs-work/eval"
M = "/mnt/home1/wyq/3dgs/mpl_las/out"


def render_dir(model_dir, name, gpu="0"):
    out = f"{EV}/{name}"
    os.makedirs(f"{out}/point_cloud/iteration_30000", exist_ok=True)
    if not os.path.exists(f"{out}/cfg_args"):
        subprocess.run(["cp", f"{model_dir}/cfg_args", f"{out}/cfg_args"], check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    r = subprocess.run([sys.executable, "render.py", "-m", out, "--skip_train"],
                       cwd=W, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:])
        raise SystemExit(f"render failed for {name}")
    return f"{out}/test/ours_30000/renders"


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def compare(dir_a, dir_b):
    fa = sorted(glob.glob(f"{dir_a}/*.png"))
    fb = sorted(glob.glob(f"{dir_b}/*.png"))
    n = min(len(fa), len(fb))
    vals = []
    for i in range(n):
        a = np.asarray(Image.open(fa[i]).convert("RGB"), dtype=np.float32) / 255.0
        b = np.asarray(Image.open(fb[i]).convert("RGB"), dtype=np.float32) / 255.0
        if a.shape != b.shape:
            h = min(a.shape[0], b.shape[0]); w = min(a.shape[1], b.shape[1])
            a, b = a[:h, :w], b[:h, :w]
        vals.append(psnr(a, b))
    return float(np.mean(vals)), n


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson,truck,train,lego")
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    VD = {"room": "room_vanilla", "drjohnson": "drjohnson_vanilla",
          "truck": "truck_vanilla", "train": "tandt_train_vanilla",
          "lego": "lego_vanilla2"}
    print(f"{'scene':10s} {'n':>4s} {'oracle(teach,gt)':>17s} "
          f"{'gt_psnr(stud,gt)':>17s} {'ref_psnr(stud,teach)':>21s} "
          f"{'gap to teacher':>15s}")
    for sn in a.scenes.split(","):
        vd = VD[sn]
        # teacher: render the uncompressed model in its own dir
        teach_dir = render_dir(f"{M}/{vd}", f"teacher_{sn}", a.gpu)
        # student: M8 + ZGT v1 = the current best
        stud_ply = f"/mnt/home1/wyq/shortft/zgt_M8_{sn}/sh1000.ply"
        if not os.path.exists(stud_ply):
            print(f"{sn:10s} (no student {stud_ply})")
            continue
        sdir = f"{EV}/stud_{sn}_m8zgt"
        os.makedirs(f"{sdir}/point_cloud/iteration_30000", exist_ok=True)
        subprocess.run(["cp", f"{M}/{vd}/cfg_args", f"{sdir}/cfg_args"], check=True)
        subprocess.run(["cp", stud_ply, f"{sdir}/point_cloud/iteration_30000/point_cloud.ply"],
                       check=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
        subprocess.run([sys.executable, "render.py", "-m", sdir, "--skip_train"],
                       cwd=W, env=env, capture_output=True, text=True)
        stud_dir = f"{sdir}/test/ours_30000/renders"
        gt_dir = f"{M}/{vd}/test/ours_30000/gt" if os.path.isdir(f"{M}/{vd}/test/ours_30000/gt") else None
        ref, n = compare(stud_dir, teach_dir)
        if gt_dir:
            o, _ = compare(teach_dir, gt_dir)
            g, _ = compare(stud_dir, gt_dir)
        else:
            o = g = float("nan")
        print(f"{sn:10s} {n:4d} {o:17.4f} {g:17.4f} {ref:21.4f} {o-g:15.4f}")


if __name__ == "__main__":
    main()
