#!/usr/bin/env python3
"""gt-PSNR AND ref-PSNR on the ORIGINAL DATASET POSES.

Both numbers are measured on the SAME held-out real test cameras:

    oracle   : teacher render vs the real photograph      (compression ceiling)
    gt_psnr  : student render vs the real photograph
    ref_psnr : student render vs the UNCOMPRESSED teacher's render

Rendering goes through the repo's `render.py --skip_train`, so the poses and
intrinsics are the dataset's, **not** any virtual pool's.  This is the
evaluation-side counterpart to `ft_virtual_sh.py --refpsnr-n`, which monitors
ref-PSNR on the virtual pool cameras *during* training (no GT there).

usage:
  refgt_eval.py --scene truck \
      --arms RAND:/mnt/.../s2_d4base_truck/sh1000.ply,DOPTANCHOR:/mnt/.../s2_dopt4anc_truck/sh1000.ply
"""
import glob
import os
import subprocess
import sys
from argparse import ArgumentParser

import numpy as np
from PIL import Image

W = "/mnt/home1/wyq/3dgs/gaussian-splatting-original"
EV = "/mnt/home1/wyq/nanogs-work/eval"
M = "/mnt/home1/wyq/3dgs/mpl_las/out"
VD = {"room": "room_vanilla", "drjohnson": "drjohnson_vanilla",
      "truck": "truck_vanilla", "train": "tandt_train_vanilla",
      "lego": "lego_vanilla2", "playroom": "playroom_vanilla",
      "garden": "garden_vanilla", "bicycle": "bicycle_vanilla"}


def render_into(vanilla_dir, name, ply, gpu):
    """Render `ply` on the dataset's test split; returns the renders dir."""
    out = f"{EV}/{name}"
    os.makedirs(f"{out}/point_cloud/iteration_30000", exist_ok=True)
    subprocess.run(["cp", f"{vanilla_dir}/cfg_args", f"{out}/cfg_args"], check=True)
    subprocess.run(["cp", ply, f"{out}/point_cloud/iteration_30000/point_cloud.ply"],
                   check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               CUDA_DEVICE_ORDER="PCI_BUS_ID")
    r = subprocess.run([sys.executable, "render.py", "-m", out, "--skip_train"],
                       cwd=W, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-600:], r.stderr[-600:])
        raise SystemExit(f"render failed: {name}")
    return f"{out}/test/ours_30000/renders"


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def compare(dir_a, dir_b):
    fa = sorted(glob.glob(f"{dir_a}/*.png"))
    fb = sorted(glob.glob(f"{dir_b}/*.png"))
    n = min(len(fa), len(fb))
    if n == 0:
        return float("nan"), 0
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
    ap.add_argument("--scene", required=True)
    ap.add_argument("--arms", required=True,
                    help="TAG:ply[,TAG:ply ...]; use TAG=TEACHER for the teacher")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--reuse-teacher", action="store_true", default=True)
    a = ap.parse_args()
    sn = a.scene
    vd = VD[sn]
    vdir = f"{M}/{vd}"
    arms = []
    for item in a.arms.split(","):
        item = item.strip()
        if not item:
            continue
        tag, ply = item.split(":", 1)
        arms.append((tag.strip(), ply.strip()))

    print(f"### {sn}: gt/ref on DATASET test poses ({vd})", flush=True)
    teach = render_into(vdir, f"rgt_teacher_{sn}", f"{vdir}/point_cloud/iteration_30000/point_cloud.ply",
                        a.gpu)
    gt_dir = f"{vdir}/test/ours_30000/gt"
    if not os.path.isdir(gt_dir):
        gt_dir = f"{EV}/rgt_teacher_{sn}/test/ours_30000/gt"
    oracle, n = compare(teach, gt_dir)
    print(f"ORACLE|{sn}|teacher_vs_gt={oracle:.4f}|n={n}", flush=True)

    for tag, ply in arms:
        if not os.path.exists(ply):
            print(f"SKIP|{sn}|{tag}|missing {ply}", flush=True)
            continue
        sdir = render_into(vdir, f"rgt_{tag}_{sn}", ply, a.gpu)
        g, n2 = compare(sdir, gt_dir)
        rf, _ = compare(sdir, teach)
        print(f"ARM|{sn}|{tag}|gt_psnr={g:.4f}|ref_psnr={rf:.4f}|"
              f"oracle={oracle:.4f}|gt_minus_oracle={g-oracle:+.4f}|n={n2}",
              flush=True)


if __name__ == "__main__":
    main()
