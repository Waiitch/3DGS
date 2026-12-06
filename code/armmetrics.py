#!/usr/bin/env python3
"""Full arm-metric table: training-side ref-PSNR@pool + evaluation-side ref-PSNR@fixed.

TWO ref-PSNR readings per arm, both teacher-relative (no GT anywhere):

  ref@pool    student render vs teacher render on THAT ARM'S OWN pool cameras
              (the views the distillation actually supervised).  Evaluated at
              step 0 (= the compressed input) and at step 1000 (= the saved
              sh1000.ply), so the pair "step0 -> step1000" is exactly what
              `ft_virtual_sh.py --refpsnr-n` prints, reconstructed retroactively
              from the artifacts instead of re-running 56 distillations.
              This is the TRAINING-side metric.

  ref@fixed   student vs teacher on a single deterministic 64-camera set per
              scene, identical for every arm, built from the union of the M8
              anchor pool, the v2 ring and the SDF ring.  This is the
              EVALUATION-side ref-PSNR: cross-arm comparable, and it is the only
              ref-PSNR that makes sense on `lego`, whose gt-PSNR is already
              saturated at the teacher ceiling (§38续: M0 gap 0.003 dB).

usage:
  armmetrics.py --arms /tmp/arms.txt --sub-pool 32 --sub-fixed 64
"""
import json
import math
import os
import sys
from argparse import ArgumentParser
from types import SimpleNamespace

import numpy as np
import torch

GS = "/mnt/home1/wyq/3dgs/gaussian-splatting-original"
if GS not in sys.path:
    sys.path.insert(0, GS)
from scene import GaussianModel                                     # noqa: E402
from gaussian_renderer import render                                # noqa: E402
from utils.graphics_utils import getProjectionMatrix                # noqa: E402
from arguments import PipelineParams                                # noqa: E402
from o2fast import load_attrs                                       # noqa: E402

ZN, ZF = 0.01, 100.0
M = "/mnt/home1/wyq/3dgs/mpl_las/out"
ND = "/mnt/home1/wyq/3dgs/data/nerf_synthetic"
VD = {"room": "room_vanilla", "drjohnson": "drjohnson_vanilla",
      "truck": "truck_vanilla", "train": "tandt_train_vanilla",
      "lego": "lego_vanilla2"}
WHITE = {"lego"}     # NeRF-Synthetic is white-background


def make_cam(c, dev):
    w2v = torch.tensor(c["w2v"], dtype=torch.float32, device=dev)
    wvt = w2v.transpose(0, 1).contiguous()
    fovx = 2.0 * math.atan(float(c["W"]) / (2.0 * float(c["fx"])))
    fovy = 2.0 * math.atan(float(c["H"]) / (2.0 * float(c["fy"])))
    proj = getProjectionMatrix(ZN, ZF, fovx, fovy).transpose(0, 1).to(dev)
    return SimpleNamespace(
        FoVx=fovx, FoVy=fovy,
        image_width=int(c["W"]), image_height=int(c["H"]),
        world_view_transform=wvt,
        full_proj_transform=wvt.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0),
        camera_center=wvt.inverse()[3, :3],
        image_name=str(c.get("name", "c")), original_image=None)


class FastGauss:
    """Attribute-only GaussianModel surface (x/y/z, opacity, scale, rot, SH)."""

    def __init__(self, ply, dev="cuda"):
        A = load_attrs(ply, verbose=False)
        self._xyz = A.xyz.to(dev)
        self._opacity = A.opacity.reshape(-1, 1).to(dev)
        self._scaling = A.scaling.to(dev)
        self._rotation = A.rotation.to(dev)
        self._features_dc = A.feats[:, :1, :].contiguous().to(dev)
        self._features_rest = A.feats[:, 1:, :].contiguous().to(dev)
        self.active_sh_degree = 3
        self.max_sh_degree = 3
        self._feats = A.feats.to(dev)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return self._opacity

    @property
    def get_scaling(self):
        return self._scaling

    @property
    def get_rotation(self):
        return self._rotation

    @property
    def get_features(self):
        return self._feats


def render_set(model, cams, pipe, bg):
    out = []
    with torch.no_grad():
        for c in cams:
            out.append(render(c, model, pipe, bg)["render"].detach())
    return out


def psnr_mean(imgs_a, imgs_b):
    vals = []
    for a, b in zip(imgs_a, imgs_b):
        mse = float(((a - b) ** 2).mean())
        vals.append(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    return float(np.mean(vals)) if vals else float("nan")


def build_fixed(sn, n=64):
    """Deterministic cross-arm view set (identical for every arm)."""
    path = f"/tmp/fixedviews_{sn}.json"
    if os.path.exists(path):
        return json.load(open(path))
    srcs = [f"/tmp/fin_{sn}.json", f"/tmp/ringfin_{sn}.json",
            f"/tmp/s3sdf_ringfin_{sn}.json"]
    if sn == "lego":
        srcs = ["/mnt/home1/wyq/nanogs-work/o2gpu5x/pools/lego_final_pinned.json"]
    pool, seen = [], set()
    for s in srcs:
        if not os.path.exists(s):
            continue
        for c in json.load(open(s)):
            w = c["w2v"]
            k = (round(float(c["C"][0]), 5), round(float(c["C"][1]), 5),
                 round(float(c["C"][2]), 5),
                 round(float(w[2][0]), 5), round(float(w[2][1]), 5),
                 round(float(w[2][2]), 5))
            if k in seen:
                continue
            seen.add(k)
            pool.append(c)
    if not pool:
        return []
    # normalise intrinsics to the scene's Final values (median of the anchor pool)
    base = json.load(open(f"/tmp/fin_{sn}.json")) if os.path.exists(
        f"/tmp/fin_{sn}.json") else pool
    fx = float(np.median([c["fx"] for c in base]))
    fy = float(np.median([c["fy"] for c in base]))
    W = float(np.median([c["W"] for c in base]))
    H = float(np.median([c["H"] for c in base]))
    for c in pool:
        c["fx"], c["fy"], c["W"], c["H"] = fx, fy, W, H
    step = max(1, len(pool) // n)
    sel = pool[::step][:n]
    json.dump(sel, open(path, "w"))
    print(f"  [fixed] {sn}: {len(pool)} candidates -> {len(sel)} views "
          f"{int(W)}x{int(H)} f={fx:.1f}", flush=True)
    return sel


def main():
    ap = ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--sub-pool", type=int, default=32)
    ap.add_argument("--sub-fixed", type=int, default=64)
    ap.add_argument("--scenes", default="")
    a = ap.parse_args()
    rows = []
    for line in open(a.arms):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sn, tag, pool = line.split("|")
        rows.append((sn, tag, pool))
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r[0], []).append(r)
    only = set(a.scenes.split(",")) - {""}
    _p = ArgumentParser(); _pp = PipelineParams(_p); _pa = _p.parse_args([])
    pipe = _pp.extract(_pa)
    dev = "cuda"
    print(f"{'scene':10s} {'tag':12s} {'refpool0':>9s} {'refpool1':>9s} "
          f"{'d_pool':>7s} {'reffix0':>9s} {'reffix1':>9s} {'d_fix':>7s}",
          flush=True)
    for sn, arms in by_scene.items():
        if only and sn not in only:
            continue
        vd = VD[sn]
        tply = f"{M}/{vd}/point_cloud/iteration_30000/point_cloud.ply"
        comp = f"/mnt/home1/wyq/nanogs-work/o2gpu5x/out/ab_{sn}.ply"
        bg = torch.tensor([1.0, 1.0, 1.0] if sn in WHITE else [0.0, 0.0, 0.0],
                          dtype=torch.float32, device=dev)
        teacher = FastGauss(tply, dev)
        compg = FastGauss(comp, dev)
        fixed = build_fixed(sn, a.sub_fixed)
        fixed_cams = [make_cam(c, dev) for c in fixed]
        t_fix = render_set(teacher, fixed_cams, pipe, bg)
        c_fix0 = render_set(compg, fixed_cams, pipe, bg)
        base_fix = psnr_mean(c_fix0, t_fix)
        del compg
        torch.cuda.empty_cache()
        cache = {}
        for (s2, tag, poolp) in arms:
            tagp = f"/mnt/home1/wyq/shortft/s2_{tag}_{sn}/sh1000.ply"
            if not os.path.exists(tagp):
                continue
            key = poolp
            if key not in cache:
                pj = json.load(open(poolp))
                st = max(1, len(pj) // a.sub_pool)
                sub = pj[::st][:a.sub_pool]
                pc = [make_cam(c, dev) for c in sub]
                t_pool = render_set(teacher, pc, pipe, bg)
                compg = FastGauss(comp, dev)
                c0 = render_set(compg, pc, pipe, bg)
                del compg
                torch.cuda.empty_cache()
                cache[key] = (pc, t_pool, psnr_mean(c0, t_pool))
                print(f"  [pool] {sn}/{os.path.basename(poolp)} "
                      f"n={len(sub)} step0={cache[key][2]:.4f}", flush=True)
            pc, t_pool, base_pool = cache[key]
            g = FastGauss(tagp, dev)
            rp1 = psnr_mean(render_set(g, pc, pipe, bg), t_pool)
            rf1 = psnr_mean(render_set(g, fixed_cams, pipe, bg), t_fix)
            del g
            torch.cuda.empty_cache()
            print(f"{sn:10s} {tag:12s} {base_pool:9.4f} {rp1:9.4f} "
                  f"{rp1-base_pool:+7.4f} {base_fix:9.4f} {rf1:9.4f} "
                  f"{rf1-base_fix:+7.4f}", flush=True)
        del teacher
        torch.cuda.empty_cache()
    print("ARMMETRICS_DONE")


if __name__ == "__main__":
    main()
