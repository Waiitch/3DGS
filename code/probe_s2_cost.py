#!/usr/bin/env python3
"""Stage-0 cost breakdown probe (read-only; writes nothing to /tmp).

Measures the hot phases of the three pool-building scripts so that the
"10x speedup" work targets the real bottleneck instead of the assumed one.
"""
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/home1/wyq/3dgs/gaussian-splatting-original")
sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
from scene import GaussianModel                                  # noqa: E402
from probe_sh_triangulation import fib_dirs                      # noqa: E402
from utils.sh_utils import eval_sh                               # noqa: E402

M = "/mnt/home1/wyq/3dgs/mpl_las/out"
VD = {"room": "room_vanilla", "drjohnson": "drjohnson_vanilla",
      "truck": "truck_vanilla", "train": "tandt_train_vanilla",
      "lego": "lego_vanilla2"}


def tic():
    return time.perf_counter()


def lap(tag, t0, out):
    dt = time.perf_counter() - t0
    out.append((tag, dt))
    print(f"  {tag:44s} {dt:8.3f} s", flush=True)
    return time.perf_counter()


def main():
    sn = sys.argv[1] if len(sys.argv) > 1 else "truck"
    ply = f"{M}/{VD[sn]}/point_cloud/iteration_30000/point_cloud.ply"
    T = []
    t = tic()
    g = GaussianModel(3)
    g.load_ply(ply)
    t = lap("GaussianModel.load_ply", t, T)
    xyz = g.get_xyz.detach().cpu().numpy()
    op = g.get_opacity.detach().reshape(-1).cpu().numpy()
    sc = g.get_scaling.detach().cpu().numpy()
    q = g.get_rotation().detach().cpu().numpy() if callable(g.get_rotation) \
        else g.get_rotation.detach().cpu().numpy()
    sh = torch.cat([g._features_dc.detach(), g._features_rest.detach()], 1) \
        .transpose(1, 2).double().cpu().numpy()
    deg = int(round(math.sqrt(sh.shape[2]) - 1))
    t = lap("pull tensors to numpy", t, T)

    from scipy.spatial import cKDTree
    solid_mask = op > 0.3
    P = xyz[solid_mask]
    t = lap("solid mask (%d pts)" % len(P), t, T)
    tree = cKDTree(P)
    t = lap("cKDTree build (%d)" % len(P), t, T)
    d8, _ = tree.query(P, k=9)
    t = lap("cKDTree query k=9 (default workers)", t, T)
    d8b, _ = tree.query(P, k=9, workers=-1)
    t = lap("cKDTree query k=9 (workers=-1)", t, T)
    print(f"  [identical?] max|d8-d8b| = {np.abs(d8 - d8b).max():.3e}", flush=True)
    dp = d8[:, 1:].mean(1)
    keep = dp <= np.quantile(dp, 0.60)
    Pc = P[keep]
    t = lap("core select (60%% density) -> %d" % len(Pc), t, T)

    # histogram phase
    Sc = sc[solid_mask][keep]
    Qc = q[solid_mask][keep]
    SHc = sh[solid_mask][keep]
    smin, smid, smax = Sc.min(1), np.median(Sc, 1), Sc.max(1)
    flat = smin < 0.25 * smid
    def qmat(qq):
        w, x, y, z = qq[:, 0], qq[:, 1], qq[:, 2], qq[:, 3]
        R = np.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)
        return R.reshape(-1, 3, 3)
    Rc = qmat(Qc)
    thin = np.argmin(Sc, 1)
    nrm = Rc[np.arange(len(Rc)), :, thin]
    t = lap("normals", t, T)
    fg = fib_dirs(64).cpu().numpy()
    cos = nrm[flat] @ fg.T
    k = np.argmax(np.abs(cos), axis=1)
    t = lap("spherical histogram (fib 64)", t, T)
    dirs32 = fib_dirs(32).float()
    with torch.no_grad():
        B = torch.zeros(32, 16, device="cuda")
        cf = torch.zeros(1, 3, 16, device="cuda")
        for i in range(32):
            for j in range(16):
                cf.zero_(); cf[0, 0, j] = 1.0
                B[i, j] = eval_sh(deg, cf, dirs32[i:i + 1])[0, 0]
    t = lap("SH basis table 32x16 (loop)", t, T)

    # kmeans on the horizontal projection
    from scipy.cluster.vq import kmeans2
    e1 = np.array([1.0, 0.0, 0.0])
    gax = np.array([0.06, -0.98, -0.20]); gax /= np.linalg.norm(gax)
    e1 = e1 - (e1 @ gax) * gax; e1 /= np.linalg.norm(e1)
    e2 = np.cross(gax, e1)
    xy = np.stack([Pc @ e1, Pc @ e2], 1)
    cen, _ = kmeans2(xy, 12, minit="++", seed=0)
    t = lap("kmeans2 gaze centres", t, T)

    # 519-camera python projection (filter_views_alpha style)
    pool = json.load(open(f"/tmp/s2_ring2d_{sn}.json")) if sn else []
    all_sel = np.nonzero(op > 0.05)[0]
    Pfull = torch.as_tensor(xyz[all_sel], device="cuda").float()
    Afull = torch.as_tensor(op[all_sel], device="cuda").float()
    t = lap("Pfull/Afull build (%d)" % len(Pfull), t, T)
    Wp, Hp = 160, 120
    import time as _t
    tt = _t.perf_counter()
    for c in pool:
        Wm = torch.as_tensor(c["w2v"], dtype=torch.float32, device="cuda")
        R, tr = Wm[:3, :3], Wm[:3, 3]
        fx = float(c["fx"]) * (Wp / float(c["W"]))
        fy = float(c["fy"]) * (Hp / float(c["H"]))
        Vf = Pfull @ R.T + tr
        Zf = Vf[:, 2]
        ok = Zf > 1e-3
        uu = fx * Vf[:, 0] / Zf.clamp_min(1e-6) + 0.5 * Wp
        vv = fy * Vf[:, 1] / Zf.clamp_min(1e-6) + 0.5 * Hp
        ok = ok & (uu >= 0) & (uu < Wp) & (vv >= 0) & (vv < Hp)
        ii = torch.nonzero(ok).flatten()
        if ii.numel() < 16:
            continue
        pix = (vv[ii].long() * int(Wp) + uu[ii].long()).clamp(0, Wp * Hp - 1)
        acc = torch.zeros(Wp * Hp, device="cuda")
        acc.scatter_add_(0, pix, Afull[ii])
        _ = float((acc > 0.9).float().mean())
    torch.cuda.synchronize()
    t = lap("python-projection coverage loop (%d cams)" % len(pool), t, T)
    print("\nSUM of measured phases: %.3f s" % sum(x[1] for x in T))


if __name__ == "__main__":
    main()
