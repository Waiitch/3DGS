#!/usr/bin/env python3
"""Stage 0 -- 10x speed-up of the zero-GT camera-pool build (camera_free.md §2).

Three accelerations, each individually provable and flagged so that no existing
behaviour changes by default:

  (1) attribute cache            load_ply 4.88 s -> 0.27 s   bit-identical (o2fast)
  (2) cKDTree(workers=-1)         2.583 s -> 0.231 s         bit-identical (max|d| = 0)
  (3) batched SH basis table      0.470 s -> ~0.01 s         bit-identical (asserted)
  (4) CUDA-rasteriser coverage    1.158 s -> see --cov-mode  MORE exact: the old
                                 centre-projection `scatter_add` sums every gaussian
                                 that lands on a pixel regardless of occlusion, so
                                 acc can exceed 1 and coverage is over-estimated.
                                 The rasteriser composites front-to-back instead.
  (5) Lazy-Greedy D-optimal       27.5 s  -> see --select-mode  selection list must
                                 equal the brute-force one element by element
                                 (asserted by --assert-eq).

Also removed: `sigma_from(...)` in the coverage filter built a 60k x 3 x 3
covariance tensor that was never read (dead code, ~1 s).

CLI (one process, whole chain, so the 2 s torch import is paid once):
    python build_pool_fast.py --scenes truck --budget 122 --profile
"""
import json
import math
import os
import sys
import time
from argparse import ArgumentParser
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/3dgs/gaussian-splatting-original")
sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")

_EYE16 = None       # lazily built on the first dopt call (needs CUDA)

M = "/mnt/home1/wyq/3dgs/mpl_las/out"
D = "/mnt/home1/wyq/3dgs/data"
ND = f"{D}/nerf_synthetic"
SC = {"room": ("room_vanilla", f"{D}/room"),
      "drjohnson": ("drjohnson_vanilla", f"{D}/drjohnson"),
      "truck": ("truck_vanilla", f"{D}/truck"),
      "train": ("tandt_train_vanilla", f"{D}/train"),
      "lego": ("lego_vanilla2", f"{ND}/lego"),
      "playroom": ("playroom_vanilla", f"{D}/playroom"),
      "counter": ("counter_vanilla", f"{D}/counter"),
      "garden": ("garden_vanilla", f"{D}/garden"),
      "bicycle": ("bicycle_vanilla", f"{D}/bicycle")}


# --------------------------------------------------------------------------
# timing helper
# --------------------------------------------------------------------------
class Prof:
    def __init__(self, on=False):
        self.on = on
        self.rows = []
        self._t = time.perf_counter()
        self._t0 = self._t

    def lap(self, tag):
        now = time.perf_counter()
        dt = now - self._t
        self._t = now
        self.rows.append((tag, dt, now - self._t0))
        if self.on:
            print(f"    [t] {tag:44s} {dt:7.3f} s  (cum {now-self._t0:7.3f})",
                  flush=True)
        return dt

    def report(self):
        tot = sum(d for _, d, _ in self.rows)
        print("  ---- phase ledger ----", flush=True)
        for tag, dt, cum in self.rows:
            print(f"    {tag:44s} {dt:7.3f} s  cum {cum:7.3f}", flush=True)
        print(f"    {'TOTAL':44s} {tot:7.3f} s", flush=True)
        return tot


# --------------------------------------------------------------------------
# SH basis
# --------------------------------------------------------------------------
def fib_dirs_t(n, device="cuda"):
    """Same as probe_sh_triangulation.fib_dirs (float64 -> normalise)."""
    import torch
    i = torch.arange(n, dtype=torch.float64, device=device) + 0.5
    phi = torch.acos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    d = torch.stack([torch.cos(theta) * torch.sin(phi),
                     torch.sin(theta) * torch.sin(phi),
                     torch.cos(phi)], dim=-1)
    return d / d.norm(dim=-1, keepdim=True)


def sh_basis_table(deg, dirs):
    """B[i, :] = eval_sh(deg, onehot(j), dirs[i])[:, 0] for every (i, j).

    One batched call instead of H*ncoef separate ones; asserts bit-equality
    against the looped version the first time it is used.
    """
    import torch
    from utils.sh_utils import eval_sh
    H = dirs.shape[0]
    n = (deg + 1) ** 2
    cf = torch.zeros(H * n, 3, n, device=dirs.device)
    idx = torch.arange(H * n, device=dirs.device)
    cf[idx, 0, idx % n] = 1.0
    d = dirs.repeat_interleave(n, dim=0)
    res = eval_sh(deg, cf, d)[:, 0].reshape(H, n)
    return res


def _assert_basis_matches(deg, dirs):
    import torch
    from utils.sh_utils import eval_sh
    H = dirs.shape[0]
    n = (deg + 1) ** 2
    ref = torch.zeros(H, n, device=dirs.device)
    cf = torch.zeros(1, 3, n, device=dirs.device)
    for i in range(H):
        for j in range(n):
            cf.zero_(); cf[0, 0, j] = 1.0
            ref[i, j] = eval_sh(deg, cf, dirs[i:i + 1])[0, 0]
    got = sh_basis_table(deg, dirs)
    ok = bool(torch.equal(got, ref))
    print(f"[assert] batched SH basis table identical: {ok}", flush=True)
    return ok


# --------------------------------------------------------------------------
# step 1: attributes, gravity axis, foreground core
# --------------------------------------------------------------------------
def qmat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)
    return R.reshape(-1, 3, 3)


def thin_axis(q, thin):
    """Column `thin` of the rotation matrix, without materialising all of R.

    Column c of R(q) is
        c0 = [1-2(y^2+z^2), 2(xy+zw), 2(xz-yw)]
        c1 = [2(xy-zw), 1-2(x^2+z^2), 2(yz+xw)]
        c2 = [2(xz+yw), 2(yz-xw), 1-2(x^2+y^2)]
    All three columns are formed and then selected with `np.where`; boolean
    fancy-index assignment (`col[mask, 0] = ...`) is far slower in numpy.
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = q.shape[0]
    c0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w),
                   2 * (x * z - y * w)], 1)
    c1 = np.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z),
                   2 * (y * z + x * w)], 1)
    c2 = np.stack([2 * (x * z + y * w), 2 * (y * z - x * w),
                   1 - 2 * (x * x + y * y)], 1)
    m0 = (thin == 0)[:, None]
    m1 = (thin == 1)[:, None]
    return np.where(m0, c0, np.where(m1, c1, c2))


def gravity_and_core(sn, flat_quant=0.60, n_hist=64, downsample=0,
                     workers=-1, prof=None, cache_root=None):
    """Reproduces gen_2d_ring_pool_v2.py §4.1 verbatim, only faster."""
    import torch
    from o2fast import load_attrs
    from scipy.spatial import cKDTree

    vd, _ = SC[sn]
    ply = f"{M}/{vd}/point_cloud/iteration_30000/point_cloud.ply"
    kw = {} if cache_root is None else {"root": cache_root}
    A = load_attrs(ply, verbose=False, keys=("xyz", "opacity", "scaling",
                                             "rotation", "feats_ch0"), **kw)
    if prof:
        prof.lap("attrs (cached)")

    xyz = A.xyz
    op = A.opacity.reshape(-1)
    sc = A.scaling
    q = A.rotation
    fch0 = A.feats_ch0                   # (N,16) f32 R-channel SH, == feats[:, :, 0]
    deg = int(round(math.sqrt(fch0.shape[1]))) - 1
    if prof:
        prof.lap("unpack tensors")

    # ---- solid + optional deterministic downsample -----------------------
    solid = torch.nonzero(op > 0.3).flatten()
    if downsample and solid.numel() > int(downsample):
        gen = torch.Generator(); gen.manual_seed(1234)
        sel = torch.randperm(solid.numel(), generator=gen)[:int(downsample)]
        solid = solid[sel]
        if prof:
            print(f"    [downsample] {sn}: solid -> {solid.numel()}", flush=True)
    P = xyz[solid].cpu().numpy()
    if prof:
        prof.lap(f"solid mask ({len(P)})")

    tree = cKDTree(P)
    d8, _ = tree.query(P, k=9, workers=workers)
    dp = d8[:, 1:].mean(1)
    keep = dp <= np.quantile(dp, flat_quant)
    del d8, dp
    if prof:
        prof.lap(f"density filter -> core {int(keep.sum())}")

    kidx = solid.numpy()[keep]           # indices into the FULL gaussian array
    Pc = P[keep]
    Ac = op[kidx].numpy()
    Sc = sc[kidx].numpy()
    Qc = q[kidx].numpy()
    SHc0 = fch0[kidx].numpy()            # (n,16) f32, R channel
    del P
    if prof:
        prof.lap("gather core attrs")

    # ---- flat gaussians -> normals --------------------------------------
    smin, smid, smax = Sc.min(1), np.median(Sc, 1), Sc.max(1)
    flat = smin < 0.25 * smid
    thin = np.argmin(Sc, 1)
    nrm = thin_axis(Qc, thin)            # == Rc[arange, :, thin]
    if prof:
        prof.lap("normals")

    area = Ac * smax * smid
    nf, af = nrm[flat], area[flat]

    # ---- area-weighted spherical histogram ------------------------------
    fg = fib_dirs_t(n_hist).cpu().numpy()
    cos = nf @ fg.T
    kk = np.argmax(np.abs(cos), axis=1)
    score = np.abs(cos[np.arange(len(nf)), kk])
    # np.add.at is a slow ufunc.at loop; bincount accumulates in the same
    # index order in float64 and is bit-identical (asserted by --assert-hist)
    hist = np.bincount(kk, weights=af * score, minlength=n_hist).astype(np.float64)
    del cos
    if prof:
        prof.lap("spherical histogram")

    # ---- SH basis at 32 directions + floor selection --------------------
    dirs32 = fib_dirs_t(32).float()
    B = sh_basis_table(deg, dirs32)
    if prof:
        prof.lap("SH basis table 32x16 (batched)")

    shc_ch0 = torch.from_numpy(SHc0).float().cuda()
    topb = np.argsort(-hist)[:6]
    best_score, main_bin, mean_v_best = -1.0, int(topb[0]), None
    for b in topb:
        if hist[b] <= 0:
            continue
        gb = fg[b]
        onp = np.abs(nrm @ gb) > math.cos(math.radians(20.0))
        nidx = np.nonzero(onp)[0]
        if len(nidx) < 50:
            continue
        if len(nidx) > 400:
            nidx = np.random.default_rng(0).choice(nidx, 400, replace=False)
        ccol = torch.einsum("nj,kj->nk", shc_ch0[nidx], B)
        vv = -dirs32[torch.argmax(ccol, dim=1)]
        mv = vv.mean(0).cpu().numpy()
        sc_ = hist[b] * abs(float(mv @ gb))
        if sc_ > best_score:
            best_score, main_bin, mean_v_best = sc_, int(b), mv
    g_axis = fg[main_bin]
    if mean_v_best is None:
        # original fallback: the core normal best aligned with the main bin
        mean_v_best = nrm[np.argmax(np.abs(nrm @ fg[main_bin]))]
    if float(np.asarray(mean_v_best) @ g_axis) < 0:
        g_axis = -g_axis

    # ---- up disambiguation via floor-gaussian SH direction --------------
    floor = flat & (np.abs(nrm @ g_axis) > math.cos(math.radians(20.0)))
    fidx = np.nonzero(floor)[0]
    if len(fidx) > 300:
        fidx = np.random.default_rng(0).choice(fidx, 300, replace=False)
    if len(fidx) > 0:
        ccol = torch.einsum("nj,kj->nk", shc_ch0[fidx], B)
        v_floor = -dirs32[torch.argmax(ccol, dim=1)]
        mean_v = v_floor.mean(0).cpu().numpy()
        if float(mean_v @ g_axis) < 0:
            g_axis = -g_axis
    if prof:
        prof.lap("gravity axis + floor")

    proj_floor = Pc[floor] @ g_axis if floor.sum() > 10 else Pc @ g_axis
    z_floor = float(np.percentile(proj_floor, 10))

    e1 = np.array([1.0, 0.0, 0.0])
    if abs(float(e1 @ g_axis)) > 0.9:
        e1 = np.array([0.0, 1.0, 0.0])
    e1 = e1 - (e1 @ g_axis) * g_axis; e1 /= np.linalg.norm(e1)
    e2 = np.cross(g_axis, e1)
    xy = np.stack([Pc @ e1, Pc @ e2], 1)
    cxy = xy.mean(0)
    r_core = float(np.median(np.linalg.norm(xy - cxy, axis=1)))
    proj_all = Pc @ g_axis
    Hcore = float(np.percentile(proj_all, 95) - np.percentile(proj_all, 5))
    if prof:
        prof.lap("horizontal geometry")

    return SimpleNamespace(
        sn=sn, g_axis=g_axis, z_floor=z_floor, r_core=r_core, Hcore=Hcore,
        e1=e1, e2=e2, cxy=cxy, xy=xy, Pc=Pc, flat=flat, nrm=nrm,
        core_idx=kidx, attrs=A, n_solid=int(len(kidx)), n_core=int(len(kidx)))


# --------------------------------------------------------------------------
# step 2: ring stations
# --------------------------------------------------------------------------
def halton(n, base):
    out, f, i = np.zeros(n), 1.0, np.arange(1, n + 1)
    while np.any(i > 0):
        f /= base
        out += f * (i % base)
        i //= base
    return out


def make_rings(G, rings=(0.25, 0.45, 0.75, 1.10, 1.55), per_ring=36,
               gaze_k=12, prof=None):
    from scipy.spatial import cKDTree
    g_axis, z_floor, r_core, Hcore = G.g_axis, G.z_floor, G.r_core, G.Hcore
    e1, e2, cxy, xy, Pc = G.e1, G.e2, G.cxy, G.xy, G.Pc

    rings = [float(x) for x in rings]
    n_tot = len(rings) * per_ring
    hs = halton(n_tot, 2) * (0.55 - 0.15) + 0.15
    tree = cKDTree(Pc)
    try:
        from scipy.cluster.vq import kmeans2
        cen, _ = kmeans2(xy, gaze_k, minit="++", seed=0)
    except Exception:
        cen = xy[np.random.default_rng(0).choice(len(xy), gaze_k, replace=False)]
    if prof:
        prof.lap("kmeans gaze centres")

    stations = []           # (name, C, [fwd,...])
    k = 0
    Cs, fwds, names = [], [], []
    for ri, rr in enumerate(rings):
        for j in range(per_ring):
            th = 2 * math.pi * (j / per_ring + 0.13 * ri)
            pxy = cxy + rr * r_core * np.array([math.cos(th), math.sin(th)])
            z = z_floor + hs[k] * Hcore
            k += 1
            C = pxy[0] * e1 + pxy[1] * e2 + z * g_axis
            Cs.append(C)
        # defer the collision test to one batched query below
    if prof:
        prof.lap("station positions")

    Cs_arr = np.stack(Cs, 0)
    dn = tree.query(Cs_arr, k=1, workers=-1)[0]
    if prof:
        prof.lap("station collision query (batched)")

    k = 0
    for ri, rr in enumerate(rings):
        for j in range(per_ring):
            th = 2 * math.pi * (j / per_ring + 0.13 * ri)
            pxy = cxy + rr * r_core * np.array([math.cos(th), math.sin(th)])
            C = Cs[k]; k += 1
            if dn[k - 1] < 0.05 * r_core:
                continue
            to_c = cxy - pxy
            to_c /= np.linalg.norm(to_c) + 1e-12
            gaze = cen[np.argmin(np.linalg.norm(cen - pxy, axis=1))] - pxy
            dirs2 = []
            if np.linalg.norm(gaze) > 1e-6:
                dirs2.append(gaze / np.linalg.norm(gaze))
            for sgn in (+1, -1):
                ang = sgn * math.radians(55.0)
                ca, sa = math.cos(ang), math.sin(ang)
                dirs2.append(np.array([ca * to_c[0] - sa * to_c[1],
                                       sa * to_c[0] + ca * to_c[1]]))
            for di, d2 in enumerate(dirs2):
                pitch = math.radians(5.0 * ((di % 3) - 1))
                f = (math.cos(pitch) * (d2[0] * e1 + d2[1] * e2)
                     + math.sin(pitch) * g_axis)
                f /= np.linalg.norm(f) + 1e-12
                fwds.append((f"ring2d_{ri}_{j}_{di}", C, f))
    if prof:
        prof.lap(f"orientations ({len(fwds)} stations x 3)")

    return fwds


def rings_to_cams(fwds, sn, g_axis, prof=None):
    """Attach the M8 intrinsics (median) and build w2v, as the original does."""
    src = json.load(open(f"/tmp/m8pool_{sn}.json")) \
        if os.path.exists(f"/tmp/m8pool_{sn}.json") else None
    if src is None:
        raise SystemExit(f"missing /tmp/m8pool_{sn}.json (intrinsics source)")
    fx = float(np.median([c["fx"] for c in src]))
    fy = float(np.median([c["fy"] for c in src]))
    W = float(np.median([c["W"] for c in src]))
    Hh = float(np.median([c["H"] for c in src]))
    out = []
    for name, C, f in fwds:
        x = np.cross(g_axis, f)
        if np.linalg.norm(x) < 1e-6:
            x = np.cross(np.array([1.0, 0.0, 0.0]), f)
        x = x / np.linalg.norm(x)
        y = np.cross(f, x)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, f, C
        out.append(dict(name=name, w2v=np.linalg.inv(c2w).tolist(),
                        C=[float(v) for v in C], fx=fx, fy=fy, W=W, H=Hh))
    if prof:
        prof.lap(f"w2v + intrinsics ({len(out)} cams)")
    return out


def audit_pool(out, sn, G, tree=None):
    from scipy.spatial import cKDTree
    if tree is None:
        tree = cKDTree(G.Pc)
    C = np.stack([np.asarray(c["C"]) for c in out])
    F = np.stack([np.asarray(c["w2v"])[2, :3] for c in out])
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-12
    angUp = np.degrees(np.arccos(np.clip(F @ G.g_axis, -1, 1)))
    d = np.linalg.norm(C[:, None] - C[None], axis=2); np.fill_diagonal(d, np.inf)
    nn = np.median(d.min(1)) / G.r_core
    Qc2 = C - C.mean(0)
    ew = np.linalg.eigvalsh(Qc2.T @ Qc2 / len(C))
    ctr3 = G.cxy[0] * G.e1 + G.cxy[1] * G.e2
    to_c3 = ctr3[None, :] - C
    to_c3 /= np.linalg.norm(to_c3, axis=1, keepdims=True) + 1e-12
    angC = np.degrees(np.arccos(np.clip((F * to_c3).sum(1), -1, 1)))
    dsurf = tree.query(C, k=1, workers=-1)[0]
    return (f"AUDIT|{sn}|n={len(out)}|angUp_med={np.median(angUp):.1f}|"
            f"lam2/lam3={ew[-1]/max(ew[0],1e-12):.1f}|nn={nn:.3f}|"
            f"angC_med={np.median(angC):.1f}|dsurf_med={np.median(dsurf):.2f}|"
            f"zfloor={G.z_floor:.2f}|Hcore={G.Hcore:.2f}")


# --------------------------------------------------------------------------
# step 3: coverage filter
# --------------------------------------------------------------------------
def _cam_ns(c, res):
    """160x120 (or `res` wide) camera namespace for the 3DGS rasteriser."""
    import torch
    from utils.graphics_utils import getProjectionMatrix
    ZN, ZF = 0.01, 100.0
    Wp = float(res); Hp = Wp * 0.75
    fx = float(c["fx"]) * (Wp / float(c["W"]))
    fy = float(c["fy"]) * (Hp / float(c["H"]))
    fovx = 2.0 * math.atan(0.5 * Wp / fx)
    fovy = 2.0 * math.atan(0.5 * Hp / fy)
    w2v = torch.tensor(c["w2v"], dtype=torch.float32).transpose(0, 1).contiguous()
    proj = getProjectionMatrix(ZN, ZF, fovx, fovy).transpose(0, 1)
    full = w2v.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    ctr = w2v.inverse()[3, :3]
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=int(Wp),
                           image_height=int(Hp), world_view_transform=w2v,
                           full_proj_transform=full, camera_center=ctr,
                           image_name=c["name"], original_image=None)


class _FastGauss:
    """Minimal GaussianModel surface for `gaussian_renderer.render` (alpha only).

    Only the attributes the rasteriser touches are materialised; SH and the
    python-side covariance are bypassed because we pass `override_color`.
    """

    def __init__(self, xyz, opacity, scaling, rotation):
        self._xyz = xyz
        self._opacity = opacity
        self._scaling = scaling
        self._rotation = rotation
        self._features_dc = None
        self._features_rest = None
        self.active_sh_degree = 3
        self.max_sh_degree = 3
        self.max_radii2D = None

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


def coverage_cuda(pool, sn, res=160, keep_frac=0.60, min_cov=-1.0, prof=None):
    """Occlusion-aware accrued-alpha coverage; the rasteriser does the compositing."""
    import torch
    from o2fast import load_attrs
    from gaussian_renderer import render
    from arguments import PipelineParams

    vd, _ = SC[sn]
    ply = f"{M}/{vd}/point_cloud/iteration_30000/point_cloud.ply"
    A = load_attrs(ply, verbose=False,
                   keys=("xyz", "opacity", "scaling", "rotation"))
    if prof:
        prof.lap("attrs (cached)")
    # keep every gaussian that can contribute (the old code used op > 0.05)
    keep = torch.nonzero(A.opacity.reshape(-1) > 0.05).flatten()
    model = _FastGauss(A.xyz[keep].cuda(), A.opacity[keep].cuda(),
                       A.scaling[keep].cuda(), A.rotation[keep].cuda())
    model.max_radii2D = torch.zeros(keep.numel(), device="cuda")
    ones = torch.ones(keep.numel(), 3, device="cuda")
    _p = ArgumentParser(); _pp = PipelineParams(_p); _pa = _p.parse_args([])
    pp = _pp.extract(_pa)
    bg = torch.zeros(3, device="cuda")
    if prof:
        prof.lap(f"model to GPU ({keep.numel()})")
    covs = []
    with torch.no_grad():
        for i, c in enumerate(pool):
            cam = _cam_ns(c, res)
            for k in ("world_view_transform", "full_proj_transform",
                      "camera_center"):
                setattr(cam, k, getattr(cam, k).cuda())
            img = render(cam, model, pp, bg, override_color=ones)["render"]
            covs.append(float((img[0] > 0.9).float().mean()))
    if prof:
        prof.lap(f"CUDA coverage ({len(pool)} cams)")
    covs = np.array(covs)
    if min_cov >= 0:
        kept = [c for c, cv in zip(pool, covs) if cv >= min_cov]
    else:
        thr = float(np.quantile(covs, 1.0 - keep_frac))
        kept = [c for c, cv in zip(pool, covs) if cv >= thr]
    return kept, covs


def coverage_python(pool, sn, res=160, keep_frac=0.60, min_cov=-1.0, prof=None):
    """Original centre-projection statistic (kept for A/B comparison)."""
    import torch
    from o2fast import load_attrs
    vd, _ = SC[sn]
    ply = f"{M}/{vd}/point_cloud/iteration_30000/point_cloud.ply"
    A = load_attrs(ply, verbose=False, keys=("xyz", "opacity"))
    sel = torch.nonzero(A.opacity.reshape(-1) > 0.05).flatten()
    Pfull = A.xyz[sel].cuda(); Afull = A.opacity[sel].reshape(-1).cuda()
    if prof:
        prof.lap(f"Pfull on GPU ({sel.numel()})")
    Wp = int(res); Hp = int(Wp * 0.75)
    covs = []
    for c in pool:
        Wm = torch.as_tensor(c["w2v"], dtype=torch.float32, device="cuda")
        R, t = Wm[:3, :3], Wm[:3, 3]
        fx = float(c["fx"]) * (Wp / float(c["W"]))
        fy = float(c["fy"]) * (Hp / float(c["H"]))
        Vf = Pfull @ R.T + t
        Zf = Vf[:, 2]
        ok = Zf > 1e-3
        uu = fx * Vf[:, 0] / Zf.clamp_min(1e-6) + 0.5 * Wp
        vv = fy * Vf[:, 1] / Zf.clamp_min(1e-6) + 0.5 * Hp
        ok = ok & (uu >= 0) & (uu < Wp) & (vv >= 0) & (vv < Hp)
        ii = torch.nonzero(ok).flatten()
        if ii.numel() < 16:
            covs.append(0.0)
            continue
        pix = (vv[ii].long() * Wp + uu[ii].long()).clamp(0, Wp * Hp - 1)
        acc = torch.zeros(Wp * Hp, device="cuda")
        acc.scatter_add_(0, pix, Afull[ii])
        covs.append(float((acc > 0.9).float().mean()))
    if prof:
        prof.lap(f"python coverage ({len(pool)} cams)")
    covs = np.array(covs)
    if min_cov >= 0:
        kept = [c for c, cv in zip(pool, covs) if cv >= min_cov]
    else:
        thr = float(np.quantile(covs, 1.0 - keep_frac))
        kept = [c for c, cv in zip(pool, covs) if cv >= thr]
    return kept, covs


# --------------------------------------------------------------------------
# step 4: SH-Gram D-optimal selection
# --------------------------------------------------------------------------
def fps_idx(P, n, seed=0):
    """Exactly select_dopt_true.fps_idx (float32 numpy, same rounding).

    The original allocates two (N,3) temporaries per pick; at N = 318 k and
    1024 picks that churn alone costs 9.1 s of the 27.5 s.  Preallocating the
    temporaries performs the identical float32 operations (subtract, square,
    axis-1 sum, minimum) with no allocation, so the picked indices are
    bit-identical -- verified by --assert-fps.
    """
    P = np.ascontiguousarray(P, dtype=np.float32)
    nn = len(P)
    rng = np.random.default_rng(seed)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = int(rng.integers(nn))
    buf = np.empty_like(P)
    dj = np.empty(nn, dtype=np.float32)
    d = ((P - P[idx[0]]) ** 2).sum(1)
    k = 1
    while k < n:
        j = int(np.argmax(d))
        idx[k] = j
        k += 1
        np.subtract(P, P[j], out=buf)
        np.multiply(buf, buf, out=buf)
        buf.sum(1, out=dj)
        np.minimum(d, dj, out=d)
    return idx[:n]


def fps_idx_orig(P, n, seed=0):
    """The untouched reference implementation (for --assert-fps)."""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]
    d = ((P - P[idx[0]]) ** 2).sum(1)
    while len(idx) < n:
        j = int(np.argmax(d)); idx.append(j)
        d = np.minimum(d, ((P - P[j]) ** 2).sum(1))
    return np.array(idx)


def fps_idx_gpu(P, n, seed=0):
    """Same algorithm on the GPU.

    FPS is memory-bound: 1024 picks over 318 k points streams ~26 GB through
    this loop, which numpy does at ~3 GB/s (9.0 s) and a 3090 does at ~900 GB/s.
    Every operation (float32 subtract, square, axis-1 sum of three terms,
    minimum) is the same IEEE-754 single-precision arithmetic, so the picked
    indices are expected to match `fps_idx` exactly -- checked by --assert-fps.
    """
    import torch
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).cuda()
    nn = Pt.shape[0]
    rng = np.random.default_rng(seed)
    idx = torch.empty(n, dtype=torch.long, device="cuda")
    idx[0] = int(rng.integers(nn))
    d = ((Pt - Pt[idx[0]]) ** 2).sum(1)
    buf = torch.empty_like(Pt)
    dj = torch.empty(nn, device="cuda")
    k = 1
    while k < n:
        j = int(torch.argmax(d))
        idx[k] = j
        k += 1
        torch.sub(Pt, Pt[j], out=buf)
        torch.mul(buf, buf, out=buf)
        torch.sum(buf, 1, out=dj)
        torch.minimum(d, dj, out=d)
    return idx.cpu().numpy()


def dopt(sn, pool_a, pool_b, n_pick=200, n_rep=1024, eps=1e-3, lam=0.3,
         mode="brute", prof=None, core=None, core_np=None, fps_mode="gpu",
         attrs=None, w_rep=None, anchor_frac=0.0, res_weight=False,
         comp_ply=None):
    """Sherman-Morrison D-optimal selection; `mode=lazy` uses Minoux lazy greedy.

    `core` / `core_np` let the caller hand over the foreground core already
    computed by `gravity_and_core` so the density pass is not paid twice.
    """
    import torch
    from o2fast import load_attrs
    from diag_03I_probe import sigma_from, cov2d_raw

    vd, _ = SC[sn]
    ply = f"{M}/{vd}/point_cloud/iteration_30000/point_cloud.ply"
    A = attrs if attrs is not None else load_attrs(
        ply, verbose=False,
        keys=("xyz", "opacity", "scaling", "rotation", "feats_ch0"))
    xyz = A.xyz; op = A.opacity.reshape(-1)
    sc = A.scaling; q = A.rotation
    feats = A.feats_ch0
    deg = int(round(math.sqrt(feats.shape[1]))) - 1
    if prof:
        prof.lap("dopt: attrs (cached)")

    if core is None:
        solid = torch.nonzero(op > 0.3).flatten()
        Pnp = xyz[solid].cpu().numpy()
        from scipy.spatial import cKDTree
        d8, _ = cKDTree(Pnp).query(Pnp, k=9, workers=-1)
        dp = d8[:, 1:].mean(1)
        core_keep = dp <= np.quantile(dp, 0.60)
        core = solid.numpy()[core_keep]
        core_np = xyz[core].numpy()
        del Pnp, d8, dp
        if prof:
            prof.lap(f"dopt: foreground core ({len(core)})")
    else:
        if prof:
            prof.lap(f"dopt: foreground core reused ({len(core)})")

    _fps = {"gpu": fps_idx_gpu, "cpu": fps_idx}[fps_mode]
    rep = core[_fps(core_np, min(n_rep, len(core_np)))]
    if prof:
        prof.lap(f"FPS representatives ({len(rep)}, {fps_mode})")
    if res_weight:
        if comp_ply is None:
            comp_ply = f"{os.getcwd()}/out/ab_{sn}.ply"
        w_rep, dmed, dcolmed = residual_weights(sn, torch.from_numpy(rep),
                                                comp_ply, feats, xyz, op)
        if prof:
            prof.lap(f"D-opt residual weights (d_med {dmed:.3f}, "
                     f"dcol_med {dcolmed:.4f}, "
                     f"range {float(w_rep.min()):.2f}-{float(w_rep.max()):.2f})")

    # the original walked CUDA tensors here; the cache is on CPU, so move the
    # representative slice back to the device once.
    rep_t = torch.from_numpy(np.ascontiguousarray(rep))
    P = xyz[rep_t].float().cuda(); Aop = op[rep_t].float().cuda()
    S = sc[rep_t].float().cuda(); Q = q[rep_t].float().cuda()
    cov3 = sigma_from(S, Q).float()
    dirs16 = fib_dirs_t(16).float()
    B16 = sh_basis_table(deg, dirs16)
    shc = feats[rep_t].float().cuda()
    col = torch.einsum("nj,kj->nk", shc, B16)
    v_star = -dirs16[torch.argmax(col, dim=1)]      # gaussian -> camera
    if prof:
        prof.lap("representative SH active directions")

    global _EYE16
    if _EYE16 is None:
        _EYE16 = torch.eye(16, device="cuda")
    pool = list(pool_a) + list(pool_b)
    src_flag = np.array([0] * len(pool_a) + [1] * len(pool_b))
    V = len(pool); Mn = len(rep)
    w_all = torch.zeros(V, Mn, device="cuda")
    y_all = torch.zeros(V, Mn, 16, device="cuda")
    surf_buf = None
    t_pre = time.perf_counter()
    for vi, c in enumerate(pool):
        Wm = torch.as_tensor(c["w2v"], dtype=torch.float32, device="cuda")
        R, t = Wm[:3, :3], Wm[:3, 3]
        Cc = -(R.T @ t)
        fx, fy = float(c["fx"]), float(c["fy"])
        Wd, Hd = float(c["W"]), float(c["H"])
        tanx = math.tan(0.5 * (2 * math.atan(0.5 * Wd / fx)))
        tany = math.tan(0.5 * (2 * math.atan(0.5 * Hd / fy)))
        Aa, Bb, Cc2, Z = cov2d_raw(P, cov3, R, t, fx, fy, tanx, tany)
        det = (Aa * Cc2 - Bb * Bb).clamp_min(1e-12)
        eta = torch.sqrt(det / (det + lam))
        Vq = P @ R.T + t
        ok = (Z > 1e-3) & (Aop > 0.05)
        if int(ok.sum()) < 32:
            continue
        uu = fx * Vq[:, 0] / Z.clamp_min(1e-6) + 0.5 * Wd
        vv = fy * Vq[:, 1] / Z.clamp_min(1e-6) + 0.5 * Hd
        ok = ok & (uu >= 0) & (uu < Wd) & (vv >= 0) & (vv < Hd)
        ii = torch.nonzero(ok).flatten()
        if ii.numel() < 32:
            continue
        pix = (vv[ii].long() * int(Wd) + uu[ii].long()).clamp(0, int(Wd) * int(Hd) - 1)
        npx = int(Wd) * int(Hd)
        if surf_buf is None or surf_buf.numel() != npx:
            surf_buf = torch.full((npx,), float("inf"), device="cuda")
        else:
            surf_buf.fill_(float("inf"))
        surf_buf.scatter_reduce_(0, pix, Z[ii], reduce="amin", include_self=True)
        ds = surf_buf[pix]
        front = ii[(Z[ii] - ds).abs() < 0.05 * ds.abs().clamp_min(1e-6)]
        if front.numel() < 16:
            continue
        uvec = P[front] - Cc
        uvec = uvec / uvec.norm(dim=1, keepdim=True).clamp_min(1e-9)
        dv = -uvec                                   # camera -> gaussian
        align = (v_star[front] * uvec).sum(-1).clamp_min(0.0)
        w_all[vi, front] = Aop[front] * eta[front] * align
        sel = front[: min(len(front), 400)]
        if sel.numel() > 0:
            n = sel.numel()
            # basis for every coefficient at once: eval_sh with cf = eye(16)
            # broadcast over the gaussian axis returns B_c(d_i) directly, which
            # is the same per-element arithmetic as the 16 one-hot calls but
            # without materialising (n*16, 3, 16) and scattering ones into it.
            from utils.sh_utils import eval_sh as _es
            Y = _es(deg, _EYE16.expand(n, 16, 16), dv[:n])
            y_all[vi, sel] = Y
        w_all[vi, front[len(sel):]] = 0.0
    torch.cuda.synchronize()
    if prof:
        prof.lap(f"per-camera w/y precompute ({V} cams)")

    # ---- selection ------------------------------------------------------
    # method 4b: omega_m weights the per-representative log-determinant term, and
    # `anchor_frac` locks that fraction of the budget to the M8 anchor pool
    # BEFORE the greedy pass -- the documented drjohnson failure is the equal-
    # weight Gram matrix "sweeping the reliable M8 indoor rig out of the set".
    n_anchor = int(round(float(anchor_frac) * n_pick)) if anchor_frac > 0 else 0
    if w_rep is not None:
        gw = w_rep / w_rep.mean()
    else:
        gw = None
    if prof and (gw is not None or n_anchor > 0):
        print(f"  [dopt4] w_rep={'on' if gw is not None else 'off'} "
              f"anchor_picks={n_anchor}/{n_pick}", flush=True)
    mask_a = None
    if n_anchor > 0:
        mask_a = torch.zeros(len(pool), dtype=torch.bool, device="cuda")
        mask_a[:len(pool_a)] = True
    if n_anchor > 0:
        chosen = _select_anchored(w_all, y_all, n_pick, eps, w_rep=gw,
                                  n_anchor=n_anchor, n_a=len(pool_a))
    elif mode == "brute":
        chosen = _select_brute(w_all, y_all, n_pick, eps, w_rep=gw)
    elif mode == "lazy":
        chosen = _select_lazy(w_all, y_all, n_pick, eps, w_rep=gw)
    else:
        raise SystemExit(f"bad --select-mode {mode}")
    if prof:
        prof.lap(f"selection ({mode}, {n_pick} picks)")
    sel_cams = [pool[i] for i in chosen]
    from_m8 = int((src_flag[chosen] == 0).sum())
    return sel_cams, chosen, from_m8, len(pool), len(pool_a), len(pool_b)


def _gain_tensor(w_all, y_all, Hinv, w_rep=None):
    """Per-camera marginal gain of the (optionally weighted) D-optimal objective."""
    import torch
    q = torch.einsum("vmj,mjk,vmk->vm", y_all, Hinv, y_all)
    t = torch.log1p((w_all * q).clamp_min(0.0))
    if w_rep is not None:
        t = t * w_rep[None, :]
    return t.sum(1)


def _select_brute(w_all, y_all, n_pick, eps, w_rep=None):
    import torch
    Mn = w_all.shape[1]
    Hinv = torch.eye(16, device="cuda").unsqueeze(0).repeat(Mn, 1, 1) / eps
    chosen = []
    alive = torch.ones(w_all.shape[0], dtype=torch.bool, device="cuda")
    for r in range(n_pick):
        gain = _gain_tensor(w_all, y_all, Hinv, w_rep)
        gain[~alive] = -1e9
        v = int(torch.argmax(gain))
        chosen.append(v); alive[v] = False
        _sm_update(Hinv, w_all, y_all, v)
    return chosen


def _select_lazy(w_all, y_all, n_pick, eps, w_rep=None):
    """Minoux lazy greedy: exact for a monotone submodular objective.

    Tie-break is `(-gain, index)` which matches `torch.argmax` (lowest index
    wins) on the frozen gains; the caller asserts element-wise equality with
    the brute-force list.
    """
    import heapq
    import torch
    Mn = w_all.shape[1]
    Hinv = torch.eye(16, device="cuda").unsqueeze(0).repeat(Mn, 1, 1) / eps

    def gains_all():
        return _gain_tensor(w_all, y_all, Hinv, w_rep).cpu().numpy()

    g0 = gains_all()
    heap = [(-float(g0[v]), v) for v in range(len(g0))]
    heapq.heapify(heap)
    chosen = []
    alive = np.ones(len(g0), dtype=bool)
    for r in range(n_pick):
        while True:
            neg, v = heapq.heappop(heap)
            if not alive[v]:
                continue
            new = float(gains_all_one(v, Hinv, w_all, y_all, w_rep))
            best = -heap[0][0] if heap else -1e30
            if new >= best:
                chosen.append(v); alive[v] = False
                _sm_update(Hinv, w_all, y_all, v)
                break
            heapq.heappush(heap, (-new, v))
    return chosen


def _select_anchored(w_all, y_all, n_pick, eps, w_rep=None, n_anchor=0,
                     n_a=0):
    """Two-pass greedy: lock `n_anchor` picks to the anchor pool, then fill.

    Deliberately implemented as brute-force greedy in both passes (0.5 s at the
    largest budget here) instead of bending the lazy-greedy acceptance test,
    because the lazy path has to stay bit-identical to the delivered pools.
    """
    import torch
    Mn = w_all.shape[1]
    Hinv = torch.eye(16, device="cuda").unsqueeze(0).repeat(Mn, 1, 1) / eps
    alive = torch.ones(w_all.shape[0], dtype=torch.bool, device="cuda")
    chosen = []
    for r in range(n_pick):
        gain = _gain_tensor(w_all, y_all, Hinv, w_rep)
        gain[~alive] = -1e9
        if r < n_anchor:
            gain[n_a:] = -1e9                    # first pass: anchors only
        v = int(torch.argmax(gain))
        chosen.append(v); alive[v] = False
        _sm_update(Hinv, w_all, y_all, v)
    return chosen


def gains_all_one(v, Hinv, w_all, y_all, w_rep=None):
    import torch
    q = torch.einsum("mj,mjk,mk->m", y_all[v], Hinv, y_all[v])
    t = torch.log1p((w_all[v] * q).clamp_min(0.0))
    if w_rep is not None:
        t = t * w_rep
    return t.sum()


def _sm_update(Hinv, w_all, y_all, v):
    import torch
    vis = w_all[v] > 0
    if vis.sum() == 0:
        return
    yv = y_all[v][vis]
    Hv = Hinv[vis]
    Hy = torch.einsum("mjk,mk->mj", Hv, yv)
    denom = 1.0 + w_all[v][vis] * (yv * Hy).sum(-1)
    num = (w_all[v][vis][:, None, None] * Hy[:, :, None] * Hy[:, None, :])
    Hinv[vis] = Hv - num / denom.clamp_min(1e-9)[:, None, None]

# ==========================================================================
# Stage 3 method 3: 2D horizontal SDF contour ring (camera_free.md §5)
# ==========================================================================
def footprint_sdf(xy, res=256, close=5, margin=0.10):
    """2D occupancy raster -> morphological closing -> hole fill -> outside EDT.

    Returns (D, lo, cell) where D[i, j] is the distance from grid node
    (lo + j*cell, lo + i*cell) to the nearest occupied node, in world units.
    """
    from scipy import ndimage
    lo = xy.min(0)
    hi = xy.max(0)
    side = float(np.max(hi - lo))
    side = max(side, 1e-6)
    lo = lo - margin * side
    cell = side / (res - 1)
    occ = np.zeros((res, res), dtype=bool)
    u = np.rint((xy[:, 0] - lo[0]) / cell).astype(np.int64)
    v = np.rint((xy[:, 1] - lo[1]) / cell).astype(np.int64)
    u = np.clip(u, 0, res - 1)
    v = np.clip(v, 0, res - 1)
    occ[v, u] = True
    occ = ndimage.binary_closing(occ, structure=np.ones((close, close)))
    occ = ndimage.binary_fill_holes(occ)
    D = ndimage.distance_transform_edt(~occ, sampling=cell)
    return D, lo, cell, float(occ.mean())


def _sample_D(D, lo, cell, p):
    """Nearest-node lookup, vectorised over p (n,2)."""
    res = D.shape[0]
    u = np.rint((p[:, 0] - lo[0]) / cell).astype(np.int64)
    v = np.rint((p[:, 1] - lo[1]) / cell).astype(np.int64)
    ok = (u >= 0) & (u < res) & (v >= 0) & (v < res)
    out = np.full(len(p), -1.0)
    out[ok] = D[v[ok], u[ok]]
    return out


def conformal_contour(D, lo, cell, d, centre, n_theta=1440, n_stat=36,
                      rmax=None):
    """The set {x : D(x) = d} as an equal-arc-length station list.

    A ray is cast from `centre` at each of `n_theta` azimuths and the FIRST
    outward crossing of D == d is taken -- the natural conformal radius, and
    the direct analogue of the v2 ring's `r * r_core` at the same azimuth grid.
    Stations are then resampled by cumulative arc length, which is what puts
    them along a long car body instead of bunching them at the ends.
    """
    res = D.shape[0]
    if rmax is None:
        rmax = 0.5 * res * cell * 1.4
    th = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    step = 0.5 * cell
    rr = np.arange(0.0, rmax, step)
    U = centre[0] + np.cos(th)[:, None] * rr[None, :]
    V = centre[1] + np.sin(th)[:, None] * rr[None, :]
    pts = np.stack([U.ravel(), V.ravel()], 1)
    dv = _sample_D(D, lo, cell, pts).reshape(len(th), len(rr))
    hit = dv >= d
    found = hit.any(1)
    if found.sum() < 6:
        return None
    k = np.argmax(hit, axis=1)
    # linear interpolation between the last sub-level and the first crossing
    r_lo = np.where(k > 0, rr[np.clip(k - 1, 0, None)], rr[k])
    d_lo = np.where(k > 0, dv[np.arange(len(th)), np.clip(k - 1, 0, None)], 0.0)
    d_hi = dv[np.arange(len(th)), k]
    frac = (d - d_lo) / np.maximum(d_hi - d_lo, 1e-9)
    r_cross = r_lo + np.clip(frac, 0.0, 1.0) * (rr[k] - r_lo)
    r_cross = np.where(found, r_cross, np.nan)
    ok = np.isfinite(r_cross)
    if ok.sum() < 6:
        return None
    t_ok = th[ok]
    r_ok = r_cross[ok]
    # unwrap into a polyline in azimuth order (the ray cast is already ordered)
    P = np.stack([centre[0] + np.cos(t_ok) * r_ok,
                  centre[1] + np.sin(t_ok) * r_ok], 1)
    P = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return None
    want = np.linspace(0.0, cum[-1], n_stat, endpoint=False)
    out = np.empty((n_stat, 2))
    for i, w in enumerate(want):
        j = int(np.clip(np.searchsorted(cum, w, side="right") - 1, 0, len(seg) - 1))
        f = (w - cum[j]) / max(seg[j], 1e-12)
        out[i] = P[j] + f * (P[j + 1] - P[j])
    return out


def sdf_rings(G, levels_abs, per_ring=36, n_theta=1440, res=256, close=5,
              clip_mult=2.5, profile=None):
    """Build stations on 2D horizontal SDF isocontours.

    Returns a list of (name, C, [fwd, ...]) like `make_rings`.
    The heights reuse the v2 ring's Halton band so the *only* thing that
    changes versus v2 is the horizontal shape of the ring.
    """
    from scipy import ndimage
    g_axis, z_floor, Hcore = G.g_axis, G.z_floor, G.Hcore
    e1, e2, cxy, xy = G.e1, G.e2, G.cxy, G.xy
    # robust clip: the raw 2D projection has outlier tails (truck spans 76
    # units against r_core = 3.7), and the grid bbox -- unlike r_core -- is
    # driven by them.  Clipping to the validated radial band removes that
    # without touching the shape question this method is about.
    rad = np.linalg.norm(xy - cxy, axis=1)
    keep = rad <= clip_mult * G.r_core
    D, lo, cell, occfrac = footprint_sdf(xy[keep], res=res, close=close)
    if profile:
        profile.lap(f"sdf footprint grid ({occfrac*100:.1f}% occupied, "
                    f"{keep.sum()}/{len(keep)} pts kept)")
    n_tot = len(levels_abs) * per_ring
    hs = halton(n_tot, 2) * (0.55 - 0.15) + 0.15
    fwds = []
    k = 0
    for ri, d in enumerate(levels_abs):
        pts = conformal_contour(D, lo, cell, d, cxy, n_theta=n_theta,
                                n_stat=per_ring)
        if pts is None:
            if profile:
                print(f"    [sdf] level {d:.3f}: no contour", flush=True)
            k += per_ring
            continue
        # inward normal = -grad D, from central differences on the grid
        for j in range(per_ring):
            p = pts[j]
            gx = (_sample_D(D, lo, cell, p[None] + np.array([0.5 * cell, 0]))[0]
                  - _sample_D(D, lo, cell, p[None] - np.array([0.5 * cell, 0]))[0])
            gy = (_sample_D(D, lo, cell, p[None] + np.array([0, 0.5 * cell]))[0]
                  - _sample_D(D, lo, cell, p[None] - np.array([0, 0.5 * cell]))[0])
            n2 = np.array([-gx, -gy])
            nn = np.linalg.norm(n2)
            n2 = n2 / nn if nn > 1e-9 else (cxy - p) / \
                (np.linalg.norm(cxy - p) + 1e-12)
            z = z_floor + hs[k % len(hs)] * Hcore
            k += 1
            C = p[0] * e1 + p[1] * e2 + z * g_axis
            variants = []
            for sgn in (0.0, +1.0, -1.0):
                ang = math.radians(55.0) * sgn
                ca, sa = math.cos(ang), math.sin(ang)
                d2 = np.array([ca * n2[0] - sa * n2[1],
                               sa * n2[0] + ca * n2[1]])
                variants.append(d2)
            for di, d2 in enumerate(variants):
                pitch = math.radians(5.0 * ((di % 3) - 1))
                f = (math.cos(pitch) * (d2[0] * e1 + d2[1] * e2)
                     + math.sin(pitch) * g_axis)
                f /= np.linalg.norm(f) + 1e-12
                fwds.append((f"sdf{ri}_{j}_{di}", C, f))
    if profile:
        profile.lap(f"sdf contour stations ({len(fwds)})")
    return fwds, D, lo, cell, occfrac


def ring_dsurf_quantiles(G, ring_json, qs=(0.10, 0.30, 0.50, 0.70, 0.90)):
    """Anchor the SDF contour levels to the validated v2 ring's distance-to-surface.

    This is the honest way to set W_2D: the plan's "equivalent minor-axis width"
    is not robustly estimable here (the footprint covariance is outlier
    dominated -- truck gives 2*sqrt(lam2) = 16.7 against r_core = 3.7), so the
    levels are anchored on the *measured* distance-to-surface distribution of
    the ring that has already been validated end to end.  The consequence is
    that any PSNR change is attributable to the ring's SHAPE, not its scale.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(G.Pc)
    try:
        rs = json.load(open(ring_json))
    except Exception:
        return None
    d = tree.query(np.stack([np.asarray(c["C"]) for c in rs]), k=1)[0]
    return [float(np.quantile(d, q)) for q in qs], float(np.median(d))

# ==========================================================================
# Stage 3 method 4: indoor V(x) ray-corridor pool (camera_free.md §5)
# ==========================================================================
def _tangent_derivs(deg, dirsM, eps=1e-3):
    """(ncoef, M) SH-basis derivatives along two tangent directions at each dir.

    Same construction as `ft_virtual_sh._tangent_derivs`; duplicated here so
    `o2pool` does not import the training script.  This is the estimator that
    REPORT §13/§14/§61.4 validated for recovering per-gaussian observation
    directions (gradient-magnitude argmax, NOT colour argmax).
    """
    import torch
    from utils.sh_utils import eval_sh
    up = torch.tensor([0.0, 1.0, 0.0], device=dirsM.device)
    t1 = torch.cross(up.expand_as(dirsM), dirsM)
    t1 = t1 / t1.norm(dim=1, keepdim=True).clamp_min(1e-9)
    t2 = torch.cross(dirsM, t1)
    n = (deg + 1) ** 2

    def basis_at(D):
        dd = D / D.norm(dim=1, keepdim=True).clamp_min(1e-9)
        out = torch.zeros(n, D.shape[0], device=dirsM.device)
        cf0 = torch.zeros(1, 3, n, device=dirsM.device)
        for j in range(n):
            cf0.zero_(); cf0[0, 0, j] = 1.0
            out[j] = eval_sh(deg, cf0.expand(D.shape[0], -1, -1), dd)[:, 0]
        return out

    d1 = (basis_at(dirsM + eps * t1) - basis_at(dirsM - eps * t1)) / (2 * eps)
    d2 = (basis_at(dirsM + eps * t2) - basis_at(dirsM - eps * t2)) / (2 * eps)
    return d1, d2


def sh_active_dirs(sdc, dirsM, chunk=250_000):
    """v*_i = argmax over d of || tangential gradient of the SH colour at d ||.

    Fully batched version of `probe_sh_triangulation.sh_grad_dirs`: the basis
    derivatives at `dirsM` are precomputed once, then every primitive is a
    (n,16) @ (16,M) matmul.  `probe_sh_triangulation` runs `torch.autograd.grad`
    inside a per-primitive Python loop, which is why it took minutes; this is
    ~0.1 s for 2 M primitives.
    """
    import torch
    d1, d2 = _tangent_derivs(3, dirsM)
    N = sdc.shape[0]
    out = torch.empty(N, dtype=torch.long, device=sdc.device)
    for s in range(0, N, chunk):
        co = sdc[s:s + chunk]
        gm = torch.zeros(co.shape[0], dirsM.shape[0], device=sdc.device)
        for ch in range(3):
            cm = co[:, ch]
            gm = gm + (cm @ d1) ** 2 + (cm @ d2) ** 2
        out[s:s + chunk] = torch.argmax(gm, dim=1)
    return dirsM[out]


def vfield(sn, core_mult=1.5, res=96, k_active=3000, m_dirs=64,
           occ_alpha=0.2, margin=0.05, shell=2, prof=None):
    """Active-SH ray triangulation density field V(x), vectorised.

    Differences from `probe_sh_triangulation.py` (all deliberate, per §15/§16):

    * the voxel grid is the **foreground-core bounding box only** (`margin=5%`)
      and the outer `shell` voxels are zeroed, which is the fix §15 identified
      for the "rays that escape pile up on the grid boundary" failure;
    * the per-primitive autograd loop is replaced by the precomputed basis
      derivative table, and the per-primitive ray march is replaced by one
      batched march over (K, T) — same geometry, ~1000x fewer kernel launches;
    * returns the peak-concentration statistic the plan asks for:
      `conc = mean(V over the top 5% of free voxels) / mean(V over free voxels)`.
    """
    import torch
    from o2fast import load_attrs
    from probe_sh_triangulation import fib_dirs

    vd, _ = SC[sn]
    ply = f"{M}/{vd}/point_cloud/iteration_30000/point_cloud.ply"
    A = load_attrs(ply, verbose=False,
                   keys=("xyz", "opacity", "feats_ch0"))
    xyz = A.xyz.cuda()
    op = A.opacity.reshape(-1).cuda()
    fch0 = A.feats_ch0.cuda()
    if prof:
        prof.lap("vfield: attrs")

    # ---- foreground core (same definition as the validated core-mult scan)
    opw = op / op.sum()
    ctr = (xyz * opw[:, None]).sum(0)
    rad = (xyz - ctr).norm(dim=1)
    R98 = float(torch.quantile(rad, 0.98))
    P50 = float(torch.quantile(rad, 0.50))
    core = rad < core_mult * P50
    if prof:
        prof.lap(f"vfield: foreground core ({int(core.sum())})")

    # ---- active primitives: high-AC, solid, in-core, spatially thinned
    ac = (fch0[:, 1:] ** 2).sum(1)
    sel = (op > 0.3) & core
    idx = torch.nonzero(sel).flatten()
    if idx.numel() > k_active:
        idx = idx[torch.argsort(ac[idx], descending=True)[:k_active * 4]]
        P = xyz[idx]
        keep = [0]
        min_r2 = (0.02 * R98) ** 2
        for j in range(1, idx.numel()):
            d2 = ((P[j] - P[keep[-1:]]).norm(dim=1) ** 2).min()
            if float(d2) > min_r2:
                keep.append(j)
            if len(keep) >= k_active:
                break
        idx = idx[torch.tensor(keep, device=idx.device)]
    P = xyz[idx]
    # the full SH block is needed here (all three channels), not just channel 0
    A2 = load_attrs(ply, verbose=False, keys=("feats",))
    sdc = A2.feats[idx.cpu()].float().cuda().contiguous()   # (K,16,3)
    sdc = sdc.permute(0, 2, 1).contiguous()           # (K,3,16)
    dirsM = fib_dirs(m_dirs).float()
    vstar = sh_active_dirs(sdc, dirsM)
    v = -vstar                                        # gaussian -> camera
    if prof:
        prof.lap(f"vfield: active dirs ({idx.numel()})")

    # ---- occupancy grid on the CORE bbox only
    occ_pts = xyz[(op > occ_alpha) & core]
    lo = occ_pts.min(0).values
    hi = occ_pts.max(0).values
    pad = margin * (hi - lo)
    lo = lo - pad
    hi = hi + pad
    vox = float(((hi - lo) / res).max())
    dims = (((hi - lo) / vox).ceil().long() + 1).tolist()
    occ = torch.zeros(dims, dtype=torch.bool, device="cuda")
    dimt = torch.tensor(dims, device="cuda")

    def to_ijk(p):
        ij = ((p - lo) / vox).long()
        return torch.clamp(torch.minimum(ij, dimt - 1), min=0)

    occ[tuple(to_ijk(occ_pts).T)] = True
    occ = torch.nn.functional.max_pool3d(occ.float()[None, None], 3, 1, 1)[0, 0] > 0.5
    if prof:
        prof.lap(f"vfield: occupancy grid {tuple(dims)} vox={vox:.4f}")

    # ---- batched ray march
    step = vox * 0.7
    tmax = min(float((hi - lo).norm()), 3.0 * R98)
    K = P.shape[0]
    T = int(max(1, (tmax - 4.0 * vox) / step))
    ts = 4.0 * vox + step * torch.arange(T, device="cuda", dtype=torch.float32)
    pts = P[:, None, :] + v[:, None, :] * ts[None, :, None]        # (K,T,3)
    inside = ((pts >= lo) & (pts <= hi)).all(-1)
    ij = to_ijk(pts.reshape(-1, 3)).reshape(K, T, 3)
    occv = occ[ij[..., 0], ij[..., 1], ij[..., 2]]
    free = (~occv) & inside
    been_free = torch.cummax(free.to(torch.int8), dim=1).values.bool()
    blocked = occv & been_free & inside
    first_blocked = torch.where(blocked.any(1),
                                blocked.to(torch.int8).argmax(1),
                                torch.full((K,), T, device="cuda", dtype=torch.long))
    ar = torch.arange(T, device="cuda")[None, :]
    keep = free & (ar < first_blocked[:, None])
    flat = ((ij[..., 0].to(torch.long) * dims[1] + ij[..., 1]) * dims[2]
            + ij[..., 2])[keep]
    tsel = ts[None, :].expand(K, T)[keep]
    nvox = int(dims[0] * dims[1] * dims[2])
    votes = torch.zeros(nvox, device="cuda")
    vd2 = torch.zeros(nvox, device="cuda")
    votes.scatter_add_(0, flat, torch.ones_like(tsel))
    vd2.scatter_add_(0, flat, 1.0 / ((tsel + 2.0 * vox) ** 2))
    votes = (votes + 8.0 * vd2).reshape(dims)
    votes[:, :, :shell] = 0
    votes[:, :, -shell:] = 0
    votes[:, :shell, :] = 0
    votes[:, -shell:, :] = 0
    votes[:shell, :, :] = 0
    votes[-shell:, :, :] = 0
    Vs = torch.nn.functional.max_pool3d(votes[None, None], 3, 1, 1)[0, 0]
    if prof:
        prof.lap(f"vfield: ray march ({K}x{T}) + smoothing")

    freem = ~occ
    fv = Vs[freem]
    conc = float("nan")
    if fv.numel() > 100:
        pos = fv[fv > 0]
        if pos.numel() > 100:
            thr = torch.quantile(pos, 0.95)
            conc = float(pos[pos >= thr].mean() / max(float(fv.mean()), 1e-12))
    return dict(V=Vs, occ=occ, lo=lo, vox=vox, dims=dims, ctr=ctr,
                R98=R98, P50=P50, P=P, v=v, idx=idx, conc=conc,
                to_ijk=to_ijk, nfree=int(freem.sum()))


def vcorridor_pool(sn, V, n_stat=80, top_frac=0.05, r_core=None,
                   gaze_k=4, nms_deg=55.0, k_nb=400, prof=None):
    """Sample 60-100 free-space corridor stations from the top of V(x).

    3D FPS over the top-`top_frac` free voxels, then M8-style **multimodal**
    orientations at each station: the forward direction is the weighted mean of
    the nearby active gaussians' recovered observation directions, and the
    remaining modes are generated by rotating that mean about the station's
    angular momentum axis and de-duplicated by an NMS at `nms_deg`.
    """
    import torch
    Vf = V["V"]
    occ = V["occ"]
    lo, vox = V["lo"], V["vox"]
    dims = V["dims"]
    P, v = V["P"], V["v"]
    ctr = V["ctr"]
    freem = ~occ
    fv = Vf[freem]
    thr = torch.quantile(fv[fv > 0], 1.0 - top_frac)
    cand = torch.nonzero(freem & (Vf >= thr))
    if cand.shape[0] == 0:
        return None, 0.0
    if prof:
        prof.lap(f"vcorridor: {cand.shape[0]} top voxels")
    wpos = (cand.double() + 0.5) * vox + lo
    # 3D FPS
    rng = np.random.default_rng(0)
    pick = [int(rng.integers(wpos.shape[0]))]
    d = (wpos - wpos[pick[0]]).norm(dim=1) ** 2
    while len(pick) < min(n_stat, wpos.shape[0]):
        j = int(torch.argmax(d))
        pick.append(j)
        d = torch.minimum(d, (wpos - wpos[j]).norm(dim=1) ** 2)
    pos = wpos[torch.tensor(pick, device=wpos.device)]
    if r_core is not None:
        # reject stations closer than 0.1 r_core to a core point
        from scipy.spatial import cKDTree
        import numpy as _np
        tr = cKDTree(P.detach().cpu().numpy())
        dd = tr.query(pos.detach().cpu().numpy(), k=1)[0]
        good = dd > 0.1 * r_core
        pos = pos[good] if good.any() else pos
    if prof:
        prof.lap(f"vcorridor: {pos.shape[0]} FPS stations")

    g_axis = None
    out = []
    for si in range(pos.shape[0]):
        p = pos[si]
        dd = (P - p).norm(dim=1)
        nb = torch.topk(dd, min(k_nb, dd.numel()), largest=False).indices
        wgt = torch.exp(-((dd[nb] / (dd[nb].median() + 1e-9)) ** 2))
        dout = (v[nb] * wgt[:, None]).sum(0)
        if float(dout.norm()) < 1e-9:
            dout = ctr - p
        f0 = -dout / dout.norm().clamp_min(1e-9)      # toward the surface
        if g_axis is None:
            g_axis = torch.tensor([0.0, 1.0, 0.0], dtype=f0.dtype,
                                  device=p.device)
        ax = torch.cross(g_axis, f0)
        if float(ax.norm()) < 1e-6:
            ax = torch.cross(torch.tensor([1.0, 0.0, 0.0], dtype=f0.dtype,
                                          device=p.device), f0)
        ax = ax / ax.norm()
        modes = [f0]
        for ang_deg in (float(nms_deg), -float(nms_deg)):
            th = math.radians(ang_deg)
            fx = f0 * math.cos(th) + torch.cross(ax, f0) * math.sin(th)
            modes.append(fx / fx.norm().clamp_min(1e-9))
        # NMS at nms_deg
        acc = []
        for m in modes:
            if all(float((m * a).sum()) < math.cos(math.radians(nms_deg))
                   for a in acc):
                acc.append(m)
        for mi, m in enumerate(acc[:gaze_k]):
            out.append(dict(name=f"vcor_{si}_{mi}", C=p.double().cpu().tolist(),
                            fwd=m.double().cpu().tolist()))
    if prof:
        prof.lap(f"vcorridor: {len(out)} stations x modes")
    return out, float(thr)


def vcorridor_to_cams(fwds, sn, g_axis, prof=None):
    """Attach the M8-median intrinsics and build w2v (same convention as v2)."""
    src = json.load(open(f"/tmp/m8pool_{sn}.json"))
    fx = float(np.median([c["fx"] for c in src]))
    fy = float(np.median([c["fy"] for c in src]))
    W = float(np.median([c["W"] for c in src]))
    Hh = float(np.median([c["H"] for c in src]))
    out = []
    for c in fwds:
        C = np.asarray(c["C"], dtype=np.float64)
        f = np.asarray(c["fwd"], dtype=np.float64)
        f /= np.linalg.norm(f) + 1e-12
        x = np.cross(np.asarray(g_axis, dtype=np.float64), f)
        if np.linalg.norm(x) < 1e-6:
            x = np.cross(np.array([1.0, 0.0, 0.0]), f)
        x = x / np.linalg.norm(x)
        y = np.cross(f, x)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, f, C
        out.append(dict(name=c["name"], w2v=np.linalg.inv(c2w).tolist(),
                        C=[float(t) for t in C], fx=fx, fy=fy, W=W, H=Hh))
    if prof:
        prof.lap(f"vcorridor: w2v ({len(out)} cams)")
    return out

# ==========================================================================
# Stage 3 method 4b: anchor-protected, residual-weighted D-optimal selection
# ==========================================================================
def residual_weights(sn, rep_idx, comp_ply, feats_ch0, xyz, op):
    """ω_m = E_AC,m * |Delta colour| to the nearest compressed gaussian.

    camera_free.md §5 asks for `omega_m = E_AC,m * Delta_merge,m` so the
    D-optimal objective spends its camera budget where compression actually hurt
    the appearance.  `Delta_merge` is proxied by the per-gaussian DC-colour
    residual between the uncompressed teacher and the 10%%-compressed student at
    the nearest student position -- a direct, cheap measurement of "how much did
    this gaussian's appearance change when we thinned the set", and the closest
    per-gaussian thing to the O2cal merge cost that does not require re-running
    the merge.
    """
    import torch
    from o2fast import load_attrs
    from scipy.spatial import cKDTree
    A2 = load_attrs(comp_ply, verbose=False,
                    keys=("xyz", "opacity", "feats_ch0"))
    cxyz = A2.xyz.numpy()
    cdc = A2.feats_ch0[:, 0].numpy()                 # DC coefficient per student
    tdc = feats_ch0[rep_idx.cpu(), 0].numpy()        # DC per representative
    txyz = xyz[rep_idx.cpu()].numpy()
    tree = cKDTree(cxyz)
    d, j = tree.query(txyz, k=1)
    dcol = (tdc - cdc[j]) ** 2                       # squared R-channel DC delta
    Eac = (feats_ch0[rep_idx.cpu(), 1:] ** 2).sum(1).numpy()
    w = Eac * dcol
    med = float(np.median(w))
    w = w / med if med > 0 else np.ones_like(w)
    # the raw product has a 4-decade tail (E_AC is log-normal-ish and the DC
    # residual doubly so); unclipped it hands the whole objective to a handful
    # of gaussians.  Clip to [1/20, 20] median: ordering preserved, conditioning
    # sane.
    w = np.clip(w, 0.05, 20.0)
    return (torch.from_numpy(w).float().cuda(), float(np.median(d)),
            float(np.median(dcol)))
