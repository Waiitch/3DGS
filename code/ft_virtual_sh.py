#!/usr/bin/env python3
"""Phase 2 quick test: SH-only self-distillation against VIRTUAL-camera pseudo-GT.

No real cameras, no GT images: the pseudo-GT is rendered from the *uncompressed*
.ply with the same 24 virtual cameras that the compressor used, and only the SH
coefficients of the 10%-compressed model are trained (geometry + opacity frozen).

Compare against the earlier real-camera fine-tune: 22.9845 (1k) / 23.2650 (2k).
"""
import json
import math
import os
import random
import sys
import time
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
from utils.loss_utils import l1_loss, ssim                          # noqa: E402
from arguments import PipelineParams                                # noqa: E402

ZN = 0.01
ZF = 100.0


def _tangent_derivs(deg, dirsM, eps=1e-3):
    """(ncoef, M) SH-basis derivatives along two tangent directions at each dir.

    Identical construction to the `--sh3d-mode grad` block, factored out so the
    2D trust map (Stage 2 method 1) uses exactly the estimator that REPORT §13,
    §14 and §61.4 validated: gradient-magnitude argmax, NOT colour argmax.
    """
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


def _active_dirs(sdc, d1, d2, dirsM, chunk=250_000):
    """v*_i = argmax_d || tangential gradient of colour(.) at d ||, chunked."""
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


def make_cam(c, dev):
    w2v = torch.tensor(c["w2v"], dtype=torch.float32, device=dev)
    wvt = w2v.transpose(0, 1).contiguous()          # 3DGS stores the transpose
    fovx = 2.0 * math.atan(c["W"] / (2.0 * c["fx"]))
    fovy = 2.0 * math.atan(c["H"] / (2.0 * c["fy"]))
    proj = getProjectionMatrix(ZN, ZF, fovx, fovy).transpose(0, 1).to(dev)
    full = wvt.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    ctr = wvt.inverse()[3, :3]
    return SimpleNamespace(
        FoVx=fovx, FoVy=fovy,
        image_width=int(c["W"]), image_height=int(c["H"]),
        world_view_transform=wvt, full_proj_transform=full,
        camera_center=ctr, image_name=c["name"], original_image=None)


def main():
    ap = ArgumentParser()
    ap.add_argument("--orig", required=True, help="uncompressed .ply (pseudo-GT source)")
    ap.add_argument("--comp", default="/tmp/c24.ply", help="compressed .ply to train")
    ap.add_argument("--cams", default="/tmp/cams24.json")
    ap.add_argument("--out-dir", default="/mnt/home1/wyq/shortft/v24")
    ap.add_argument("--steps", type=int, nargs="+", default=[500, 1000, 2000])
    ap.add_argument("--lr-dc", type=float, default=2.5e-3)
    ap.add_argument("--lr-rest", type=float, default=1.25e-4)
    ap.add_argument("--dc-only", action="store_true")
    ap.add_argument("--mask", default="none", choices=["none", "clean"],
                    help="pixel-level anti-poison mask in the SH loss")
    ap.add_argument("--mask-rho", type=float, default=0.02)
    ap.add_argument("--mask-tau-min", type=float, default=0.04)
    ap.add_argument("--mask-min-cov", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--station-balanced", type=int, default=0,
                    help="1 = sample a unique 3D station first, then an orientation")
    ap.add_argument("--jitter-frac", type=float, default=0.0,
                    help="per-step translation jitter = frac * d_surf (0 = off)")
    ap.add_argument("--jitter-deg", type=float, default=3.0)
    ap.add_argument("--sh3d-lambda", type=float, default=0.0,
                    help="weight of the 3D SH anchor loss (0 = off)")
    ap.add_argument("--sh3d-n", type=int, default=20000,
                    help="number of active student gaussians to anchor")
    ap.add_argument("--sh3d-k", type=int, default=4)
    ap.add_argument("--sh3d-cone", type=float, default=10.0)
    ap.add_argument("--sh3d-mode", default="grad", choices=["grad", "colour"])
    ap.add_argument("--sh3d-ref", default="init", choices=["init", "teacher"])
    ap.add_argument("--sh3d-scope", default="visible", choices=["visible", "all"],
                    help="apply the anchor only to gaussians visible this frame")
    ap.add_argument("--ac-lambda", type=float, default=0.0,
                    help="L2 anchor on l>=2 SH coefficients")
    # ---- Stage 1 diagnostics (camera_free.md §3); all default to old behaviour
    ap.add_argument("--lr-cosine", action="store_true",
                    help="cosine LR decay from the initial lr to 5%% over the run")
    ap.add_argument("--sh-band", default="all", choices=["all", "le1", "dc"],
                    help="which SH bands receive gradients: all (default), "
                         "le1 = l<=1 only (l=2,3 frozen), dc = l=0 only")
    # ---- Stage 2 (camera_free.md §4); all default to off
    ap.add_argument("--trust-gamma", type=float, default=0.0,
                    help="weight of the 2D SH-direction trust map in the L1 term "
                         "(0 = off, i.e. the old uniform L1)")
    ap.add_argument("--trust-beta", type=float, default=2.0,
                    help="exponent on the direction-consistency term")
    ap.add_argument("--trust-box", type=int, default=1,
                    help="half-size of the foreground dilation used for Q(v)")
    ap.add_argument("--mine-alpha", type=float, default=0.0,
                    help="Stage 2 method 2: weight of the trust-weighted "
                         "teacher/student residual in the view-sampling "
                         "distribution (0 = uniform random, the old behaviour)")
    ap.add_argument("--refpsnr-n", type=int, default=0,
                    help="compute ref-PSNR (student vs teacher) on this many "
                         "virtual pool cameras at every step mark; 0 = off. "
                         "This is the training-side metric: no GT is touched.")
    ap.add_argument("--mine-stage1", type=int, default=400,
                    help="step at which the residual is re-estimated from the "
                         "partially distilled student")
    a = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(int(a.seed))
    random.seed(int(a.seed))
    os.makedirs(a.out_dir, exist_ok=True)

    cam_dicts = json.load(open(a.cams))
    cams = [make_cam(c, dev) for c in cam_dicts]

    # ---- station groups (method 2b)
    stations = None
    if int(a.station_balanced):
        groups = {}
        for i, c in enumerate(cam_dicts):
            key = tuple(round(float(v), 4) for v in c["C"])
            groups.setdefault(key, []).append(i)
        stations = list(groups.values())
        print(f"[v2] station-balanced: {len(stations)} stations / {len(cams)} cams",
              flush=True)

    # ---- jitter radii (method 3) -- deferred until `g` exists
    r_jit = None
    _jitter_pending = float(a.jitter_frac) > 0
    if False:
        from scipy.spatial import cKDTree
        import numpy as _np
        Pw = g.get_xyz.detach().cpu().numpy()
        Aw = g.get_opacity.detach().reshape(-1).cpu().numpy()
        tree = cKDTree(Pw[Aw > 0.3])
        Cc = _np.array([c["C"] for c in cam_dicts], dtype=_np.float64)
        d_surf = tree.query(Cc, k=1)[0]
        r_jit = float(a.jitter_frac) * d_surf
        print(f"[v2] jitter: r = {a.jitter_frac:g} * d_surf, "
              f"median r {_np.median(r_jit):.4f}", flush=True)

    # ---- AC anchor (method 4) -- deferred until `g` exists
    sh_init = None
    _ac_pending = float(a.ac_lambda) > 0
    if False:
        sh_init = torch.cat([g._features_dc.detach(), g._features_rest.detach()],
                            1).transpose(1, 2).clone()
        print(f"[v2] AC anchor on l>=2, lambda {a.ac_lambda:g}", flush=True)
    print(f"[v2] {len(cams)} virtual cameras, {cams[0].image_width}x{cams[0].image_height}",
          flush=True)

    _p = ArgumentParser()
    _pp = PipelineParams(_p)          # adds its own flags to _p
    _pa = _p.parse_args([])
    pp = _pp.extract(_pa)
    # background must match the scene the model was trained on: NeRF-Synthetic
    # (lego/ficus/...) is white-background, T&T / DB are black.  Rendering a
    # white-background model on black puts a dark halo around every silhouette
    # and the SH fit then wastes capacity compensating for it.
    _wb = bool(getattr(pp, "white_background", False))
    bg = torch.tensor([1.0, 1.0, 1.0] if _wb else [0.0, 0.0, 0.0],
                      dtype=torch.float32, device=dev)

    # ---- pseudo-GT from the UNCOMPRESSED model -----------------------------
    t0 = time.time()
    src = GaussianModel(3)
    src.load_ply(a.orig)
    teacher_model = src
    src.active_sh_degree = 3
    gts = []
    masks = []
    with torch.no_grad():
        for c in cams:
            gts.append(render(c, src, pp, bg)["render"].detach().clone())
            if str(a.mask) != "clean":
                continue
            H, W = c.image_height, c.image_width
            # --- main view depth
            out0 = render(c, src, pp, bg)
            D0 = out0["depth"].squeeze(0)
            z0 = 1.0 / D0.clamp_min(1e-6)
            # --- micro shifted view (fixed baseline/depth ratio)
            w2v = c.world_view_transform.transpose(0, 1)
            R0, tr0 = w2v[:3, :3], w2v[:3, 3]
            m = float(torch.median(z0[D0 > 1e-4])) if bool((D0 > 1e-4).any()) else 0.0
            w2v1 = torch.eye(4, device=D0.device)
            w2v1[:3, :3] = R0
            w2v1[:3, 3] = tr0 - (R0 @ (R0[0, :] * (a.mask_rho * m)))
            c1 = SimpleNamespace(
                FoVx=c.FoVx, FoVy=c.FoVy, image_width=W, image_height=H,
                world_view_transform=w2v1.transpose(0, 1).contiguous(),
                full_proj_transform=w2v1.transpose(0, 1).contiguous().unsqueeze(0).bmm(
                    getProjectionMatrix(ZN, ZF, c.FoVx, c.FoVy).transpose(0, 1)
                    .to(D0.device).unsqueeze(0)).squeeze(0),
                camera_center=w2v1.inverse()[3, :3],
                image_name=c.image_name + "_s", original_image=None)
            out1 = render(c1, src, pp, bg)
            D1 = out1["depth"].squeeze(0)
            z1 = 1.0 / D1.clamp_min(1e-6)
            solid = (D1 > 1e-4) & ((z1 - z0).abs() < 0.05 * z0)
            if int(solid.sum()) < 100:
                masks.append(None)
                continue
            # --- cycle error: project view-0 pixels into view 1
            vv, uu = torch.meshgrid(
                torch.arange(H, device=D0.device, dtype=torch.float32),
                torch.arange(W, device=D0.device, dtype=torch.float32),
                indexing="ij")
            fx, fy = W / (2 * math.tan(c.FoVx / 2)), H / (2 * math.tan(c.FoVy / 2))
            x0 = (uu + 0.5 - W / 2) / fx * z0
            y0 = (vv + 0.5 - H / 2) / fy * z0
            P0 = torch.stack([x0, y0, z0], dim=-1)
            Rrel = R0 @ R0.transpose(0, 1)
            trel = w2v1[:3, 3] - Rrel @ tr0
            P1 = P0 @ Rrel.transpose(0, 1) + trel
            zz = P1[..., 2].clamp_min(1e-6)
            gx = (fx * P1[..., 0] / zz + W / 2) / (W - 1) * 2 - 1
            gy = (fy * P1[..., 1] / zz + H / 2) / (H - 1) * 2 - 1
            inside = (zz > 1e-3) & (gx.abs() <= 1) & (gy.abs() <= 1)
            samp = torch.nn.functional.grid_sample(
                z1.unsqueeze(0).unsqueeze(0),
                torch.stack([gx, gy], -1).unsqueeze(0),
                align_corners=True, mode="bilinear", padding_mode="zeros")[0, 0]
            ec = ((P1[..., 2] - samp).abs()
                  / (torch.maximum(P1[..., 2].abs(), samp.abs()) + 1e-6))
            ok = solid & inside
            tau = max(float(a.mask_tau_min),
                      3.0 * float(torch.median(ec[ok]))) if int(ok.sum()) > 100 else 1.0
            mask = ok & (ec < tau)
            if float(mask.float().mean()) < float(a.mask_min_cov):
                masks.append(None)          # whole-frame artefact -> drop the view
                print(f"[mask] drop {c.image_name}: coverage "
                      f"{float(mask.float().mean()):.3f}", flush=True)
                continue
            masks.append(mask)
    if str(a.mask) == "clean":
        kept = [i for i, mm in enumerate(masks) if mm is not None]
        print(f"[mask] {len(kept)}/{len(cams)} views kept; mean coverage "
              f"{sum(float(masks[i].float().mean()) for i in kept)/max(len(kept),1):.3f}",
              flush=True)
        if len(kept) < 2:
            raise SystemExit("[mask] too few usable views")
        cams = [cams[i] for i in kept]
        gts = [gts[i] for i in kept]
        masks = [masks[i] for i in kept]
    print(f"[v2] rendered {len(gts)} pseudo-GT in {time.time()-t0:.1f}s "
          f"({sum(g.numel() for g in gts)*4/1048576:.0f} MB on GPU)", flush=True)
    del src
    torch.cuda.empty_cache()

    # =====================================================================
    # Stage 2 method 1: 2D SH direction trust map W_trust,v(x)
    # =====================================================================
    # The per-gaussian active observation direction v*_i (gradient-magnitude
    # argmax, 4-21 deg accuracy per REPORT §12-§14) is projected into 2D by
    # swapping the teacher's RGB for the scalar direction-consistency value
    # s_{i,v} and letting the ordinary rasteriser alpha-composite it.  That
    # keeps the map pixel-aligned with the RGB loss and never drops a pixel.
    wtrust = None
    p_sample = None
    need_trust = (float(a.trust_gamma) > 0.0) or (float(a.mine_alpha) > 0.0)
    if need_trust:
        ttr = time.time()
        from probe_sh_triangulation import fib_dirs
        if float(a.jitter_frac) > 0:
            print("[trust] jitter and trust are mutually exclusive this run; "
                  "trust uses the un-jittered cameras", flush=True)
        with torch.no_grad():
            tdc = teacher_model._features_dc.detach()
            trest = teacher_model._features_rest.detach()
            Nt = tdc.shape[0]
            sdc = torch.cat([tdc, trest], 1).transpose(1, 2)      # (Nt,3,16)
            Eac = (trest ** 2).sum(dim=(1, 2))
            e_raw = torch.log1p(Eac / Eac.median().clamp_min(1e-12))
            # dividing by a global constant keeps s in [0,1] so the renderer's
            # clamp(0,1) is a no-op; the per-frame mean normalisation below
            # cancels it exactly anyway.
            e = (e_raw / e_raw.max().clamp_min(1e-12)).reshape(-1)
            dirsM = fib_dirs(64).float()
            d1, d2 = _tangent_derivs(3, dirsM)
            vstar = _active_dirs(sdc, d1, d2, dirsM)              # (Nt,3)
            txyz = teacher_model.get_xyz.detach()
            col3 = torch.zeros(Nt, 3, device="cuda")
            bg0 = torch.zeros(3, device="cuda")
            beta = float(a.trust_beta)
            wtrust = []
            for k, c in enumerate(cams):
                u = txyz - c.camera_center.reshape(1, 3)
                u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-9)
                cs = (vstar * u).sum(-1).clamp_min(0.0)
                s = e * cs.pow(beta)
                col3[:, 0] = s; col3[:, 1] = s; col3[:, 2] = s
                W = render(c, teacher_model, pp, bg0,
                           override_color=col3)["render"][0]
                wtrust.append((W / W.mean().clamp_min(1e-9)).detach())
            del sdc, d1, d2, vstar, col3
            torch.cuda.empty_cache()
        print(f"[trust] gamma {a.trust_gamma:g} beta {beta:g}: "
              f"{len(wtrust)} 2D trust maps in {time.time()-ttr:.1f}s "
              f"({sum(w.numel() for w in wtrust)*4/1048576:.0f} MB)", flush=True)

    # ---- Stage 2 method 2: Q(v) = trust-weighted compression residual -----
    def _residual_scores():
        q = []
        with torch.no_grad():
            for k, c in enumerate(cams):
                Is = render(c, g, pp, bg)["render"]
                d = (gts[k] - Is).abs().mean(0)
                q.append(float((wtrust[k] * d).mean()))
        return np.asarray(q, dtype=np.float64)

    def _make_sampler(alpha_mine, q):
        if alpha_mine <= 0.0:
            return None
        q = np.clip(q, 0.0, None)
        s = q.sum()
        p = (1.0 - alpha_mine) / len(q) + alpha_mine * (q / s if s > 0 else 1.0 / len(q))
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        return cdf

    wtrust_q = None
    # (the initial Q(v) is computed below, once the student `g` exists)

    # ---- trainable SH on the COMPRESSED model -----------------------------
    g = GaussianModel(3)
    g.load_ply(a.comp)
    g.active_sh_degree = 3
    for p in (g._xyz, g._scaling, g._rotation, g._opacity):
        p.requires_grad_(False)
    groups = [{"params": [g._features_dc], "lr": a.lr_dc}]
    if not a.dc_only:
        groups.append({"params": [g._features_rest], "lr": a.lr_rest})
    g.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    print(f"[v2] trainable: {'DC only' if a.dc_only else 'DC + rest'}  "
          f"lr {a.lr_dc:g}/{a.lr_rest:g}", flush=True)
    # Stage 1 band control: freeze the grad of everything above `nkeep` rest
    # coefficients (index 0..2 = l=1, 3..7 = l=2, 8..14 = l=3).
    nkeep_rest = {"all": 15, "le1": 3, "dc": 0}[str(a.sh_band)]
    base_lrs = [float(gr["lr"]) for gr in groups]
    T_max = max(int(s) for s in a.steps)
    if str(a.sh_band) != "all" or a.dc_only:
        print(f"[v2] SH band: {a.sh_band} (rest coeffs trained: {nkeep_rest})",
              flush=True)
    if a.lr_cosine:
        print(f"[v2] cosine LR decay over {T_max} steps", flush=True)

    # ---- Stage 2 method 2: initial Q(v) from the just-compressed student --
    if float(a.mine_alpha) > 0.0 and wtrust is not None:
        p_sample = _make_sampler(float(a.mine_alpha), _residual_scores())
        print(f"[mine] alpha {a.mine_alpha:g}: initial Q(v) estimated; "
              f"re-estimate at step {a.mine_stage1}", flush=True)

    # ---------------- Step 1: 3D SH anchor (camera-free) ----------------
    sh3d = None
    if float(a.sh3d_lambda) > 0:
        from utils.sh_utils import eval_sh as _eval_sh
        from probe_sh_triangulation import fib_dirs as _fib
        from scipy.spatial import cKDTree as _KD
        import numpy as _np
        deg = int(round(math.sqrt(g._features_rest.shape[1] + 1))) - 1
        ncoef = (deg + 1) ** 2
        dirs32 = _fib(32).float()
        with torch.no_grad():
            # basis matrix: colour_j(d) = sum_j c_j * B[d, j]
            cf = torch.zeros(1, 3, ncoef, device="cuda")
            B32 = torch.zeros(32, ncoef, device="cuda")
            for i in range(32):
                vals = []
                for j in range(ncoef):
                    cf.zero_(); cf[0, 0, j] = 1.0
                    vals.append(_eval_sh(deg, cf, dirs32[i:i + 1])[0, 0])
                B32[i] = torch.stack(vals)
            sdc = torch.cat([g._features_dc, g._features_rest], 1).transpose(1, 2).detach()
            alpha = g.get_opacity.detach().reshape(-1)
            Eac = (sdc[:, :, 4:] ** 2).sum(dim=(1, 2))
            idx = torch.nonzero(alpha > 0.1).flatten()
            if idx.numel() > int(a.sh3d_n):
                idx = idx[torch.argsort(Eac[idx], descending=True)[: int(a.sh3d_n)]]
            if str(a.sh3d_mode) == "grad":
                # spherical tangential gradient magnitude via finite differences
                dirsM = _fib(64).float()
                eps = 1e-3
                up = torch.tensor([0.0, 1.0, 0.0], device="cuda")
                t1 = torch.cross(up.expand_as(dirsM), dirsM)
                t1 = t1 / t1.norm(dim=1, keepdim=True).clamp_min(1e-9)
                t2 = torch.cross(dirsM, t1)
                # basis values at d, d +- eps*t1, d +- eps*t2
                def basis_at(D):
                    dd = D / D.norm(dim=1, keepdim=True).clamp_min(1e-9)
                    out = torch.zeros(16, D.shape[0], device="cuda")
                    cf0 = torch.zeros(1, 3, 16, device="cuda")
                    for j in range(16):
                        cf0.zero_(); cf0[0, 0, j] = 1.0
                        out[j] = _eval_sh(deg, cf0.expand(D.shape[0], -1, -1), dd)[:, 0]
                    return out                      # (16, M)
                B0 = basis_at(dirsM)
                Bp1 = basis_at(dirsM + eps * t1); Bm1 = basis_at(dirsM - eps * t1)
                Bp2 = basis_at(dirsM + eps * t2); Bm2 = basis_at(dirsM - eps * t2)
                d1 = (Bp1 - Bm1) / (2 * eps)        # (16, M)
                d2 = (Bp2 - Bm2) / (2 * eps)
                coefm = sdc[idx]                    # (n, 3, 16)
                gm = torch.zeros(len(idx), 64, device="cuda")
                for ch in range(3):
                    cm = coefm[:, ch]               # (n,16)
                    g1 = cm @ d1                    # (n,M)
                    g2 = cm @ d2
                    gm = gm + g1 * g1 + g2 * g2
                gm = torch.sqrt(gm.clamp_min(1e-20))
                d_star = dirsM[torch.argmax(gm, dim=1)]
            else:
                col = torch.einsum("nj,kj->nk", sdc[idx, 0], B32)     # (n,32)
                d_star = dirs32[torch.argmax(col, dim=1)]
            up = torch.tensor([0.0, 1.0, 0.0], device="cuda")
            e1 = torch.cross(up.expand_as(d_star), d_star)
            e1 = e1 / e1.norm(dim=1, keepdim=True).clamp_min(1e-9)
            e2 = torch.cross(d_star, e1)
            cone = math.radians(float(a.sh3d_cone))
            angs = torch.linspace(0, 2 * math.pi, int(a.sh3d_k) + 1, device="cuda")[:-1]
            rad = torch.full_like(angs, cone * 0.7)
            D3 = (torch.cos(rad)[None, :, None] * d_star[:, None, :]
                  + torch.sin(rad)[None, :, None] *
                  (torch.cos(angs)[None, :, None] * e1[:, None, :]
                   + torch.sin(angs)[None, :, None] * e2[:, None, :]))
            D3 = D3 / D3.norm(dim=2, keepdim=True).clamp_min(1e-9)   # (n,K,3)
            txyz = teacher_model.get_xyz.detach().cpu().numpy()
            top = teacher_model.get_opacity.detach().reshape(-1).cpu().numpy()
            keep = top > 0.3
            txyz = txyz[keep]
            tsh = torch.cat([teacher_model._features_dc.detach(), teacher_model._features_rest.detach()],
                            1).transpose(1, 2)[torch.as_tensor(keep, device="cuda")]
            talpha = teacher_model.get_opacity.detach().reshape(-1).to(torch.bool)[None]
            talpha = teacher_model.get_opacity.detach().reshape(-1).cpu().numpy()[keep]
            talpha = torch.as_tensor(talpha, device="cuda")
            tree = _KD(txyz)
            mu = g.get_xyz.detach()[idx].cpu().numpy()
            _, nn = tree.query(mu, k=4)
            nbr = torch.as_tensor(nn, device="cuda").reshape(-1)      # (n*4,)
            arep = torch.arange(D3.shape[0], device="cuda").repeat_interleave(4)
            cf3 = tsh[nbr]                                            # (n*4,3,16)
            w = talpha[nbr]
            refs = []
            for kk in range(D3.shape[1]):
                ccol = _eval_sh(deg, cf3, D3.repeat_interleave(4, dim=0)[:, kk, :])  # (n*4,3)
                agg = torch.zeros(D3.shape[0], 3, device="cuda").index_add_(0, arep, ccol * w[:, None])
                wsum = torch.zeros(D3.shape[0], device="cuda").index_add_(0, arep, w)
                refs.append(agg / wsum.clamp_min(1e-9)[:, None])
            if str(a.sh3d_ref) == "init":
                # variant B: anchor to the student's OWN initial SH colour
                refs = []
                for kk in range(D3.shape[1]):
                    ccol = _eval_sh(deg, sdc[idx], D3[:, kk, :])   # (n,3)
                    refs.append(ccol.detach())
                ref = torch.stack(refs, dim=1)
            else:
                ref = torch.stack(refs, dim=1)                    # (n,K,3)
            sh3d = dict(idx=idx, D=D3.detach(), ref=ref.detach(), K=D3.shape[1], deg=deg)
        print(f"[v2] 3D SH anchor: {sh3d['idx'].numel()} gaussians x {sh3d['K']} dirs, "
              f"lambda {a.sh3d_lambda:g}", flush=True)

    # ---- training-side ref-PSNR monitor (student vs teacher on the SAME
    # virtual pool cameras the distillation uses; zero GT involved).  A pool
    # that does not supervise anything shows up here as a flat / NaN curve --
    # the `lego` slot-orientation bug was exactly that (loss 0.00000 for 1000
    # steps) and would have been caught at step 0.
    ref_ev = []
    if int(a.refpsnr_n) > 0:
        step_ev = max(1, len(cams) // int(a.refpsnr_n))
        ref_ev = list(range(0, len(cams), step_ev))[:int(a.refpsnr_n)]
        print(f"[refpsnr] monitoring {len(ref_ev)} of {len(cams)} virtual "
              f"cameras at every step mark", flush=True)

    def _refpsnr_pool(step):
        if not ref_ev:
            return float("nan")
        vals = []
        with torch.no_grad():
            for kk in ref_ev:
                im = render(cams[kk], g, pp, bg)["render"]
                mse = float(((im - gts[kk]) ** 2).mean())
                vals.append(10.0 * math.log10(1.0 / max(mse, 1e-12)))
        m = float(sum(vals) / len(vals))
        print(f"REFPSNR|step={step}|pool_mean={m:.4f}|n={len(vals)}|"
              f"min={min(vals):.4f}|max={max(vals):.4f}", flush=True)
        return m

    _refpsnr_pool(0)          # pre-distillation baseline

    marks = sorted(set(a.steps))
    t0 = time.time()
    ema = 0.0
    done = 0
    for step in range(1, max(marks) + 1):
        if _jitter_pending and r_jit is None:
            _jitter_pending = False
            from scipy.spatial import cKDTree
            import numpy as _np
            Pw = g.get_xyz.detach().cpu().numpy()
            Aw = g.get_opacity.detach().reshape(-1).cpu().numpy()
            tree = cKDTree(Pw[Aw > 0.3])
            Cc = _np.array([c["C"] for c in cam_dicts], dtype=_np.float64)
            d_surf = tree.query(Cc, k=1)[0]
            r_jit = float(a.jitter_frac) * d_surf
            print(f"[v2] jitter: r = {a.jitter_frac:g} * d_surf, "
                  f"median r {_np.median(r_jit):.4f}", flush=True)
        if _ac_pending:
            _ac_pending = False
            sh_init = torch.cat([g._features_dc.detach(), g._features_rest.detach()],
                                1).transpose(1, 2).clone()
            print(f"[v2] AC anchor on l>=2, lambda {a.ac_lambda:g}", flush=True)
        if p_sample is not None:
            # Stage 2 method 2: sample the view by trust-weighted compression
            # residual instead of uniformly
            k = int(np.searchsorted(p_sample, random.random(), side="right"))
            k = min(max(k, 0), len(cams) - 1)
        elif stations is not None:
            k = random.choice(random.choice(stations))
        else:
            k = random.randint(0, len(cams) - 1)
        cam_k = cams[k]
        if r_jit is not None and float(r_jit[k]) > 0:
            rr = float(r_jit[k])
            cd = cam_dicts[k]
            Wm = _np.asarray(cd["w2v"], dtype=_np.float64).copy()
            dx = _np.random.uniform(-rr, rr, 3)
            Cd = Wm[:3, :3].T @ (-Wm[:3, 3]) + dx        # new centre
            ax = _np.random.normal(size=3)
            ax /= _np.linalg.norm(ax) + 1e-12
            th = _np.radians(_np.random.uniform(-float(a.jitter_deg),
                                                float(a.jitter_deg)))
            K = _np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]],
                           [-ax[1], ax[0], 0]])
            Rj = _np.eye(3) + _np.sin(th) * K + (1 - _np.cos(th)) * (K @ K)
            Rn = Rj @ Wm[:3, :3]
            w2v2 = _np.eye(4)
            w2v2[:3, :3] = Rn
            w2v2[:3, 3] = -Rn @ Cd
            cd2 = dict(cd)
            cd2["w2v"] = w2v2.tolist()
            cd2["C"] = Cd.tolist()
            cam_k = make_cam(cd2, dev)
        _out = render(cam_k, g, pp, bg)
        img = _out["render"]
        _rad = _out.get("radii", None)
        _vis = (_rad > 0) if _rad is not None else None
        if _vis is not None and _vis.numel() != g.get_xyz.shape[0]:
            _vis = None
        gt = gts[k]
        if r_jit is not None and float(r_jit[k]) > 0:
            # teacher and student MUST see the same (jittered) camera
            gt = render(cam_k, teacher_model, pp, bg)["render"].detach()
        if str(a.mask) == "clean":
            mk = masks[k]
            den = mk.float().sum().clamp_min(1.0)
            l1m = ((img - gt).abs().mean(0) * mk.float()).sum() / den
            img_f = torch.where(mk.unsqueeze(0), img, gt.detach())
            loss = 0.8 * l1m + 0.2 * (1.0 - ssim(img_f, gt))
        else:
            if wtrust is not None and float(a.trust_gamma) > 0.0 \
                    and r_jit is None:
                # Stage 2 method 1: foreground + trust focused L1.  Base weight
                # 1 keeps every pixel (no high-frequency edge is dropped, which
                # is exactly why the anti-poison mask of REPORT §19 failed);
                # the gamma term pulls the gradient back onto the subject.
                w = 1.0 + float(a.trust_gamma) * wtrust[k]
                l1t = ((img - gt).abs().mean(0) * w).sum() / w.sum().clamp_min(1e-9)
            else:
                l1t = l1_loss(img, gt)
            loss = 0.8 * l1t + 0.2 * (1.0 - ssim(img, gt))
        if sh3d is not None:
            ntot = sh3d["idx"].numel()
            B = int(min(4096, ntot))
            if str(a.sh3d_scope) == "visible" and _vis is not None:
                _vflat = _vis.reshape(-1).bool()
                _safe = sh3d["idx"].clamp_max(_vflat.numel() - 1)
                cand = torch.nonzero(_vflat[_safe]).flatten()
                if cand.numel() >= 64:
                    pick = cand[torch.randint(0, cand.numel(),
                                              (min(B, cand.numel()),), device="cuda")]
                else:
                    pick = torch.zeros(0, dtype=torch.long, device="cuda")
            else:
                pick = torch.randint(0, ntot, (B,), device="cuda")
            si = sh3d["idx"][pick]
            Dd = sh3d["D"][pick]                      # (B,K,3)
            Rf = sh3d["ref"][pick]                    # (B,K,3)
            cs = torch.cat([g._features_dc, g._features_rest], 1).transpose(1, 2)[si]  # (B,3,16)
            if pick.numel() > 0:
                acc3 = 0.0
                for kk in range(sh3d["K"]):
                    cc = _eval_sh(sh3d['deg'], cs, Dd[:, kk, :])   # (n,3)
                    acc3 = acc3 + ((cc - Rf[:, kk, :]) ** 2).sum()
                loss = loss + float(a.sh3d_lambda) * acc3 / (
                    pick.numel() * sh3d["K"])
        if sh_init is not None:
            sh_now = torch.cat([g._features_dc, g._features_rest], 1).transpose(1, 2)
            loss = loss + float(a.ac_lambda) * (
                (sh_now[:, :, 4:] - sh_init[:, :, 4:]) ** 2).sum()
        loss.backward()
        # Stage 1 band control: zero the gradient of the frozen l>=2 coefficients
        if nkeep_rest < 15 and g._features_rest.grad is not None and not a.dc_only:
            g._features_rest.grad[:, nkeep_rest:] = 0.0
        g.optimizer.step()
        g.optimizer.zero_grad(set_to_none=True)
        if a.lr_cosine:
            # explicit multiplier rather than a scheduler: the param groups start
            # with lr 0.0 and carry per-group base lrs, which a stock scheduler
            # would clobber.
            f = 0.5 * (1.0 + math.cos(math.pi * min(step, T_max) / T_max))
            f = 0.05 + 0.95 * f
            for gr, bl in zip(g.optimizer.param_groups, base_lrs):
                gr["lr"] = bl * f
        ema = 0.9 * ema + 0.1 * float(loss)
        if p_sample is not None and step == int(a.mine_stage1) \
                and int(a.mine_stage1) < max(marks):
            # Stage 2 stage-2: re-estimate the residual with the partially
            # distilled student and re-target the remaining budget at views
            # that still have real colour error.
            q1 = _residual_scores()
            p_sample = _make_sampler(float(a.mine_alpha), q1)
            q0s = np.asarray(sorted(q1), dtype=np.float64)
            print(f"[mine] step {step}: Q re-estimated, "
                  f"range {q1.min():.5f}-{q1.max():.5f} "
                  f"ratio {q1.max()/max(q1.min(),1e-12):.1f}x", flush=True)
        if step in marks:
            torch.cuda.synchronize()
            _refpsnr_pool(step)
            out = os.path.join(a.out_dir, f"sh{step}.ply")
            g.save_ply(out)
            print(f"[v2] step {step:5d}  loss {ema:.5f}  wall {time.time()-t0:.1f}s "
                  f"-> {out}", flush=True)
            done += 1
    try:
        print(f"[v2] peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB",
              flush=True)
    except Exception:
        pass
    print("[v2] done", flush=True)


if __name__ == "__main__":
    main()
