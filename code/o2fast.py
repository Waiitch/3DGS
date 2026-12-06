#!/usr/bin/env python3
"""Stage 0 shared fast attribute cache for the teacher `.ply` files.

WHY
---
`GaussianModel.load_ply` costs **~5 s per scene** (measured 2026-12-06, truck,
2 055 713 vertices): `PlyData.read` plus 16 per-property `np.asarray` calls over
1-3 M vertices, all pure Python, then a 0.5 GB H2D copy.  Every pool-building
stage (ring generation, coverage filter, D-optimal selection) needs the same
handful of attributes, so that 5 s is paid three times for nothing.

WHAT
----
One-time cache write, then `np.load` (uncompressed, page-cache friendly) on every
subsequent run.

BIT-IDENTITY
------------
The cache stores **the post-activation tensors the scripts actually consume**, as
produced by the original `load_ply` + `get_*` path:

    xyz        = g.get_xyz                  (N, 3)
    opacity    = g.get_opacity              (N, 1)   sigmoid already applied
    scaling    = g.get_scaling              (N, 3)   exp already applied
    rotation   = g.get_rotation             (N, 4)   normalize already applied
    feats      = cat([_features_dc, _features_rest], 1)  -> (N, 16, 3)
    feats_ch0  = feats[:, :, 0]                       -> (N, 16)   R-channel SH

so a cache hit hands the caller exactly the same float32 values, with no
re-computation of any activation.  Verify with `--verify`, which compares a
cache hit against a fresh `load_ply` for every attribute.

USAGE
-----
    from o2fast import load_attrs
    A = load_attrs("/path/to/point_cloud.ply")
    xyz = A.xyz            # torch CPU float32 (N,3), same as g.get_xyz.cpu()
    op  = A.opacity.reshape(-1)
    sh  = A.feats          # (N,16,3)

    python o2fast.py --ply ... --verify
"""
import json
import os
import sys
import time
from argparse import ArgumentParser
from types import SimpleNamespace

import numpy as np
import torch

GS = "/mnt/home1/wyq/3dgs/gaussian-splatting-original"
if GS not in sys.path:
    sys.path.insert(0, GS)

CACHE_ROOT = "/mnt/home1/wyq/nanogs-work/o2gpu5x/cache/attrs"
FILES = ("xyz", "opacity", "scaling", "rotation", "feats", "feats_ch0")
_WRITERS = []          # background cache writers, joined at interpreter exit


def _join_writers():
    for th in _WRITERS:
        if th.is_alive():
            th.join(timeout=120)


atexit_registered = False


def _ensure_atexit():
    global atexit_registered
    if not atexit_registered:
        import atexit
        atexit.register(_join_writers)
        atexit_registered = True


def cache_key(ply):
    st = os.stat(ply)
    return (f"{os.path.basename(os.path.dirname(os.path.dirname(ply)))}"
            f"_{os.path.basename(os.path.dirname(ply))}"
            f"_{st.st_size}_{int(st.st_mtime)}")


def cache_dir(ply, root=CACHE_ROOT):
    return os.path.join(root, cache_key(ply))


def is_cached(ply, root=CACHE_ROOT, keys=FILES):
    d = cache_dir(ply, root)
    # meta.json is written LAST, so a half-finished (or async-in-progress) cache
    # is never mistaken for a complete one.
    if not os.path.exists(os.path.join(d, "meta.json")):
        return False
    return all(os.path.exists(os.path.join(d, f"{k}.npy")) for k in keys)


def _arrays_from_model(g):
    """Exactly what the original slow path produced."""
    with torch.no_grad():
        arrays = {
            "xyz": g.get_xyz.detach().cpu().contiguous(),
            "opacity": g.get_opacity.detach().cpu().reshape(-1, 1).contiguous(),
            "scaling": g.get_scaling.detach().cpu().contiguous(),
            "rotation": g.get_rotation.detach().cpu().contiguous(),
        }
        feats = torch.cat([g._features_dc.detach(),
                           g._features_rest.detach()], 1).cpu().contiguous()
        arrays["feats"] = feats
        arrays["feats_ch0"] = feats[:, :, 0].contiguous()
    return arrays


def _arrays_from_raw(raw):
    """Same tensors, built from `fastply.read_ply_fast`.

    The activations run on CUDA because that is where `load_ply` puts the
    parameters, so `sigmoid`/`exp`/`normalize` produce identical rounding.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        o = torch.from_numpy(raw["opacity"]).to(dev)
        s = torch.from_numpy(raw["scaling"]).to(dev)
        r = torch.from_numpy(raw["rotation"]).to(dev)
        arrays = {
            "xyz": torch.from_numpy(raw["xyz"]).contiguous(),
            "opacity": torch.sigmoid(o).cpu().contiguous(),
            "scaling": torch.exp(s).cpu().contiguous(),
            "rotation": torch.nn.functional.normalize(r, dim=1).cpu().contiguous(),
        }
        feats = torch.cat([torch.from_numpy(raw["features_dc"]),
                           torch.from_numpy(raw["features_rest"])],
                          1).cpu().contiguous()
        arrays["feats"] = feats
        arrays["feats_ch0"] = feats[:, :, 0].contiguous()
    return arrays


def verify_fast_vs_slow(ply):
    """Build the cache both ways into temp roots and bit-compare."""
    import tempfile
    r_fast = tempfile.mkdtemp(prefix="o2fast_")
    r_slow = tempfile.mkdtemp(prefix="o2slow_")
    print("[verify] building fast cache ...", flush=True)
    t = time.perf_counter()
    build_cache(ply, r_fast, verbose=False, slow=False)
    t_fast = time.perf_counter() - t
    print("[verify] building slow cache ...", flush=True)
    t = time.perf_counter()
    build_cache(ply, r_slow, verbose=False, slow=True)
    t_slow = time.perf_counter() - t
    ok = True
    for k in FILES:
        a = np.load(os.path.join(cache_dir(ply, r_fast), f"{k}.npy"))
        b = np.load(os.path.join(cache_dir(ply, r_slow), f"{k}.npy"))
        same = a.shape == b.shape and bool(np.array_equal(a, b))
        ok &= same
        md = float(np.abs(a - b).max()) if a.shape == b.shape else float("nan")
        print(f"  {k:10s} {'bit-identical' if same else 'MISMATCH'}  "
              f"{a.shape}  max|d|={md:.3e}")
    print(f"  fast {t_fast:.2f} s   slow {t_slow:.2f} s   "
          f"speedup {t_slow/max(t_fast,1e-9):.1f}x")
    print("VERIFY:", "PASS" if ok else "FAIL")
    return ok

def build_cache(ply, root=CACHE_ROOT, verbose=True, slow=False, keys=None,
                async_write=True):
    """One-time: dump the consumed tensors.

    `slow=False` (default) uses `fastply.read_ply_fast` (one `np.fromfile` into a
    structured dtype, ~0.9 s cold on a 2 M-vertex file) instead of
    `GaussianModel.load_ply` (~4.8 s).  The activations are then applied on the
    SAME device `load_ply` uses (CUDA), so `sigmoid` / `exp` / `normalize` round
    identically.  `slow=True` keeps the original path and exists only so that
    `--verify` can compare a fast-built cache against a slow-built one.
    """
    t = time.perf_counter()
    d = cache_dir(ply, root)
    os.makedirs(d, exist_ok=True)
    if slow:
        from scene import GaussianModel
        g = GaussianModel(3)
        g.load_ply(ply)
        t_load = time.perf_counter() - t
        arrays = _arrays_from_model(g)
        del g
        torch.cuda.empty_cache()
    else:
        from fastply import read_ply_fast
        raw = read_ply_fast(ply)
        t_load = time.perf_counter() - t
        arrays = _arrays_from_raw(raw)
    want = FILES if keys is None else tuple(keys)
    meta = {"ply": os.path.abspath(ply), "n": int(arrays["xyz"].shape[0]),
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "load_s": round(t_load, 3), "slow": bool(slow),
            "sh_degree": int(round((arrays["feats"].shape[1]) ** 0.5)) - 1}

    def _write():
        for k in want:
            # NB: np.save appends ".npy" when the path lacks it, so the temp
            # name must already end in ".npy".
            tmp = os.path.join(d, f"{k}.tmp.npy")
            np.save(tmp, arrays[k].numpy())
            os.replace(tmp, os.path.join(d, f"{k}.npy"))
        with open(os.path.join(d, "meta.json.tmp"), "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(os.path.join(d, "meta.json.tmp"),
                   os.path.join(d, "meta.json"))

    if async_write:
        # The write is 130-400 MB and is pure cost on the FIRST run.  Overlap it
        # with the pool-building compute instead of skipping it: the thread is
        # registered for a join at interpreter exit (a bare daemon thread is
        # killed at shutdown and the cache would never be completed -- that bug
        # made every "warm" run rebuild).  meta.json lands last, so an
        # interrupted write is simply rebuilt next time.
        _ensure_atexit()
        import threading
        th = threading.Thread(target=_write, daemon=False)
        _WRITERS.append(th)
        th.start()
    else:
        _write()
    if verbose:
        print(f"[o2fast] cached {arrays['xyz'].shape[0]} gaussians "
              f"({t_load:.2f} s {'load_ply' if slow else 'fastply'}) -> {d}",
              flush=True)
    return d, arrays


def load_attrs(ply, root=CACHE_ROOT, rebuild=False, verbose=True, keys=None,
               cold=False):
    """Return the cached tensors as CPU float32 torch tensors.

    `keys` restricts the read to the attributes a caller actually needs: the
    full 16x3 SH block is 394 MB while the R-channel slice used by the
    pool-building stages is 132 MB, so the selection matters for cold reads.
    """
    want = FILES if keys is None else tuple(keys)
    if rebuild or not is_cached(ply, root, want):
        t = time.perf_counter()
        _, built = build_cache(ply, root, verbose=verbose, keys=want)
        if verbose:
            print(f"[o2fast] cache build {time.perf_counter()-t:.2f} s", flush=True)
        # use the freshly-built arrays directly: the write is needed for later
        # runs, but re-reading 600 MB back from disk on this run is not.
        return SimpleNamespace(**{k: built[k] for k in want})
    t = time.perf_counter()
    d = cache_dir(ply, root)
    arr = {}
    for k in want:
        arr[k] = torch.from_numpy(np.load(os.path.join(d, f"{k}.npy")))
    if verbose:
        print(f"[o2fast] cache hit {time.perf_counter()-t:.2f} s "
              f"({arr[want[0]].shape[0]} gaussians)", flush=True)
    return SimpleNamespace(**arr)


# --------------------------------------------------------------------------
def verify(ply, root=CACHE_ROOT):
    """Bit-exactness check of the cache against a fresh `load_ply`."""
    from scene import GaussianModel
    d = cache_dir(ply, root)
    if not is_cached(ply, root):
        build_cache(ply, root)
    g = GaussianModel(3)
    g.load_ply(ply)
    ref = {
        "xyz": g.get_xyz.detach().cpu(),
        "opacity": g.get_opacity.detach().cpu().reshape(-1, 1),
        "scaling": g.get_scaling.detach().cpu(),
        "rotation": g.get_rotation.detach().cpu(),
        "feats": torch.cat([g._features_dc.detach(),
                            g._features_rest.detach()], 1).cpu(),
    }
    ref["feats_ch0"] = ref["feats"][:, :, 0]
    ok = True
    for k in FILES:
        got = torch.from_numpy(np.load(os.path.join(d, f"{k}.npy")))
        same = (got.shape == ref[k].shape) and bool(torch.equal(got, ref[k]))
        if not same:
            ok = False
            md = float((got - ref[k]).abs().max()) if got.shape == ref[k].shape \
                else float("nan")
            print(f"  {k:10s} MISMATCH shape {tuple(got.shape)} vs "
                  f"{tuple(ref[k].shape)} max|d|={md:.3e}")
        else:
            print(f"  {k:10s} bit-identical  {tuple(got.shape)}")
    print("VERIFY:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--root", default=CACHE_ROOT)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-fast", action="store_true",
                    help="bit-compare the fastply cache against a load_ply cache")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.verify_fast:
        verify_fast_vs_slow(a.ply)
    elif a.verify:
        verify(a.ply, a.root)
    else:
        load_attrs(a.ply, a.root, rebuild=a.rebuild)
