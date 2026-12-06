#!/usr/bin/env python3
"""Fast binary PLY reader for the 3DGS attribute cache (o2fast cold start).

`GaussianModel.load_ply` costs 4.88 s on a 2 M-vertex / 510 MB file: `PlyData.read`
plus sixteen per-property `np.asarray` calls, all pure Python.  Every 3DGS ply is
a flat `binary_little_endian` table of float32 properties, so the whole thing is
one `np.fromfile` into a structured dtype.

Bit-identity: the file stores `property float`, so reading straight into float32
gives exactly the values `PlyData.read` produced.  `load_cache` applies no
further transform beyond the same reshape/permute `load_ply` does, and
`--verify-slow` checks the two paths byte for byte on every attribute.
"""
import os
import sys
import time
from argparse import ArgumentParser

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")

PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1",
             "uint8": "u1", "char": "i1", "int8": "i1", "short": "<i2",
             "ushort": "<u2", "int": "<i4", "uint": "<u4", "int32": "<i4",
             "uint32": "<u4"}


def read_ply_fast(path):
    """Return the same dict `GaussianModel.load_ply` would put in its parameters."""
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a ply")
        fmt = None
        elements = []          # [(name, count, [(type, name), ...]), ...]
        cur = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: EOF before end_header")
            s = line.strip().decode("ascii", "replace")
            if s == "end_header":
                break
            parts = s.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                cur = (parts[1], int(parts[2]), [])
                elements.append(cur)
            elif parts[0] == "property":
                if parts[1] == "list":
                    raise ValueError(f"{path}: list property unsupported")
                cur[2].append((parts[1], parts[2]))
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: format {fmt} unsupported (need "
                             f"binary_little_endian)")
        if not elements or elements[0][0] != "vertex":
            raise ValueError(f"{path}: first element is not `vertex`")
        name, n, props = elements[0]
        dtype = np.dtype([(pn, PLY_TYPES[pt]) for pt, pn in props])
        data = np.fromfile(f, dtype=dtype, count=n)
        if data.shape[0] != n:
            raise ValueError(f"{path}: truncated ({data.shape[0]}/{n})")
    dt = time.perf_counter() - t0

    def get(nm):
        return np.ascontiguousarray(data[nm])

    xyz = np.stack([get("x"), get("y"), get("z")], 1).astype(np.float32)
    opacity = get("opacity").reshape(-1, 1).astype(np.float32)
    scaling = np.stack([get(nm) for nm in
                        _sorted_suffix(data.dtype.names, "scale_")],
                       1).astype(np.float32)
    rotation = np.stack([get(nm) for nm in
                         _sorted_suffix(data.dtype.names, "rot")],
                        1).astype(np.float32)
    fdc = np.stack([get(nm) for nm in
                    _sorted_suffix(data.dtype.names, "f_dc_")],
                   1).astype(np.float32)                       # (N,3)
    fr_names = _sorted_suffix(data.dtype.names, "f_rest_")
    frest = np.stack([get(nm) for nm in fr_names], 1).astype(np.float32) \
        if fr_names else np.zeros((n, 0), np.float32)
    nsh = len(fr_names) // 3
    # (N, 3*nsh) -> (N, 3, nsh) -> transpose -> (N, nsh, 3), exactly like load_ply
    frest = frest.reshape(n, 3, nsh).transpose(0, 2, 1)
    return dict(xyz=xyz, opacity=opacity, scaling=scaling, rotation=rotation,
                features_dc=fdc.reshape(n, 1, 3), features_rest=frest,
                n=n, read_s=dt)


def _sorted_suffix(names, prefix):
    got = [nm for nm in names if nm.startswith(prefix)]
    return sorted(got, key=lambda x: int(x.split("_")[-1]))


def verify_slow(ply):
    """Bit-compare the fast reader against GaussianModel.load_ply."""
    import torch
    from scene import GaussianModel
    fast = read_ply_fast(ply)
    g = GaussianModel(3)
    t = time.perf_counter()
    g.load_ply(ply)
    slow_s = time.perf_counter() - t
    # compare against the RAW parameters: the reader must not apply any
    # activation, that is `o2fast.build_cache`'s job (so that the cache stores
    # exactly what `load_ply` put in the parameters).
    ref = {
        "xyz": g._xyz.detach().cpu(),
        "opacity": g._opacity.detach().cpu(),
        "scaling": g._scaling.detach().cpu(),
        "rotation": g._rotation.detach().cpu(),
        "features_dc": g._features_dc.detach().cpu(),
        "features_rest": g._features_rest.detach().cpu(),
    }
    ok = True
    for k, v in ref.items():
        got = torch.from_numpy(fast[k])
        same = got.shape == v.shape and bool(torch.equal(got, v))
        ok &= same
        md = (float((got - v).abs().max())
              if got.shape == v.shape else float("nan"))
        print(f"  {k:14s} {'bit-identical' if same else 'MISMATCH'}  "
              f"{tuple(got.shape)}  max|d|={md:.3e}")
    print(f"  fast read {fast['read_s']:.3f} s   GaussianModel.load_ply "
          f"{slow_s:.3f} s   speedup {slow_s/max(fast['read_s'],1e-9):.1f}x")
    print("VERIFY:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--verify-slow", action="store_true")
    a = ap.parse_args()
    if a.verify_slow:
        verify_slow(a.ply)
    else:
        d = read_ply_fast(a.ply)
        print(f"{a.ply}: n={d['n']} sh={d['features_rest'].shape} "
              f"{d['read_s']:.3f} s")
