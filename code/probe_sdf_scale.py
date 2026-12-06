#!/usr/bin/env python3
"""Stage 3 method 3 scale probe: what feature length does the 2D footprint give?

`camera_free.md` §5 asks for contour lines at
    D_2D(u, v) in {0.15, 0.35, 0.65, 1.05, 1.50} * W_2D
where W_2D is "the foreground core footprint's equivalent minor-axis width".
That wording admits two readings -- full minor width or semi-minor axis -- and
they differ by 2x, which is the difference between a usable pool and one that is
twice too far out.  This probe measures, for every scene:

  * the footprint's 2D PCA eigenvalues in the (e1, e2) horizontal frame
  * the implied semi-axes of a uniform ellipse (a = 2*sqrt(lam1), b = 2*sqrt(lam2))
  * r_core (the v2 ring's scale constant) and the v2 ring's median dsurf
  * the contour radii both readings would produce, and the dsurf they imply for
    a *circular* subject (radius R, where the contour is R + level*W_2D)

so the level set can be anchored to the already-validated distance-to-surface
band instead of guessed.
"""
import json
import sys
from argparse import ArgumentParser

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
import o2pool as OP                                             # noqa: E402

LEVELS = (0.15, 0.35, 0.65, 1.05, 1.50)


def footprint_grid(xy, res=256, margin=0.05):
    lo = xy.min(0)
    hi = xy.max(0)
    span = np.maximum(hi - lo, 1e-9)
    lo = lo - margin * span
    hi = hi + margin * span
    occ = np.zeros((res, res), dtype=bool)
    u = ((xy[:, 0] - lo[0]) / (hi[0] - lo[0]) * (res - 1)).astype(np.int64)
    v = ((xy[:, 1] - lo[1]) / (hi[1] - lo[1]) * (res - 1)).astype(np.int64)
    np.clip(u, 0, res - 1, out=u)
    np.clip(v, 0, res - 1, out=v)
    occ[v, u] = True
    cell = np.array([(hi[0] - lo[0]) / (res - 1), (hi[1] - lo[1]) / (res - 1)])
    return occ, lo, cell


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson,truck,train")
    ap.add_argument("--res", type=int, default=256)
    a = ap.parse_args()
    print(f"{'scene':10s} {'r_core':>7s} {'lam1':>8s} {'lam2':>8s} "
          f"{'a=2s1':>7s} {'b=2s2':>7s} {'occ%':>5s} "
          f"{'v2 dsurf':>9s} {'W=b radii':>28s} {'W=2b radii':>28s}")
    for sn in a.scenes.split(","):
        G = OP.gravity_and_core(sn, prof=None)
        xy = G.xy
        c = xy - xy.mean(0)
        cov = c.T @ c / len(c)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        a_semi = 2.0 * math_sqrt(max(ev[0], 0.0))
        b_semi = 2.0 * math_sqrt(max(ev[1], 0.0))
        occ, lo, cell = footprint_grid(xy, res=a.res)
        from scipy import ndimage
        occc = ndimage.binary_closing(occ, structure=np.ones((3, 3)))
        occc = ndimage.binary_fill_holes(occc)
        # v2 ring dsurf for reference
        v2 = []
        p = f"/tmp/ring2d_{sn}.json"
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(G.Pc)
            v2 = [float(tree.query(np.asarray(cc["C"]), k=1)[0])
                  for cc in json.load(open(p))[:200]]
            v2m = float(np.median(v2))
        except Exception:
            v2m = float("nan")
        rb = [l * b_semi for l in LEVELS]
        r2b = [2 * l * b_semi for l in LEVELS]
        print(f"{sn:10s} {G.r_core:7.2f} {ev[0]:8.3f} {ev[1]:8.3f} "
              f"{a_semi:7.2f} {b_semi:7.2f} {100*occc.mean():5.1f} "
              f"{v2m:9.2f} "
              f"{' '.join(f'{r:5.2f}' for r in rb):>28s} "
              f"{' '.join(f'{r:5.2f}' for r in r2b):>28s}")


def math_sqrt(x):
    import math
    return math.sqrt(x)


if __name__ == "__main__":
    main()
