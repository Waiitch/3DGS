#!/usr/bin/env python3
"""Stage 3 method 3 CLI: build the 2D horizontal SDF contour ring pool.

    python gen_sdf_ring_pool.py --scenes truck,train,room,drjohnson \
        --prefix /tmp/s3sdf_ --levels quantile

Level anchoring (`--levels`):
    quantile  (default) levels = the 10/30/50/70/90 percentiles of the v2 ring's
              own distance-to-surface, so the SDF pool has the SAME radial band
              as the already-validated v2 ring and only its horizontal SHAPE
              changes.  This is the clean ablation camera_free.md §5 wants.
    fixed     levels = {0.15,0.35,0.65,1.05,1.50} * k * r_core, the plan's literal
              reading with W_2D = k * r_core (k from --w-mult).  Reported for
              comparison only: the plan's W_2D = 2*sqrt(lam2) is 4.5x r_core on
              truck, which puts every contour far outside the validated band.

Output: <prefix>sdf_<scene>.json with M8-median intrinsics (same convention as
`gen_2d_ring_pool_v2.py`), so `fix34_pools.py`-style rewriting applies unchanged.
"""
import json
import sys
from argparse import ArgumentParser

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
import o2pool as OP                                             # noqa: E402

FIXED_LEVELS = (0.15, 0.35, 0.65, 1.05, 1.50)


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="truck,train,room,drjohnson")
    ap.add_argument("--per-ring", type=int, default=36)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--close", type=int, default=5)
    ap.add_argument("--n-theta", type=int, default=1440)
    ap.add_argument("--levels", default="quantile", choices=["quantile", "fixed"])
    ap.add_argument("--w-mult", type=float, default=1.0,
                    help="fixed mode only: W_2D = w_mult * r_core")
    ap.add_argument("--ref-ring", default="/tmp/ring2d_{}.json",
                    help="v2 ring used to anchor the quantile levels")
    ap.add_argument("--prefix", default="/tmp/s3sdf_")
    ap.add_argument("--out", default="{p}sdf_{sn}.json")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    for sn in a.scenes.split(","):
        sn = sn.strip()
        if not sn:
            continue
        print(f"########## {sn} ##########", flush=True)
        prof = OP.Prof(a.profile)
        G = OP.gravity_and_core(sn, prof=prof)
        if a.levels == "quantile":
            r = OP.ring_dsurf_quantiles(G, a.ref_ring.format(sn))
            if r is None:
                print(f"  [{sn}] no reference ring, falling back to fixed",
                      flush=True)
                lv = [x * a.w_mult * G.r_core for x in FIXED_LEVELS]
                anchor = "fixed(fallback)"
            else:
                lv, dmed = r
                anchor = f"quantile(v2 dsurf median {dmed:.3f})"
        else:
            lv = [x * a.w_mult * G.r_core for x in FIXED_LEVELS]
            anchor = f"fixed {a.w_mult:g}x r_core"
        print(f"  levels [{anchor}]: " + " ".join(f"{x:.3f}" for x in lv),
              flush=True)
        fwds, D, lo, cell, occfrac = OP.sdf_rings(
            G, lv, per_ring=a.per_ring, n_theta=a.n_theta, res=a.res,
            close=a.close, profile=prof)
        cams = OP.rings_to_cams(fwds, sn, G.g_axis, prof=prof)
        json.dump(cams, open(a.out.format(p=a.prefix, sn=sn), "w"))
        print("  " + OP.audit_pool(cams, sn, G), flush=True)
        print(f"  saved {len(cams)} -> {a.out.format(p=a.prefix, sn=sn)}",
              flush=True)
        prof.report()


if __name__ == "__main__":
    main()
