#!/usr/bin/env python3
"""Stage 3 method 4: build the indoor V(x) ray-corridor camera pool.

    python gen_vcorridor_pool.py --scenes room,drjohnson,playroom \
        --n-stat 80 --prefix /tmp/s3vcor_

Also prints the plan's zero-GT "does this scene have a cohesive interior cavity"
statistic -- peak concentration of V(x), i.e.
`mean(V over the top 5% of free voxels) / mean(V over all free voxels)` -- which
is what §5 of camera_free.md proposes to gate method 4 on, and which is the only
candidate found so far that might also gate the SDF contour ring.
"""
import json
import sys
from argparse import ArgumentParser

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
import o2pool as OP                                             # noqa: E402


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson,truck,train")
    ap.add_argument("--n-stat", type=int, default=80)
    ap.add_argument("--top-frac", type=float, default=0.05)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--core-mult", type=float, default=1.5)
    ap.add_argument("--k-active", type=int, default=3000)
    ap.add_argument("--nms-deg", type=float, default=55.0)
    ap.add_argument("--pool-only", action="store_true",
                    help="only build the pool for scenes in --pool-scenes")
    ap.add_argument("--pool-scenes", default="room,drjohnson,playroom")
    ap.add_argument("--prefix", default="/tmp/s3vcor_")
    ap.add_argument("--out", default="{p}pool_{sn}.json")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()

    rows = []
    for sn in a.scenes.split(","):
        sn = sn.strip()
        if not sn:
            continue
        print(f"########## {sn} ##########", flush=True)
        prof = OP.Prof(a.profile)
        V = OP.vfield(sn, core_mult=a.core_mult, res=a.res,
                      k_active=a.k_active, prof=prof)
        G = OP.gravity_and_core(sn, prof=None)
        print(f"  peak concentration (top5% / mean of free V) = {V['conc']:.2f}  "
              f"free={V['nfree']}  R98={V['R98']:.2f}", flush=True)
        rows.append((sn, V["conc"]))
        if a.pool_only and sn not in a.pool_scenes.split(","):
            print("  (skipping pool export)", flush=True)
            continue
        fwds, thr = OP.vcorridor_pool(sn, V, n_stat=a.n_stat,
                                      top_frac=a.top_frac, r_core=G.r_core,
                                      nms_deg=a.nms_deg, prof=prof)
        if fwds is None:
            print("  no corridor stations", flush=True)
            continue
        cams = OP.vcorridor_to_cams(fwds, sn, G.g_axis, prof=prof)
        json.dump(cams, open(a.out.format(p=a.prefix, sn=sn), "w"))
        print(f"  pool: {len(cams)} cams -> {a.out.format(p=a.prefix, sn=sn)}",
              flush=True)
        prof.report()

    print("\n=== zero-GT peak concentration (higher = cohesive interior) ===")
    for sn, c in rows:
        print(f"  {sn:12s} {c:8.2f}")


if __name__ == "__main__":
    main()
