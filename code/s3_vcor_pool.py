#!/usr/bin/env python3
"""Stage 3 method 4: turn a V-corridor pool into an equal-budget camera set.

Pipeline (identical to the validated v2 recipe, so the only new variable is the
corridor supply):
    corridor json  ->  coverage filter (keep 60%)  ->  match the Final intrinsics
    ->  union with the M8 anchor pool  ->  equal-budget RAND draw

    python s3_vcor_pool.py --scenes room,drjohnson --budget room=216,drjohnson=238
"""
import json
import sys
from argparse import ArgumentParser

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
import o2pool as OP                                             # noqa: E402


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson")
    ap.add_argument("--budget", default="room=216,drjohnson=238")
    ap.add_argument("--corridor", default="/tmp/s3vcor_pool_{}.json")
    ap.add_argument("--anchor", default="/tmp/fin_{}.json")
    ap.add_argument("--cov-mode", default="python", choices=["cuda", "python"])
    ap.add_argument("--keep-frac", type=float, default=0.60)
    ap.add_argument("--select", default="rand", choices=["rand", "dopt"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--prefix", default="/tmp/s3vcor_")
    a = ap.parse_args()
    budgets = {}
    for it in a.budget.split(","):
        if it.strip():
            k, v = it.split("=")
            budgets[k.strip()] = int(v)
    import random as _r
    _r.seed(0)
    for sn in a.scenes.split(","):
        sn = sn.strip()
        if not sn:
            continue
        print(f"########## {sn} ##########", flush=True)
        prof = OP.Prof(a.profile)
        try:
            cor = json.load(open(a.corridor.format(sn)))
        except FileNotFoundError:
            print(f"  missing {a.corridor.format(sn)}", flush=True)
            continue
        print(f"  corridor supply: {len(cor)}", flush=True)
        fn = OP.coverage_cuda if a.cov_mode == "cuda" else OP.coverage_python
        kept, covs = fn(cor, sn, keep_frac=a.keep_frac, prof=prof)
        print(f"  coverage[{a.cov_mode}]: kept {len(kept)}/{len(cor)} "
              f"p10/p50/p90={np.percentile(covs,[10,50,90]).round(3)}", flush=True)
        base = json.load(open(a.anchor.format(sn)))
        fx = float(np.median([c["fx"] for c in base]))
        fy = float(np.median([c["fy"] for c in base]))
        W = float(np.median([c["W"] for c in base]))
        H = float(np.median([c["H"] for c in base]))
        for c in kept:
            c["fx"], c["fy"], c["W"], c["H"] = fx, fy, W, H
        json.dump(kept, open(a.prefix + f"ringfin_{sn}.json", "w"))
        budget = budgets.get(sn, len(base))
        if a.select == "rand":
            union = list(base) + list(kept)
            pool = _r.sample(union, min(budget, len(union)))
            print(f"  union {len(union)} -> RAND {len(pool)}", flush=True)
            json.dump(pool, open(a.prefix + f"rand_{sn}.json", "w"))
        else:
            pool, chosen, from_m8, V, na, nb = OP.dopt(
                sn, base, kept, n_pick=budget, mode="lazy", prof=prof)
            print(f"  union {V} (m8 {na} + cor {nb}) -> DOPT {len(pool)} "
                  f"(m8={from_m8})", flush=True)
            json.dump(pool, open(a.prefix + f"dopt_{sn}.json", "w"))
        prof.report()


if __name__ == "__main__":
    main()
