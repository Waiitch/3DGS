#!/usr/bin/env python3
"""Stage 3 method 4b: anchor-protected, residual-weighted D-optimal pools.

    python s3_dopt4_pool.py --scenes room,drjohnson,truck,train \
        --budget room=216,drjohnson=238,truck=122,train=122 \
        --res-weight --anchor-frac 0.5 --prefix /tmp/s3d4_

Ablation switches (both default OFF, so the base case must keep reproducing the
delivered `doptfin_*` pools bit for bit):
    --res-weight        omega_m = E_AC,m * Delta_colour,m  (compression residual)
    --anchor-frac F     lock round(F * budget) picks to the M8 anchor pool first
"""
import json
import sys
from argparse import ArgumentParser

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
import o2pool as OP                                             # noqa: E402


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson,truck,train")
    ap.add_argument("--budget", default="room=216,drjohnson=238,truck=122,train=122")
    ap.add_argument("--pool-a", default="/tmp/fin_{}.json")
    ap.add_argument("--pool-b", default="/tmp/ringfin_{}.json")
    ap.add_argument("--res-weight", action="store_true")
    ap.add_argument("--anchor-frac", type=float, default=0.0)
    ap.add_argument("--select-mode", default="lazy", choices=["lazy", "brute"])
    ap.add_argument("--comp", default="/mnt/home1/wyq/nanogs-work/o2gpu5x/out/ab_{}.ply")
    ap.add_argument("--assert-lazy-eq", action="store_true")
    ap.add_argument("--prefix", default="/tmp/s3d4_")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    budgets = {}
    for it in a.budget.split(","):
        if it.strip():
            k, v = it.split("=")
            budgets[k.strip()] = int(v)
    for sn in a.scenes.split(","):
        sn = sn.strip()
        if not sn:
            continue
        print(f"########## {sn} ##########", flush=True)
        prof = OP.Prof(a.profile)
        base = json.load(open(a.pool_a.format(sn)))
        ring = json.load(open(a.pool_b.format(sn)))
        budget = budgets.get(sn, len(base))
        sel, chosen, from_m8, V, na, nb = OP.dopt(
            sn, base, ring, n_pick=budget, mode=a.select_mode, prof=prof,
            anchor_frac=a.anchor_frac, res_weight=a.res_weight,
            comp_ply=a.comp.format(sn))
        out = a.prefix + f"dopt_{sn}.json"
        json.dump(sel, open(out, "w"))
        print(f"  {a.select_mode}: candidates={V} (m8 {na} + ring {nb}) "
              f"-> {len(sel)} (m8={from_m8} ring={len(sel)-from_m8}) -> {out}",
              flush=True)
        if a.assert_lazy_eq:
            _, ch_b, *_ = OP.dopt(sn, base, ring, n_pick=budget, mode="brute",
                                  prof=None, anchor_frac=a.anchor_frac,
                                  res_weight=a.res_weight,
                                  comp_ply=a.comp.format(sn))
            same = ch_b == chosen
            print(f"  [assert] selected_lazy == selected_brute: {same}", flush=True)
            if not same:
                for i, (x, y) in enumerate(zip(chosen, ch_b)):
                    if x != y:
                        print(f"    first divergence at pick {i}: {x} vs {y}",
                              flush=True)
                        break
        prof.report()


if __name__ == "__main__":
    main()
