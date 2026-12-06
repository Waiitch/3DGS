#!/usr/bin/env python3
"""M8-share-matched control for the Stage-3 method-4a (V-corridor) arm.

The corridor pool changes TWO things at once relative to the `RAND` baseline:

  (i)  it swaps corridor cameras for v2-ring cameras, and
  (ii) because its candidate supply is small (72 / 62 after filtering) while the
       M8 anchor pool is large (216 / 238), it raises the M8 SHARE of the drawn
       pool from 38.0% / 45.8% to 75.5% / 78.2%.

Since pure M8 (`M8_ZGT_Final`) already beats `RAND` on `drjohnson`
(28.1626 vs 28.0624), (ii) alone can manufacture a positive delta.  This script
builds the control that isolates (i): the SAME M8 share, achieved by drawing the
same NUMBER of cameras at random from the v2 ring instead of from the corridor.

    python s3_m8control.py --scenes room,drjohnson

Then run the control pools through s2run.sh and compare against the corridor arm.
"""
import json
import sys
from argparse import ArgumentParser

import numpy as np

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")

RINGF = "/tmp/ringfin_{}.json"
CORF = "/tmp/s3vcor_ringfin_{}.json"
M8 = "/tmp/fin_{}.json"
BUDGET = {"room": 216, "drjohnson": 238, "truck": 122, "train": 122}


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson")
    ap.add_argument("--prefix", default="/tmp/s3m8ctl_")
    ap.add_argument("--ring-seed", type=int, default=0)
    ap.add_argument("--pool-seed", type=int, default=0)
    a = ap.parse_args()
    import random
    for sn in a.scenes.split(","):
        sn = sn.strip()
        if not sn:
            continue
        m8 = json.load(open(M8.format(sn)))
        ring = json.load(open(RINGF.format(sn)))
        cor = json.load(open(CORF.format(sn)))
        n_cor = len(cor)                     # the corridor arm's supply size
        budget = BUDGET[sn]
        # same M8 share as the corridor arm: union size = len(m8) + n_cor
        r1 = random.Random(a.ring_seed)
        sub = r1.sample(ring, min(n_cor, len(ring)))
        union = list(m8) + list(sub)
        r2 = random.Random(a.pool_seed)
        pool = r2.sample(union, min(budget, len(union)))
        m8set = {(round(float(c["C"][0]), 6), round(float(c["C"][1]), 6),
                  round(float(c["C"][2]), 6),
                  round(float(c["w2v"][2][0]), 6), round(float(c["w2v"][2][1]), 6),
                  round(float(c["w2v"][2][2]), 6)) for c in m8}
        sh = sum(1 for c in pool
                 if (round(float(c["C"][0]), 6), round(float(c["C"][1]), 6),
                     round(float(c["C"][2]), 6),
                     round(float(c["w2v"][2][0]), 6),
                     round(float(c["w2v"][2][1]), 6),
                     round(float(c["w2v"][2][2]), 6)) in m8set) / len(pool)
        out = a.prefix + f"rand_{sn}.json"
        json.dump(pool, open(out, "w"))
        print(f"  {sn:10s} m8={len(m8)} ring_supply={n_cor} "
              f"(corridor arm had {n_cor}) union={len(union)} "
              f"pool={len(pool)} M8_share={100*sh:.1f}%  -> {out}")


if __name__ == "__main__":
    main()
