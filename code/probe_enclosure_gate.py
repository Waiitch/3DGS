#!/usr/bin/env python3
"""Zero-GT gate for "is the camera inside the footprint or outside it?".

The Stage-3 method 3 result splits cleanly: the conformal SDF contour helps the
outdoor, elongated subjects (train +0.147, truck +0.047) and hurts the enclosed
indoor rooms (room -0.135, drjohnson -0.198).  The mechanism is obvious in
hindsight -- for a closed room the projected footprint IS the room outline, so an
"outside the footprint" contour puts the camera behind the walls.

This probe looks for a cheap, zero-GT statistic that says which regime a scene is
in.  Candidate: render the TEACHER from the core centroid.  If the centroid is in
free interior space (a room) the view is well covered; if the centroid is inside
the subject (a truck/train) the view is nearly empty.
"""
import sys
from argparse import ArgumentParser

import numpy as np
import torch

sys.path.insert(0, "/mnt/home1/wyq/nanogs-work/o2gpu5x")
import o2pool as OP                                             # noqa: E402


def main():
    ap = ArgumentParser()
    ap.add_argument("--scenes", default="room,drjohnson,truck,train,lego")
    a = ap.parse_args()
    from scipy.spatial import cKDTree
    print(f"{'scene':10s} {'r_core':>7s} {'|ctr-ctr3d|':>11s} {'d_ctr':>7s} "
          f"{'cov@ctr':>8s} {'cov@ctrx2':>9s}  verdict")
    for sn in a.scenes.split(","):
        sn = sn.strip()
        if not sn:
            continue
        G = OP.gravity_and_core(sn, prof=None)
        cxy = G.cxy
        ctr3 = cxy[0] * G.e1 + cxy[1] * G.e2 + G.z_floor * G.g_axis
        tree = cKDTree(G.Pc)
        d_ctr = float(tree.query(ctr3, k=1)[0])
        # a coverage of the teacher from the centroid
        cov = []
        for mult in (1.0, 2.0):
            C = ctr3 + (mult - 1.0) * G.r_core * G.g_axis
            camp = dict(name="ctr", C=[float(v) for v in C],
                        fx=730.0, fy=730.0, W=1024.0, H=768.0)
            f = cxy[0] * G.e1 + cxy[1] * G.e2 - C
            f = f / (np.linalg.norm(f) + 1e-12)
            f = G.g_axis * 0.0 + f
            fw = f / (np.linalg.norm(f) + 1e-12)
            x = np.cross(G.g_axis, fw)
            x = x / (np.linalg.norm(x) + 1e-12)
            y = np.cross(fw, x)
            c2w = np.eye(4)
            c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, fw, C
            camp["w2v"] = np.linalg.inv(c2w).tolist()
            kept, covs = OP.coverage_python([camp], sn, res=160,
                                            keep_frac=1.0, prof=None)
            cov.append(float(covs[0]))
        verdict = "ENCLOSED/indoor" if cov[0] > 0.2 else "OBJECT/outdoor-ish"
        print(f"{sn:10s} {G.r_core:7.2f} {np.linalg.norm(ctr3-cxy[0]*G.e1-cxy[1]*G.e2):11.2f} "
              f"{d_ctr:7.2f} {cov[0]:8.3f} {cov[1]:9.3f}  {verdict}")


if __name__ == "__main__":
    main()
