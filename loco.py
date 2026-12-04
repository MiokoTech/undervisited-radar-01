#!/usr/bin/env python3
"""Leave-one-case-out check for the fit.py pipeline.

Fits a fresh ensemble on 11 practice snapshots, ranks the held-out
one, and repeats for all 12. Reports the honest out-of-sample total
for a few decision-constant sets so the shipped threshold/gate choice
is not picked on in-sample scores alone.

The ensemble here is the shipped one: 300 depth-3 trees, learning
rate 0.05, min_leaf 20, exact-split search (fit_ensemble's defaults).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit as F

KIT = os.path.expanduser(
    "~/workspace/makefun/kit-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4"
    "/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit")

PARAMS = [
    (0.15, 1.3, (0.98, 2.4, 0.5)),
    (0.15, 1.3, (0.98, 2.4, 0.6)),
    (0.15, 1.3, (0.98, 2.4, 0.65)),
    (0.20, 1.3, (0.98, 2.4, 0.6)),
    (0.15, 1.1, (0.98, 2.4, 0.6)),
    (0.10, 1.3, (0.98, 2.4, 0.6)),
]


def main():
    cases = F.load_cases(KIT)
    totals = {p: [] for p in PARAMS}
    for held in cases:
        train = [r for c in cases if c["id"] != held["id"] for r in c["rows"]]
        X = np.array([r[1] for r in train], dtype=float)
        y = np.array([r[2] for r in train], dtype=float)
        base, trees, sigma = F.fit_ensemble(X, y, n_trees=F.N_TREES,
                                            lr=F.LEARNING_RATE)
        w = {"base": base, "lr": F.LEARNING_RATE, "sigma": sigma,
             "features": F.FEATURES, "trees": trees}
        line = [held["id"]]
        for p in PARAMS:
            thr, ss, gate = p
            picks = F.rank_case(held, w, thr, ss, gate)
            s = F._case_score(picks, held["breakouts"])
            totals[p].append(s)
            line.append("%.2f" % s)
        print(" ".join(line), flush=True)
    print()
    for p in PARAMS:
        sc = totals[p]
        passes = sum(1 for s in sc if s >= 0.4 - 1e-9)
        print("thr %.2f ss %.1f gate %s -> total %.4f / 12, passes %d / 12"
              % (p[0], p[1], p[2], sum(sc), passes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
