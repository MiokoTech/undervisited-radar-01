#!/usr/bin/env python3
"""Fit the Undervisited Radar ensemble from the kit's practice snapshots.

Reads the 12 public practice snapshots (examples/input/p01..p12.in) and
their known 30-day outcomes (examples/reference/pXX.out, `outcomes` maps
every game id to its visits after the 30 days). Writes weights.json: a
gradient-boosted regression ensemble that predicts log(multiplier), where

    multiplier = (visits gained over the next 30 days) / (30 * last3)
    last3      = mean daily visits over the last 3 days of the snapshot

so a multiplier of 1 means the game keeps running at its recent pace for
the next month. The ranking program (main.py) turns the prediction into
a breakout probability with a normal tail and lists the likeliest games.

The ensemble is 300 depth-3 trees at learning rate 0.05, min_leaf 20,
with an exact split search (every distinct feature value tried as a
split) over the 38 shipped features. Only numpy is used here, at fit
time only. The shipped program itself (main.py) is standard library
only and just walks the trees in weights.json.

Usage:
    python3 fit.py [kit-dir] [repo-dir]
"""

import json
import math
import os
import sys

import numpy as np

TARGET_VISITS = 100_000
ELIGIBLE_BELOW = 25_000

N_TREES = 300
LEARNING_RATE = 0.05

FEATURES = [
    "log_last3", "log_last7", "log_mean14",
    "slope14", "slope7", "slope_nz",
    "fav", "log_fav", "sess", "log_days", "is_new",
    "log_visits", "log_headroom",
    "spike", "inc", "log_accel", "ratio", "last_over_mean", "zeros",
    "log_last1", "last1_over_last3", "log_last2", "slope3", "logvol",
    "age_nz", "log_visits_over_sum14",
    "fav_x_slope", "sess_x_slope", "fav_x_last3", "sess_x_last3",
    "slope_x_last3",
    "new_x_slope", "new_x_fav", "new_x_sess",
    "fav2", "sess2", "slope_nz2", "slope_x_fav_x_sess",
]


def _log_slope(values):
    """Slope of log(visits + 1) against day index (per-day log growth)."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = np.arange(n, dtype=float)
    ys = np.log(np.asarray(values, dtype=float) + 1.0)
    mx = xs.mean()
    my = ys.mean()
    den = float(((xs - mx) ** 2).sum())
    if den == 0.0:
        return 0.0
    return float(((xs - mx) * (ys - my)).sum() / den)


def game_features(g):
    """The 38 signals. daily_visits is oldest-first, 14 counts (7 in
    the brief's tiny example, which the same code handles). Games
    released fewer than 14 days ago carry 0s before their release, so
    slopes are also taken over the nonzero days only: a naive slope
    over all 14 days would credit every fresh launch with huge growth
    just for existing."""
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    fav = g["favorites"] / max(visits, 1.0)
    sess = float(g["avg_session_min"])
    days = float(g["days_since_release"])

    last1 = d[-1]
    last2 = sum(d[-2:]) / 2.0
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    mean14 = sum(d) / n

    nz = [x for x in d if x > 0]
    slope_nz = _log_slope(nz) if len(nz) >= 3 else 0.0
    slope14 = _log_slope(d)
    slope7 = _log_slope(d[-7:])
    med = sorted(d)[n // 2]
    spike = max(d) / max(med, 1.0)
    inc = sum(1 for a, b in zip(d[-7:], d[-6:]) if b > a) / 6.0
    prev4 = sum(d[-7:-3]) / 4.0 if n >= 7 else mean14
    accel = last3 / max(prev4, 1.0)
    ratio = last7 / max(sum(d[:7]) / 7.0, 1.0)

    ys3 = [math.log(v + 1.0) for v in d[-3:]]
    slope3 = (ys3[2] - ys3[0]) / 2.0 if len(ys3) == 3 else 0.0
    lg = [math.log(v + 1.0) for v in d]
    m = sum(lg) / n
    logvol = math.sqrt(sum((x - m) ** 2 for x in lg) / n)
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    age_nz = (n - 1 - nz_idx[0]) if nz_idx else 0

    log_last3 = math.log1p(last3)
    is_new = 1.0 if days < 14 else 0.0
    f = {
        "log_last3": log_last3,
        "log_last7": math.log1p(last7),
        "log_mean14": math.log1p(mean14),
        "slope14": slope14,
        "slope7": slope7,
        "slope_nz": slope_nz,
        "fav": fav,
        "log_fav": math.log(fav + 0.005),
        "sess": sess,
        "log_days": math.log(days),
        "is_new": is_new,
        "log_visits": math.log1p(visits),
        "log_headroom": math.log(max(TARGET_VISITS - visits, 1.0)),
        "spike": math.log(spike),
        "inc": inc,
        "log_accel": math.log(accel),
        "ratio": math.log(ratio),
        "last_over_mean": last3 / max(mean14, 1.0),
        "zeros": sum(1 for x in d if x == 0) / n,
        "log_last1": math.log1p(last1),
        "last1_over_last3": last1 / max(last3, 1.0),
        "log_last2": math.log1p(last2),
        "slope3": slope3,
        "logvol": logvol,
        "age_nz": float(age_nz),
        "log_visits_over_sum14": math.log(visits / max(sum(d), 1.0)),
        "fav_x_slope": fav * slope_nz,
        "sess_x_slope": sess * slope_nz,
        "fav_x_last3": fav * log_last3,
        "sess_x_last3": sess * log_last3,
        "slope_x_last3": slope_nz * log_last3,
        "new_x_slope": is_new * slope_nz,
        "new_x_fav": is_new * fav,
        "new_x_sess": is_new * sess,
        "fav2": fav ** 2,
        "sess2": sess ** 2,
        "slope_nz2": slope_nz ** 2,
        "slope_x_fav_x_sess": slope_nz * fav * sess,
    }
    return [f[name] for name in FEATURES], last3


def load_cases(kit_dir):
    """One row per eligible game in the 12 practice snapshots.

    Rows whose recent pace is zero carry no multiplier signal (their
    future depends on a rise that starts after the snapshot), so they
    are left out of the fit; the ranking program still scores them,
    they just get a low predicted multiplier."""
    cases = []
    for i in range(1, 13):
        cid = "p%02d" % i
        snap = json.load(open(os.path.join(kit_dir, "examples/input",
                                           cid + ".in")))
        ref = json.load(open(os.path.join(kit_dir, "examples/reference",
                                          cid + ".out")))
        outcomes = ref["outcomes"]
        breakouts = set(ref["breakouts"])
        rows = []
        for g in snap["games"]:
            if g["visits"] >= ELIGIBLE_BELOW:
                continue
            x, last3 = game_features(g)
            gained = outcomes[g["id"]] - g["visits"]
            if last3 <= 0:
                continue
            y = math.log(max(gained, 1.0) / (30.0 * last3))
            rows.append((g["id"], x, y, g["id"] in breakouts,
                         g["visits"], last3))
        cases.append({"id": cid, "snap": snap, "rows": rows,
                      "breakouts": breakouts})
    return cases


# ------------------------------------------------------------------- boosting

def _best_split(X, grad, idx, min_leaf):
    """Best squared-loss split of the rows in idx, or None.

    Every distinct value of every feature is tried as a cut (vectorised
    over the sorted order); the split score is the usual
    gradient-boosting gain with the leaf value = -sum(grad) / count
    (squared loss, hessian 1)."""
    best = None  # (gain, feature, threshold, left_idx, right_idx)
    total_g = float(grad[idx].sum())
    total_n = len(idx)
    base_term = total_g * total_g / total_n
    for j in range(X.shape[1]):
        col = X[idx, j]
        order = np.argsort(col, kind="stable")
        svals = col[order]
        cum = np.cumsum(grad[idx[order]])
        k = np.arange(1, total_n)
        left_g = cum[:-1]
        right_g = total_g - left_g
        gain = (left_g * left_g / k
                + right_g * right_g / (total_n - k)
                - base_term)
        # a cut is usable only with enough rows on both sides and
        # with different values on either side of it
        ok = (k >= min_leaf) & (k <= total_n - min_leaf) \
            & (svals[:-1] != svals[1:])
        if not ok.any():
            continue
        gain = np.where(ok, gain, -np.inf)
        cut = int(np.argmax(gain)) + 1
        if best is None or gain[cut - 1] > best[0]:
            thr = (svals[cut - 1] + svals[cut]) / 2.0
            best = (float(gain[cut - 1]), j, thr,
                    idx[order[:cut]], idx[order[cut:]])
    return best


def _fit_tree(X, grad, idx, depth, min_leaf):
    """One depth-limited regression tree, stored as a flat node list.

    Node = [feature, threshold, left, right, value]; feature -1 marks
    a leaf, whose value is -sum(grad) / count."""
    nodes = []

    def build(sub, d):
        node_i = len(nodes)
        nodes.append(None)  # placeholder, filled below
        gsum = float(grad[sub].sum())
        if d == 0 or len(sub) < 2 * min_leaf:
            nodes[node_i] = [-1, 0.0, -1, -1, -gsum / max(len(sub), 1)]
            return node_i
        split = _best_split(X, grad, sub, min_leaf)
        if split is None or split[0] <= 0:
            nodes[node_i] = [-1, 0.0, -1, -1, -gsum / max(len(sub), 1)]
            return node_i
        _, feat, thr, left, right = split
        li = build(left, d - 1)
        ri = build(right, d - 1)
        nodes[node_i] = [feat, float(thr), li, ri, 0.0]
        return node_i

    build(idx, depth)
    return nodes


def _tree_predict(nodes, x):
    i = 0
    while True:
        feat, thr, left, right, val = nodes[i]
        if feat == -1:
            return val
        i = left if x[feat] <= thr else right


def fit_ensemble(X, y, n_trees=N_TREES, depth=3, lr=LEARNING_RATE,
                 min_leaf=20):
    """Gradient boosting on squared loss; returns (base, trees, sigma)."""
    base = float(y.mean())
    pred = np.full(len(y), base)
    trees = []
    all_idx = np.arange(len(y))
    for _ in range(n_trees):
        grad = pred - y  # d/dpred of 0.5*(pred-y)^2
        tree = _fit_tree(X, grad, all_idx, depth, min_leaf)
        trees.append(tree)
        step = np.array([_tree_predict(tree, X[i]) for i in range(len(y))])
        pred = pred + lr * step
    resid = y - pred
    sigma = float(np.sqrt(np.mean(resid ** 2)))
    return base, trees, sigma


def predict_all(base, trees, lr, X):
    out = np.full(X.shape[0], base)
    for tree in trees:
        out = out + lr * np.array([_tree_predict(tree, X[i])
                                   for i in range(X.shape[0])])
    return out


# ------------------------------------------------------------------- scoring

def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _case_score(picks, breakouts):
    """The kit's DCG-style score for one snapshot's picks."""
    if not picks:
        return 1.0 if not breakouts else 0.0
    t = set(breakouts)
    gain = sum(1.0 / math.log2(i + 2) for i, pid in enumerate(picks)
               if pid in t)
    n = max(len(picks), min(len(t), 10))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(n))
    return gain / ideal


def platform_drift(snap):
    first = last = 0
    for g in snap["games"]:
        if g["visits"] >= ELIGIBLE_BELOW:
            d = g["daily_visits"]
            first += sum(d[:7])
            last += sum(d[-7:])
    return last / first if first > 0 else 1.0


def rank_case(case, weights, threshold, sigma_scale, gate):
    """Rank one practice snapshot with a fitted ensemble dict."""
    snap = case["snap"]
    eligible = [g for g in snap["games"] if g["visits"] < ELIGIBLE_BELOW]
    probs = {}
    for g in eligible:
        x, last3 = game_features(g)
        pred = weights["base"]
        for tree in weights["trees"]:
            pred += weights["lr"] * _tree_predict(tree, x)
        needed = max(TARGET_VISITS - g["visits"], 1) / 30.0 / max(last3, 1)
        sigma = weights["sigma"] * sigma_scale
        probs[g["id"]] = 1.0 - _norm_cdf(
            (math.log(needed) - pred) / sigma)
    total_p = sum(probs.values())
    best_p = max(probs.values()) if probs else 0.0
    if (platform_drift(snap) < gate[0] and total_p < gate[1]
            and best_p < gate[2]):
        return []
    ordered = sorted(eligible, key=lambda g: (-probs[g["id"]], g["id"]))
    return [g["id"] for g in ordered
            if probs[g["id"]] >= threshold][:10]


def evaluate(cases, weights, threshold, sigma_scale, gate):
    """Per-case scores and pass count at bar 0.4 for a parameter set."""
    scores = {}
    for case in cases:
        picks = rank_case(case, weights, threshold, sigma_scale, gate)
        scores[case["id"]] = _case_score(picks, case["breakouts"])
    passes = sum(1 for s in scores.values() if s >= 0.4 - 1e-9)
    return scores, passes


# ---------------------------------------------------------------------- main

CANDIDATES = [
    (0.15, 1.3, (0.98, 2.4, 0.5)),
    (0.20, 1.3, (0.98, 2.4, 0.6)),
    (0.10, 1.3, (0.98, 2.4, 0.6)),
    (0.15, 1.1, (0.98, 2.4, 0.6)),
    (0.15, 1.0, (0.98, 2.4, 0.5)),
]


def loco_pick(cases, candidates):
    """Pick the decision constants by leave-one-case-out score.

    The trees are re-fit on 11 snapshots and the 12th is ranked, so
    the choice is made on weeks the model has never seen — picking on
    in-sample scores instead would reward constants that only look
    good because the trees memorised those weeks (in particular the
    no-breakout gate, whose job is exactly the unseen week)."""
    totals = {}
    for held in cases:
        train = [r for c in cases if c["id"] != held["id"] for r in c["rows"]]
        X = np.array([r[1] for r in train], dtype=float)
        y = np.array([r[2] for r in train], dtype=float)
        base, trees, sigma = fit_ensemble(X, y, n_trees=N_TREES,
                                          lr=LEARNING_RATE)
        w = {"base": base, "lr": LEARNING_RATE, "sigma": sigma,
             "features": FEATURES, "trees": trees}
        for cand in candidates:
            thr, ss, gate = cand
            picks = rank_case(held, w, thr, ss, gate)
            s = _case_score(picks, held["breakouts"])
            totals.setdefault(cand, []).append(s)
    ranked = []
    for cand, sc in totals.items():
        passes = sum(1 for s in sc if s >= 0.4 - 1e-9)
        ranked.append((round(sum(sc), 6), passes, cand))
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    for total, passes, cand in ranked:
        print("  LOCO thr %.2f ss %.1f gate %s -> %.4f / 12, %d / 12 pass"
              % (cand[0], cand[1], cand[2], total, passes))
    return ranked[0][2], ranked[0][0], ranked[0][1]


def _round(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, list):
        return [_round(v) for v in o]
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    return o


def main():
    kit_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "kit-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4",
        "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit")
    repo_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(
        os.path.abspath(__file__))

    cases = load_cases(kit_dir)
    rows = [r for c in cases for r in c["rows"]]
    X = np.array([r[1] for r in rows], dtype=float)
    y = np.array([r[2] for r in rows], dtype=float)
    print("fit rows: %d (eligible games with a nonzero recent pace)"
          % len(rows))

    base, trees, sigma = fit_ensemble(X, y, n_trees=N_TREES,
                                      lr=LEARNING_RATE)
    n_nodes = sum(len(t) for t in trees)
    print("trees: %d, nodes: %d, residual sigma: %.4f"
          % (len(trees), n_nodes, sigma))
    weights = {"base": base, "lr": LEARNING_RATE, "sigma": sigma,
               "sigma_scale": 1.3, "threshold": 0.15,
               "gate": {"drift": 0.98, "sump": 2.4, "maxp": 0.5},
               "features": FEATURES, "trees": trees}

    print("leave-one-case-out choice of decision constants:")
    (threshold, sigma_scale, gate), loco_total, loco_passes = loco_pick(
        cases, CANDIDATES)
    weights["threshold"] = threshold
    weights["sigma_scale"] = sigma_scale
    weights["gate"] = {"drift": gate[0], "sump": gate[1],
                       "maxp": gate[2]}
    print("chosen: threshold %.2f sigma_scale %.1f gate %s "
          "(LOCO %.4f / 12, %d / 12 pass)"
          % (threshold, sigma_scale, gate, loco_total, loco_passes))

    scores, passes = evaluate(cases, weights, threshold, sigma_scale,
                              gate)
    for cid in sorted(scores):
        print("  %s score %.4f %s" % (
            cid, scores[cid], "pass" if scores[cid] >= 0.4 - 1e-9
            else "MISS"))
    print("practice total (in-sample): %.4f / 12, passes %d / 12"
          % (sum(scores.values()), passes))

    out = os.path.join(repo_dir, "weights.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(_round(weights), fh, separators=(",", ":"))
        fh.write("\n")
    print("wrote", out, os.path.getsize(out), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
