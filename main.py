#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
visits < 25,000) to /output/<id>.out.

How it works
------------
A breakout needs visits + 30 days of future visits >= 100,000, so what
matters is not today's size but the *multiplier*: how many times a game's
current daily visits its next 30 days will average. The program predicts
log(multiplier) with a small gradient-boosted tree ensemble (60 depth-3
trees, fitted offline on the kit's 12 public practice snapshots, whose
30-day outcomes are known) and turns the prediction into a breakout
probability with a normal tail: P = 1 - Phi((log(needed) - pred) / sigma).
Games with P >= 0.15 are listed, likeliest first, at most 10.

Two things the practice data taught us:

* Past slope alone is a trap. New launches ramp hard for a few days and
  then fade; steady growers with modest slopes and strong staying power
  (favorites share, session length) are the ones that keep compounding.
  The model therefore leans on the interaction of growth with staying
  power, not on raw growth.
* Some weeks nothing breaks out. When the whole platform drifts down
  (established games' last-7-days visits / first-7-days visits < 0.98)
  and no game looks strong (sum of P < 2.4 and best P < 0.5), the honest
  answer is an empty list: on a no-breakout week any pick scores 0,
  while an empty list scores 1.

Only the Python standard library is used. No randomness, no network, no
clock: the same input always produces the same output bytes.
"""

import json
import math
import os
import sys

TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000
MAX_PICKS = 10
PROB_THRESHOLD = 0.15


# ---------------------------------------------------------------- features

def _slope_log(values):
    """Log-linear slope of a daily-visits series (per-day log growth)."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    """The 38 signals, computed exactly as they were when the model was fit.

    daily_visits is oldest-first. A game released fewer than 14 days ago
    has 0s for the days before its release, so slopes are also computed
    over the nonzero days only (slope_nz): otherwise a launch's leading
    zeros would fake an enormous growth rate.
    """
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    fav = g["favorites"] / max(visits, 1)
    sess = g["avg_session_min"]
    days = g["days_since_release"]

    last1 = d[-1]
    last2 = sum(d[-2:]) / 2
    last3 = sum(d[-3:]) / 3
    last7 = sum(d[-7:]) / 7
    mean14 = sum(d) / n

    nz = [x for x in d if x > 0]
    slope_nz = _slope_log(nz) if len(nz) >= 3 else 0.0
    slope14 = _slope_log(d)
    slope7 = _slope_log(d[-7:])
    med = sorted(d)[n // 2]
    spike = max(d) / max(med, 1)
    inc = sum(1 for a, b in zip(d[-7:], d[-6:]) if b > a) / 6
    prev4 = sum(d[-7:-3]) / 4 if n >= 7 else mean14
    accel = last3 / max(prev4, 1)
    ratio = last7 / max(sum(d[:7]) / 7, 1)

    ys3 = [math.log(v + 1) for v in d[-3:]]
    slope3 = (ys3[2] - ys3[0]) / 2 if len(ys3) == 3 else 0.0
    lg = [math.log(v + 1) for v in d]
    m = sum(lg) / n
    logvol = math.sqrt(sum((x - m) ** 2 for x in lg) / n)
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    age_nz = n - 1 - nz_idx[0] if nz_idx else 0

    log_last3 = math.log1p(last3)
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
        "is_new": 1.0 if days < 14 else 0.0,
        "log_visits": math.log1p(visits),
        "log_headroom": math.log(max(TARGET_VISITS - visits, 1)),
        "spike": math.log(spike),
        "inc": inc,
        "log_accel": math.log(accel),
        "ratio": math.log(ratio),
        "last_over_mean": last3 / max(mean14, 1),
        "zeros": sum(1 for x in d if x == 0) / n,
        "log_last1": math.log1p(last1),
        "last1_over_last3": last1 / max(last3, 1),
        "log_last2": math.log1p(last2),
        "slope3": slope3,
        "logvol": logvol,
        "age_nz": age_nz,
        "log_visits_over_sum14": math.log(visits / max(sum(d), 1)),
        "fav_x_slope": fav * slope_nz,
        "sess_x_slope": sess * slope_nz,
        "fav_x_last3": fav * log_last3,
        "sess_x_last3": sess * log_last3,
        "slope_x_last3": slope_nz * log_last3,
        "new_x_slope": (1.0 if days < 14 else 0.0) * slope_nz,
        "new_x_fav": (1.0 if days < 14 else 0.0) * fav,
        "new_x_sess": (1.0 if days < 14 else 0.0) * sess,
        "fav2": fav ** 2,
        "sess2": sess ** 2,
        "slope_nz2": slope_nz ** 2,
        "slope_x_fav_x_sess": slope_nz * fav * sess,
    }
    return f, last3


# ------------------------------------------------------------------- model

def _tree_value(nodes, x):
    """Walk one tree: node = [feature, threshold, left, right, value]."""
    i = 0
    while True:
        feat, thr, left, right, val = nodes[i]
        if feat == -1:
            return val
        i = left if x[feat] <= thr else right


def load_weights():
    """Fitted ensemble shipped beside this file (plain JSON data)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "weights.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict_log_mult(weights, x):
    pred = weights["base"]
    lr = weights["lr"]
    for tree in weights["trees"]:
        pred += lr * _tree_value(tree, x)
    return pred


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_probability(weights, pred_log_mult, visits, last3):
    """P(future 30-day visits lift the game to 100k)."""
    needed_mult = max(TARGET_VISITS - visits, 1) / 30.0 / max(last3, 1)
    need = math.log(needed_mult)
    sigma = weights["sigma"] * weights["sigma_scale"]
    return 1.0 - _norm_cdf((need - pred_log_mult) / sigma)


# ------------------------------------------------------- fallback (no file)

def fallback_score(g):
    """Plain heuristic used only if weights.json cannot be read at all."""
    d = g["daily_visits"]
    last3 = sum(d[-3:]) / 3
    slope = _slope_log([x for x in d if x > 0])
    fav = g["favorites"] / max(g["visits"], 1)
    return math.log1p(last3) + 3.0 * slope + 2.0 * fav + 0.05 * g["avg_session_min"]


# ------------------------------------------------------------------ ranking

def platform_drift(games):
    """Last-7-days / first-7-days total visits of established games.

    Established games (25k+ visits) carry the week's weather: in viral
    weeks the whole platform drifts up, in no-breakout weeks it drifts
    down. No established games (the brief's tiny example) means no
    signal, so the drift reads as flat.
    """
    first = 0
    last = 0
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            d = g["daily_visits"]
            first += sum(d[:7])
            last += sum(d[-7:])
    if first <= 0:
        return 1.0
    return last / first


def rank_games(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    if not eligible:
        return []

    try:
        weights = load_weights()
    except Exception:
        # Never crash the run: fall back to a plain heuristic ranking.
        scored = sorted(eligible, key=lambda g: (-fallback_score(g), g["id"]))
        return [g["id"] for g in scored[:MAX_PICKS]]

    names = weights["features"]
    threshold = weights["threshold"]
    gate = weights["gate"]

    probs = {}
    for g in eligible:
        feats, last3 = game_features(g)
        x = [feats[name] for name in names]
        pred = predict_log_mult(weights, x)
        probs[g["id"]] = breakout_probability(weights, pred, g["visits"], last3)

    total_p = sum(probs.values())
    best_p = max(probs.values())

    # No-breakout week? A falling platform, a weak field, and no single
    # convincing candidate together mean: answer with an empty list.
    if (platform_drift(games) < gate["drift"]
            and total_p < gate["sump"]
            and best_p < gate["maxp"]):
        return []

    ordered = sorted(eligible, key=lambda g: (-probs[g["id"]], g["id"]))
    return [g["id"] for g in ordered if probs[g["id"]] >= threshold][:MAX_PICKS]


# ---------------------------------------------------------------------- io

def find_input():
    """Locate the snapshot: argv, then /input, then ./input (one *.in)."""
    if len(sys.argv) > 1:
        cand = sys.argv[1]
        if os.path.isfile(cand):
            return cand
        if os.path.isdir(cand):
            ins = sorted(f for f in os.listdir(cand) if f.endswith(".in"))
            if ins:
                return os.path.join(cand, ins[0])
    for base in ("/input", "input"):
        if os.path.isdir(base):
            ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if ins:
                return os.path.join(base, ins[0])
    return None


def output_path(stem):
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if not outdir:
        outdir = "/output" if os.path.isdir("/output") else "output"
    os.makedirs(outdir, exist_ok=True)
    return os.path.join(outdir, stem + ".out")


def main():
    in_path = find_input()
    if in_path is None:
        sys.stderr.write("undervisited-radar: no .in snapshot found\n")
        return 1
    stem = os.path.splitext(os.path.basename(in_path))[0]
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    out = output_path(stem)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
