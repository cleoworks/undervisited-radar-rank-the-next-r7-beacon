#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked list of at most 10 eligible game ids expected to pass 100,000 visits
within the 30 days after the snapshot, likeliest first.

Usage: python3 main.py [input.json [output.json]]
With no arguments the entry reads the single *.in file under /input and
writes /output/<same id>.out, which is how the grader runs it.

Method (fixed hand-built score, no fitting per snapshot):
  * Only the days since a game's release are used. Days before release are
    zeros in the file and are excluded from every trend feature: with them
    in, flat games get huge fake log-slopes from 0 -> level.
  * For each eligible game (visits < 25,000) let y = ln(daily + 1) over its
    valid window. slope is the Theil-Sen slope of y against day (robust to
    one-day spikes), capped to [-0.3, 0.3]; r2 is the R^2 of the log-linear
    OLS fit; frac_up is the share of up-days in the window.
  * log_proj is a 30-day geometric projection at the capped slope:
    ln(30 * last_daily * exp(30 * slope) / (100000 - visits)).
  * score = log_proj + 2.0*slope + 1.2*r2 + 0.04*avg_session_min
          + 2.0*favorites/visits + 0.5*frac_up
  * Launches aged 4 days or less are scored with slope 0 (their two or
    three days cannot support a slope) and are never filtered out.
  * Candidate filters (measured on the 12 public practice weeks):
    age <= 90 (no breakout older) and last-3-day mean <= 1,500 (fading
    spikes above it never broke out). If fewer than 2 candidates pass,
    relax the level cap to 2,500, then to age-only.
  * Empty-week gate: if the median valid-window slope over eligible games
    is below -0.010, the week is a nothing-broke-out week and the answer
    is the empty list. Top-candidate scores do not separate empty weeks,
    so no second condition is used.
  * Answer length (position-aware list length): the length is set from the
    ranked list's own shape, not from a scalar count. A Platt sigmoid
    (fitted once on the 12 public practice weeks, constants below) maps
    each score to a breakout probability P. Let E[B] be the sum of P over
    all eligible games, N4 the number of ranked candidates scoring above
    4.0, and P1/P3 the probabilities of the 1st and 3rd ranked
    candidates; k0 = max(1, round(E[B])). If N4 <= 4, k = min(k0, 2)
    (hits, if any, sit at ranks 1-2). Else if N4 >= 7 and P3 >= 0.7*P1,
    k = max(k0, plateau), where plateau is the largest rank r (<= 10)
    whose score is >= 0.7 times the top-ranked score (the strong-evidence
    plateau's extent, read off the week's own ranked scores). Otherwise
    k = k0. k is capped at 10 and at the number of ranked candidates.
    There is no fixed lower bound on k.

Deterministic: no randomness, no clock, no network; ties break by id.
"""

import json
import math
import os
import sys
from statistics import median

AGE_CAP = 90
LAST3_CAP = 1500.0
LAST3_RELAXED = 2500.0
EMPTY_SLOPE = -0.010
HIGH_SCORE = 4.0
SLOPE_CAP = 0.3
YOUNG_AGE = 4
TARGET_VISITS = 100000
ELIGIBLE_VISITS = 25000
# Platt calibration (fitted once by maximum likelihood on the pooled
# eligible games of the 12 public practice weeks; the refit reproduces
# these constants).
PLATT_A = 1.5355
PLATT_B = -4.7933
PLATT_MU = -1.7923
PLATT_SIGMA = 3.0395


def theil_sen(xs, ys):
    """Median of all pairwise slopes (robust linear trend)."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    if not slopes:
        return 0.0
    return median(slopes)


def r2_ols(xs, ys):
    """R^2 of the least-squares line y ~ x; 0 when undefined."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0.0 or syy == 0.0:
        return 0.0
    return (sxy * sxy) / (sxx * syy)


def game_features(game):
    """Trend features and score for one eligible game."""
    age = int(game["days_since_release"])
    daily = [int(v) for v in game["daily_visits"]]
    window = min(len(daily), age)
    valid = daily[len(daily) - window:] if window > 0 else []

    xs = list(range(len(valid)))
    ys = [math.log(v + 1) for v in valid]
    if len(xs) >= 2:
        slope = theil_sen(xs, ys)
        r2 = r2_ols(xs, ys)
    else:
        slope, r2 = 0.0, 0.0
    slope = max(-SLOPE_CAP, min(SLOPE_CAP, slope))
    if age <= YOUNG_AGE:
        slope = 0.0

    if len(valid) >= 2:
        frac_up = sum(
            1 for i in range(1, len(valid)) if valid[i] > valid[i - 1]
        ) / (len(valid) - 1)
    else:
        frac_up = 0.0

    visits = int(game["visits"])
    favshare = float(game["favorites"]) / visits if visits else 0.0
    last = valid[-1] if valid else 0
    needed = TARGET_VISITS - visits
    projected = 30.0 * last * math.exp(30.0 * slope)
    if needed > 0 and projected > 0:
        log_proj = math.log(projected / needed)
    else:
        log_proj = -5.0

    score = (
        log_proj
        + 2.0 * slope
        + 1.2 * r2
        + 0.04 * float(game["avg_session_min"])
        + 2.0 * favshare
        + 0.5 * frac_up
    )
    last3 = sum(valid[-3:]) / min(3, len(valid)) if valid else 0.0
    return {"slope": slope, "score": score, "age": age, "last3": last3}


def platt_prob(score):
    """Calibrated breakout probability for one score (Platt sigmoid)."""
    z = (score - PLATT_MU) / PLATT_SIGMA
    u = PLATT_A * z + PLATT_B
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    return math.exp(u) / (1.0 + math.exp(u))


def choose_length(ranked, feats, e_b):
    """Position-aware list length (frozen mechanism).

    ranked is the sorted candidate list; feats maps game id to features;
    e_b is the expected breakout count (sum of Platt P over all eligible
    games). Returns k before the 10 / len(ranked) cap, applied by the
    caller. No fixed lower bound on k: the floor is the adaptive
    plateau, read off the week's own ranked scores.
    """
    k0 = max(1, round(e_b))
    n4 = sum(1 for g in ranked if feats[g["id"]]["score"] > HIGH_SCORE)
    if n4 <= 4:
        return min(k0, 2)
    if n4 >= 7 and len(ranked) >= 3:
        p1 = platt_prob(feats[ranked[0]["id"]]["score"])
        p3 = platt_prob(feats[ranked[2]["id"]]["score"])
        if p3 >= 0.7 * p1:
            top = feats[ranked[0]["id"]]["score"]
            plateau = 0
            for g in ranked[:10]:
                if feats[g["id"]]["score"] >= 0.7 * top:
                    plateau += 1
                else:
                    break
            return max(k0, plateau)
    return k0


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])
    eligible = [g for g in games if int(g["visits"]) < ELIGIBLE_VISITS]
    if not eligible:
        return []
    feats = {g["id"]: game_features(g) for g in eligible}

    med_slope = median([f["slope"] for f in feats.values()])
    if med_slope < EMPTY_SLOPE:
        return []

    cands = [
        g
        for g in eligible
        if feats[g["id"]]["age"] <= AGE_CAP
        and feats[g["id"]]["last3"] <= LAST3_CAP
    ]
    if len(cands) < 2:
        cands = [
            g
            for g in eligible
            if feats[g["id"]]["age"] <= AGE_CAP
            and feats[g["id"]]["last3"] <= LAST3_RELAXED
        ]
    if len(cands) < 2:
        cands = [g for g in eligible if feats[g["id"]]["age"] <= AGE_CAP]

    ranked = sorted(cands, key=lambda g: (-feats[g["id"]]["score"], g["id"]))
    e_b = sum(platt_prob(feats[g["id"]]["score"]) for g in eligible)
    k = choose_length(ranked, feats, e_b)
    k = min(k, 10, len(ranked))
    return [g["id"] for g in ranked[:k]]


def find_case_paths():
    """Resolve (input_path, output_path) from argv or the /input mount."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    input_dir = "/input"
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file under /input")
    case = names[0][:-3]
    if len(sys.argv) == 2:
        return sys.argv[1], os.path.join("/output", case + ".out")
    return os.path.join(input_dir, names[0]), os.path.join(
        "/output", case + ".out"
    )


def main():
    in_path, out_path = find_case_paths()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
