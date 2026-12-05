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
  * Answer length (iter-3, H2: position-aware list length, entry
    structure): the fixed score is mapped to a breakout probability with
    Platt scaling, fitted once offline on the pooled eligible games of
    the 12 public practice weeks only (see PLATT_* constants below).
    Let E[B] be the sum of those probabilities over ALL eligible games
    in the snapshot, N4 the number of ranked candidates scoring above
    4.0, P1/P3 the Platt probabilities of the 1st/3rd ranked candidates,
    and k0 = max(1, round(E[B])). Then:
      - if N4 <= 4: k = min(k0, 2)  (few strong games: hits sit at
        ranks 1-2, listing more only dilutes);
      - else if N4 >= 7 AND P3 >= 0.7*P1: k = max(k0, plateau), where
        plateau is the largest rank r (<= 10) whose score is >= 0.7
        times the top-ranked candidate's score, read off that week's
        own ranked score list (adaptive floor: no fixed lower bound);
      - otherwise: k = k0.
    k = min(k, 10, len(ranked)); the answer is the top-k ranked
    candidates. The iter-2 rule (count + fixed min(7, N4) floor) is
    superseded: the floor overfits p01/p02 (SINTETIS FAIL 64/96) and
    dropping it breaks real p04 (DEV 92/100). The ranking, score,
    weights, filters, and empty-week gate are unchanged.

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
VIRAL_SLOPE = 0.015
QUIET_SLOPE = 0.003
HIGH_SCORE = 4.0
SLOPE_CAP = 0.3
YOUNG_AGE = 4
TARGET_VISITS = 100000
ELIGIBLE_VISITS = 25000

# Platt calibration of the fixed score (iter-2 H1, reused by iter-3 H2).
# Fitted once offline by maximum likelihood (plain logistic regression on
# the standardised score, no target smoothing) on the pooled eligible games
# of the 12 public practice weeks p01-p12 ONLY (n = 2,325 eligible games,
# 68 breakouts).
#   PLATT_MU    = mean of the score over those games        = -1.7923
#   PLATT_SIGMA = population std of the score over them     =  3.0395
#   PLATT_A, PLATT_B = logistic coefficients on z = (s - mu) / sigma.
# P = 1 / (1 + exp(-(a*z + b))). The constants are plain literals fitted
# offline; the shipped program fits nothing at runtime.
PLATT_A = 1.5355
PLATT_B = -4.7933
PLATT_MU = -1.7923
PLATT_SIGMA = 3.0395


def platt_prob(score):
    """Calibrated breakout probability for one fixed score."""
    z = (score - PLATT_MU) / PLATT_SIGMA
    u = PLATT_A * z + PLATT_B
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    e = math.exp(u)
    return e / (1.0 + e)


def theil_sen(xs, ys):
    """Median of all pairwise slopes (robust linear trend)."""
    slopes = []
    for i in range(len(xs)):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, len(xs)):
            slopes.append((ys[j] - yi) / (xs[j] - xi))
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
    n = min(len(daily), age)
    valid = daily[len(daily) - n:] if n > 0 else []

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
    last3 = (
        sum(valid[-3:]) / min(3, len(valid)) if valid else 0.0
    )
    return {"slope": slope, "score": score, "age": age, "last3": last3}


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

    ranked = sorted(
        cands, key=lambda g: (-feats[g["id"]]["score"], g["id"])
    )
    if not ranked:
        return []
    # H2 (iter-3): position-aware list length. E[B] is the sum of
    # Platt-calibrated breakout probabilities over ALL eligible games
    # (not just candidates); N4 counts ranked candidates above
    # HIGH_SCORE; P1/P3 are the Platt probabilities of the 1st/3rd
    # ranked candidates. The fixed min(7, N4) floor of iter-2 is GONE,
    # replaced by the adaptive plateau: the largest rank r <= 10 whose
    # score is >= 0.7 times the top-ranked candidate's score, read off
    # this week's own ranked score list. The median-slope buckets
    # (VIRAL_SLOPE / QUIET_SLOPE) stay superseded; their constants
    # above are kept at their iter-1 values, unchanged.
    e_b = sum(platt_prob(f["score"]) for f in feats.values())
    k0 = max(1, round(e_b))
    n4 = sum(1 for g in ranked if feats[g["id"]]["score"] > HIGH_SCORE)
    if n4 <= 4:
        # Short branch: few strong games, hits sit at ranks 1-2.
        k = min(k0, 2)
    elif n4 >= 7:
        p1 = platt_prob(feats[ranked[0]["id"]]["score"])
        p3 = platt_prob(feats[ranked[2]["id"]]["score"])
        if p3 >= 0.7 * p1:
            # Flat-top extension: adaptive floor from this week's own
            # score plateau (walk down the ranked scores while each is
            # >= 0.7 * the top score; plateau is the last rank passed).
            top = feats[ranked[0]["id"]]["score"]
            threshold = 0.7 * top
            plateau = 0
            for g in ranked[:10]:
                if feats[g["id"]]["score"] >= threshold:
                    plateau += 1
                else:
                    break
            k = max(k0, plateau)
        else:
            k = k0
    else:
        k = k0
    k = min(k, 10, len(ranked))
    return [g["id"] for g in ranked[:k]]


def find_case_paths():
    """Resolve (input_path, output_path) from argv or the /input mount."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    input_dir = "/input"
    names = sorted(
        n for n in os.listdir(input_dir) if n.endswith(".in")
    )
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
