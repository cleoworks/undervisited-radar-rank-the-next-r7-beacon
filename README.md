# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500).

The program reads one snapshot of Roblox games and writes a ranked list of
at most 10 eligible games (under 25,000 total visits) expected to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

## Run

```
python3 main.py [input.json [output.json]]
```

With no arguments it reads the single `*.in` file under `/input` and writes
`/output/<same id>.out`, which is how the grader runs it (Python 3.13,
2-second cap per case, no network, deterministic output).

## Method

Fixed hand-built score — nothing is fitted per snapshot.

* **Valid window only.** Trend features use only the days since a game's
  release. Days before release are zeros in the file and are excluded:
  with them in, flat games get huge fake log-slopes from 0 to level.
* For each eligible game let `y = ln(daily + 1)` over its valid window.
  `slope` is the Theil–Sen slope of `y` against day (robust to one-day
  spikes), capped to [-0.3, 0.3]. `r2` is the R² of the log-linear OLS fit.
  `frac_up` is the share of up-days in the window.
* `log_proj = ln(30 * last_daily * exp(30 * slope) / (100000 - visits))`,
  a 30-day geometric projection at the capped slope against the visits
  still needed for 100,000.
* `score = log_proj + 2.0*slope + 1.2*r2 + 0.04*avg_session_min
  + 2.0*favorites/visits + 0.5*frac_up`
* **Young launches** (released 4 days ago or less) are scored with slope 0
  — two or three days cannot support a slope — and are never filtered out.
* **Candidate filters** (measured on the 12 public practice weeks):
  age ≤ 90 and last-3-day mean ≤ 1,500. If fewer than 2 candidates pass,
  the level cap relaxes to 2,500, then to age-only.
* **Empty-week gate:** if the median valid-window slope over eligible
  games is below -0.010, the week is a nothing-broke-out week and the
  answer is the empty list. Top-candidate scores do not separate empty
  weeks, so no second condition is used.
* **Answer length** (position-aware, from the ranked list's own shape):
  a Platt sigmoid maps each score to a breakout probability P
  (a=1.5355, b=−4.7933, μ=−1.7923, σ=3.0395, fitted once on the 12 public
  practice weeks). Let E[B] be the sum of P over all eligible games, N4
  the number of ranked candidates scoring above 4.0, and P1/P3 the
  probabilities of the 1st and 3rd ranked candidates; k0 =
  max(1, round(E[B])). If N4 ≤ 4, k = min(k0, 2). Else if N4 ≥ 7 and
  P3 ≥ 0.7·P1, k = max(k0, plateau), where plateau is the largest rank
  r (≤ 10) whose score is ≥ 0.7 times the top-ranked score. Otherwise
  k = k0. k is capped at 10 and at the number of ranked candidates.
  There is no fixed lower bound on k.

## Verified results (kit reference checker, all 13 public cases)

DEV **100/100** (13/13 pass): ex1 1.0000 (k=1); p01 0.6131 (k=2);
p02 0.6131 (k=2); p03 0.7654 (k=2); p04 0.4025 (k=7); p05 0.5531 (k=5);
p06 0.4601 (k=6); p07 0.6754 (k=10); p08 0.7846 (k=10); p09 0.7354 (k=10);
p10–p12 1.0000 (empty lists, correct).

Fresh SYNTH v6 (seed 11, 12 cases): **72/96** (9/12 pass), no per-case
regression vs the iter-1 control (64/96) on the same set. Per case:
u01 0.4693 (k=2), u02 0.2394 (k=8), u03 0.4725 (k=4), u04 0.2918 (k=7),
u05 0.5531 (k=2), u06 0.3026 (k=2), u07 0.5795, u08 0.5329, u09 0.9149,
u10–u12 1.0000.

Determinism: 13/13 cases byte-identical across 2 runs (real), 12/12
(fresh SYNTH v6). Timing: well under the 2 s cap per case.

## Known weaknesses

* p01: the second breakout is a 3-day-old launch with declining days
  (1195, 954, 810) — indistinguishable from non-breakout young launches.
* p02: the second breakout is a 4-day-old launch; young launches score
  with slope 0 and sit too low to be picked.
* p04 (0.4025, just over the bar): one breakout is flat at the snapshot
  (~70/day) and rises only after it — invisible in the snapshot. It
  passes only at k=7.
* The empty gate rests on one statistic with a small measured gap between
  the closest empty and quiet weeks; a hidden week just across it would
  be mis-gated either way.
* The age-90 and last3-1500 caps are hard cutoffs from 12 practice weeks;
  a hidden breakout beyond either is excluded (relaxed fallback only
  when fewer than 2 candidates pass at all).

## Files

* `main.py` — the whole entry (standard library only).
* `LICENSE` — MIT.
* `.makefun/freshness.json` — repository freshness anchor from `makefun init`.
