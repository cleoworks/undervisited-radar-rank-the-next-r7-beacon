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
* **Answer length** adapts to the week: 10 when the median slope is above
  0.015 (viral), 7 when it is above 0.003 or at least 6 candidates score
  above 4.0, else 4.

## Verified results (kit reference checker, all 13 public cases)

DEV **84/100**: ex1 1.0000 (4 pts) + 10 of 12 practice weeks at bar 0.4
(8 pts each). Failing cases: p01 (0.3904) and p02 (0.3904), both just
under the 0.4 bar with 4 picks each. Scores: p03 0.6367, p04 0.4025,
p05 0.4483, p06 0.4601, p07 0.6754, p08 0.7846, p09 0.7354,
p10–p12 1.0000 (empty lists, correct).

Determinism: 13/13 cases byte-identical across 2 runs.
Timing: 0.05–0.11 s per case (cap 2 s).

## Known weaknesses

* p01: the second breakout is a 3-day-old launch with declining days
  (1195, 954, 810) — indistinguishable from non-breakout young launches.
* p02: the second breakout is a 4-day-old launch; young launches score
  with slope 0 and sit too low to be picked.
* p04 (0.4025, just over the bar): one breakout is flat at the snapshot
  (~70/day) and rises only after it — invisible in the snapshot.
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
