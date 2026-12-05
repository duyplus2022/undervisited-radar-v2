[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/duyplus2022/undervisited-radar-v2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/duyplus2022/undervisited-radar-v2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"**: read one snapshot of game records, rank the games under 25,000
total visits that are likeliest to pass 100,000 visits within the 30 days
after the snapshot, and write the top picks (at most 10) as
`{"ranked": [...]}`.

`main.py` is a single-file, standard-library-only Python 3.13 program. It
reads the one `<id>.in` file in `/input` and writes `<id>.out` in `/output`
(usage: `main.py [input_dir] [output_dir]`). It is fully deterministic — no
randomness, no clock reads — and runs each snapshot in well under 0.2 s
against a 2 s cap.

## How the model works

**Per-game probability.** A logistic regression (weights fitted on the 12
public practice snapshots, embedded as constants in `main.py`) scores every
eligible game from 21 trajectory features:

- recent level: log of the median last-3-days, last-day and median last-2-days
  daily visits;
- growth: log-slopes of daily visits over the active window (since the first
  nonzero day), the last 7 days and the last 4 days, all clipped;
- two damped-exponential 30-day projections (growth decaying with time
  constants of 12 and 25 days) expressed as log-ratios to the 100,000 line,
  plus the current level measured against the daily pace a breakout needs;
- spike and fade measures: log spike ratio (peak vs median of the last 7
  days), a fade term (how far the last two days have fallen from the week's
  peak) and a sustain term (share of the last week at at least half the
  peak) — these separate one-day wonders, whose projections are instead run
  at their recent falling rate, from sustained growers;
- staying power and context: favorites share, average session minutes,
  log launch age, a new-launch × level interaction, 7-day momentum, weekly
  volume, zero-day share, log total visits and short-term momentum.

**Week kind.** The median and mean full-window log-slope of the established
games (≥ 25,000 visits) measure the platform's drift. When both are strongly
negative (median < −0.017 and mean < −0.010) the week is one where nothing
breaks out, and the program answers with an empty list — the only answer
that scores in such a week.

**List length.** Picks are the highest-probability eligible games, and the
list length is the rounded sum of all predicted probabilities (the expected
number of breakouts), capped at 10; a non-gated week always names at least
its single likeliest game. Extra picks dilute the score's denominator, so
the list stays close to the expected count.

Short or missing-field records (like the brief's 7-day example) are handled
gracefully throughout.

## Practice results

Scored with the kit's own checker on the 13 public examples (bar: 1.0 for
the brief's example, 0.4 for each practice snapshot):

| Case | Kind | Score | Result |
| --- | --- | --- | --- |
| ex1 | brief example | 1.0000 | pass |
| p01 | quiet | 0.0000 | fail |
| p02 | quiet | 0.4104 | pass |
| p03 | quiet | 0.5087 | pass |
| p04 | normal | 0.3212 | fail |
| p05 | normal | 0.4123 | pass |
| p06 | normal | 0.4483 | pass |
| p07 | viral | 0.5017 | pass |
| p08 | viral | 0.9337 | pass |
| p09 | viral | 0.4331 | pass |
| p10 | nothing breaks out | 1.0000 | pass |
| p11 | nothing breaks out | 1.0000 | pass |
| p12 | nothing breaks out | 1.0000 | pass |

**11 of 13 pass.** A leave-one-out pass over the 12 practice snapshots
(refit on 11, score the held-out one) totals 6.65 of 12 against the
in-sample 6.97, so the fit is not propped up by overfitting. The two misses
are the noise-limited cases the rules warn about: in p01 both breakouts are
effectively invisible at the snapshot (one is a three-day-old launch whose
series is already declining), and p04's tail breakouts sit far down every
reasonable ranking.
