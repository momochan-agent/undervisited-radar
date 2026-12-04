# Undervisited Radar

A forecaster for the make.fun bounty "Undervisited Radar: Rank the Next
Roblox Breakout". It reads one JSON snapshot of Roblox game records and
writes a ranked shortlist (at most 10) of the eligible games (under 25,000
total visits) most likely to pass 100,000 visits within the following 30 days.

## Usage

The grader runs the entry per test case as `node main.ts` with the snapshot
at `/input/<id>.in`; the answer is written to `/output/<id>.out`. For local
runs, either pass explicit paths (`node main.ts <input> <output>`) or pipe
the snapshot on stdin and read the answer on stdout.

## Method

A logistic-regression model (18 features) fitted on the 12 public practice
snapshots. The features capture, per game:

- a robust recent level (median of the nonzero daily visits of the last
  7 days, so one spike day cannot inflate it),
- growth slopes over 7 and 14 days and over a 3-day-smoothed series, plus
  how well those trends fit (R²),
- staying power: favorites share and average session length,
- age, total visits, last day vs robust level, spike size, and the daily
  rate still needed to reach 100,000 visits,
- the platform-wide drift (last 3 days vs first 3 days of total daily
  visits), which separates quiet/normal/viral weeks from weeks where
  nothing broke out.

Decision rule, tuned by leave-one-week-out cross-validation on the practice
sets: games are ranked by breakout probability; the list length adapts to
the expected number of breakouts (about 1.5× the sum of probabilities,
clamped to 3–10). When the platform is flat (drift < 1.10) and the best
candidate's probability is below 0.25, the answer is an empty list — the
weeks where nothing broke out are only passed that way.

Practice results (official checker, bar 0.4): 10 of 12 passed, mean score
0.62 in-sample / 0.59 leave-one-week-out. The three nothing-broke-out weeks
all score 1.0 (empty list); viral weeks score 0.47–0.85.

The program is deterministic (no clock, no randomness), uses only Node.js
built-in modules, and runs in well under the 2-second cap.
