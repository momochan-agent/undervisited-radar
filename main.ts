// Undervisited Radar: rank the eligible Roblox games most likely to pass
// 100,000 total visits within 30 days after the snapshot.
//
// Method: a logistic-regression forecaster fitted on the 12 public practice
// snapshots (features below). Each eligible game gets a breakout probability;
// the list length adapts to the expected number of breakouts, and when the
// platform looks flat and no game looks promising the answer is an empty
// list (the "nothing broke out" weeks are worth full points only for []).
//
// Features per game (18):
//   robust level = median of the nonzero daily visits of the last 7 days
//     (a single spike day cannot inflate it, unlike a 3-day mean),
//   recent 3-day mean, log-linear growth slopes over 7/14 days and over a
//     3-day-smoothed series, fit quality (R^2) of those trends,
//   favorites share and average session length (staying power),
//   age, total visits, last day vs robust level, spike size vs robust level,
//   robust level vs the daily rate still needed to reach 100k,
//   share of up-days in the last week, and the platform-wide drift
//     (last-3-days / first-3-days total daily visits over all games).
// The weights were fitted on the practice snapshots with L2-regularized
// logistic regression (lambda 3.0). The program is deterministic: no clock,
// no randomness; ties break by numeric game id.

import {
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  writeFileSync,
} from "node:fs";
import { dirname } from "node:path";

// --- fitted model (logistic regression on the 12 practice snapshots) ---
const BIAS = -5.789717;
const W = [
  1.542951, 1.031455, -0.307708, -0.296106, 0.216231, 0.325077, 0.284199,
  0.391741, 0.265094, -0.106506, -0.322574, 0.732227, -1.126448, 0.018809,
  -0.304626, 0.224018, 0.665647, 0.206353,
];
const MU = [
  2.018491, 2.046495, 0.179306, 0.123678, 0.171001, 0.408348, 0.409229,
  0.052467, 13.89871, 1.551636, 3.50054, 0.034643, 0.436539, 1.987413,
  0.085139, 0.491849, 1.352264, 0.121741,
];
const SD = [
  0.647576, 0.671468, 0.414736, 0.204376, 0.407274, 0.303563, 0.300043,
  0.029847, 7.748136, 0.686942, 0.571093, 0.25145, 0.225748, 0.638019,
  0.125226, 0.232216, 0.341341, 0.26743,
];

// --- decision constants (tuned by leave-one-week-out cross-validation) ---
const GATE_PROB = 0.25; // below this top probability ...
const GATE_DRIFT = 1.1; // ... and a platform drift below this -> empty list
const LIST_MULT = 1.5; // list length ~= expected breakouts * this
const LIST_MIN = 3;
const LIST_MAX = 10;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

// Log-linear slope and fit quality over the last k entries of a series.
function slopeR2(series: number[], k: number): [number, number] {
  const seg = series.slice(Math.max(0, series.length - k));
  const n = seg.length;
  if (n < 2) return [0, 0];
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    xs.push(i);
    ys.push(Math.log(Math.max(1, seg[i])));
  }
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  const slope = den === 0 ? 0 : num / den;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const pred = my + slope * (xs[i] - mx);
    ssRes += (ys[i] - pred) * (ys[i] - pred);
    ssTot += (ys[i] - my) * (ys[i] - my);
  }
  return [slope, ssTot > 0 ? 1 - ssRes / ssTot : 0];
}

// 3-day moving average (edges use the available neighbours).
function smooth3(d: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < d.length; i++) {
    const lo = Math.max(0, i - 1);
    const hi = Math.min(d.length, i + 2);
    out.push(mean(d.slice(lo, hi)));
  }
  return out;
}

function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last = n > 0 ? d[n - 1] : 0;
  const last3 = d.slice(Math.max(0, n - 3));
  const last7 = d.slice(Math.max(0, n - 7));
  const rec3 = mean(last3);
  const nz7 = last7.filter((v) => v > 0);
  const robust = median(nz7);
  const nzAll = d.filter((v) => v > 0);
  const robust14 = median(nzAll);
  const [s7, r2_7] = slopeR2(d, 7);
  const [s14, r2_14] = slopeR2(d, 14);
  const [ss7] = slopeR2(smooth3(d), 7);
  const favr = g.favorites / Math.max(1, g.visits);
  const need = (100000 - g.visits) / 30;
  let ups = 0;
  let pairs = 0;
  for (let i = Math.max(0, n - 7); i < n - 1; i++) {
    if (d[i] > 0 && d[i + 1] > 0) {
      pairs++;
      if (d[i + 1] >= d[i]) ups++;
    }
  }
  const upfrac = pairs > 0 ? ups / pairs : 0;
  const max7 = last7.length > 0 ? Math.max(...last7) : 0;
  const max3 = last3.length > 0 ? Math.max(...last3) : 0;
  return [
    Math.log10(robust + 1),
    Math.log10(rec3 + 1),
    s7,
    s14,
    ss7,
    r2_7,
    r2_14,
    favr,
    g.avg_session_min,
    Math.log10(Math.max(1, g.days_since_release)),
    Math.log10(g.visits + 1),
    Math.log10((last + 1) / (robust + 1)),
    Math.log10(max7 / Math.max(1, robust) + 1),
    Math.log10(robust14 + 1),
    robust / Math.max(1, need),
    upfrac,
    drift,
    Math.log10(max3 + 1) - Math.log10(robust + 1),
  ];
}

function breakoutProb(g: Game, drift: number): number {
  const f = features(g, drift);
  let z = BIAS;
  for (let i = 0; i < W.length; i++) {
    z += W[i] * ((f[i] - MU[i]) / SD[i]);
  }
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

function idNum(id: string): number {
  const m = /^g(\d+)$/.exec(id);
  return m ? Number(m[1]) : 0;
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  // Platform drift: total daily visits, last 3 days vs first 3 days.
  const dayCount = games.length > 0 ? games[0].daily_visits.length : 0;
  let first3 = 0;
  let last3 = 0;
  if (dayCount > 0) {
    for (const g of games) {
      const d = g.daily_visits;
      for (let i = 0; i < Math.min(3, d.length); i++) first3 += d[i];
      for (let i = Math.max(0, d.length - 3); i < d.length; i++) last3 += d[i];
    }
  }
  const drift = first3 > 0 ? last3 / first3 : 1;

  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (typeof g.visits !== "number" || g.visits >= 25000) continue;
    if (!Array.isArray(g.daily_visits)) continue;
    scored.push({ id: g.id, p: breakoutProb(g, drift) });
  }
  scored.sort((a, b) => {
    if (b.p !== a.p) return b.p - a.p;
    const na = idNum(a.id);
    const nb = idNum(b.id);
    if (na !== nb) return na - nb;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  if (scored.length === 0) return [];

  // Nothing-broke-out weeks: flat platform and no promising game -> [].
  if (scored[0].p < GATE_PROB && drift < GATE_DRIFT) return [];

  let sumP = 0;
  for (const s of scored) sumP += s.p;
  const k = Math.max(
    LIST_MIN,
    Math.min(LIST_MAX, Math.round(sumP * LIST_MULT), scored.length),
  );
  return scored.slice(0, k).map((s) => s.id);
}

function main(): void {
  const args = process.argv.slice(2);
  let outputPath: string | null = null;
  let inputText: string;

  if (args.length >= 2) {
    // Explicit paths: node main.ts <input> <output>
    inputText = readFileSync(args[0], "utf-8");
    outputPath = args[1];
  } else if (existsSync("/input")) {
    // Grader layout: /input/<id>.in -> /output/<id>.out
    const files = readdirSync("/input")
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (files.length === 0) {
      process.stdout.write(JSON.stringify({ ranked: [] }));
      return;
    }
    const id = files[0].slice(0, -3);
    inputText = readFileSync(`/input/${files[0]}`, "utf-8");
    outputPath = `/output/${id}.out`;
  } else {
    // Fallback: stdin -> stdout
    inputText = readFileSync(0, "utf-8");
  }

  const text = inputText.replace(/^\uFEFF/, "");
  let snapshot: { games: Game[] };
  try {
    snapshot = JSON.parse(text);
  } catch {
    snapshot = { games: [] };
  }
  const out = JSON.stringify({ ranked: rank(snapshot) });
  if (outputPath) {
    mkdirSync(dirname(outputPath), { recursive: true });
    writeFileSync(outputPath, out);
  } else {
    process.stdout.write(out);
  }
}

main();
