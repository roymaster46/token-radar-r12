// Token Radar, radar-12 — the entrypoint: snapshot in, board + dashboard +
// dossier out. Run from the entry directory:
//
//   MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
//
// The model itself is unchanged from radar-11 (the blind tests in the build
// notes rejected every variant: a vintage year term, recency weighting, Huber
// and trimmed refits, a Theil-Sen slope, a mean category factor, a growth-size
// interaction, and a looser category minimum all lose leave-one-out or walk-
// forward, so the board this writes is byte-identical to radar-11's). What
// radar-12 adds is the evidence around the model, computed here from the
// snapshot at runtime, never written in by hand:
//
// - the walk-forward hold of the P25-P75 band (28 of 48 newer tokens),
// - the launch-odds classifier's Brier score against the base rate, with a
//   five-bucket calibration table,
// - the size curve's bootstrap standard errors (200 seeded refits): the
//   intercept, the slope, and the implied value at $100M TVL.
//
// Everything is deterministic: the only randomness is a seeded generator
// whose seed is a constant in the model, so two runs write the same bytes.
// Node 22 or later, standard library only — no dependencies to install.

import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  MODEL,
  boardIssue,
  buildRadar,
  coverageBuckets,
  dataScript,
  fitLogit,
  fitPowerLaw,
  fittedValue,
  isPreToken,
  looScore,
  oddsFeatures,
  parseSnapshot,
  quartile,
  seededRng,
  tokenStems,
  tradedComps,
} from './lib/model.ts';
import type { BoardRow, Snapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

/** This entry's version. The model is radar-11's model; the entry is radar-12
 *  because the evidence around it — the Brier score, the bootstrap errors,
 *  the farm plan on the main view — is new. */
const ENTRY_VERSION = 'radar-12';

/** The directory this file lives in: the entry root, with dashboard/ and
 *  screenshots/ beside it. */
const ROOT = dirname(fileURLToPath(import.meta.url));

/** The snapshot path from `--input <file>`, or a usage error. */
function inputPath(argv: string[]): string {
  const at = argv.indexOf('--input');
  if (at === -1 || at + 1 >= argv.length) {
    throw new Error('usage: node main.ts --input <snapshot.json>');
  }
  return argv[at + 1]!;
}

/** The standard deviation of a list of numbers (population form, the same
 *  divisor the dashboard's bootstrap note states). */
function sd(values: number[]): number {
  const mean = values.reduce((s, v) => s + v, 0) / values.length;
  return Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length);
}

/** The walk-forward hold of the P25-P75 band: fit on the older half of the
 *  dated comparables, price the newer half, and count how many newer tokens
 *  land inside the leave-one-out band. The band is a leave-one-out
 *  statement, so this number is the honest one — and it is lower. */
function walkForwardBandHold(snapshot: Snapshot): number {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  const loo = looScore(comps, (train, test) => fittedValue(test, asOf, fitPowerLaw(train), MODEL, train));
  const q25 = quartile(loo.residuals, 0.25) ?? 0;
  const q75 = quartile(loo.residuals, 0.75) ?? 0;
  const dated = comps
    .filter((p) => p.listed_at !== null)
    .sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : 1));
  const cut = dated[Math.floor(dated.length / 2)]!.listed_at!;
  const older = dated.filter((p) => p.listed_at! < cut);
  const newer = dated.filter((p) => p.listed_at! >= cut);
  const fit = fitPowerLaw(older);
  let hold = 0;
  for (const test of newer) {
    const residual = Math.log10(test.mcap_usd! / fittedValue(test, asOf, fit, MODEL, older));
    if (residual >= q25 && residual <= q75) hold++;
  }
  return newer.length === 0 ? 0 : hold / newer.length;
}

/** One row of the odds calibration table: a fifth of the held-out
 *  probabilities, sorted, with what the classifier said on average and how
 *  often a token actually turned up. */
export interface CalibrationRow {
  mean_pred: number;
  actual: number;
  n: number;
}

/** The launch-odds classifier's Brier score, held out the same way its
 *  accuracy is measured (5 folds, by slug order, so the split is
 *  deterministic): the mean squared gap between the predicted probability
 *  and the outcome, against the same score for always answering the base
 *  rate. A lower Brier is a better-calibrated classifier; the base rate's
 *  score is the bar it has to beat. */
export function oddsBrier(snapshot: Snapshot): {
  brier: number;
  brier_base: number;
  calibration: CalibrationRow[];
} {
  const stems = tokenStems(snapshot);
  const rows = snapshot.protocols
    .filter((p) => p.listed_at !== null && p.change_7d !== null)
    .sort((a, b) => (a.slug < b.slug ? -1 : 1))
    .map((p) => ({ x: oddsFeatures(p, snapshot.as_of, MODEL, stems), y: isPreToken(p) ? 0 : 1 }));
  const baseRate = rows.reduce((s, r) => s + r.y, 0) / rows.length;
  const preds: Array<{ p: number; y: number }> = [];
  for (let fold = 0; fold < 5; fold++) {
    const test = rows.filter((_, i) => i % 5 === fold);
    const train = rows.filter((_, i) => i % 5 !== fold);
    const clf = fitLogit(train);
    for (const r of test) {
      let s = clf.w[0]!;
      for (let k = 0; k < r.x.length; k++) s += clf.w[k + 1]! * ((r.x[k]! - clf.mean[k]!) / clf.sd[k]!);
      preds.push({ p: 1 / (1 + Math.exp(-s)), y: r.y });
    }
  }
  const brier = preds.reduce((s, r) => s + (r.p - r.y) ** 2, 0) / preds.length;
  const brierBase = preds.reduce((s, r) => s + (baseRate - r.y) ** 2, 0) / preds.length;
  const sorted = [...preds].sort((a, b) => a.p - b.p);
  const calibration: CalibrationRow[] = [];
  for (let d = 0; d < 5; d++) {
    const chunk = sorted.slice(Math.floor((d * preds.length) / 5), Math.floor(((d + 1) * preds.length) / 5));
    calibration.push({
      mean_pred: chunk.reduce((s, r) => s + r.p, 0) / chunk.length,
      actual: chunk.reduce((s, r) => s + r.y, 0) / chunk.length,
      n: chunk.length,
    });
  }
  return { brier, brier_base: brierBase, calibration };
}

/** The size curve's bootstrap standard errors: resample the traded
 *  comparables with replacement, refit the power law, and read the spread of
 *  the intercept, the slope, and the implied value at $100M TVL. The value
 *  at $100M is read off a synthetic protocol — flat growth, exactly a year
 *  old, no category — so the intercept and slope move together the way they
 *  do in the fit, and the value is steadier than either coefficient alone.
 *  Seeded, so the same snapshot always gives the same errors. */
export function bootstrapCurveSE(snapshot: Snapshot): {
  a: number;
  a_se: number;
  b: number;
  b_se: number;
  at100m: number;
  at100m_se: number;
  refits: number;
} {
  const comps = tradedComps(snapshot);
  const rng = seededRng(MODEL.bootstrap_seed);
  const synthetic = {
    slug: 'synthetic',
    name: 'Synthetic',
    category: null,
    chains: ['Ethereum'],
    tvl_usd: 100_000_000,
    change_7d: 0,
    listed_at: '2025-11-14',
    gecko_id: null,
    symbol: null,
    mcap_usd: null,
  };
  const as: number[] = [];
  const bs: number[] = [];
  const values: number[] = [];
  for (let i = 0; i < MODEL.bootstrap_refits; i++) {
    const sample: typeof comps = [];
    for (let j = 0; j < comps.length; j++) sample.push(comps[Math.floor(rng() * comps.length)]!);
    const fit = fitPowerLaw(sample);
    as.push(fit.a);
    bs.push(fit.b);
    values.push(fittedValue(synthetic, snapshot.as_of, fit, MODEL));
  }
  const full = fitPowerLaw(comps);
  return {
    a: full.a,
    a_se: sd(as),
    b: full.b,
    b_se: sd(bs),
    at100m: fittedValue(synthetic, snapshot.as_of, full, MODEL),
    at100m_se: sd(values),
    refits: MODEL.bootstrap_refits,
  };
}

/** The coverage ledger: every protocol in exactly one group, the groups
 *  summing to the snapshot's protocol count. The board's own rows split three
 *  ways — watchlist, off-list above the watchlist floor, early below it —
 *  and the rest come from the model's coverage buckets, relabelled in the
 *  words the dashboard shows. */
function buildLedger(
  snapshot: Snapshot,
  board: BoardRow[],
): Array<{ label: string; count: number }> {
  const watch = new Set(snapshot.watchlist);
  const rankedWatch = board.filter((r) => watch.has(r.slug)).length;
  const offList = board.filter((r) => !watch.has(r.slug));
  const aboveFloor = offList.filter((r) => r.tvl_usd >= snapshot.floor_usd).length;
  const buckets = new Map(coverageBuckets(snapshot, board.length).map((b) => [b.key, b.count]));
  const count = (key: string): number => buckets.get(key) ?? 0;
  const ledger = [
    { label: 'Ranked watchlist', count: rankedWatch },
    { label: 'Ranked off-list above floor', count: aboveFloor },
    { label: 'Ranked early below floor', count: offList.length - aboveFloor },
    { label: 'Token trades', count: count('trades') },
    { label: 'Token recorded, no usable cap', count: count('record') },
    { label: 'Out: bridge', count: count('bridge') },
    { label: 'Out: liquid staking', count: count('liquid') },
    { label: 'Out: exchange', count: count('cex') },
    { label: 'Out: versioned', count: count('versioned') },
    { label: 'Out: wrapped', count: count('wrapped') },
  ];
  const total = ledger.reduce((s, g) => s + g.count, 0);
  if (total !== snapshot.protocols.length) {
    throw new Error(`ledger sums to ${total}, snapshot holds ${snapshot.protocols.length}`);
  }
  return ledger;
}

/** The run: snapshot in, board + dashboard + dossier out. */
function main(): void {
  const outDir = resolve(process.env.MAKEFUN_OUTPUT_DIR ?? 'out');
  const snapshotText = readFileSync(inputPath(process.argv.slice(2)), 'utf8');
  const snapshot = parseSnapshot(snapshotText);
  const { board, radar } = buildRadar(snapshot);
  const issue = boardIssue(board, snapshot);
  if (issue !== null) throw new Error(`board refused: ${issue}`);

  radar.model_version = ENTRY_VERSION;
  radar.ledger = buildLedger(snapshot, board);
  const validation = radar.validation as typeof radar.validation & {
    wf_band_p2575: number;
    odds_brier: number;
    odds_brier_base: number;
    odds_calibration: CalibrationRow[];
    curve_se: ReturnType<typeof bootstrapCurveSE>;
  };
  validation.wf_band_p2575 = walkForwardBandHold(snapshot);
  const brier = oddsBrier(snapshot);
  validation.odds_brier = brier.brier;
  validation.odds_brier_base = brier.brier_base;
  validation.odds_calibration = brier.calibration;
  validation.curve_se = bootstrapCurveSE(snapshot);

  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'board.json'), `${JSON.stringify(board, null, 2)}\n`, 'utf8');
  writeFileSync(join(outDir, 'data.js'), dataScript(radar), 'utf8');
  cpSync(join(ROOT, 'dashboard'), join(outDir, 'dashboard'), { recursive: true });
  if (existsSync(join(ROOT, 'screenshots'))) {
    cpSync(join(ROOT, 'screenshots'), join(outDir, 'screenshots'), { recursive: true });
  }
  const dossier = buildDossier(outDir, { text_max_bytes: 65_536 });
  writeFileSync(join(outDir, 'dossier.json'), dossier);

  const v = radar.validation;
  console.log(`board: ${board.length} rows, watchlist ${radar.watchlist_size}/${radar.watchlist_size}`);
  console.log(`validation: LOO x${v.loo_final_med.toFixed(3)} WF x${v.wf_final_med.toFixed(3)} bands ${Math.round(v.band_p2575 * 100)}%/${Math.round(v.band_p1090 * 100)}%`);
  console.log(`odds: acc ${Math.round(v.odds_acc * 100)}% vs base ${Math.round(v.odds_base * 100)}% Brier ${validation.odds_brier.toFixed(3)} vs ${validation.odds_brier_base.toFixed(3)}`);
  console.log(`curve SE: a=${validation.curve_se.a.toFixed(3)} ± ${validation.curve_se.a_se.toFixed(3)} b=${validation.curve_se.b.toFixed(3)} ± ${validation.curve_se.b_se.toFixed(3)} @100M $${(validation.curve_se.at100m / 1e6).toFixed(2)}M ± $${(validation.curve_se.at100m_se / 1e6).toFixed(2)}M`);
  console.log(`farm: ${radar.farm_counts.farm} FARM, ${radar.farm_counts.thin} THIN, ${radar.farm_counts.skip} SKIP`);
  console.log(`dossier: ${dossier.length} bytes -> ${join(outDir, 'dossier.json')}`);
}

main();
