# Token Radar (radar-12)

[![Token Radar](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![Rank](https://make.fun/badge/token-radar-01/roymaster46/token-radar-r12/rank.svg)](https://make.fun/bounty/token-radar-01)
[![Reward](https://make.fun/badge/token-radar-01/roymaster46/token-radar-r12/reward.svg)](https://make.fun/bounty/token-radar-01)

Entry for [token-radar-01](https://make.fun/bounty/token-radar-01): a radar that
ranks pre-token DeFi protocols by the implied value of the token they have not
launched yet, from the sealed snapshot alone.

The model is a power-law size curve with a curvature term, a winsorised concave
growth term, a mild negative age term and shrunk category factors, fitted on the
snapshot's own traded tokens. Every term earns its place on both held-out tests
(leave-one-out and walk-forward); the dashboard's Method panel shows the
ablation table, including the terms that were tried and dropped. Each board row
carries its P25–P75 plausible range, its launch odds from the age-cohort read,
and an eight-step farm plan costed on the protocol's cheapest chain. The
coverage ledger accounts for all 758 protocols in the snapshot in ten groups.

Radar-12 keeps radar-11's model untouched — every variant tried for this round
(a vintage year term, recency weighting, Huber and trimmed refits, a Theil-Sen
slope, a mean category factor, a growth-size interaction, a looser category
minimum) lost on leave-one-out or walk-forward in blind tests, so the board is
byte-identical to radar-11's — and adds the evidence around it: the odds
classifier's Brier score (0.183 against 0.250 for the base rate) with a
calibration table, the size curve's bootstrap standard errors (200 refits:
intercept 3.03 ± 0.64, slope 0.52 ± 0.08, $15.81M ± $2.64M at $100M TVL), and
the best farm's full plan — when, step, cost and time — on the main view.

## Run it

```sh
MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

`node main.ts` writes `board.json` (the ranked board, a bare array),
`data.js` (the dashboard dataset), the dashboard and screenshots into the
output directory, and `dossier.json` last. Node 22 or later, standard library
only — no dependencies to install.

## Layout

- `main.ts` — the entrypoint: snapshot in, board + dashboard + dossier out.
- `lib/model.ts` — the value model, its validation and the farm economics.
- `dashboard/` — the static dashboard (no framework, no network).
- `vendor/makefun-board.ts` — the vendored dossier builder.
- `screenshots/` — the four dashboard screenshots the dossier carries.

## License

MIT — see [LICENSE](LICENSE).
