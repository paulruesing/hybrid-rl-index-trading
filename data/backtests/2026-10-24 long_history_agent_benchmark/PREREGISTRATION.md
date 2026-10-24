# Long-history agent benchmark (re-run of #63) — pre-registration (2026-10-24, before any run)

Reviewed by trading-chief (option 1 approved, plus 4 changes). Nothing below has been run on agent
signals. The only runs so far are plumbing smoke tests with a zero-potential dummy predictor and
buy-and-hold agents (results below, since they shaped the design). **The d config is fixed by the
d-volume ablation (its own ledger row; number assigned when written) and is written into §Predictors before launch.**

## Question
Can the production agent's edge vs buy-and-hold be resolved on a long OOS window, against baselines
matched on realised risk? (#63: not established at n=69 months.)

## Predictors (walk-forward, fresh init per fold, same harness as #63)
- c1, c2, d1, d2, d3 on `cd_price_definition='asof_daily_close'` (#65), at production's resolved
  config (`returns`, dropout 0, 3x64). **d volume: per the d-volume ablation** (filled in below before launch).
- c: 182-day validation folds; d: 365-day folds. Expanding training window. Folds tile the whole
  scored period.
- b1, b2: hourly data starts 2012, so b is in Segment S only (refit as in #63).
- Seeds 0, 1. 200 epochs, patience 10.
- **d volume is decided mechanically** by the d-volume ablation's rule, pre-registered in a74061c before any
  ablation result (`../2026-10-24 d_volume_ablation/PREREGISTRATION.md`). It is not a choice made here.
  If the ablation keeps volume, d's price can only start at 1999-11 (no volume before), so Segment L is
  scored from the first month where all five predictors have coverage, and that start is reported.
- Inherited caveat (#63's harness, unchanged): each fold early-stops on its own validation window,
  so the per-fold model choice has seen the OOS labels. That's mildly optimistic for every arm
  equally; it doesn't affect the baselines.

## Warm-up rule (change 3)
Scoring in Segment L starts **1996-01**. By then every fold's training set holds >= ~2,000 c
samples (the threshold was >= 1,000) and >= ~400 d samples (1988-01 + 400 weeks ≈ 1995-09).
1996-1999 is also reported separately as the weakest-trained stretch.

## Segments
**L — daily env, 1996-01 → last full month before the earliest replay coverage end.**
Env price = settled close(D) stamped D 16:00 (SR 1440). Predictors read the as-of c/d series
through the env's native path (`index <= t`), so input is close(D-1) and execution is at close(D).
Only arm A (production c1,c2,d1,d2,d3, equal weights, production thresholds) is run; there is no b
before 2012.
**S — hourly env, 2020-11 → 2026-07** (#63's window): arms A, B (all 7 equal), C (all 7 min-var,
#63 procedure), with c/d on the new definition through the env's native path.

## Products and costs (changes 1 + (a))
Script-local synthetic KO set (`scripts/products_lh.py`): semiannual generations, 5 leverages x 2
directions, each **issued at its own generation date**. KO is **absorbing** for both directions.
(The library's short-side KO is not absorbing; verified 2026-10-24 and reported to trading-chief.)
Commission 0.1% as in #63.
- **KO barrier, primary: the bar's adverse extreme** (long: Low <= base, short: High >= base;
  daily Low/High in L, from 1993-12; hourly bar Low/High in S). Sensitivity: close-only.
- **Financing, primary: 2.5%/yr base-price drift** (long base up, short base down). That's the
  real KO financing mechanism, ≈ 2.5% x (L-1) of equity per year. Sensitivity: 0%, 2% (#63's
  setting), 4%. Applied identically to every env-based arm and baseline.

## Baselines
Env-based, same products/costs/mechanics as the agent:
- **D1** buy-and-hold 1x (repeated 'Buy long 1.0x - 2.0x', as #63)
- **D2** MovingAverageAgent defaults (as #63)
- **D4** always-long at the top tier (repeated 'Buy long 4.0x - 5.0x').

Analytic, daily-rebalanced levered index. These are the risk-matched yardsticks; the env cannot
express 'hold exposure E'. Costs: financing f x max(E-1, 0) per year accrued daily (same f as the
env run), plus commission 0.1% x |ΔE|. No KO, by construction (a rebalanced exposure cannot
knock out):
- **D3** constant exposure E = arm A's realised mean signed exposure (from the env log, per seed
  and segment)
- **D5** vol-targeted: E_t = clip(k / σ̂20_{t-1}, 0, 5), σ̂20 = 20-session realised vol up to t-1,
  with k solved so D5's realised vol equals arm A's. That's an ex-post risk match by design: a
  yardstick, not a tradable strategy.

**Why D3/D5 aren't env-based (smoke result, 1995-2003, close KO, 2.5% financing):** holding the
'4-5x' category gives a realised exposure of mean **2.09x** (median 1.67, max 6.82), not 4-5x.
The env buys ~50% of the balance per action and never rebalances. Matching on the category label
would therefore not match risk. Realised exposure is the matching variable.

## Reporting (changes 2 + 4)
- Monthly returns; annualised Sharpe, β, alpha t, max drawdown, number of KO events per arm.
- **Realised exposure** (mean, median, share of days in the top tier) per arm, from the env log.
  If A sits in the top tier ~90% of days (#63), **D4 is the decisive comparison**.
- **Sub-periods:** 1996-2013 = the **cleanest test**. The production thresholds (.0025/.0075/.015)
  and the preset set were selected on 2014+ data (#25/#27, #58), so **2014+ is NOT clean OOS for the
  agent config**; 2014-2026 is reported separately. Also 1996-1999 (warm-up check, see above).
- **Crisis table:** 2000-03 (2000-03..2003-03), 2008-09, 2011 (Jul-Dec), 2020 (Feb-Apr): return,
  max drawdown, KO count, per arm and baseline.

## Tests (answer (b))
ΔSharpe of A vs each baseline. **Primary: paired 3-month block bootstrap** over months (20k).
Sensitivity: 6-month blocks, and iid (as #63). **"Established" = the block-bootstrap 95% CI
excludes 0 in both seeds**, for the primary cost/barrier setting.
n_configs_evaluated: L = 1 arm + 5 baselines = 6; S = 3 arms + 5 baselines = 8. The cost/barrier
sensitivities are robustness views of the same arms, not extra configs. No parameter is tuned on
any of this.

## Out of scope
HAR-RV, the extra-asset backfill (DATA_STRATEGY_PROPOSAL.md Phase 0; Paul hasn't decided),
retraining production checkpoints.
Research models go under `data/research_models/2026-10-24_long_history_benchmark/`.

## Amendment 2026-10-24 ~23:00: d volume filled in, implementation conventions (before any agent result)
Written after the walk-forwards finished, before any env backtest on real signals was run or scored.
The only env runs so far were plumbing smoke tests on a 4-12-month window, with c1's replay standing in for c2's.
- **d volume: no.** The d-volume ablation (ledger #71) was inconclusive, so its rule 3 applies ("if (1)
  fails, d drops volume and trains price-only on A, the full history"). All d walk-forwards ran with
  `--d-volume no`, price-only from 1988-01 (`volume_used: false` in every per-run JSON).
- **Walk-forward state, verified from the JSONs:** every run resolved to `returns`, dropout 0, preset
  RW/FH, and completed all its folds. Collapse rate, pred_std_ratio < 0.1, seed0/seed1:
  - b1 16/16, 13/16; b2 14/16, 13/16
  - c1 54/63, 56/63
  - d1 24/32, 27/32; d2 23/32, 18/32; d3 21/32, 18/32
  - c2: reported with the results.
  So arm A's ensemble is mostly near-constant bias. **A vs D3/D5 is the primary timing test.** A null
  there means production as it runs today has no timing value. It is not a verdict on the timing
  mechanism (CLAUDE.md, degenerate upstream signal).
- **Added reporting** (trading-chief's request; descriptive):
  - per-step share of A's members whose current fold collapsed, by year, with the ensemble-potential std;
  - a sub-analysis restricted to months with ≤ 2 of 5 members collapsed. Labelled descriptive, not
    pre-registered, untested.
- **Scoring conventions** (`scripts/analyse_lh.py`):
  - monthly return = month-end equity over the previous month-end, from per-step records, for every
    arm and baseline (run_env_backtest's own monthly series drops the step between months and
    rescales by duration);
  - Sharpe excess over 2.78%/yr (#63's convention), 0% rf shown untested;
  - signed exposure is computed per step from the held products (KO'd legs = 0).
- **Replay start:** as #63, at the last as-of row ≤ 12 days before the first scored month. Steps
  are once per session at 16:00 in both segments.
- **Arm C:** the first min-var cutoff is the replays' earliest start, so the env's first step has a
  weight vector estimated strictly before it.
- **Analytic baselines** (D3 E, D5 k and the vol-matching target): k is solved on monthly-return std.
  σ20 comes from the step-hour price history over the whole env range.
- **S product generations** start 2019-07 and **L** 1994-07, each issued at its own date, so the env
  price reaches back past d3's 48-week calendar window before the replay starts.
- **S adverse extreme at step t:** the previous archive bar's Low/High together with the price at t,
  i.e. the extreme between t−1 and t.

## Amendment 2, 2026-10-25: nested checkpoint selection (MADE AFTER SEEING LEAKED RESULTS; see LEAK.md, ledger #72)
- **What happened.** The first scoring (ed21eb6 conventions, `results/`) was done on walk-forwards whose
  checkpoint selection used the scored window's labels. Under that, the predictions fit each fold's drift
  (fold-mean vs own-target corr 0.56-0.94), so those results are void. They are kept for the record only.
- **What changes.** Only label isolation. Each fold's best-epoch restore, early stopping and plateau LR
  schedule now run on an inner slice:
  - at the end of that fold's training data;
  - the same length as the fold's validation window;
  - separated by forecast_horizon samples.

  The scored window is never seen in training or selection (`scripts/wf_nested_control.py`; it asserts the
  patch ran on every fold). All presets, both seeds, same folds, configs and epochs/patience as before.
  The d1-d3 seed0 control runs are reused as their benchmark runs; same script, unchanged.
- **What does not change.** Scorer (`analyse_lh.py`, ed21eb6 conventions), arms, baselines, products, costs,
  segments, sub-periods, tests and the "established" rule are all unchanged.
- **Why seeing the leaked results doesn't bias this.** Nothing that could be tuned to the outcome is
  touched. The change is a correctness fix that is fully specified by "don't select on the scored labels".
  It has no free parameter except the inner-slice size. That size is set to the val-window length to keep
  selection noise comparable, and was fixed before any nested run was scored.
  Cleared by trading-chief (Paul delegated coordination).
- Output: `results_nested/`, from `backtest_lh.py ... --nested` and `analyse_lh.py results_nested`.
