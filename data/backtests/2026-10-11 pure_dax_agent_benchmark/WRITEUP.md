# Pure-DAX agent-level benchmark (2026-10-11)

Open item from `FINDINGS_LEDGER.md` #61: does the production agent have any measurable edge on the pure-DAX
series, and does #58's proposed fix (min-variance combination weights) let the b-presets back in?

## Design and why

**Walk-forward retrain plus `ReplayPredictor` (option 1).** I did not backtest the 2026-10-11 checkpoints.
Each one is in-sample for the first 80% of history. It is also the product of a fine-tune chain (ETF era,
then 08-18, 08-24, 10-11) whose earlier links trained on parts of today's validation window. That makes the
validation-window option (2) weaker than "weakly out-of-sample". Walk-forward was cheap: about 25 minutes
wall-clock for 7 presets × 2 seeds. So it was clearly feasible within the compute budget.

- All 7 presets were retrained from fresh initialisation, one model per fold, using
  `evaluation.walk_forward_validate`. The fold scheme was: b/c have 16 folds × 182-day windows, d has
  8 folds × 365-day windows. Out-of-sample (OOS) coverage runs from about 2018-10 to 2026-10.
  Training used 200 max epochs with patience 10, the same values as `workflow.fine_tune_predictors`.
- **Category b on walk-forward.** #47's two blockers are gone. (1) Real hourly data now goes back to 2012
  (#57). (2) The harness gate was a missing dict entry. I added it **in-process only**
  (`E._CATEGORY_FOLD_DEFAULTS['b']`), with no library edit.
- **Volume feature for d.** Production d checkpoints use `use_volume_feature=True`. The harness cannot pass
  volume per fold, so a script-local `LSTMPredictor` subclass adds `volume_series` sliced to each fold's
  price index. There is no library edit here either.
- **Stitching and evaluation window.** Fold predictions were stitched into `ReplayPredictor`s. The pure-DAX
  env (60-min, (9,18) operating hours, level about 25,000) runs from 2020-10-20. Scoring covers
  **2020-11 to 2026-07, n = 69 monthly epochs**. The start leaves about 2 years of OOS errors for the first
  weight estimate. The end follows a pre-registered rule: the last full month before the earliest replay
  `coverage_end`. That is d3 at 2026-08-27, because of its 6-week horizon.
- **Products and costs.** The product set is a synthetic, in-memory `KOCertificateSet`: semiannual
  generations from 2018-01 to 2026-07, 5 leverages × 2 directions, 18 generations = 180 certificates. Costs are
  `commission_rate=0.001`, the 2%/yr base-price drift, and `risk_premium=0`. The premium was shown to be
  immaterial in the 2026-07-27 roadmap entry.
- **Env and agent settings** are copied verbatim from `src/workflow.py`: `trading_quantity_per_leverage_factor=2.5`,
  sell-opposite True/True, leverage categories (1,2,3,4,5), no open category, 90-day potential horizon.
  Thresholds `(.0025,.0075,.015)` and the production set `c1,c2,d1,d2,d3` were read from
  `input/env_configuration.txt` (read-only) and asserted.

**Pre-registered arms. There was no grid search and no config selection, so `holdout_protocol.py` was not
needed. `n_configs_evaluated = 5`.**

- A: production, `c1,c2,d1,d2,d3`, equal weighting.
- B: all 7 presets, equal weighting.
- C: all 7 presets, min-variance weights from `forecast_combination.combine_forecasts`:
  - `scaling='sqrt'` per #52, Ledoit-Wolf shrinkage, w ≥ 0.
  - Weights are re-estimated once per eval year (cutoffs 2020-10-20, then each 11-01 from 2021 to 2025).
  - The expanding window uses walk-forward OOS errors whose targets had **resolved before the cutoff**,
    using a conservative resolution buffer.
  - Errors are aligned on the env's daily lookup grid. Horizons follow `MultiProductAgent`'s own convention
    (FH × SR minutes).
  - The agent asserts that every weight vector it uses has a cutoff at or before the decision timestamp.
- D1: buy-and-hold. The agent always picks `Buy long 1.0x - 2.0x` on the same products and costs. Sanity
  check: β = 0.997 and corr = 0.99999 against the frictionless index.
- D2: `MovingAverageAgent` at its class defaults (20/60d, 2 moving averages, same thresholds), anchored on
  the c1 replay.

Seed 0 is the primary run. Seed 1 is a full independent replicate (retrain, backtest, analysis), not a
selection step.

## Config verification (what actually ran)

Each preset's config was resolved from the live-eligible production checkpoint. All 7 have
`input_representation='returns'`, `dropout=0.0`, 3×64 LSTM, `lambda_dir=wd=lambda_cls=lambda_vol=0`,
`class_balanced=True` and `use_pre_lstm_fc_layer=True`. d1/d2/d3 have `use_volume_feature=True`; b/c have
False. The source checkpoints were `LSTM_b1_ValHR0.5198`, `b2_0.4529`, `c1_0.5497`, `c2_0.5176`,
`d1_0.5548`, `d2_0.5347` and `d3_0.6978`, all from `working_dir_pred_manager/2026-10-11 21_09-21_11`. The
full paths and fold metadata are in `data/research_models/2026-10-11_pure_dax_benchmark/wf_*.json`.

Price series:

| Series | Rows | End | Last level |
|---|---|---|---|
| b (`b_real_intraday_prices`, Dukascopy hourly) | 36,714 | 2026-10-09 | 25,091 |
| c (`c_interp_prices`) | 3,737 | 2026-10-09 | 25,128 |
| d (`d_interp_prices`) | 748 | 2026-10-08 | 24,957 |
| env (60-min, 9 bars/day) | 33,626 | 2026-10-09 | 25,091 |

The per-arm resolved env/agent kwargs and predictor names are in `seed*/resolved_config.json`.

## Results

Monthly policy returns, n = 69 epochs (2020-11 to 2026-07).

| Arm | Sharpe s0 | Mean/mo s0 | Sharpe s1 | Mean/mo s1 |
|---|---|---|---|---|
| A prod, equal | 0.244 | 3.39% | 0.347 | 5.17% |
| B all 7, equal | 0.316 | 4.40% | 0.384 | 5.60% |
| C all 7, min-var | 0.285 | 3.68% | 0.328 | 4.73% |
| D1 buy-and-hold 1x | 0.198 | 1.12% | 0.198 | 1.12% |
| D2 MA default | −0.104 | −0.62% | −0.104 | −0.62% |
| (frictionless index) | 0.198 | 1.12% | — | — |

The ML arms run at about 3× the index volatility (std 12–14%/mo vs 4.5%). On 89–92% of days the composite
sits in the **top leverage tier** (|composite| > 0.015). The thresholds are therefore effectively
non-binding: the agent is a long/short switch at maximum leverage, long about 70–76% of days.

Paired bootstrap, 20k resamples over months:

| Comparison | ΔSharpe s0 [95% CI], P(better) | ΔSharpe s1 [95% CI], P(better) | ΔMean s0 / s1 |
|---|---|---|---|
| A vs D1 buy-and-hold | +0.047 [−0.281, +0.343], 0.61 | +0.149 [−0.158, +0.437], 0.83 | +2.3% (P 0.93) / +4.1% (P 0.995) |
| A vs D2 MA | +0.349 [+0.033, +0.624], 0.98 | +0.451 [+0.127, +0.742], 0.996 | |
| B vs A | +0.072 [−0.049, +0.219], 0.87 | +0.037 [−0.105, +0.174], 0.73 | |
| C vs A | +0.040 [−0.020, +0.108], 0.91 | −0.019 [−0.108, +0.080], 0.35 | |
| C vs B | −0.031 [−0.179, +0.102], 0.32 | −0.056 [−0.192, +0.079], 0.19 | |

- **Noise floor.** The #54 SE scaled to n = 69 is 0.087·√(132/69) ≈ **0.120**. The expected maximum Sharpe
  from 5 pure-noise configs is 0.12·√(2 ln 5) ≈ **0.216**.
- **Regression on the index.** Monthly alpha is 3.2% for s0 (t = 2.0, β = 0.14) and 5.0% for s1 (t = 2.8,
  β = 0.20). The A return stream is nearly uncorrelated with the index (corr 0.05–0.2).
- **Min-variance weights** were stable across cutoffs. d3 got 0.40–0.46, c1 0.28–0.44, c2 0.12–0.18, d1
  0–0.08 and d2 0. **b1 + b2 together got only 1–3.5%**: b2 was 0 in s0 and b1 was 0 in s1.

## Verdicts

1. **Is there measurable edge on pure DAX? Not established; directionally positive.**
   - A does not beat 1x buy-and-hold on Sharpe. The CIs straddle zero in both seeds, and the point
     differences (+0.05 / +0.15) are 0.4–1.2 SE.
   - A's higher mean (+2.3 / +4.1 %/mo) comes at about 3× the volatility.
   - A does significantly beat the default MA agent. That baseline has a negative Sharpe in this window,
     so beating it is weak evidence.
   - The low-β, positive-alpha profile (t 2.0–2.8, uncorrected) is the most interesting part. It is
     suggestive, not proven, given the caveats below.
2. **Does min-variance weighting let b back in? No.**
   - Min-variance nearly excludes b: about 1–3.5% total weight.
   - C does not beat A (+0.040 / −0.019) or B (−0.031 / −0.056); every CI straddles zero. Min-variance
     weighting is again unbeaten by equal weighting (consistent with #50/#52).
3. **#58's "b-presets significantly hurt" does not replicate.** On pure DAX with walk-forward b, B vs A is
   +0.072 / +0.037, with CIs straddling zero in both seeds.
   - The b models are near-constant bias emitters: 15–16/16 folds collapsed, up-share 0.54–0.66, AUC about
     0.53. Any B advantage is plausibly a long bias in a rising market, not skill. There is no evidence
     that b helps or hurts.
   - **#58's mechanism is contradicted by its own numbers.** `MultiProductAgent` averages potentials
     *after* rescaling them by 90d/horizon. For b (840 min) that factor is 154×; for d3 (25,200 min) it is
     5.1×.
   - #58's raw magnitudes (b1 0.00133, d3 0.01365) therefore become about 0.205 vs 0.070 in the units the
     agent averages. b is the **largest** signal, not the smallest, so "dilution toward zero" cannot be
     the mechanism.
   - Here too, scaled mean |potential| is b 0.18–0.21 vs d3 0.07–0.09.

## Caveats that limit interpretation

1. **The live production agent is not what was tested. There is a live input bug.**
   - `RLTradingEnv._slice_rolling_window` strides the 60-min env series by `SR/60` bars: c gets 14, d gets
     70. That stride assumed 14 bars/day, which matched the old (8,22) hours on a 15-min grid. Since
     #61's switch to (9,18) at 60 min, a day has **9 bars**.
   - As a result, live c/d windows span about 1.56× the trained time scale at irregular intraday hours.
     For example, c1 covers 23 trading days instead of 15, and d3 covers 367 instead of 48 weeks.
   - Their last bar is also staler: c ends 1.5 days back and d about 8 days back.
   - Measured on the live 2026-10-11 checkpoints over the last 260 steps, live vs correctly-windowed
     potentials correlate only **c1 0.57, c2 0.65, d1 0.23, d2 0.34, d3 0.49**. Sign agreement is 62–85%.
     Data: `env_stride_mismatch.json`.
   - The walk-forward replays compute signals on correct native windows. Only the env's as-of *lookup key*
     inherits the extra staleness: about 1 extra day for c, 1 extra week for d. This can only hurt.
   - So these results describe the intended agent. The deployed one is fed a materially different signal.
   - I did not fix this, because `rl_environments.py` is read by the live process. **This should be fixed
     before any further live use.**
2. **Mildly optimistic predictions.** `walk_forward_validate` uses each fold's evaluation window for
   early-stopping and best-epoch selection, which is its documented behaviour. Best epochs were often
   2–20.
3. **Short sample, one market regime.** There are 69 epochs in a single regime: the DAX roughly doubled
   from 2020-11 to 2026-07, which favours long-biased collapsed predictors. Two seeds give A Sharpe
   0.244 vs 0.347, which is as large as the SE. The CIs are iid month bootstraps.
4. **Fresh models, not the production fine-tune chain.** The walk-forward trains fresh models per fold.
   Production instead fine-tunes weekly from the previous weights.
5. **Data issues behind d and the replay.**
   - The Dukascopy-era **volume is 0 for every bar after 2026-08-06**, because yfinance-appended rows carry
     no volume. It also has extreme outliers (max 620k vs median 16). This affects d inputs in the last
     fold and in live inference.
   - d replays hold the latest weekly prediction between samples (as-of lookup).
6. **Simplified products and costs.** The synthetic certificates are not the real product universe, and
   the risk premium is 0.
7. **Return convention.** Monthly returns use `run_env_backtest`'s first-to-last-step-in-month
   convention, the same as #50/#58. Month-boundary gaps are excluded.

## Files

- `scripts/`:
  - `common.py`: read-only data-manager construction.
  - `walk_forward.py`
  - `backtest.py`: pre-registered arms.
  - `analyse.py`: metrics and bootstrap.
  - `diagnostics.py`: post-hoc only.
  - `stride_check.py`: measures the live bug.
- `seed0/`, `seed1/`: `monthly_policy_returns.csv`, `significance.json`, `paired_bootstrap.csv`,
  `arm_summary.csv`, `minvar_weights.json`, `diagnostics.json`, `resolved_config.json`.
- `env_stride_mismatch.json`, `logs/`.
- `data/research_models/2026-10-11_pure_dax_benchmark/wf_{preset}_seed{0,1}.{pkl,json}`: fold results only.
  No model checkpoints were saved anywhere.
- **No library code changed.** The b fold defaults and the volume injection are in-process overrides inside
  `walk_forward.py`.

## Draft FINDINGS_LEDGER row

| 63 | 2026-10-11 | Agent/decision layer — **first honest OOS agent test on pure DAX; edge vs buy-and-hold not established, min-var does not rescue b, #58 does not replicate, and a live input bug found** | Walk-forward retrain (fresh init per fold) of all 7 presets at production's verified config (`returns`/`dropout=0`, 3×64, d with volume; b via in-process harness extension, now possible on 14y of real hourly data) on the pure-DAX series; stitched `ReplayPredictor`s; production env/agent settings; synthetic KO set. Pre-registered arms, no search (`n_configs_evaluated=5`): A prod c1,c2,d1,d2,d3 equal; B all-7 equal; C all-7 min-var (`sqrt` scaling, LW, annual expanding re-estimation on OOS errors resolved before each cutoff); D1 1x buy-and-hold; D2 default MA. 69 monthly epochs 2020-11..2026-07, 2 seeds, paired bootstrap 20k. | **Sharpe (s0/s1): A 0.244/0.347, B 0.316/0.384, C 0.285/0.328, B&H 0.198, MA −0.104.** A vs B&H ΔSharpe +0.047 [−0.28,+0.34] / +0.149 [−0.16,+0.44]; A vs MA +0.35 [+0.03,+0.62] / +0.45 [+0.13,+0.74]; B vs A +0.072 [−0.05,+0.22] / +0.037 [−0.11,+0.17]; C vs A +0.040 [−0.02,+0.11] / −0.019 [−0.11,+0.08]; C vs B −0.031 / −0.056 (CIs straddle 0). SE floor at n=69 ≈ 0.120. Min-var gives b1+b2 only 1–3.5% weight (d3 ~0.45, c1 ~0.3). A: β 0.14–0.20, monthly alpha t 2.0–2.8, about 3× index vol, top leverage tier on ~90% of days (thresholds non-binding). b walk-forward folds 15–16/16 collapsed. **Live bug:** env strides c/d windows by SR/60 bars assuming 14 bars/day; pure-DAX (9,18) has 9, so live c/d windows span ~1.56× the trained scale (live vs correct potentials corr 0.23–0.65). | **Measured, no config change.** Edge vs B&H: not established (positive, inside noise). #58 fix: rejected (min-var ≈ excludes b; no gain over equal). #58's b-harm: not replicated on pure DAX; #58's dilution mechanism is arithmetically wrong (after the agent's 90d/horizon rescaling, b is the largest signal). **Open, high priority:** fix the env stride (`rl_environments.py`), which affects live production since #61. | `data/backtests/2026-10-11 pure_dax_agent_benchmark/` |

## Draft RESEARCH_ROADMAP section

### Pure-DAX agent benchmark (2026-10-11): first honest OOS test after the #61 switch

Every agent-level result from #25 to #58 ran on the 0.805-correlated ETF proxy. This pass re-ran the agent
benchmark on the pure DAX with a walk-forward design.

**Method.** All 7 presets were retrained with walk-forward, fresh per fold. Category b is now testable
because #57 gives 14 years of real hourly data. The b fold defaults and the d volume injection were done
in-process, with no library edit. Fold predictions were replayed through the production env and agent
settings. Five pre-registered arms were run with no search, then repeated as a second-seed replicate.

**Result.** The production agent's monthly Sharpe (0.24–0.35) is not distinguishable from 1x buy-and-hold
(0.20) on a paired bootstrap. Its higher mean comes from running at about 3× the volatility, at the top
leverage tier about 90% of the time.

**What this closes.**
- Min-variance combination (#58's proposed fix) is closed. It assigns b only 1–3.5% weight and does not
  beat equal weighting.
- #58's "b hurts" result is closed: it did not replicate.
- #58's dilution explanation is also wrong. It compared unscaled potentials, but after the agent's own
  horizon rescaling, b dominates the composite.

**Most important outcome.** The env's per-category window stride hard-codes 14 bars/day, so since
2026-08-18 live c/d predictors receive windows on a ~1.56× distorted time scale.

**Next steps.**
1. Fix the stride: derive bars/day from the env series or the operating hours, and add a regression test
   comparing env windows to native category windows.
2. Re-run this benchmark unchanged after the fix, as a pre-registered re-test.
3. Fix the zero volume after 2026-08-06 for d.
4. Revisit the thresholds: (.0025,.0075,.015) is non-binding in 90-day units with these magnitudes. Any
   retune must go through `holdout_protocol.py`.
