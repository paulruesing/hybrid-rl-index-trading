# Research & Implementation Roadmap

Compiled from pipeline audit (June/July 2026). Items are grouped by phase; each phase builds on the previous.

---

## Phase 1 — Fix Evaluation & Training Foundations

These must land before any architectural experiments, since current metrics are unreliable.

### 1.1 Per-window ratio normalisation
- **What:** Replace global `Normaliser` (fit on full series) with per-window normalisation: divide each input window by its last value so the model works in ratio space (~1.0 centered).
- **Why:** Eliminates data leakage through normalisation, resolves the artificial ceiling under temporal split, and makes cross-source data (ETF vs index) compatible without a conversion factor.
- **Where:** `NNPredictor.prepare_data()`, `NNPredictor.predict()`, `Normaliser` class.
- **Considerations:** Targets (Y) must also be expressed as ratios relative to the same reference point (last X value). Inverse transform at prediction time multiplies by the known current price.
- **R2 findings (resolved — code read of `pt_metrics.py`):**
  - `HitRateMetric` works unchanged in ratio space. It only compares `sign(prediction - feature[-1])` vs `sign(target - feature[-1])`; dividing by a positive per-window constant preserves sign, and `feature[:,-1]` becomes exactly `1.0` (no float precision issue — `x/x == 1.0` exactly in IEEE-754). No fix needed.
  - `WeightedMSELoss` is mathematically still valid but numerically fragile: ratio targets cluster tightly around 1.000 (e.g. 0.995–1.010), so MSE collapses to ~1e-5–1e-6. Early-stopping thresholds and the LR plateau scheduler would then operate near float noise, and a model that trivially predicts "no change" (ratio=1.0) looks deceptively good.
  - **Fix (part of 1.1, not deferred):** scale targets as `(ratio - 1) * 100` (percent deviation from no-change) to keep loss magnitude in a healthy numeric range.
  - **Critical implementation detail (Fable-flagged):** this scaling must happen **inside `WeightedMSELoss`**, not in `prepare_data()`/dataset preparation. If the dataset targets themselves get scaled, model outputs live in scaled space and `HitRateMetric`'s sign comparison (which relies on `feature[:,-1] == 1.0` in unscaled ratio space) silently breaks. Keep ratio-space (unscaled) as the canonical representation for data/predictions; scale only at the loss computation boundary.
  - **Add as diagnostic:** compute a naive "always predict ratio=1.0" baseline loss/hit-rate alongside the trained model's metrics, so a model that hasn't learned anything beyond triviality is visible immediately.

### 1.2 Temporal train/val split with gap
- **What:** Replace random shuffle split with chronological split. Insert a gap of `rolling_window_size + forecast_horizon` steps between train and val to prevent any window overlap.
- **Why:** Random splits leak ~97% of each validation window into training via overlapping rolling windows. Current validation hit rates are unreliable.
- **Where:** `create_train_validation_split()` in `preprocessing.py`. Remove `randomise_validation_data_every` from `NNPredictor`.
- **Considerations:** Walk-forward validation (see 1.4) supersedes this for evaluation, but a simple temporal split is still needed for early stopping during individual training runs.

### 1.3 Best-model checkpoint at early stopping
- **What:** Save model state_dict when `best_loss` improves. Restore best weights when early stopping triggers (or training ends).
- **Why:** Currently keeps weights from `patience` epochs past the optimum.
- **Where:** `NNPredictor.run_training()`.

### 1.4 Batch-averaged epoch loss
- **What:** Divide `epoch_loss` by the number of batches so the scalar is independent of batch size.
- **Why:** Early stopping patience and LR scheduler plateau detection currently change behavior when batch size changes.
- **Where:** `LSTMModel.run_epoch()`, `TransformerModel.run_epoch()`.

### 1.5 Walk-forward validation harness
- **What:** Implement an expanding-window walk-forward evaluation loop. Train on `[0...T]`, gap, validate on `[T+gap...T+window]`, expand T, repeat. Aggregate val metrics across folds.
- **Why:** Gold standard for financial time-series evaluation. Tells us the true expected out-of-sample performance.
- **Where:** New function, likely in `predictors.py` or a new `evaluation.py`.
- **Usage:** Run infrequently (when architecture/features change). Not part of weekly fine-tuning.
- **Considerations:** Computationally expensive (multiple full training runs). Design to be parallelisable.

### 1.6 Gradient clipping
- **What:** Add `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` after `loss.backward()`.
- **Why:** LSTMs and Transformers on financial data can hit gradient spikes. Cheap safety net.
- **Where:** `LSTMModel.run_epoch()`, `TransformerModel.run_epoch()`.

---

## Phase 2 — Training Strategy Improvements

### 2.1 Two-stage training (pretrain + fine-tune)
- **What:** Pretrain on full history (done once, or infrequently). Fine-tune on a recent window (e.g., last 12–18 months) with a reduced learning rate.
- **Why:** Full-history training lets the model learn general market dynamics (including crashes/crises). Recent-window fine-tuning adapts to the current regime without being dominated by old-regime gradients.
- **Where:** `PredictorManager.fine_tune_predictors()` and the Saturday workflow.
- **Considerations:**
  - Pretrained base models could be stored separately and reused across fine-tuning runs.
  - Fine-tuning LR should be ~10x lower than pretraining LR.
  - The recent window length is a hyperparameter to tune via walk-forward.
- **D2 corrected (was: flat 12 months — superseded by Phase 2 Fable elaboration):** a flat 12-month fine-tuning window is mathematically impossible for d-presets. All presets produce 1 sample/day (b/c) or 1/week (d) due to `daily_prediction_hour=16`; d3 needs 54 weekly rows to form a single window, so 52 weeks (12 months) yields **zero** training samples. **Corrected to per-category windows:** 365 days for b/c-presets, 1825 days (5 years) for d-presets, sharing one constant with a `<50 train samples` guard (error, not silent failure) if a preset still ends up too thin. See `PHASE2_IMPLEMENTATION_AGENDA.md` §2.1 for full detail.

### 2.2 Loss design: temporal weighting, regularisation, and a directionally meaningful objective
- **What:** Weight loss by recency: `weight = exp(-lambda * days_ago)` so recent observations matter more. **Expanded scope (post Phase-1-bootstrap finding, see below):** also add a directional-agreement auxiliary term and weight decay, so the training objective itself rewards what the deployed agent actually consumes (direction), not just squared error.
- **Why:** Complements two-stage training. Even within the fine-tuning window, more recent data should dominate.
- **Where:** Custom loss function wrapping `WeightedMSELoss`.
- **Considerations:** Lambda controls the half-life. A half-life of ~6 months seems reasonable as starting point.
- **R5 findings (resolved — web research):**
  - Standard formula: `weight = exp(-lambda * days_ago)`, with `lambda = ln(2) / half_life` so the half-life parameter is directly interpretable (weight at exactly one half-life = 0.5). Confirms the planned approach.
  - A power-exponential variant `exp(-lambda * days_ago^p)` exists for accelerating/decelerating decay, and a comparative study found linear decay performs strongly, close behind exponential. Not worth the extra complexity here — stick with plain exponential decay as planned.
  - **Critical scoping decision:** recency weighting must apply to the **training loss only**, not the validation loss. Validation/early-stopping loss should stay on the unweighted `WeightedMSELoss` fixed in Phase 1. Reasoning: `ReduceLROnPlateau` and the Phase 1.3 best-checkpoint logic both compare validation loss across epochs — if validation itself were recency-weighted, "best_loss" would no longer be an honest, stable comparison (checked confirms `ReduceLROnPlateau` only consumes the final validation scalar and has no visibility into how it was computed internally, so there's no scheduler-side conflict — the risk is purely on the interpretability/consistency of "best" model selection).
- **Loss-design finding (from the Phase 1 bootstrap run, 2026-07-05 — motivates the expanded scope):** across all 7 freshly-bootstrapped presets, validation loss barely beats the naive "no-change" baseline for b/c presets (0.2-1.3% better) and is **worse than naive for all three d-presets** (e.g. d3: model 16.70 vs naive 15.63) — while honest validation hit-rate sits at a real 54-69%, clearly above the 50% coin-flip. Classic MSE-rewards-timidity: squared error is minimised near the unconditional mean (≈ no change), which looks identical to "learned nothing" on loss alone, even when hit-rate shows real directional signal. Since `MultiProductAgent` acts on direction/magnitude of potential, not raw MSE, the training objective is misaligned with what's deployed. See `PHASE2_IMPLEMENTATION_AGENDA.md` §3f for the full design: a directional-agreement hinge penalty (added to the training loss), standard weight decay on the optimiser, and an optional (higher-risk, validation-gated) difficulty-aware reweighting. The ablation for this folds into the Stage-B hyperparameter sweep (see Validation Hierarchy below) rather than being a separate pass.
  - **CORRECTION (2026-07-06, `DIRECTION_SIGNAL_INVESTIGATION.md` F1): the "real directional signal" claim above is retracted.** Loading the actual Stage A checkpoints and probing them with adversarial inputs (flat windows, time-reversed windows, superimposed ramps) showed every model is a bias-only constant emitter — output variance is 3-4 orders of magnitude below target variance, and outputs don't change under any input perturbation. The 54-69% hit-rates were never model skill; they equal the always-up base rate of the validation block to float precision (cross-checked against `Always-Up Val HR`). The directional hinge penalty (Stage B's `lambda_dir`) cannot fix this — see F5: it can only relocate which trivial constant is cheapest, not create input-dependence where none exists. See `DIRECTION_SIGNAL_INVESTIGATION.md` for the full root-cause investigation and the revised fix (a decoupled direction-classification head with class-balanced BCE, replacing the retired hinge penalty).

### 2.4 Transaction-cost-aware evaluation
- **What:** Translate predictor hit-rate / directional accuracy into expected P&L after realistic knock-out certificate costs (spread, financing/overnight cost, commission).
- **Why:** A sub-0.5% hourly directional edge can be fully consumed by certificate spread and financing costs. Hit rate alone doesn't tell us whether a signal is tradeable — this must be evaluated early, not bundled into the deferred RL/reward-shaping bucket.
- **Where:** `financial_products.py` already models `KOCertificate` leverage/intrinsic value; `RLTradingEnv` already has a `commission_rate` parameter (currently 0.001, described as "reflects a typical spread"). Build a standalone cost-aware evaluation function that takes predictor output + a representative certificate cost structure and computes expected net return per signal, independent of the RL environment.
- **Considerations:** This is an evaluation tool, not a trading system change — it answers "is this signal worth anything after costs?" before we invest further in improving the signal itself.
- **Fable-flagged gaps to close:**
  - **Move magnitude, not just hit rate:** expected P&L needs `avg_win × p − avg_loss × (1−p) − costs`, not hit rate alone. A 55% hit rate on small wins and large losses can still be net-negative. The evaluation must track win/loss magnitude conditional on hit/miss, not just direction.
  - **Knock-out risk is a separate cost from spread/financing:** a KO certificate can be knocked out intraday even if the predicted direction is eventually correct. This needs its own term, not folded into spread.
  - **Use empirical, leverage-dependent spreads** from the scraped certificate CSVs (`data/portfolios/`) instead of the flat `commission_rate=0.001` placeholder — real spreads widen with leverage.
  - **Output a break-even hit rate per horizon/preset** — directly actionable: "this preset needs >X% hit rate to be worth trading after costs."

### 2.3 Monthly drift monitoring
- **What:** Track rolling 30-day live prediction accuracy (hit rate, MSE) and compare against walk-forward expected performance. Alert (via chatbot) if live accuracy drops below walk-forward lower bound for 2+ consecutive months.
- **Why:** Detects regime shifts or model degradation without re-running full walk-forward.
- **Where:** Integrate into `predict_and_trade()` workflow; store results in a tracking file.
- **Dependency decision:** chose to resolve R4/D5 (walk-forward fold size/gap parameters) now rather than scoping 2.3 down to a simpler baseline, so 2.3 works as originally envisioned. **On hold** — pausing this research until the Phase 1 Opus implementation completes (sequencing: finish and review Phase 1 before spending further Fable budget on Phase 2 planning).

---

## Phase 3 — Data Pipeline Enhancements

### 3.1 Real intraday data via yfinance (+ Twelve Data fallback)
- **What:** Download 60-day history at 60min intervals from yfinance (`^GDAXI`) for the b-presets (hourly models). Keep daily Alpha Vantage data for c/d-presets.
- **Why:** Current 15min/60min data is synthetically interpolated from daily points. Real intraday data captures actual volatility, gaps, and microstructure.
- **Where:** New download method in `StockPriceDataManager` or standalone function. Wire into `update()`.
- **Research findings (R1, completed):**

  | Provider | Free tier | Intraday intervals | History depth | DAX coverage | Verdict |
  |---|---|---|---|---|---|
  | yfinance | Unlimited but unofficial, rate-limited (observed live) | 1min (7d), 5–60min (60d) | Rolling window only | `^GDAXI` direct | **Primary** — real data, free, already integrated |
  | Twelve Data | 800 req/day, 8/min | 1min+ | Months to ~2yr (plan-dependent) | `GDAXI` via `time_series` endpoint, confirmed | **Fallback/secondary** — generous quota, good redundancy |
  | EODHD | 20 calls/day, intraday = 5 calls/req → ~4 intraday req/day | 1min, 5min | 1yr (paid) | `GDAXI.INDX` confirmed | Rejected — too thin for daily automation |
  | Finnhub | 60 req/min (generous) | Mostly US equities on free tier | Unclear for DAX | Uncertain | Rejected — weak on European indices |
  | FDAX futures (Eurex/Databento/dxFeed) | No free real-time feed; 10–15min delayed via Barchart | — | — | Could cover extended hours | Needs paid feed — deferred, see 3.3 |

- **Decision:** yfinance as primary source, Twelve Data as fallback/secondary for redundancy. EODHD and Finnhub ruled out for this use case.
- **Alpha Vantage is NOT being replaced.** It remains the source for daily data (c/d-presets) — this works well and isn't in question. The R1 research only addresses the intraday gap (b-presets), since Alpha Vantage's `get_intraday()` is premium-only (established earlier). Final picture: **Alpha Vantage (daily, c/d) + yfinance (intraday, b, primary) + Twelve Data (intraday, fallback)**.
- **Considerations:**
  - yfinance rate limits (already observed). Implement retry with backoff.
  - Per-window ratio normalisation makes ETF-vs-index price levels irrelevant for training, but intraday data covers XETRA hours only (9:00–17:30 CET).
  - **Critical:** yfinance only exposes a rolling window (60-day for hourly, 7-day for 1min) — build a persistent archive that appends each day's new data, rather than relying on the live window (data is lost otherwise, same accumulation pattern as the existing Alpha Vantage daily downloads).
  - Twelve Data integration can be deferred until yfinance reliability becomes a real bottleneck (not urgent for initial implementation).

### 3.2 Multi-feature input
- **What:** Expand model input from 1 feature (price) to multiple: price, high-low range (volatility proxy), volume, and optionally a few moving average ratios (MA5/MA20/MA50 relative to current price).
- **Why:** Volume and volatility carry information about trend strength and exhaustion that price alone can't provide.
- **Where:** `TimeSeriesDataset`, model `input_size` parameter, data preparation in `NNPredictor`.
- **Considerations:**
  - Each feature needs its own normalisation (per-window ratios for prices, separate scaling for volume).
  - Start with price + high-low range + volume (3 features) before adding MAs.
  - Only the Transformer presets should use multi-feature initially; keep LSTM presets single-feature as a baseline.

### 3.3 Trading hours alignment
- **What:** Explicitly define and handle the different trading hour windows across data sources and deployment.
- **Sources & hours (CET):**
  - Wikifolio (deployment): 8:00–22:00
  - DAX XETRA (yfinance `^GDAXI`): 9:00–17:30
  - Alpha Vantage ETF: US hours, ~15:30–22:00
  - Current interpolation setting: `manual_operating_h_tuple=(8, 22)`
- **Decision needed:** Either restrict model predictions and trading to XETRA hours (safest, avoids thin-market artifacts), or source extended-hours data (e.g., futures) to cover 8:00–22:00.
- **Research findings (from R1):** FDAX futures (Eurex) would cover extended hours, but no free real-time feed exists — Databento/dxFeed require payment, Barchart is 10–15min delayed. Free extended-hours coverage is not currently achievable.
- **Leaning:** Given no free extended-hours source exists, D1 defaults to **XETRA-hours-only (9:00–17:30 CET)** for now, unless there's appetite to pay for a futures feed later.
- **Impact:** Affects interpolation, the `step_timestamp_list` in `RLTradingEnv`, and the `predict_and_trade()` schedule.

---

## Phase 4 — Architecture Evolution

### 4.1 Multi-feature Transformer presets
- **What:** Add Transformer-based presets (e.g., `b1_tf`, `c1_tf`) that accept multi-feature input, alongside existing LSTM single-feature presets.
- **Why:** Attention handles heterogeneous features (price + volume + volatility) better than LSTMs. Cross-feature temporal patterns ("volume spike 5 steps ago + price stall now → reversal") are learnable.
- **Where:** `TransformerPredictor` already exists. Needs multi-feature `input_size` wiring.
- **Considerations:**
  - Run both LSTM (single-feature) and Transformer (multi-feature) in the ensemble. Walk-forward will show which contributes.
  - Transformer presets need their own preset definitions in the preset_type_dict.

### 4.2 Hierarchical prediction: regime + direction
- **What:** Two-layer model architecture:
  - **Layer 1 (Context):** Regime classifier → {trending-up, trending-down, range-bound, high-volatility}
  - **Layer 2 (Signal):** Directional models (LSTM/Transformer) → price prediction conditioned on regime
- **Why:** Separates "what kind of market is this?" from "where is price going?" Each sub-model has a cleaner target, is independently validatable, and is more interpretable.
- **Open questions:**
  - **Labeling:** How to define regimes? Options: HMM-based (unsupervised), volatility-threshold-based (rules), or cluster-based (returns distribution).
  - **Conditioning:** Does the directional model receive regime as an input feature, or do we train separate directional models per regime?
  - **Avoiding ambiguity:** Keep to 2 layers (regime + direction) initially. Finer splits (trend duration, trend strength, reversal timing) risk compounding label noise and should only be added once the 2-layer system is validated.

### 4.3 CNN feature extractor (research item)
- **What:** 1D CNN processing raw OHLC windows into a feature vector, feeding into the ensemble alongside LSTM/Transformer outputs.
- **Why:** Translation-invariant pattern recognition (chart patterns: head-and-shoulders, flags, double bottoms). Complementary to sequential models.
- **Approach:** Train end-to-end as a feature extractor, not as a standalone predictor. Avoids the need for pattern labeling.
- **Priority:** Lower than 4.1 and 4.2. Worth prototyping once the multi-feature Transformer is working.

### 4.4 Fundamental vs cyclical price distinction (long-term research)
- **What:** Overlay that distinguishes sustainable price moves (productivity gains, policy shifts) from cyclical mean-reversion.
- **Why:** Determines whether a price level is a new equilibrium or a temporary extreme.
- **Data requirements:** Macro features beyond price data — ECB rates, Bund yields, PMI/IFO indices, earnings growth, EUR/USD. This is a fundamentally different data pipeline.
- **Priority:** Later-stage enhancement. The price-based system should be validated first. Frame as a separate sub-project.

---

## Deferred Buckets (out of scope for now)

### RL Agent & Reward Shaping
Deferred until predictor pipeline is validated (Phases 1–4). Notes for future reference:
- Reward normalisation (percentage return or Sharpe-ratio-based)
- Adaptive volatility-scaled thresholds (rolling ATR)
- Only train RL on validated predictor signals
- Consider continuous action space vs discrete leverage categories

### Fundamental vs Cyclical Price Distinction
Requires macro data pipeline (ECB rates, PMI/IFO, earnings, EUR/USD). Separate sub-project.

---

## Decisions Made (post Fable review)

- **Declined: frozen before/after baseline.** Fable suggested recording current val/hit-rate metrics on a fixed temporal holdout before touching anything, so we could later prove the Phase 1 fixes helped. Declined — the fixes (normalisation leakage, overlapping-window shuffle, missing checkpoint) are considered necessary regardless of measured before/after impact; no need to justify them with a comparison.
- **Confirmed sequencing:** for any deferred/paused research item (R2, R3, R4/1.5), the rule is "clarify before coding it in" — not "code around it and revisit later." This resolves Fable's 2.3↔1.5 dependency concern: 1.5/R4 will be resolved before 2.3 is implemented, not skipped past.
  - **Scope (Fable-flagged caveat):** this rule applies only when the deferred item is a genuine dependency of the work about to be coded — not every open question in the roadmap. Clarification steps should be timeboxed; otherwise every tangential question becomes a gate and a solo project stalls.
- **Transaction costs added** as 2.4, not bundled with the deferred RL/reward-shaping bucket — evaluating whether a signal survives real trading costs belongs early.
- **D3 decided: drop the a-presets (15min) now.** No real intraday source existed for them (synthetically interpolated from daily data), so there's no defensible reason to keep training on invented data. Remove `a1` from `preset_type_dict` and any a-preset handling in `PredictorManager`/`workflow.py`. Revisit only if/when a genuine 15min real data source appears.
- **1.5 (Walk-forward harness) excluded from the immediate Phase 1 implementation batch.** Its prerequisites (R4 literature review, D5 fold/gap parameters) are paused. Phase 1 implementation scope is now: **1.1, 1.2, 1.3, 1.4, 1.6** (normalisation, temporal split, checkpointing, batch-averaged loss, gradient clipping). Walk-forward (1.5) will be picked up in a later pass once R4/D5 are resolved, per the "clarify before coding it in" rule.
- **Preset-validation Stage B moved ahead of Phase 2 implementation.** Confirmed (via `PHASE2_IMPLEMENTATION_AGENDA.md`) that Phase 2 is calibrated against the *exact current* `rolling_window_size`/`forecast_horizon` per preset, not just the sampling-rate category: the walk-forward fold sizes, the "12mo window is impossible for d-presets" finding (D2 fix), the 5-year d-category fine-tuning window, and the recency half-life (derived as `finetune_window_days / 2`) all key off today's specific preset definitions. If Stage B's hyperparameter sweep (window/horizon, and now also architecture size — see below) changes any preset's numbers, this calibration would need to be redone. **Do Stage B (+ the loss-design ablation from 2.2's §3f) before implementing Phase 2.**
- **Architecture size added to the Stage B sweep.** The Phase 1 bootstrap run used `LSTMPredictor`'s default architecture (3 layers, 64 hidden units), not the larger architecture of the original pre-Phase-1 models (4 layers, 256 units) — `train_fresh_predictors` doesn't override these. The honest ~54-69% hit rates from the bootstrap can't yet be attributed cleanly to "the leakage fix revealed the truth" vs. "smaller model capacity" — Stage B's sweep should include hidden-layer-size/depth as an axis, not just window/horizon.

## Open Items & Known Issues

- **Transformer training instability:** Transformer scripts have not always worked reliably. Audit `TransformerModel` and `TransformerPredictor` for training issues (NaN losses, convergence failures, teacher forcing behavior) before relying on them for multi-feature presets in Phase 4.
- **Trading hours mismatch:** See 3.3. Decision pending.
- **yfinance rate limiting:** Observed during data update. Needs retry/backoff implementation before relying on it for automated intraday downloads.

### Infrastructure track (cross-cutting, deferred — own planning pass needed)

- **Model storage/versioning:** Keep the current human-readable filenames, but add a companion structured metadata manifest (JSON or lightweight SQLite) recording preset, architecture, git commit hash at training time, data date range, hyperparameters, metrics, and pretrain/fine-tune lineage. Adopt Phase 2's `pretrained_base_models/` vs. deployed-model directory separation; add a pruning policy for `working_dir_pred_manager` (currently 95+ unpruned fine-tune artifacts).
- **MLflow — deferred, not now.** Reasonable long-term choice, but premature: integration cost (wiring into `run_training`, `fine_tune_predictors`, `train_fresh_predictors`, and the future walk-forward harness) competes directly with Phase 1-3 work, and the tracking schema isn't stable yet (Phase 2's pretrain/fine-tune lineage and Phase 3's feature versioning will shape what actually needs tracking). **Trigger to revisit:** once Stage B's preset hyperparameter sweep (window/horizon grid search) produces enough runs that comparing them via the plain manifest becomes painful — the manifest will have proven out which fields matter, informing a better MLflow schema than guessing now.
- **Internal REST-API layer:** The current `multiprocessing.Array`+`Event` IPC between `WorkflowProcess` and `ChatbotProcess` doesn't scale as more channels are added (Telegram now, dashboard later) — each new consumer needs its own shared-memory wiring. Replace with a lightweight internal API (e.g. FastAPI) exposing `describe_*` functions as GET endpoints and `do *` actions as POST with job-status polling for long-running jobs (fine-tuning, backtesting). Needs its own dedicated planning pass, not squeezed into the ML roadmap.
- **Feature store:** Deferred in favor of the model-storage manifest above (versioned feature-computation code via git, referenced in the manifest) rather than a dedicated feature-store platform (Feast/Tecton) — revisit if Phase 3.2's multi-feature input outgrows that.

---

## Proposed Operational Schedule

### Weekly (Saturdays — existing slot)
- Fine-tune best predictors on recent data window (two-stage: use pretrained base, fine-tune on last 12–18 months)
- Runs automatically via `fine_tune_predictors()` in the cron schedule

### Monthly (1st Saturday of month)
- **Drift check:** Compare rolling 30-day live hit rate against walk-forward expected bounds
- If within bounds: no action, continue weekly fine-tuning
- If below bounds for 2+ consecutive months: trigger architecture reassessment
- Log results to a tracking file; alert via chatbot

### Quarterly (or event-driven)
- **Backtest current ensemble** via walk-forward on latest data to refresh expected performance bounds
- Review whether predictor preset composition (which b/c/d types are included) should change
- Low cost: reuses existing `back_test_predictors()` infrastructure

### On architecture change (event-driven only)
- **Full walk-forward validation** of the new architecture/feature set
- Compare against current walk-forward baseline
- Only adopt if statistically significant improvement across folds
- Triggers: drift alert sustained 3+ months, new data source available, new model type implemented

---

## Decision Issues vs Research Issues

### Decisions (require your input before implementation)

| # | Question | Options | Impact |
|---|----------|---------|--------|
| D1 | Trading hours: restrict to XETRA (9–17:30) or try to cover full Wikifolio window (8–22)? | (a) XETRA only — safest, real data only (b) Full window — needs futures/extended-hours data source | Affects data pipeline, interpolation, prediction schedule, and deployment |
| D2 | Fine-tuning window length for two-stage training? | 6 / 12 / 18 months — tune via walk-forward, but need a starting point | Shorter = more adaptive but less robust to rare events |
| D3 | When to drop the a-presets (15min)? | Now (synthetic data, no real source) vs after real intraday data is available | a-presets currently train on interpolated data; questionable value |
| D4 | Transformer audit: fix existing implementation or rewrite? | Fix (lower effort, keep existing trained models) vs rewrite (cleaner, but loses compatibility) | Blocks Phase 4 |
| D5 | Walk-forward fold size and gap for initial baseline run? | e.g., 6-month val windows, 2-month gap — or longer? | Determines computational cost and statistical power of evaluation |

### Research (I can look up / prototype independently)

| # | Question | What I'd do |
|---|----------|-------------|
| R1 | What intraday data sources exist for DAX beyond yfinance? (Twelve Data, Finnhub, EODHD, etc.) | Web search for free/cheap DAX intraday APIs, compare coverage & hours |
| R2 | How does per-window ratio normalisation interact with the existing `WeightedMSELoss` and `HitRateMetric`? | Read `pt_metrics.py`, verify both metrics still make sense in ratio space |
| R3 | What's the current state of the Transformer training code — what fails and why? | Audit `TransformerModel.forward()`, run a small training loop, identify issues |
| R4 | Optimal walk-forward parameters for financial time-series (fold size, gap, expanding vs sliding window) — literature review | Web search for best practices, especially for daily/hourly equity data |
| R5 | Exponential decay loss weighting — existing PyTorch implementations and interaction with LR schedulers | Search for reference implementations, check for scheduler conflicts |
| R6 | DAX futures data sources for extended-hours coverage (8:00–22:00 CET) | Web search — relevant only if D1 resolves to "full window" |

---

## Research Agenda (next session)

**Status (as of this discussion):** R2 (metrics check), R3 (Transformer audit), and R4/1.5 (walk-forward) are **deferred/paused** — not needed to get started, and each opens its own can of worms. Revisit R3 before Phase 4 (Transformer presets) actually begins; revisit R4/1.5 before running the first walk-forward evaluation.

**Active now:**
1. **R1** — Survey DAX intraday data sources beyond yfinance — cost, coverage, rate limits, trading-hours alignment (feeds D1). This is the immediate foundation: without a reliable intraday source, Phase 3.1 can't proceed. (web search)

**Paused for later:**
2. ~~R2~~ — Verify `WeightedMSELoss`/`HitRateMetric` work in ratio space. Needed before 1.1 ships, not before.
3. ~~R3~~ — Transformer training audit. Needed before Phase 4.1, not before.
4. ~~R4~~ — Walk-forward parameter literature scan. Needed before 1.5 is implemented, not before.

After R1, the plan is to have a second model (Fable) review the resulting strategy/roadmap before implementation starts.

---

## Implementation Order

```
Phase 1 (Foundations)     <- current priority, immediate implementation batch
  1.1  Per-window ratio normalisation (incl. R2 loss-scaling fix)
  1.2  Temporal split with gap
  1.3  Best-model checkpoint
  1.4  Batch-averaged loss
  1.6  Gradient clipping
  --   Drop a-presets (D3, decided) as part of this pass
  --   1.5 Walk-forward harness EXCLUDED from this batch — paused pending R4/D5, revisit later

Phase 2 (Training strategy)
  2.1  Two-stage training
  2.2  Temporal loss weighting
  2.3  Drift monitoring

Phase 3 (Data pipeline)
  3.1  Real intraday data
  3.2  Multi-feature input
  3.3  Trading hours alignment

Phase 4 (Architecture)
  4.1  Multi-feature Transformer presets
  4.2  Hierarchical regime + direction
  4.3  CNN feature extractor

Deferred: RL & reward shaping, fundamental/cyclical overlay
```

---

## Agent Benchmark Results — full-history synthetic-certificate run (2026-07-22)

**Context.** `AGENT_BENCHMARK_AGENDA.md` designed a `weighting_scheme` axis on `MultiProductAgent`, a new
`MovingAverageAgent` technical baseline, and a numeric decision gate (`evaluate_agent_benchmark_gate`)
comparing the two. That agenda cites a prior "~321-day, 22/29-configs-identical, mean alpha
+0.043%/month" result at `RESEARCH_ROADMAP.md` L211-212 as the reason this benchmark exists — that
specific entry could not be located in this file's actual history (`git log --all -- RESEARCH_ROADMAP.md`
shows no such commit); it may have been produced by a session/branch that was never merged. This entry is
the first dated agent-benchmark result actually recorded here, and stands on its own regardless.

This pass added two "patience mechanisms" to reduce decision whipsaw without RL: `signal_smoothing_halflife_days`
(EMA-smooths the resolved, already-averaged potential before threshold lookup) and `min_holding_days`
(suppresses a long<->short reversal for N days/calls after the last entry) on both `MultiProductAgent`
and `MovingAverageAgent`, plus a synthetic, full-history (2014-10-23 to 2025-10-01, ~11 years) certificate
benchmark to escape the real scraped portfolio's ~321-day coverage window — far too short for the
`MovingAverageAgent`'s slow (120-250 trading day) end to produce a statistically meaningful number of
independent trend segments (the exact caveat `AGENT_BENCHMARK_AGENDA.md` §3.4 flagged).

**Setup.** Full DAX price history interpolated locally (no network) from the existing raw daily download
(`data/minutely_price_downloads/`) at 15-min/business-hours resolution (159,836 rows). A synthetic,
in-memory `KOCertificateSet` was built via `KOCertificateSet(underlying_price_series=..., base_price_inference_timestamps=[...12 yearly generations...], n_products_per_direction=5, lowest_leverage=1.0, highest_leverage=5.0)`
(120 certificates total) — **not** written to `data/portfolios/` (a research artifact only, kept clearly
separate from the real `Scraped`/`Artificial` CSVs `workflow.py` reads). Leverage availability across the
full window: 97.7%/86.4%/48.4%/31.5% for long >1x/2x/3x/4x, 100%/97.7%/90.5%/77.0% for short (lower at
the highest leverage tiers, especially long, since the underlying grew ~2.3x over 11 years and older
certificate generations drift out of range faster on the long side — `take_action`'s existing
next-smaller-leverage fallback absorbs most of this). The 7 honest (2026-07-05, post-leakage-fix)
predictor checkpoints were used, matching `AGENT_BENCHMARK_AGENDA.md` §1.7 exactly.

**Honest limitation, stated plainly.** The synthetic certificates carry **zero issuer premium/spread**:
`initialise_products_from_leverage` constructs each `KOCertificate` with `scrape_data_if_possible=False`
and does not override `risk_premium` (default `0`) or `subscription_ratio` (default `1`) — confirmed by
reading `KOCertificate.__init__`/`price_series`, which computes price as `intrinsic_value + risk_premium`
with `risk_premium=0`. This answers "does the momentum/direction signal itself have legs over 11 years,"
**not** "what would real trading costs have been" — real scraped certificates carry a time-varying,
leverage-dependent premium this synthetic set does not. Both agents pay the same `commission_rate=0.001`
env-level cost, so the ML-vs-MA *comparison* is fair; the absolute return numbers are not directly
comparable to a real-cert backtest.

**Two operational bugs found and fixed before the numbers below could be trusted** (both root-caused via
direct instrumentation, not assumed):
1. Every `MovingAverageAgent` config initially crashed with "Not enough trailing daily history (0
   available)". Root cause: `ma_agent_parametrisation_loop`'s `env.reset()` → `init_start_step()` only
   accounts for the **anchor predictor's** own rolling-window warm-up (`MovingAverageAgent` isn't itself
   a registered predictor, so its `long_window_days` need is invisible to it). A small-window anchor let
   the env start far too early in the 11-year series for a 60/120/250-day MA window to have any trailing
   data. Fixed by anchoring on the `d3` checkpoint (largest available warm-up, 48 weeks = 240 trading
   days), pushing the env's start to ~336 calendar days in, and capping `long_window_days` at 200 (margin
   under d3's 240-day requirement). This is a real, reusable-elsewhere gap in the already-merged driver,
   not something specific to this run — worth flagging for any future sweep with MA windows > ~230 days.
2. The first `MultiProductAgent` sweep produced byte-identical results across all 16 configs
   (`weighting_scheme`, smoothing, holding all varied; results didn't). Verified this is **not** a wiring
   bug: constructing two agents with `weighting_scheme='equal'` vs `'skill'` and an identical
   `potential_estimates` vector gives different `_predictor_weights` and a different resolved
   `avg_potential` (0.003024 vs 0.003231). Instrumenting the *real* backtest's per-step action sequence
   directly (a `Counter` over all 2,615 trading-day steps) showed the agent picks **one single action for
   the entire 11-year backtest**, because the 7 honest predictors' averaged potential is essentially
   constant over time (per-predictor std/mean ratios of ~0.001-0.03, sampled quarterly across all 11
   years) — a direct, far-longer-horizon re-confirmation of this project's own already-documented
   "bias-only constant emitter" finding (§2.2 above / `DIRECTION_SIGNAL_INVESTIGATION.md` F1). The
   originally-tested threshold tuples both happened to place that constant above their own top
   threshold, pinning identical behaviour under both. Fixed by widening one grid arm to straddle the
   constant's actual magnitude, so the results below show it landing in genuinely different (each
   internally static) zones instead of masking the finding.

**Grid actually run** (trimmed from a maximal design — a single-config timing probe measured ~30s/config
for `MultiProductAgent`, dominated by predictor NN forward passes recomputed per grid point — to keep
wall-clock time reasonable): `MultiProductAgent`, 16 configs (`abs_potential_threshold_steps` in
`{(.0025,.0075,.015), (.02,.075,.35)}` × `weighting_scheme` in `{equal, skill}` ×
`signal_smoothing_halflife_days` in `{None, 30}` × `min_holding_days` in `{0, 10}`); `MovingAverageAgent`,
24 valid configs (`short_window_days` in `{10, 20}` × `long_window_days` in `{60, 120, 200}` ×
`signal_smoothing_halflife_days` in `{None, 30}` × `min_holding_days` in `{0, 10}`).

**Results.**
- `MultiProductAgent`: the 8 configs at the tight threshold tuple all give mean alpha -0.82%/period,
  Sharpe -0.015 (a real, if unprofitable, static max-leverage-long position held for all 11 years); the 8
  configs at the wide threshold tuple all give mean alpha -0.83%/period, Sharpe **-inf** (a degenerate,
  never-trading config — the constant lands in a sell-short "unwind" zone with nothing to unwind).
  `weighting_scheme`/`signal_smoothing_halflife_days`/`min_holding_days` have **zero effect** on outcome
  within either threshold tuple — confirmed correctly wired but inert, because there is no time-varying
  signal for them to act on with this predictor pool.
- `MovingAverageAgent`: genuine variation across all 24 configs, Sharpe ranging -0.140 to **+0.041**. Best
  config (`short_window_days=10`, `long_window_days=200`, no smoothing, `min_holding_days=10`): mean alpha
  **+0.13%/period**, Sharpe **+0.041** — modestly positive, but the best of 24 configs tried (a real
  multiple-comparisons caveat), with many neighbouring configs negative. This should be read as
  suggestive, not conclusive, of a small full-history momentum edge — not as a validated strategy.
- **Gate verdict: `fail`.** ML best mean alpha (-0.82%) does not clear MA best mean alpha (+0.13%) by the
  required 2x cross-config margin — it is worse, not just short of the margin (gap -0.95pp vs. required
  +1.62pp). ML best Sharpe (-0.015) likewise fails to clear MA best Sharpe (+0.041) by the required margin
  (gap -0.057 vs. required +0.125). Both conditions fail cleanly (not ambiguous).

**Critical methodological caveat — read before drawing any conclusion from this result.** The 7
checkpoints used here were **fine-tuned on a recent window only**, per this project's own two-stage
training design (§2.1 above: pretrain on full history, then fine-tune on a recent window — up to ~18
months for b/c-presets, up to 5 years for d-presets — `PHASE2_IMPLEMENTATION_AGENDA.md` §2.1). Stage C's
real, fold-validated Dir AUC of ~0.58-0.60 for these presets (cited in `AGENT_BENCHMARK_AGENDA.md` §1.6)
is a statement about their skill **in that recent-data regime**, not across the full 2014-2025 span this
benchmark runs them over. Feeding an 11-year history to a model fine-tuned on its last ~1.5-5 years pushes
most of that history far outside the distribution it was ever actually trained or validated on. This
session's own "near-constant averaged potential over 11 years" finding (above) is **fully consistent with
an out-of-distribution symptom** — a model reverting to something close to its bias/prior on inputs unlike
anything in its fine-tuning window — and is not, by itself, proof that the underlying recent-regime skill
Stage C measured is illusory.

**Read this benchmark's result as:** *"these specific checkpoints, each fine-tuned on one recent vintage,
do not generalize to the full 11-year span they were never trained or validated on"* — a real and useful
finding about a real limitation of applying a fixed recent-vintage checkpoint far outside its own regime —
**not** as *"the ML/predictor approach is worse than momentum in general"*, and **not** as contradicting
or superseding the earlier, Stage-C-validated recent-regime Dir AUC result. Those are two different
claims about two different regimes, and this pass only speaks to the second (full-history) one. The gate's
literal "fail" verdict is accurate for the specific comparison run (a fixed recent-vintage `MultiProductAgent`
ensemble vs. a `MovingAverageAgent` baseline, both over the full 2014-2025 window) — it should not be read
as a verdict on the predictor approach's viability within its own native, recent-data regime, which remains
whatever Stage C already found it to be.

Consistent with, and now extending over the *full* 11-year history (not just a ~321-day window), the
narrower, correctly-scoped finding: a fixed, recent-vintage predictor pool run far outside its fine-tuning
window carries no usable directional edge over that longer span. The new patience mechanisms (EMA
smoothing, min-holding-period) are implemented and verified correct in isolation, but cannot help a
decision layer whose upstream signal doesn't move — regardless of whether that flatness is genuine
lack-of-skill or an out-of-distribution artifact, the mechanism-level finding (correctly wired, inert here)
holds either way. The `MovingAverageAgent` baseline's own best config is weakly positive but not put
through the same scrutiny (cost-realism calibration, statistical significance across independent trend
segments) a "pass" verdict would warrant.

**Open questions before merge:** (1) whether to re-run with the full (untrimmed) grid now that both
operational bugs are fixed, given the ~30s/config cost is now a known, bounded quantity; (2) whether the
`ma_agent_parametrisation_loop` anchor-warm-up gap (bug 1 above) is worth a small, separate fix (e.g.
letting the driver check `long_window_days` against the anchor's own warm-up and raise loudly if
insufficient, rather than a config author having to discover it via a spray of `Not enough trailing daily
history` exceptions) — left unfixed here since `AGENT_BENCHMARK_AGENDA.md`/this task's own non-goals
scope this pass to reusing the existing driver, not redesigning it; (3) **flagged as a follow-up, not
designed or started now**: whether re-running this same full-history MA-vs-ML comparison with predictors
fine-tuned/rolled specifically *within* each historical era (a proper walk-forward-style full-history ML
backtest matching each period's own model, rather than one fixed recent-vintage checkpoint applied
uniformly across 11 years) would change the verdict — this is a materially larger undertaking (repeated
fine-tuning across many historical windows) than this pass, and is left open rather than attempted here.
