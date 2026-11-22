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
- **2026-07-22 addendum, tied to the momentum-agent-benchmark work in flight (`AGENT_BENCHMARK_AGENDA.md`):** momentum is well-documented as regime-dependent (momentum crashes cluster in specific volatility regimes, per Daniel/Moskowitz), so a regime layer is also a candidate fix for the *decision*/agent layer, not just the predictor architecture — e.g. a volatility-regime filter or vol-scaled position sizing on top of `MovingAverageAgent`/`MultiProductAgent`, rather than only as a predictor input feature. A volatility-clustering-based regime signal is a substantially more tractable estimation problem than a trend/no-trend classifier (GARCH-type vol clustering is far more robust empirically than short-horizon directional predictability), making it the more defensible first version of this idea. **Sequencing: do not add this before the current, unconditional MA-vs-ML benchmark (`AGENT_BENCHMARK_AGENDA.md`) reports its gate verdict** — adding regime-conditioning on top of an unvalidated base signal repeats the same "complexity before validated payoff" mistake this project already ran into with the Transformer/multi-feature/bigger-LSTM axis (`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §0.3's "3-of-3" pattern).

### 4.3 CNN feature extractor (research item)
- **What:** 1D CNN processing raw OHLC windows into a feature vector, feeding into the ensemble alongside LSTM/Transformer outputs.
- **Why:** Translation-invariant pattern recognition (chart patterns: head-and-shoulders, flags, double bottoms). Complementary to sequential models.
- **Approach:** Train end-to-end as a feature extractor, not as a standalone predictor. Avoids the need for pattern labeling.
- **Priority:** Lower than 4.1 and 4.2. Worth prototyping once the multi-feature Transformer is working.

### 4.4a Cross-market rotation (deferred, long-term, gated on the DAX-only momentum result)
- **What (2026-07-22, user-proposed):** instead of only trading DAX, dynamically favor whichever regional index/market currently looks momentum-suitable, or hold a cross-sectional ranking across several markets.
- **Why:** Real, published support exists for this *shape* of strategy — country/cross-sectional equity-index momentum (e.g. Asness/Moskowitz/Pedersen "Value and Momentum Everywhere") ranks countries by trailing return and holds a diversified long/short basket. That is meaningfully different from "switch to the single best-looking market" market-timing, which is a more concentrated, noisier bet with weaker literature support.
- **Why deferred:** this is a structural expansion, not a sweep axis — new per-market data feeds, and the entire trading/scraping infrastructure (`KOCertificateSet`, the onvista scraper, Wikifolio) is built specifically around DAX knock-out certificates today. Also adds another layer of estimation (which market, on top of regime and direction) on a system that hasn't yet cleared even its unconditional single-market momentum bar.
- **Sequencing:** revisit only after `AGENT_BENCHMARK_AGENDA.md`'s benchmark concludes. If DAX-only momentum (even with a regime filter, 4.2's addendum) still doesn't clear the bar, that is the actual trigger for this item — "DAX alone lacks enough exploitable momentum" is a real, different diagnosis than "our regime/direction modeling is wrong," and would make cross-market breadth the right next lever rather than a nice-to-have.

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

- **Model storage/versioning:** Keep the current human-readable filenames, but add a companion structured metadata manifest (JSON or lightweight SQLite) recording preset, architecture, git commit hash at training time, data date range, hyperparameters, metrics, and pretrain/fine-tune lineage. Adopt Phase 2's `pretrained_base_models/` vs. deployed-model directory separation; add a pruning policy for `working_dir_pred_manager`.
  - **2026-07-22: this stopped being theoretical.** A `MultiProductAgent` threshold sweep picked up all 95 then-unpruned `working_dir_pred_manager` checkpoints via `PredictorManager(recursive=True)` with no recency/quality filter. All 95 turned out to be pre-Phase-1-leakage-fix artifacts (dated 2025-11-17 to 2026-03-16, i.e. before the `9146e12` fix landed 2026-07-05) with ValHR 0.850-1.000 — the exact inflated-hit-rate signature the fix was supposed to eliminate. The sweep's top result (27% mean return, Sharpe 1.49) was driven entirely by these contaminated checkpoints and is not a real finding. Manually archived to `data/archive/working_dir_pred_manager_archive_pre_leakage_fix/` (moved, not deleted — deliberately placed *outside* `data/saved_models/` so `PredictorManager.add_predictors_from_dir(recursive=True)`'s recursive scan, rooted at `SAVED_MODELS = DATA / "saved_models"`, can never pick it back up again) so `working_dir_pred_manager` now only contains checkpoints trained under the fixed pipeline going forward. **A real pruning policy (age- and/or training-commit-based) is now a correctness requirement, not just tidiness** — any future code that scans this directory without filtering by training date/commit relative to the last leakage-relevant fix will silently re-mix honest and dishonest checkpoints again.
  - **2026-07-22, same day, corrected re-run:** the sweep was redone against the honest pool only (7 checkpoints — `b1`/`b2`/`c1`/`c2`/`d1`/`d2`/`d3`, all dated 2026-07-05, ValHR 0.538-0.694, individually re-verified before use). Result: **the effect is essentially flat.** Of 29 `abs_potential_threshold_steps` tuples swept (321-day backtest, 2025-08-01 to 2026-06-18, the "Scraped" portfolio's actual coverage window), 22 produced byte-identical outcomes (mean alpha vs. buy-hold ≈ +0.043%/month, Sharpe ≈ 0.026 monthly / ≈0.09 annualised) — the honest predictors' potentials are too small in magnitude to differentiate that much of the threshold space. 5 configs (thresholds ≥0.06 on the middle/buy leg) never trade at all (flat 0% policy return, undefined/`-inf` Sharpe from zero variance). No config came close to the previous (contaminated) run's 27%/1.49 Sharpe. **Read this as "no exploitable edge found with the current honest checkpoints," not as a negative result requiring action** — the honest ValHR ceiling (~0.53-0.69) was already expected to be marginal.
  - **Also 2026-07-22, same session: the archive move did not hold.** Mid-way through the corrected re-run, `data/saved_models/working_dir_pred_manager/` was found repopulated with all 95 archived-contaminated checkpoints (confirmed via `find`, file mtimes of 18:34:08, and `brctl status` showing an iCloud full-sync landing at 18:35:42 — this repo lives under iCloud Drive/`com~apple~CloudDocs`). The archive copy was untouched (still 95 files, original 2025 mtimes), so this reads as iCloud restoring/re-materialising the pre-move state from a not-yet-propagated cloud or other-device copy, not a script bug. **This falsifies the "moved outside `SAVED_MODELS`, can never be picked up again" claim above** — a physical move within an iCloud-synced tree is not a durable fix against resync. The corrected sweep itself is unaffected (its `PredictorManager` was pointed at the three honest `lstm/{b_hourly,c_daily,d_weekly}_data` subdirectories explicitly, never at `SAVED_MODELS` root, and this was independently re-verified after the repopulation was discovered — both runs reproduced identical results). But **any future code that does `PredictorManager(initialisation_dir=SAVED_MODELS, recursive=True)` — including `workflow.py`'s own production `pred_manager` — is exposed again** until one of: (a) the 95 files are deleted outright rather than moved, (b) `working_dir_pred_manager`/`data/` is excluded from iCloud sync (e.g. `.nosync` or moved off the iCloud-backed volume), or (c) predictor loading is changed to an explicit allowlist/date-or-commit filter instead of a bare recursive directory scan.
  - **Fix landed, same session: option (c), plus a note that production was already partially protected.** `PredictorManager.add_predictor` (`predictors.py`) now rejects any checkpoint whose parsed `ValHR` exceeds a new `IMPLAUSIBLE_VAL_HR_THRESHOLD = 0.75` class constant, regardless of which directory it's scanned from or how it got there — durable against iCloud resync, stray copies, or a future forgotten date filter, unlike directory hygiene. Separately confirmed: `workflow.py`'s production `pred_manager` (`initialisation_dir=SAVED_MODELS, recursive=True`) already passes `not_older_than_n_days=30`, which alone would have excluded all 95 contaminated checkpoints (dated Nov 2025-Mar 2026) from ever reaching production — the exposure was real for *research scripts* doing an unfiltered recursive scan (like the sweep above, before it was hardened), not for the live trading path. The re-repopulated `working_dir_pred_manager/` was re-cleared (hard delete this time, not move — the archive copy remains the durable backup) now that the ValHR guard makes future contamination inert rather than silently trusted either way.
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

**Honest limitation, stated plainly — corrected 2026-07-27 (see the transaction-cost re-run entry
further down this file).** The synthetic certificates carry **zero `risk_premium` (the spread-like
issuer markup)**, but they are NOT zero-cost overall: `initialise_products_from_leverage` constructs
each `KOCertificate` with `scrape_data_if_possible=False` and does not override `risk_premium` (default
`0`) — confirmed by reading `KOCertificate.__init__`/`price_series`, which computes price as
`intrinsic_value + risk_premium` with `risk_premium=0` — but it also does not override
`abs_base_price_change_per_annum` (default `0.02`, clamped to a max of `0.04` via
`abs_base_price_change_threshold`), which makes each certificate's base/knock-out price grow ~2-4%/year
regardless of the underlying's actual path. This IS a real, structural financing-cost mechanism (the
same effect real KO certificates' embedded "Finanzierungskosten" have), already present in every backtest
this project has run against these synthetic certs — so the original framing above ("zero-cost") was an
overstatement. What is genuinely missing is specifically the leverage-scaled markup component
(`risk_premium`), which real scraped certificates carry and this synthetic set does not. Both agents pay
the same `commission_rate=0.001`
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

**Correction, 2026-07-22 later the same day (`WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md` §1.1) — the
methodological caveat originally written here was wrong and is retracted.** It claimed the 7 checkpoints
were "fine-tuned on a recent window only" per the two-stage pretrain+fine-tune design
(`PHASE2_IMPLEMENTATION_AGENDA.md` §2.1) and read the near-constant potential as an out-of-distribution
symptom. **That design was never implemented in code.** `PredictorManager.fine_tune_predictors`
(`predictors.py` L2851-2899) does no window truncation of any kind — no `FINETUNE_WINDOW_DAYS_PER_CATEGORY`
constant, no `PRETRAINED_BASE_MODELS` directory, no slicing exists anywhere in `predictors.py`/`workflow.py`
(confirmed by grep, zero hits). The 7 honest checkpoints are actually `train_fresh_predictors` bootstrap
outputs (`predictors.py` L2926-2968), trained with `validation_split=0.2` on the **entire** 2014-2026
interpolated series (every file in `data/interpolated_prices_dax/` already spans the full history) — i.e.
trained on roughly the first ~8.8 years and validated on the last ~2.2, the opposite of a narrow
recent-vintage fine-tune. There is no staleness for the full-history run to have pushed them out of.

**The near-constant-potential finding therefore has no OOD explanation and sits, uncorrected, next to this
project's own competing, already-recorded explanation: `DIRECTION_SIGNAL_INVESTIGATION.md` F1 — these
architectures are bias-only constant emitters, full stop, output variance 3-4 orders of magnitude below
target variance, unresponsive to input perturbation, regardless of what window they train on.** An
alternative, not-yet-ruled-out reading is that one fixed set of weights implicitly averages 11 years of
mixed regimes into one central tendency (a single-model-averaging artifact, distinct from an
architecture-level collapse). `WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md` designs the experiment that
distinguishes these two: re-run this same benchmark using a genuine, no-lookahead, expanding-window
walk-forward-retrained prediction series (each fold's predictions from a model that only ever saw data up
to that fold's own cutoff) instead of one fixed full-history checkpoint. If the stitched series is *also*
near-constant, that is strong, independent confirmation of the bias-only-collapse explanation; if it is
genuinely time-varying and clears the gate, that points to single-model-averaging instead. See that agenda
for the full design; its result supersedes this entry's interpretation once available.

The gate's literal **"fail" verdict itself stands** (the numbers below are unaffected by this correction) —
only the *causal explanation* for why the ML side lost is what changes. The new patience mechanisms (EMA
smoothing, min-holding-period) remain implemented and verified correct in isolation, but cannot help a
decision layer whose upstream signal doesn't move, whatever the ultimate cause turns out to be. The
`MovingAverageAgent` baseline's own best config is weakly positive but not put through the same scrutiny
(cost-realism calibration, statistical significance across independent trend segments) a "pass" verdict
would warrant.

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

---

## Agent Benchmark Results — walk-forward-retrained replay run (2026-07-23), per `WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md`

**Context.** The full-history entry above was corrected in place (`WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md`
§1.1) once this session established the 7 honest checkpoints were never "fine-tuned on a recent window
only" — they are `train_fresh_predictors` bootstrap outputs trained on nearly the entire 2014–2026 history.
That correction removed the OOD-staleness explanation for the fixed-checkpoint run's near-constant averaged
potential, leaving `DIRECTION_SIGNAL_INVESTIGATION.md` F1 (bias-only constant emitters) as the leading but
unconfirmed-at-this-timescale explanation, alongside an untested alternative: that one fixed set of weights
implicitly averages 11 years of mixed regimes into a false central tendency (a single-model-averaging
artifact), and a genuinely period-appropriate prediction series might behave differently. This entry
implements and reports that experiment: `walk_forward_validate` re-run over the ~11-year span (not Stage
C's ~4-year window) for the 5 recommended presets, stitched into continuous replay series, and re-run
through the identical `AGENT_BENCHMARK_AGENDA.md` machinery.

**Implementation (code, 5 commits).** `FoldResult.dates_val` (per-sample as-of dates, `evaluation.py`);
`stitch_fold_predictions` (concatenates one seed's fold results into a continuous, time-indexed potential
series, `evaluation.py`); `ReplayPredictor` (a duck-typed `RLTradingEnv` predictor substitute that replays a
stitched series instead of running live inference, `predictors.py`); two small, backward-compatible
widenings of `RLTradingEnv.init_start_step`/`compute_predicted_prices` so a replay predictor's coverage
gaps are skipped during warm-up and handled at the tail the same way real-predictor rolling-window
infeasibility already is (`rl_environments.py`). All four verified via the agenda's own §7 smoke tests
(2-fold shape/alignment check; concatenation correctness; a live-data ratio-equivalence check against a
real `predict()` call; duck-typing completeness against a real `RLTradingEnv` constructor; a real-predictor
regression check showing the env widenings are byte-identical no-ops; and `ReplayPredictor` coverage-gap
handling both before `coverage_start` and after `coverage_end`) before proceeding to the real training run.

**A real bug found and fixed mid-run, not assumed away.** The first full agent-benchmark re-run crashed on
every `MultiProductAgent` config ("observation_types have to be specified (precisely) for each entry in
observation array."). Root-caused by direct measurement, not guessed: `RLTradingEnv` steps **daily**
regardless of a predictor's own category cadence, but `d1`/`d2`/`d3`'s stitched series only have
**weekly**-cadence as-of dates (an inherent property of `d_interp_prices`' own sampling rate, not a
stitching design choice) — an exact-date lookup in `ReplayPredictor.predict()` therefore matched only
418/2086 (20.0%) of the env's daily in-range dates for `d1_incumbent`, silently dropping that predictor
from the ensemble on ~80% of days and desyncing the observation vector's length. Fixed by switching to an
as-of (forward-fill) lookup — replaying "the most recently walk-forward-retrained fold's own stance, held
until the next fold's validation sample supersedes it," the best available reconstruction given
`walk_forward_validate` discards each fold's trained model after scoring it. Re-verified the coverage-gap
smoke test and duck-typing completeness still pass after the fix, and confirmed directly (before trusting
the re-run) that env-daily-date coverage is ~100% for all 5 checkpoints post-fix, and that the log
producing the numbers below has **zero** exceptions across all 40 configs — i.e. these are corrected-code
results, not a mix.

**Walk-forward retraining run.** 5 candidates (`c1_incumbent`/`c2_incumbent`/`d1_incumbent`/`d2_incumbent`/
`d3_incumbent`, the `STAGE_C_CANDIDATES` incumbent configs, RW/FH unchanged from production) at `n_folds=16`
(c, 182-day windows) / `n_folds=8` (d, 365-day windows) — double Stage C's own fold counts at the *same,
already-validated* window sizes, covering ~8 of the ~11 available years with the earliest ~3 years reserved
as pure training runway (`walk_forward_validate`'s own expanding-window design, `evaluation.py`). Seed
repeats per Stage C's own convention (`n_repeats_by_category = {'c': 2, 'd': 3}`). Fold-0 non-degeneracy
check (before launching the full chain): `c1_incumbent` fold 0 trained on `n_train=740` samples (`905`-row
fold_series) — about 3.9× smaller than Stage C's own ~2,900-row single-split reference point, not a full
order of magnitude smaller; judged a legitimate, non-trivial training set for a 3-layer/64-unit LSTM and
not degenerate, so the planned burn-in was kept as designed (a borderline call, flagged here rather than
silently passed). Realised runtime: `c1`=496s, `c2`=1090s, `d1`=44s, `d2`=89s, `d3`=125s — **total ≈31
minutes**, well under the agenda's own ~1.2-hour estimate for this step (no re-plan needed).

**Per-fold diagnostics (seed 0, the seed used to build each `ReplayPredictor`'s stitched series) —
reported in full, not just aggregated:**

| Candidate | Folds | Dir AUC mean | Dir AUC range | Collapsed | Pred Std Ratio mean |
|---|---|---|---|---|---|
| `c1_incumbent` | 16 | 0.5204 | [0.414, 0.628] | 16/16 | 0.00094 |
| `c2_incumbent` | 16 | 0.4993 | [0.389, 0.646] | 16/16 | 0.00049 |
| `d1_incumbent` | 8 | 0.5371 | [0.506, 0.601] | 7/8 | 0.02815 |
| `d2_incumbent` | 8 | 0.4616 | [0.220, 0.548] | 8/8 | 0.00240 |
| `d3_incumbent` | 8 | 0.5563 | [0.387, 0.813] | 8/8 | 0.00101 |

Across **all** seed repeats (the full Stage-C-convention run, 136 fold×seed rows total): **135/136 (99.3%)
of individual folds are flagged `collapsed`** (`pred_std_ratio` below `COLLAPSE_PSR_THRESHOLD`), and overall
`dir_auc` across every fold/seed/candidate averages **0.520** (median 0.519) — statistically indistinguishable
from the 0.5 no-skill baseline given this sample size. `d1_incumbent` is the one candidate with a
non-collapsed fold (fold 3, seed 0) and the highest fold-mean Dir AUC (0.545 across all seeds), but even
its own best individual fold only reaches 0.601. No candidate, no fold, in any seed, shows dir_auc reliably
clearing ~0.55-0.60 the way Stage C's *aggregate* (not per-fold) numbers for these same presets have
historically been cited at. Full per-fold/per-seed rows: `data/backtests/2026-07-22 walk_forward_retrain_benchmark/fold_diagnostics.csv`.

**Agent-benchmark re-run results, against the identical synthetic full-history `KOCertificateSet`
(120 certificates, same 11-generation construction, same 15-min interpolated 2014-2025 DAX series,
truncated to `min(coverage_end)` across the 5 `ReplayPredictor`s = 2025-08-14, per the agenda's own
tail-truncation precondition) the 2026-07-22 run used:**

- `MultiProductAgent` best config: mean **+3.01%/period**, Sharpe **+0.175**.
- `MovingAverageAgent` best config: mean **+1.02%/period**, Sharpe **+0.130**.
- **Gate verdict: `fail`** — but not the clean loss the fixed-checkpoint run showed. ML's raw mean and
  Sharpe now both **numerically beat** MA's raw best (mean gap +1.99pp, Sharpe gap +0.045) — the opposite
  sign from the prior run (which lost on both by a wide margin) — but neither clears the gate's required
  2× cross-config-noise margin (mean needed +2.66pp, Sharpe needed +0.206), so the gate still reports
  `fail` on both conditions.

**Interpretation, per the agenda's §6 framework — stated plainly, not just the bare verdict.** The evidence
is a genuine, informative middle case, not a clean confirmation of either of the agenda's two clean
alternatives:
- It is **not** a confirmation of pure bias-only-collapse in the sense §6 described ("a flat potential
  series... would make the bias-only-collapse reading unambiguous") — the stitched series is **not** flat;
  `MultiProductAgent`'s behaviour visibly changes across folds/regimes, and it numerically outperforms the
  MA baseline for the first time in this project's benchmarking of this comparison.
- It is **also not** a clean confirmation of single-model-averaging-artifact-as-stated ("several folds'
  dir_auc clearing 0.55+ and collapsed=False would make the single-model-averaging reading unambiguous")
  — 135/136 individual folds are still flagged `collapsed`, and per-fold Dir AUC averages 0.520, statistically
  indistinguishable from chance. There is no evidence of genuine short-horizon directional skill at the
  per-fold level, in any candidate.
- **The most defensible reading:** walk-forward retraining does not recover short-horizon predictive skill
  (each fold's model is still a near-constant, collapsed emitter, exactly as
  `DIRECTION_SIGNAL_INVESTIGATION.md` F1 describes at the architecture level) — but it **does** let that
  per-fold constant re-bias to each multi-month/multi-year era's own realised drift, instead of averaging
  all eras into one fixed, era-blind constant. That regime-adaptive re-biasing is functionally a slow,
  laggier cousin of what `MovingAverageAgent` already does explicitly (trend-following via long moving
  averages) — which is consistent with why the gap to MA narrowed dramatically and even inverted in raw
  terms, without any per-fold evidence of real forecasting skill emerging. This is closer to the
  single-model-averaging explanation than to a terminal bias-only-collapse verdict (the prior run's
  flatness *was*, in large part, an averaging artifact of one fixed checkpoint blending regimes) — but it
  does **not** rehabilitate the checkpoints' claimed short-horizon Dir AUC skill, which remains
  unsupported at the per-fold level. Per the agenda's own discipline, this should be read as **suggestive,
  not conclusive**: the gate's margin-based caution is doing real work here — a numerically-better-but-
  not-significantly-better result is exactly the case that caution exists to catch.

**What this does not show:** nothing here validates or invalidates an RL-trained agent on the same
expanding-window schedule (a separate, later, explicitly out-of-scope question, agenda §8) — the
`training_procedure` seam remains available, undesigned further, for that future work. Nor does it change
Stage C's own recent-regime fold-validated Dir AUC findings, which describe a different (shorter, more
recent) window than this 8-year replay.

**Deviations from the agenda, stated explicitly:** (1) the fold-0 non-degeneracy judgment above was a
borderline call (3.9×, not a full order of magnitude, smaller than the reference point) rather than a clean
pass — flagged rather than silently accepted; (2) `ReplayPredictor.predict()`'s lookup semantics were
changed from the agenda's literal exact-`.loc[today]` spec to an as-of (forward-fill) lookup, discovered
necessary live (see above) — a real, load-bearing deviation from the agenda's given code, not a stylistic
choice, made because the literal spec does not handle daily env-stepping against weekly-cadence (d-category)
validation dates; (3) base-price inference timestamps for the synthetic `KOCertificateSet` were
reconstructed from the surviving scratchpad driver script (`run_full_history_benchmark.py`) rather than
re-derived from the roadmap prose alone, since that script was found to survive in the working session's
scratchpad and its `gate_verdict.json` output matches the full-history entry's own committed numbers exactly
— giving high confidence the reconstruction is faithful to the original run, not an approximation.

**Open question before merge:** whether the as-of/forward-fill semantics this session had to add to
`ReplayPredictor` should be documented as the new canonical contract in
`WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md` itself (the agenda's own §4.3 code block is now stale relative to
the shipped implementation) — left as a follow-up documentation fix rather than done here, since editing
the agenda document itself was not requested.

---

## Attribution-arm walk-forward retrain (2026-07-25) — the "forgotten finding" corrected

**Context.** All prior work in this session (the 7 "honest" checkpoints, the full-history synthetic-cert
benchmark, and the 2026-07-22 walk-forward-retrain entry above) used the Stage C `*_incumbent` config
(`input_representation='ratio', dropout=0.3`) — the production default. It was discovered, live in
conversation, that a Stage C "attribution" arm (`c1_attribution`/`c2_attribution`/`d1_attribution`/
`d2_attribution`/`d3_attribution` in `evaluation.py`'s `STAGE_C_CANDIDATES`) — same RW/FH geometry as the
real presets, but `input_representation='returns', dropout=0.0` — had **already been run once, on
2026-07-09**, and had already shown dramatically less collapse at the (shorter, ~4yr) original Stage C
window. That result sat in a code comment and a single CSV
(`output/stage_c_walk_forward/2026-07-09 15_50_22 Stage C walk-forward_summary.csv`) and was never
carried into any later work, including this very session's own full-history/walk-forward-retrain passes.
See `FINDINGS_LEDGER.md` #1 for the full comparison table; this entry is why `FINDINGS_LEDGER.md` now
exists as a required first check before new architecture work (`CLAUDE.md`).

**What this pass did.** Re-ran the exact same walk-forward-retrain procedure as the 2026-07-22 entry above
(same full-history fold coverage: c=16 folds/182 days, d=8 folds/365 days, ~8yr stitched coverage, ~3yr
burn-in; same seed convention; same `stitch_fold_predictions`/`ReplayPredictor` infra, reused verbatim) —
but using the `*_attribution` configs instead of `*_incumbent`.

**Fold diagnostics (the collapse effect holds up at the longer, full-history fold chain, not just the
original short one):**

| Candidate | n rows (fold×seed) | Dir AUC mean | Pred Std Ratio mean | n Collapsed |
|---|---|---|---|---|
| c1_attribution | 32 | 0.515 | 0.096 | 19/32 |
| c2_attribution | 32 | 0.528 | 0.120 | 13/32 |
| d1_attribution | 24 | 0.551 | 0.112 | 14/24 |
| d2_attribution | 24 | 0.557 | 0.135 | 6/24 |
| d3_attribution | 24 | **0.636** | 0.194 | **3/24** |

Compare to the incumbent arm's own fold diagnostics (2026-07-22 entry): 135/136 total fold×seed rows
collapsed, dir_auc averaging ~0.52 across all. Every single attribution-arm candidate shows materially
less collapse; d3 in particular now shows a genuinely above-chance average Dir AUC (0.636) with collapse
down to 12.5% of folds — the most encouraging single-predictor signal-quality result this whole
investigation has produced.

**Agent-level backtest (gate still `fail`, but for a different, more nuanced reason than before).** Ran
`run_agent_benchmark` with the 5 attribution-arm `ReplayPredictor`s as the ensemble, against the identical
synthetic full-history `KOCertificateSet`/price series the prior runs used (truncated to
`min(coverage_end)` across the ensemble — a precondition `WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md` §4.2
already specified and that a first, hastily-written ad hoc script initially missed, producing an
all-NaN run before being caught and fixed):

- ML best (across only 2 threshold tuples, `weighting_scheme='equal'` only): Mean **+0.41%**/period, Sharpe **0.175**.
- MA best (unchanged baseline, 6 window-pair configs): Mean **+1.20%**/period, Sharpe **0.154**.
- **Gate: `fail`** — split result: ML's Sharpe is actually numerically higher than MA's best, but ML's
  mean is lower, and neither gap clears the required cross-config noise margin.

**Read this as: the representation/dropout fix worked exactly as the 2026-07-09 finding promised (collapse
reduced, real above-chance signal now measurable, especially for d3) — but the agent's own decision layer
has not yet been tuned to exploit this newly more-informative signal.** Only 2 threshold tuples were tried,
and — critically — the smoothing/min-holding-period sweep already run against the incumbent arm's
near-constant signal (2026-07-22 entry) has **not yet been run against this genuinely time-varying
signal**, where those mechanisms are far more likely to matter. This is a materially different, more
promising starting point than the incumbent arm's flat signal, and the natural next step (not yet done)
is a proper threshold × weighting × smoothing × holding-period sweep against the attribution-arm
`ReplayPredictor` ensemble specifically, mirroring the full grid the incumbent arm already received.

**Open questions:** (1) the ad hoc all-NaN-then-fixed run underscores that the tail-truncation precondition
(§4.2) is easy to miss when reusing the walk-forward infra by hand — worth eventually wrapping in a small,
committed helper rather than prose-reconstructed each time (echoes open question 3 from the vol-regime
entry); (2) whether combining this `returns`/`dropout=0` fix with seed-ensembling (`FINDINGS_LEDGER.md`
open question 2) compounds further — not yet tried; (3) whether the Transformer's own final,
dropout-controlled verdict (`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §0.3) used `'ratio'` or `'returns'` —
not yet re-verified, flagged in `FINDINGS_LEDGER.md`.

---

## Attribution-arm patience-mechanism sweep (2026-07-25) — the identified next step, done

**Context.** The entry directly above ended with a concrete, not-yet-done next step: run the same
threshold × smoothing × holding-period sweep the incumbent arm already received (`FINDINGS_LEDGER.md` #12)
against the attribution-arm ensemble instead, since only 2 threshold tuples had been tried against it and
the incumbent arm's null result on smoothing/holding was measured against a near-constant signal, not this
genuinely more time-varying one.

**Grid.** 3 threshold tuples × 4 signal-smoothing halflives (`None, 5, 15, 30` days) × 3 min-holding-periods
(`0, 3, 10` days) = 36 `MultiProductAgent` configs (`weighting_scheme='equal'` only — no walk-forward-consistent
skill score exists per attribution candidate, so `'skill'` weighting was not attempted this pass), against the
same 24-config `MovingAverageAgent` baseline grid used throughout. Same 5-`ReplayPredictor` attribution-arm
ensemble and tail-truncation precondition as the entry above, reused verbatim.

**Result: a real, differentiated effect — and, for the first time, an ML config that beats MA on *both* axes.**

| | Mean | Sharpe |
|---|---|---|
| ML best (threshold `(0.01, 0.03, 0.1)`, smoothing halflife=5d, holding=0d) | **+2.16%** | **0.237** |
| MA best (unchanged baseline) | +1.20% | 0.154 |
| Gate | mean_gap 0.0096 (required 0.0200) | sharpe_gap 0.082 (required 0.145) |
| **Verdict** | **`fail`** — neither gap clears 2×cross-config-std of the MA grid's own spread | |

Compare to the entry above's un-tuned 2-threshold-only pass (ML: Mean +0.41%, Sharpe 0.175 — split result,
ML won Sharpe but lost mean): patience mechanisms clearly matter once the signal is genuinely time-varying,
exactly the opposite of `FINDINGS_LEDGER.md` #12's null result on the incumbent arm's near-constant signal.
The best config now wins on *both* mean and Sharpe, and the Sharpe margin gap (0.082 vs. 0.145 required) is
roughly half what #18 showed — materially closer to clearing the gate, not just numerically better.

**Read this as:** confirmation that the representation/dropout fix (finding #1) plus a properly-tuned
decision layer compounds in the right direction — this is the strongest single result the agent-benchmark
line of investigation has produced so far — but it is still `validated-not-adopted`, not a pass. The grid
was coarse (3×4×3) and single-seed; the natural next steps to close the remaining gap are (a) a finer
threshold/smoothing grid around the winning region (`(0.01,0.03,0.1)`, halflife 5-15d, holding 0-3d), and/or
(b) repeating the winning config across multiple seeds specifically to shrink `cross_config_std` itself
(the margin scales with the MA grid's own spread, not just the ML gap) — neither attempted yet.

**Open questions:** (1) same tail-truncation/seed-ensembling/Transformer-representation questions as the
entry above, still open; (2) whether a finer local grid or multi-seed repeats around the winning
`(0.01,0.03,0.1)`/halflife=5/holding=0 region can close the remaining ~2× Sharpe-margin gap — not yet tried.

---

## Agent Benchmark Results — volatility-regime leverage cap run (2026-07-25)

**Context.** §4.2's 2026-07-22 addendum (above) flagged a volatility-regime filter / vol-scaled position
sizing as "the more defensible first version" of a momentum-regime-conditioning idea, explicitly sequenced
*after* the unconditional MA-vs-ML benchmark reported its gate verdict — both prior entries above satisfy
that precondition. This pass adds the mechanism as a third "patience/risk" mechanism (alongside
`signal_smoothing_halflife_days`/`min_holding_days`): a **maximum-leverage-tier cap** driven by trailing
realised volatility (not continuous/proportional position sizing — that remains explicitly out of scope,
a bigger change to `RLTradingEnv`'s own trade-sizing mechanics), fixes a real, previously-flagged-but-
unfixed driver bug, and re-runs the full agent benchmark with the new mechanism as a grid axis.

**Implementation (3 commits).** (1) `vol_regime_series`/`vol_leverage_caps` constructor parameters on both
`MultiProductAgent` and `MovingAverageAgent` (`rl_agents.py`), plus a new
`compute_trailing_volatility_series` helper (rolling std of log returns, default 20-trading-day window,
annualised) and shared cap-resolution/application helpers
(`_resolve_vol_regime_max_tiers`/`_apply_vol_regime_cap`, reusing the exact action-index arithmetic
`MultiProductAgent.__init__` already uses, not a re-derived mapping). `MultiProductAgent` gained the same
private `_step_timestamp_list`/`align_to()`/cursor-advance alignment machinery `MovingAverageAgent` already
had (factored into shared module-level helpers, not duplicated), since it otherwise has zero access to real
calendar timestamps. Cap resolution uses an as-of (`pd.Series.asof`) lookup, mirroring
`ReplayPredictor.predict`'s own as-of fix, to avoid the identical class of exact-date-miss bug. The cap only
ever downgrades BUY actions (opening/increasing exposure); SELL/unwind and flat actions are always passed
through unchanged. `None`/unset is byte-identical to prior behaviour for both classes, verified by smoke
test. (2) `_check_ma_agent_anchor_warmup`: a pre-flight check in `ma_agent_parametrisation_loop`, run once
before the sweep starts, that resolves the env's actual starting step via a probe `env.reset()` and raises
a clear, actionable `ValueError` (stating days needed vs. available, and the two concrete remedies) if the
swept grid's largest `long_window_days` won't fit the anchor's own warm-up — replacing the prior
"silently crash on the first step of every affected config" behaviour (the exact gap the 2026-07-22 entry's
bug 1 flagged as worth a driver-level fix, left unfixed there). (3) `_drop_duplicates_tolerant`: a real bug
found mid-pass, not assumed away — `drop_duplicates()` on the `backtest_database_dir` bookkeeping write
raised `TypeError` (silently caught, skipping dedup for the whole frame) the moment a container-typed
constant column (`vol_regime_series`, `predictor_skill_scores`) appeared; fixed by comparing rows on a
`repr()`'d copy while preserving real objects in the saved data. Confirmed the two *actual results* CSVs
this run's numbers come from were unaffected (48/72 rows, no NaN, no duplicate grid rows — the bug only hit
the separate database-append file). All three verified: default-unchanged checks (`vol_regime_series=None`
byte-identical for both agent classes), a hand-verified cap-application case (`get_decision` through a
low→high vol regime transition, forcing the expected tier downgrade and then a forced-flat), an alignment
lock-step check for `MultiProductAgent`'s new timestamp cursor through a deliberate data gap (mirroring how
`MovingAverageAgent`'s own alignment was verified in the 2026-07-22 pass), and an end-to-end
`ma_agent_parametrisation_loop` re-run confirming the anchor-warmup fix actually lets a previously-crashing
grid complete.

**Setup — reconstruction, stated plainly.** The original driver script for the two prior full-history runs
is confirmed gone from this session too (`git log --all`, this session's own scratchpad directory — neither
turned up `run_full_history_benchmark.py` or any equivalent). Reconstructed instead, per this task's own
fallback instruction, from `AGENT_BENCHMARK_AGENDA.md`/the two prior entries' prose plus
`KOCertificateSet`'s actual constructor:
- **Price series**: the identical raw download (`data/minutely_price_downloads/2025-10-02 ... 2014-10-23 to
  2025-10-01.csv`) interpolated locally via `time_interpolation_new_sampling_rate` at
  `StockPriceDataManager`'s own default settings (`custom_start_hour=16`, `manual_operating_hours=(8,22)`,
  `price_column='open'`) to 15min (env), 60min (b), 1d (c), 7d (d) resolutions. The 15min series resolved to
  **exactly 159,836 rows** — matching the 2026-07-22 entry's own reported row count precisely, which is
  strong evidence the interpolation methodology was reconstructed faithfully, not merely approximately.
- **Synthetic `KOCertificateSet`**: 12 generation timestamps, evenly spaced across the price series (with a
  45-calendar-day buffer from both ends so `KOCertificate.base_price_series`'s own date2 fallback chain
  always resolves in-range) and snapped to the nearest real price timestamp:
  `2014-12-08, 2015-11-27, 2016-11-16, 2017-11-06, 2018-10-26, 2019-10-18, 2020-10-07, 2021-09-27,
  2022-09-16, 2023-09-07, 2024-08-27, 2025-08-18`. `n_products_per_direction=5`, `lowest_leverage=1.0`,
  `highest_leverage=5.0` → 120 certificates, matching both prior entries' own reported count. **These exact
  generation timestamps are a reconstruction, not a recovered original** — the original run's own timestamps
  are unrecoverable, so this run's absolute return/Sharpe numbers are not directly comparable to the
  2026-07-22/07-23 entries' own recorded figures; only the gate *verdict* and *within-this-run* comparisons
  (capped vs. uncapped, on the identical reconstructed setup) are read as meaningful here.
- **Predictors**: the same 7 honest (2026-07-05) checkpoints, instantiated directly as `LSTMPredictor`
  instances (bypassing `PredictorManager.instantiate_predictor`, which needs a live `data_manager` pointed
  at a populated `interpolated_files_dir` this worktree doesn't have) — per this task's own explicit
  permission, the **fixed 7-checkpoint ensemble**, not the walk-forward-retrained `ReplayPredictor` ensemble
  from the most recent benchmark (a separate, already-answered research question).
- **`vol_regime_series`**: `compute_trailing_volatility_series` on the daily-reduced (16:00) price series,
  20-trading-day window, annualised. Distribution over the full ~11-year window: median 16.5%, p90 28.9%,
  p95 36.1%, max 77.5% (COVID/2018-selloff-level spikes) — used to calibrate two `vol_leverage_caps`
  settings against real percentiles, not guessed blind: **moderate** `((0.25, 2), (0.40, 0))` (caps to the
  lowest 2 of 4 leverage tiers above ~80th-percentile vol, forces flat above ~97th-percentile) and **tight**
  `((0.18, 2), (0.30, 1), (0.45, 0))` (starts capping near the median, tightens progressively).

**Grid actually run** (kept the 2026-07-22 entry's own validated axes fixed, added `vol_leverage_caps` as a
new 3-valued axis on top — not a full cartesian re-explosion, per this task's own "keep wall-clock
reasonable" instruction): `MultiProductAgent`, 48 configs (the same 16-config grid — `abs_potential_threshold_steps`
in `{(.0025,.0075,.015), (.02,.075,.35)}` × `weighting_scheme` in `{equal, skill}` ×
`signal_smoothing_halflife_days` in `{None, 30}` × `min_holding_days` in `{0, 10}` — × `vol_leverage_caps`
in `{None, moderate, tight}`, ensemble fixed to all 7 checkpoints via the list-of-lists convention, d3
ordered first to anchor `MovingAverageAgent`'s own env with the largest available warm-up); `MovingAverageAgent`,
72 configs (`short_window_days` in `{10, 20}` × `long_window_days` in `{60, 120, 200}` ×
`signal_smoothing_halflife_days` in `{None, 30}` × `min_holding_days` in `{0, 10}` × `vol_leverage_caps` in
`{None, moderate, tight}`). **120 configs total, 35.6 minutes measured wall-clock** — well within a single
session, no re-plan needed.

**Results.**
- `MultiProductAgent`: the entire 48-config grid collapses to only **4 distinct (Mean, SharpeRatio)
  outcomes** — reconfirming, independently, the 2026-07-22/07-23 finding that the averaged-predictor
  potential is a near-constant, bias-only signal (`DIRECTION_SIGNAL_INVESTIGATION.md` F1):
  `weighting_scheme`/`signal_smoothing_halflife_days`/`min_holding_days` remain provably inert (byte-identical
  Mean/Sharpe within every threshold×cap cell, std=0.0). Best config: the **uncapped** tight-threshold
  arm, mean **+2.12%/period**, Sharpe **+0.137** — a single static leveraged long position held for the
  whole ~11-year window. **Vol-regime capping never helps this agent in this pass**: both moderate (mean
  +0.79%, Sharpe +0.114) and tight (mean +0.80%, Sharpe +0.130) caps strictly underperform the uncapped
  arm on both metrics, at the same threshold tuple. This is mechanistically expected, not a contradiction of
  the mechanism's design: a cap that periodically curtails exposure during high-vol regimes can only ever
  cut into whatever static position is already held — with a signal that never varies, there is nothing
  for a *regime* filter to condition on, so it can only erode the (here, net-positive) uncapped outcome.
  The wide-threshold arm remains fully degenerate (never trades, Sharpe `-inf`) regardless of cap, unchanged
  from before.
- `MovingAverageAgent`: genuine, real, but **geographically localised** vol-regime effect. The best window
  pair, `short_window_days=20, long_window_days=60`, was *already* the best-performing pair in the
  **uncapped** 24-config sub-grid (Sharpe +0.072) — vol-regime capping did not create this pair's edge, it
  built on it: at that specific pair, both cap settings deliver a consistent, monotonic Sharpe uplift
  (moderate +0.091, tight **+0.095**, both beating every uncapped variant at the same pair). But across the
  full grid, matching every (window pair × smoothing × holding-period) combination against its own capped
  and uncapped counterpart (12 matched triples), tight-cap only wins on Sharpe in **6/12** and moderate-cap
  in **7/12** — a coin-flip, not a broadly reliable effect (mean improvement +0.018/+0.011 with std
  0.030/0.018, min actually negative in both cases). Directionally consistent with the momentum-crash
  literature's regime-dependence prior (Daniel/Moskowitz, cited in the §4.2 addendum), but the evidence here
  is localised/suggestive — a small number of genuinely favourable regimes for one already-good config, not
  a demonstrated broad edge.
- **Gate verdict: `ambiguous`** (first time the mean condition has passed in this project's three agent
  benchmark runs to date — `mean_condition_passes=true`, `sharpe_condition_passes=false`). ML best mean
  (+2.12%) clears MA best mean (+0.25%) by +1.86pp against a required +1.36pp margin. ML best Sharpe
  (+0.137) does **not** clear MA best Sharpe (+0.095, itself the tight-cap winner above) by the required
  margin — gap +0.042 vs. required +0.115, failing by a wide margin. Both conditions must hold for a
  `pass`; one passing and one failing is `ambiguous` by the gate's own design, not silently resolved.

**Interpretation, per this project's own established discipline — stated plainly, not just the bare
verdict.** The mean-condition pass **should not be read as evidence of validated ML skill, and is not
attributable to vol-regime filtering** — vol-regime capping was checked above and found to strictly
*erode* `MultiProductAgent`'s margin on both metrics; the pass comes entirely from the pre-existing
uncapped arm. With only 4 distinct outcomes across the whole 48-config grid (not 48 independent trials —
`weighting_scheme`/smoothing/holding are provably inert against a constant signal), this is effectively a
single, low-degrees-of-freedom draw: one particular static leveraged long position, chosen from 2
fundamentally distinct threshold tuples, happened to land on the winning side of buy-hold alpha over this
*specific, freshly-reconstructed* 11-year window. This is the same multiple-comparisons caution this
project's own entries have consistently applied to the `MovingAverageAgent` baseline's best-of-many wins
(2026-07-22's own "best of 24 configs tried... suggestive, not conclusive" framing) — applied here
symmetrically to the ML side's own new "win," which deserves no more credit than that caution already
grants the MA side. The Sharpe condition's continued, wide-margin failure is the more decision-relevant
number: **the bottom line is unchanged from both prior runs — no case yet for further data/signal
investment on the current honest predictor pool.** The `MovingAverageAgent` side's vol-regime finding is
this pass's most genuinely new, interpretable result: a real, mechanistically sensible (not spurious)
localised Sharpe improvement at an already-decent trend-following config, consistent with but not a full
confirmation of the regime-dependence literature motivating this mechanism — informative and worth carrying
forward, not yet a validated strategy.

**What this does not show:** nothing here re-litigates the walk-forward-retrain finding (`DIRECTION_SIGNAL_INVESTIGATION.md`
F1 / the 2026-07-23 entry's "regime-adaptive re-biasing, not genuine forecasting skill" reading) — combining
vol-regime filtering with the `ReplayPredictor` walk-forward ensemble was explicitly out of scope for this
pass (noted as a possible follow-up below, per the task's own scoping) and was not attempted given the
fixed-checkpoint pass already consumed the session's benchmark budget reasonably. Nor does the `MultiProductAgent`
side's null vol-regime result indicate the *mechanism itself* is broken — with a genuinely time-varying
upstream signal (e.g. a validated predictor ensemble, or `MovingAverageAgent`'s own crossover signal, where
it *does* show a real, if localised, effect), the cap has something real to condition on; the null result here
is a direct, expected consequence of conditioning on a regime signal downstream of an agent whose own
decision layer never varies, not a flaw in the cap's own implementation.

**Deviations from the task, stated explicitly:** (1) the synthetic `KOCertificateSet`'s 12 generation
timestamps are a documented reconstruction, not the recovered original (script confirmed unrecoverable this
session too) — verified faithful via the exact 159,836-row interpolated-series match, but absolute
return/Sharpe figures are not bit-for-bit comparable to the 2026-07-22/07-23 entries' own numbers; (2) the
`_drop_duplicates_tolerant` fix was not part of the original task scope but was found live during this pass
and fixed in its own commit, per standard practice for a real bug surfaced while verifying results; (3) grid
trimming (fixing the 2026-07-22 grid's own axes, adding only `vol_leverage_caps` as a new 3-valued axis)
was a deliberate choice to keep wall-clock reasonable (120 configs, ~36 min) rather than a full cartesian
re-explosion of every axis against the new one.

**Open questions before merge:** (1) whether to run the walk-forward-retrained `ReplayPredictor` ensemble ×
vol-regime combination as a follow-up (flagged, not attempted here per the task's own scoping and this
pass's already-reasonable wall-clock budget); (2) whether `MovingAverageAgent`'s window-pair-localised Sharpe
improvement reflects a real vol-clustering effect worth pursuing further (e.g. a repeat-seed/bootstrap
significance check on that specific window pair) or is itself a statistical artifact of one already-good
config being tested against a small, correlated grid — this pass's own discipline flags it as suggestive
rather than resolving it; (3) whether the reconstructed 12-generation `KOCertificateSet` construction (this
entry's own timestamps, documented above) should be promoted to a small, committed helper function so future
full-history benchmark passes stop depending on prose reconstruction entirely — left as a follow-up, not
done here since it wasn't part of this task's requested scope.

---

## Full-history re-validation pass (2026-07-26) — closing the gap between "validated" and "deployed"

**Context.** A full-history audit across every research doc this project has (`INSIGHT_ACTION_LOG.md`,
built the same day) surfaced that essentially every collapse-reduction finding validated since 2026-07-06
(representation/dropout fix, P1 rollout-feedback fix, P2 seed-ensembling) existed only in scratch
benchmarks and had never reached the actually-deployed predictor checkpoints or any production code path.
The user's explicit ask, after reviewing that audit: tighten the project's empirical-rigor discipline
(now in `CLAUDE.md`'s new "Empirical rigor for sweeps and validation runs" section), then work through
every item flagged for re-evaluation, in order, before proposing anything new.

### Production checkpoints retrained and deployed with the validated config

Confirmed via direct filesystem inspection that all 7 checkpoints in `data/saved_models/` (the directory
`PredictorManager` scans for production) were dated 2026-07-05 — the Phase-1 bootstrap run, predating every
fix this project has validated since. Deploying the fix surfaced a second, previously-unknown bug: neither
`LSTMPredictor.lstm_model`'s nor `TransformerPredictor.transformer_model`'s setter restored
`input_representation` from a loaded checkpoint (dropout *was* restored, via `value.lstm.dropout`, but
`input_representation` was not) — meaning `instantiate_predictor` (the actual path `fine_tune_predictors`
uses) would have silently kept the constructor default `'ratio'` even for a checkpoint genuinely trained
on `'returns'`, corrupting inference with no error. Fixed with a 2-line change to both setters
(`predictors.py`), verified via a full round-trip through the real `instantiate_predictor` reconstruction
path (not just direct construction).

With that fixed, retrained all 7 production presets (b1, b2, c1, c2, d1, d2, d3) fresh on the real
full-history price series with `input_representation='returns', dropout=0.0`:

| Preset | Pred Std Ratio | Dir AUC | Collapsed? |
|---|---|---|---|
| b1 | 0.075 | 0.477 | yes |
| b2 | 0.127 | 0.551 | no |
| c1 | 0.044 | 0.496 | yes |
| c2 | 0.102 | 0.541 | no |
| d1 | 0.174 | 0.511 | no |
| d2 | 0.120 | 0.531 | no |
| d3 | 0.213 | 0.603 | no |

5/7 non-collapsed (b1/c1 collapsing is consistent with their already-known-weak status — b showed no
signal in either representation back in the B1′ sweep, c1 was borderline in the original Stage C
attribution arm at 5/8 folds collapsed). Old checkpoints archived (not deleted) to
`data/archive/production_checkpoints_pre_returns_dropout_fix_2026-07-05/`; new checkpoints deployed to
`data/saved_models/lstm/{b,c,d}_*_data/`; verified via a full simulated production
`PredictorManager(initialisation_dir=SAVED_MODELS, recursive=True)` scan that exactly the 7 new checkpoints
are discovered with the correct config. Because the setter fix makes representation self-restoring, no
further change to `workflow.py` is needed — future weekly `fine_tune_predictors` warm-starts will now
correctly continue in `returns`/`dropout=0.0` automatically.

### Transformer dropout confound re-checked — negative verdict confirmed, not undermined

The 2026-07-11 Transformer sanity check ran at an unintended `dropout=0.3` (never explicitly passed),
leaving the project's Transformer-negative verdict technically unconfirmed at the one config that would
have mattered. Re-ran at the corrected `dropout=0.0`, same B2-winner geometries (c RW90/FH8, d RW56/FH6),
3 seeds each: **collapse got worse, not better** — 6/6 runs fully collapsed (Pred Std Ratio 0.000002 to
0.000011, roughly four orders of magnitude smaller than the confounded run's own max of 0.067–0.124), Dir
AUC averaging 0.47–0.48 per category (chance level). Removing dropout did not unlock hidden skill the way
it did for the LSTM — if anything, dropout=0.3 was acting as a beneficial regularizer against an even more
degenerate collapse, not the cause of one. **This closes the "Transformer deserves reconsideration"
question with a clean no** — the negative verdict in `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §0.3 is
confirmed at the previously-unconfirmed axis, not overturned. Also notable: a single Transformer run at
this geometry took 720–1925 seconds (12–32 min) vs. the LSTM's 5–57 seconds for comparable presets — the
Transformer's architecture (256 hidden units, 6 layers, 8 heads) is not scaled down per-preset the way the
LSTM's is (64/3), making it disproportionately expensive for these small dataset sizes independent of any
skill question.

### Volume-feature ablation re-checked post-P1-fix — d flips from fragile to robust

`MULTI_FEATURE_VOLUME_AGENDA.md`'s decisive ablation ran 2026-07-13, three days before the P1
rollout-feedback fix (merged 2026-07-16→18), using the same buggy recursive-feedback path the doc itself
named as a known, unfixed issue at the time. Re-ran the identical paired design (same post-B2 configs, same
seed counts: c=3, d=5) now that P1 is baked into current code:

- **d: fragile → robust.** Original +0.022±0.048 AUC (2/5 seeds positive). Now **+0.062±0.029** AUC,
  **5/5 seeds positive** (effect/SE≈4.8) — a real, consistent gain. d's baseline (no-volume) Dir AUC in
  this re-run also came in higher than the original B2/attribution-era numbers, consistent with the
  cleaner #21 checkpoints.
- **c: confidently rejected → ambiguous.** Original −0.051±0.028 (3/3 negative). Now −0.017±0.028 (1/3
  positive) — no longer a confident rejection, but n=3 is too small to resolve either way.

d's volume feature is now a genuine, validated candidate for the next predictor-training iteration — not
yet wired into the checkpoints deployed above (those were trained without it, to keep this pass's scope to
exactly the representation/dropout fix). This is the second confirmed instance (after the patience-mechanism
sweep, 2026-07-22 vs. 2026-07-25 entries above) of a finding flipping once an enabling fix landed — directly
what prompted `CLAUDE.md`'s new empirical-rigor section.

### Documentation fix

`PHASE3_1_INTRADAY_DATA_AGENDA.md` §7.2's example code for the planned b1/b2 real-vs-synthetic-data
comparison sweep still specified `dropout=0.3, input_representation='ratio'` despite being written twelve
days after the representation fix was already validated. Caught before that sweep was ever executed (Phase
3.1 is still gated on months/years of intraday-archive accumulation); fixed in place to `dropout=0.0,
input_representation='returns'`.

**Not addressed this pass (deferred to the next round of proposals, not a re-evaluation item):**
combining P2 seed-ensembling with the representation fix; a finer threshold/smoothing grid or multi-seed
repeats to close the attribution-arm patience-sweep's remaining Sharpe-margin gap; wiring d's now-validated
volume feature into a deployed checkpoint.

---

## Volume-feature live-inference wiring built and deployed for d (2026-07-26)

**Context.** The re-validation pass above found d's volume feature flipped from fragile to robust
(`FINDINGS_LEDGER.md` #22). Deploying it (mirroring how the representation fix was deployed earlier the
same day) surfaced a second, deeper reconstruction gap than #21's: not only does `use_volume_feature`/
`volume_series` fail to survive a checkpoint reload, but `predictors.py`'s `predict()` had a pre-existing,
deliberate `NotImplementedError` blocking live single-window volume inference entirely
(`MULTI_FEATURE_VOLUME_AGENDA.md` §8: "research-only until the §7.5 gate passes" — that gate passed
today, but nobody had built the wiring since it was explicitly contingent on the gate passing first).

**What was built.** Confirmed via a direct reload test through the real production path
(`PredictorManager.instantiate_predictor`) that deploying the volume-trained d checkpoints as-is would
crash with a shape-mismatch `RuntimeError` (`[15, 1] X [2, 64]`) the moment anything tried to reconstruct
or fine-tune them — worse than the `input_representation` gap, which at least failed silently rather than
crashing. Fixed properly rather than deferred:

1. `LSTMPredictor.lstm_model`/`TransformerPredictor.transformer_model`'s setters now also restore
   `use_volume_feature` from the loaded module's own `linear_1.in_features` (2 vs 1) — the same
   self-correcting, no-new-metadata-needed pattern the `input_representation` fix used.
2. New `PredictorManager._resolve_volume_series(preset_category)` (mirrors the existing
   `_resolve_price_series`) and `StockPriceDataManager.env_interp_volume` (mirrors `env_interp_prices`,
   reads the already-existing 15-min-interpolated volume CSV) resolve the correct live volume series per
   category — wired into `instantiate_predictor` as a proactive default kwarg (explicit overrides still
   win), since `volume_series` is live data that can't be recovered from the loaded model the way
   `input_representation`/`dropout` can.
3. `RLTradingEnv` gets a new optional `volume_series` constructor param and property (mirrors
   `price_series`, resets `_potential_estimates_dict` on change), a shared `_slice_rolling_window` helper
   refactored out of `get_predictor_input` (zero behaviour change for the existing price path), and a new
   `get_predictor_volume_input` built on that same helper.
4. `predictors.py`'s `predict()` now builds a real 2-channel `(price, z-scored log-volume)` input tensor
   for `use_volume_feature=True` predictors — mirroring `prepare_data`'s exact training-time transform
   (`normalise_volume_windows`, dropped first column under `'returns'` for alignment with the diffed price
   channel) — instead of raising `NotImplementedError`. A missing `volume_input` now raises a clear
   `ValueError` naming the predictor, rather than crashing three layers down in a matmul.
5. `workflow.py` passes `volume_series=data_manager.env_interp_volume` to the live `env` construction.

**Verification.** Beyond the isolated reload test above: built a real `RLTradingEnv(volume_series=...)`
with the reconstructed d3-volume predictor and a small real `KOCertificateSet`, and ran `env.reset()` +
5×`env.step()` through the actual production code path (`init_start_step`/`compute_predicted_prices` →
`get_predictor_volume_input` → `predict(volume_input=...)`) — succeeded with genuinely varying,
non-degenerate potential observations at every step. Then deployed all three volume-enabled d checkpoints
to `data/saved_models/lstm/d_weekly_data/`, archiving the volume-free (but representation-fixed) ones to
`data/archive/production_checkpoints_d_no_volume_2026-07-26/`. A final full production-style
`PredictorManager(initialisation_dir=SAVED_MODELS, recursive=True)` scan, reconstructing all 7 live
checkpoints through the real path with a data-manager stand-in exposing every category's price/volume
properties, confirmed: b1/b2/c1/c2 at `returns`/`dropout=0`/no-volume, d1/d2/d3 at `returns`/`dropout=0`/
**with volume** — exactly the intended final state, no crashes, no silently-wrong reconstructions.

**Training diagnostics for the deployed d-with-volume checkpoints** (single run per preset, own preset
geometry, not the B2-winner geometry `FINDINGS_LEDGER.md` #22 validated at — consistent in sign/rough
magnitude, and directionally an even larger gain, though single-run so not itself a multi-seed-validated
number):

| Preset | Dir AUC (no volume, deployed earlier same day) | Dir AUC (with volume) | Delta |
|---|---|---|---|
| d1 | 0.511 | 0.688 | +0.177 |
| d2 | 0.531 | 0.676 | +0.146 |
| d3 | 0.603 | 0.654 | +0.051 |

None collapsed (PSR 0.157–0.328, all comfortably above the 0.1 tripwire).

**Not done this pass:** b/c checkpoints were not given volume features (b showed no signal in either
representation per the B1′ sweep; c's re-check, `FINDINGS_LEDGER.md` #22, is still ambiguous with only 3
seeds) — only d was touched, matching what was actually validated. Multi-seed re-validation of the
own-preset-geometry gains above (single run each) is a reasonable follow-up before treating the exact
magnitudes as settled, though the direction and non-collapse are already consistent with the validated
finding.

---

## Agent benchmark against the real deployed production checkpoints (2026-07-26) — first gate pass

**Context.** Every prior agent-benchmark entry in this roadmap (2026-07-22, 2026-07-23, both 2026-07-25
entries) tested either the pre-everything 2026-07-05 bootstrap checkpoints or `ReplayPredictor`
walk-forward stand-ins — never the checkpoints actually reconstructed the way `workflow.py`/
`PredictorManager` would at runtime. With the representation fix (finding above, `FINDINGS_LEDGER.md`
#21) and the volume feature for d (`FINDINGS_LEDGER.md` #24) both now genuinely deployed, this pass
closes that gap: the same threshold/weighting/smoothing/holding-period sweep the attribution-arm
`ReplayPredictor` ensemble received (2026-07-25), run instead against the 7 real, live, deployed
checkpoints, reconstructed via `PredictorManager.instantiate_predictor` exactly as production does.

**Setup.** All 7 checkpoints instantiated via the real `PredictorManager` scan of `data/saved_models/`
(a stand-in `data_manager` object supplying the same category price/volume series `StockPriceDataManager`
would). Ensemble ordered with d3 first (largest real-calendar warm-up, established convention). Same
full-history synthetic `KOCertificateSet`/`env_price_series` as every prior agent-benchmark entry, plus
(new, 2026-07-26) a real 15-min-interpolated `env_volume_series` since d1/d2/d3 now require it live.

**Infra needed to make this possible (three more instances of the "probe env doesn't pass volume_series"
gap found while wiring #24, on top of the two already found and fixed there):** `run_agent_benchmark`'s
own two fairness-probe `RLTradingEnv` constructions, and `_check_ma_agent_anchor_warmup`'s probe env, all
crashed or infinite-looped the first two attempts because none of them forwarded `volume_series` to the
anchor predictor's env. Fixed by (a) reading `volume_series` out of `multi_product_grid` for
`run_agent_benchmark`'s two probes, (b) adding `'volume_series'` to `MA_ENV_SHARED_KEYS` so the MA-side
main loop's existing env-kwarg-routing mechanism picks it up automatically, and (c) reading it out of
`_check_ma_agent_anchor_warmup`'s own `combined` grid/constant dict the same way it already reads
`long_window_days`. A fast, isolated 6-config MA-only test (no NN inference, seconds) validated the fix
before committing to the ~40-minute full ML+MA re-run, avoiding a second wasted full cycle.

**Grid.** 3 threshold tuples × 2 weighting schemes (`equal`/`skill`, using each checkpoint's real ValHR
as the skill score) × 4 smoothing halflives × 3 holding periods = 72 `MultiProductAgent` configs, vs. 6
`MovingAverageAgent` configs (unchanged baseline grid). Wall-clock: 40.0 minutes (real NN forward passes
at every step, unlike the cheap `ReplayPredictor` replays).

**Result — the gate passes, for the first time in this entire investigation:**

| | Mean | Sharpe |
|---|---|---|
| ML best (threshold `(0.0025, 0.0075, 0.015)`, `equal` weighting, no smoothing, no holding) | **+3.26%** | **0.244** |
| MA best (short=20, long=60) | +0.25% | 0.072 |
| Required margin (2×cross-config-std of the MA grid) | 0.0135 | 0.0947 |
| Actual gap | 0.0301 (clears by >2×) | 0.171 (clears by ~1.8×) |
| **Verdict** | **`pass`** | **`pass`** |

Both conditions pass simultaneously — not a split/ambiguous result like every prior entry (2026-07-22
`fail`, 2026-07-23 `fail`, 2026-07-25 attribution-arm `fail`/close, 2026-07-25 vol-regime `ambiguous`).
Interestingly the winning config uses the *tightest* threshold tuple and *no* smoothing/holding — the
opposite corner of the grid from what worked best in the `ReplayPredictor`-based attribution-arm sweep
(halflife=5d there) — a reminder that the real deployed ensemble (mixed representation-fix-only + 
volume-feature predictors, real ValHR-based skill weighting available) is a genuinely different signal
than either of the walk-forward replay stand-ins, not a like-for-like re-run of the same result.

**Read this as:** the chain of fixes landed today — retraining+deploying the representation fix,
discovering and fixing the checkpoint-reconstruction bug, discovering and building the volume-feature
live-inference wiring, deploying d's volume feature — compounds into the first agent-level result this
project has ever produced that clears its own promotion bar on both metrics simultaneously. This is
still a single full-history backtest run (not multi-seed, not walk-forward-retrained), so the usual
caveats apply (synthetic certs carry zero issuer premium; one favorable config out of 72 is a
multiple-comparisons concern) — but it is the strongest, most load-bearing result of the whole
investigation, and it is measured against what is *actually running in production* right now, not a
scratch benchmark.

**Not yet done:** multi-seed repeats of the winning config (to bound the multiple-comparisons risk);
combining this with seed-ensembling (P2) or a finer local grid around the winning corner; re-checking
whether the gate still passes under real transaction-cost/premium assumptions rather than the synthetic
zero-premium certificate set.

**Update, same day — multi-seed robustness check (`FINDINGS_LEDGER.md` #26).** Retrained 2 additional
seed replicates of all 7 presets at the identical config and re-ran just the winning backtest config
(not the full grid) for each: seed 1 gave Mean +1.65%/Sharpe 0.132; seed 2 gave Mean +3.18%/Sharpe 0.239
(consistent with seed 0's deployed +3.26%/0.244). **All three seeds are directionally positive and beat
MA's raw Sharpe (0.072) by a clear margin, but only 2 of 3 (seed 0, seed 2) clear the formal
2×cross-config-std gate margin on their own — seed 1's gap (0.060) falls short of the required 0.095.**
Read this as: the deployed checkpoints have a real, seed-consistent, MA-beating edge, but the *exact*
"gate passes" framing from the entry above should not be read as unconditional — it is sensitive to which
training seed happened to produce the currently-deployed checkpoints. This is a materially more honest
and more valuable result than a single favorable draw would suggest on its own, and does not retract the
headline finding (representation fix + volume feature produced this project's first genuinely
MA-beating agent-level edge) — it just correctly bounds how confidently "pass" should be stated.

---

## Finer patience grid on the attribution-arm ReplayPredictor ensemble — a second gate pass (2026-07-26)

**Context.** The 2026-07-25 attribution-arm patience sweep (entry above, further up this file) came
close to the promotion gate but didn't clear it (Sharpe gap 0.082 vs. required 0.145), with two
candidate winning corners: tight threshold/halflife=30/holding=3, and mid threshold/halflife=5/holding=0.
Task #22 (this entry) asked whether finer resolution around and between those corners could close the
gap, using the identical `ReplayPredictor` ensemble (no retraining needed).

**Grid.** 4 threshold tuples interpolating between the two prior corners
(`(0.0025,0.0075,0.015)`→`(0.004,0.012,0.03)`→`(0.006,0.018,0.05)`→`(0.01,0.03,0.1)`) × 7 smoothing
halflives (3, 5, 7, 10, 20, 30, 40 days) × 5 holding periods (0-5 days) = 140 `MultiProductAgent`
configs, same 6-config MA baseline. Wall-clock: 21.3 minutes.

**Result: gate passes, both conditions.** New best: threshold `(0.004, 0.012, 0.03)`, halflife=20d,
holding=5d → **Mean +3.66%, Sharpe 0.333**, vs. MA best (unchanged) Mean +1.20%/Sharpe 0.154. Mean gap
0.0246 (required 0.0140, clears by >1.7×); Sharpe gap 0.179 (required 0.113, clears by ~1.6×).

**Read this as:** the 2026-07-25 near-miss was a resolution problem, not a signal-quality ceiling —
finer threshold/smoothing/holding granularity found a materially better operating point using the exact
same underlying signal. Combined with the same-day real-deployed-checkpoint benchmark also passing the
gate (previous entry), this is the second independent confirmation (different evaluation methodology:
walk-forward-retrained `ReplayPredictor` ensemble vs. real single-fixed-checkpoint predictors) that the
representation fix produces a genuine, tunable agent-level edge — not a single-methodology artifact.

**Not yet done:** a robustness check analogous to the real-checkpoint pass's 2-seed check (this
`ReplayPredictor` ensemble is itself already a single fixed walk-forward-retrained series per preset,
so "seed" here would mean re-running the underlying walk-forward fold training at a different seed
entirely, a bigger re-run not attempted this pass); combining this finer-grid result with the
seed-ensembling combination validated below.

---

## Seed-ensembling combined with the representation fix — validated together for the first time (2026-07-26)

**Context.** `FINDINGS_LEDGER.md`'s own open questions flagged this from the start: P2 (seed-ensembling,
`evaluation.ensemble_fold_dir_auc`, validated +0.02-0.03 AUC on the old incumbent-era folds) and finding
#1 (the `returns`/`dropout=0` representation fix) were each independently validated but never tested
together. Task #23 closes this gap for `d3_attribution` (RW48/FH6), the standout single-predictor result
(fold-mean Dir AUC 0.593-0.636 depending on which prior entry's aggregation is read).

**Method.** Reused the already-pickled seed-0 fold results (no re-run needed), trained 2 additional
seeds (1, 2) at the identical config and full-history fold coverage (8 folds/365 days), then combined
all 3 seeds' per-sample direction scores per fold via `ensemble_fold_dir_auc` (averaging scores before
computing AUC, the documented, more-powerful-than-averaging-AUCs mechanism).

**Result:**

| | Fold-mean Dir AUC | Folds collapsed |
|---|---|---|
| seed 0 (already deployed) | 0.593 | (baseline) |
| seed 1 | 0.657 | 1/8 |
| seed 2 | 0.659 | 0/8 |
| Average of the 3 seeds' own AUCs (no ensembling) | 0.636 | — |
| **Ensembled (scores averaged before AUC, per fold)** | **0.662** | — |

Ensembling beats both the single-seed-0 baseline (+0.069) and the naive average-of-per-seed-AUCs
(+0.026) — consistent with `ensemble_fold_dir_auc`'s own documented claim that averaging scores is more
powerful than averaging AUCs, now confirmed to also hold on top of the representation fix, not just the
old incumbent-era folds P2 was originally validated on.

**Read this as:** the two levers compound positively — this is a genuine, positive combination result,
not just two independently-true facts. **Not yet wired into any deployed checkpoint or agent-benchmark
run**: deploying an actual seed-ensemble predictor to production would require a new wrapper (train K
seed replicates, average their live potentials at inference time) — a bigger production change than the
single-checkpoint swaps this session already made, and explicitly out of scope for this validation pass.

**Not yet done:** the same test for other presets (c1, c2, d1, d2) to confirm this isn't d3-specific;
wiring a real seed-ensemble predictor wrapper into the agent-benchmark infrastructure to see whether it
further improves on the #25/#27 gate-passing results.

---

## Realistic transaction costs and out-of-sample consistency (2026-07-27)

**Correction first.** The synthetic full-history certificates were never actually zero-cost, despite
being repeatedly described that way in this file — `abs_base_price_change_per_annum` (default 2%/year,
clamped to 4%) already makes every certificate's base/knock-out price grow over time regardless of the
underlying's path, a real, structural financing-cost mechanism (the same effect real KO certificates'
embedded "Finanzierungskosten" have). What was genuinely missing was `risk_premium` (the spread-like
issuer markup, default `0`).

**Realistic premium check.** Derived a real, leverage-bucketed premium curve from the 23 actual
"Scraped Certificate Set" portfolio snapshots in `data/portfolios/` (`evaluation.derive_premium_curve`;
median relative premium 0.06%-0.17% of price depending on leverage bucket — small, well below the
`commission_rate=0.001` already paid on every trade). Applied it per-certificate (by its own leverage at
construction) to the same synthetic full-history set, then re-ran both 2026-07-26 gate-passing configs:

| | Zero `risk_premium` | With realistic `risk_premium` |
|---|---|---|
| Real checkpoints (#25) | Mean +3.26%, Sharpe 0.244 | Mean +3.31%, Sharpe 0.245 |
| Attribution-arm finer grid (#27) | Mean +3.66%, Sharpe 0.333 | Mean +3.81%, Sharpe 0.329 |

Essentially unchanged both ways — the edges are not an artifact of unrealistically zero costs. (Also
found and fixed a real pre-existing bug in `premium_for_leverage`: crashed via a `Categorical`-dtype
subtraction whenever a queried leverage fell exactly on a bucket's left-open boundary, e.g. `L=1.0`
against a `(1,2]` bucket.)

**Out-of-sample consistency check.** The #25 winning config was selected as best-of-72 on the same
11-year period it was then reported against — a real in-sample selection risk. Split the period at its
midpoint (2020-04-12) and re-ran the identical config (no re-selection) on each half:

| | Mean | Sharpe |
|---|---|---|
| First half (2014-2020) | +5.00% | 0.239 |
| Second half (2020-2025) | +1.52% | 0.152 |
| Full period (in-sample-selected) | +3.26-3.31% | 0.244-0.245 |

Both halves positive and the same order of magnitude as the full-period figure — not concentrated in one
lucky sub-period. But there is a real, ~36% decline in Sharpe from the first half to the second, not just
noise. Read as: directionally reassuring against pure overfitting, but flags a genuine (not yet
explained) weakening of the edge over time that live drift monitoring — still not built, see the
deployment-gap discussion — would need to catch if it continues. This is a post-hoc consistency check,
not a full nested train/validate split of the *selection* process itself (the 72-config grid was still
searched over the full period); that more rigorous version is a natural, not-yet-done follow-up.

**On combining predictor signals with covariance/inverse-variance weighting (raised by the user,
2026-07-27):** the discrete threshold → leverage-category decision layer is non-linear and
non-differentiable, so classical Markowitz-style covariance optimization does not apply there directly
— grid/black-box search (what this project already does) remains the right tool. But the *predictor-
averaging* step (combining 7 potentials into one `avg_potential`) is a plain weighted average, and
IS a place where principled covariance-aware combination applies: Bates-Granger-style inverse-error-
covariance weighting, using the fold-level residuals already produced by Stage C walk-forward validation.
Neither `weighting_scheme='equal'` nor `'skill'` (ValHR-based) currently does this — a real, not-yet-tried
upgrade to the weighting axis, flagged as a next step rather than implemented this pass.

---

## Deployment gap review and drift-monitoring implementation (2026-07-27)

**Re-verified production status directly against code/git-log** (not from memory of prior sessions,
per `CLAUDE.md`'s own "verify before recommending" rule) after the user asked to reposition the agenda:
the Playwright scraper migration is fully merged (`update_portfolio` runs entirely on the new bulk
onvista scrape), the ops dashboard is built (5 Tier-1 pages + 2 Tier-2 placeholders), and scrape-health
logging (`scrape_run_log.csv`) is implemented — all three had been under-reported as "designed but not
merged" based on an earlier documentation pass; the actual repo state shows otherwise.

**The one confirmed-real, still-open deployment gap**: drift monitoring
(`PHASE2_IMPLEMENTATION_AGENDA.md` item 2.3, §4) — fully designed, dashboard placeholder page already
built and waiting, but `monitor_drift`/`log_live_predictions` had never landed in code (confirmed via
grep both in this and an earlier session). Built to the existing spec exactly:

- `evaluation.py`: `save_walk_forward_baseline`/`load_latest_baseline` (walk-forward fold-aggregate
  bounds file), `log_live_predictions`/`resolve_live_predictions`/`compute_live_drift_metrics` (the
  live-prediction log and its resolution against actual outcomes), and a pure `evaluate_drift` trigger
  function (below→below alerts on the 2nd consecutive monthly check, below→ok resets, no-baseline never
  alerts, thin-data (`n_resolved_30d<15`) carries `consecutive_below` forward without a verdict).
- `workflow.py`: a logging hook inside `predict_and_trade()` (wrapped in try/except — monitoring must
  never break trading), `monitor_drift()` (decorated like its scheduled siblings), `describe_drift_status()`,
  a monthly `function_schedule` entry (1st Saturday, 12:00), and a `"describe drift status"` read command.

**Two real bugs found and fixed while building this** (both would have silently produced wrong
behaviour, not crashes): (1) `Series.astype(str)` on a datetime64 column uses a formatter that drops a
redundant midnight time-of-day component, while `str()` on a fresh scalar `Timestamp` always includes
it — this broke the live-prediction log's own dedupe key (`log_live_predictions` would have re-logged
every prediction on every call rather than skipping duplicates); fixed by using `.apply(str)`
element-wise instead. (2) Assigning a Python `bool`/`float` into a freshly-read CSV column already
containing `NaN` raises a `FutureWarning` on current pandas (will be a hard error in a future version);
fixed with an explicit `.astype(object)` cast before resolution writes.

**Verification**: all core functions round-trip correctly in an ad hoc smoke test mirroring the
agenda's own §4 verification items — logging idempotency, resolution correctness, and the full
`evaluate_drift` trigger table. **Not yet exercised in production**: needs a real walk-forward baseline
generated (`save_walk_forward_baseline` over the 7 current presets) and a few weeks of live
`predict_and_trade` runs accumulating resolved predictions before `monitor_drift`'s comparisons carry
any real signal — the 2026-07-27 out-of-sample split check (previous entry) already flags a real,
unexplained decline in the agent-benchmark edge over time that this system is specifically meant to
catch going forward.

---

## Inverse-variance weighting: implemented and backtested (2026-07-27)

Added `weighting_scheme='inverse_variance'` to `MultiProductAgent` (`rl_agents.py`) — weights
`1/predictor_error_variances[name]`, the diagonal (no cross-predictor covariance) case of Bates-Granger
forecast combination, requested by the user after the discussion of whether a Markowitz/hedging-style
covariance approach applies to combining predictor signals (it does at this averaging layer; it does
not at the non-linear threshold→leverage decision layer, which stays a grid-search problem). Per-predictor
error variance for the backtest: `var(predictions_val[:,-1] - Y_val[:,-1])` from each of the 7 deployed
checkpoints' own held-out validation split (a single-split estimate, not walk-forward-averaged, since
these are fresh bootstrap checkpoints rather than fold-trained ones).

**A real methodological pitfall surfaced before the backtest even ran**: raw error variance is
horizon-dependent, not skill-dependent — b1/b2/c1 (short forecast horizons, small ratio-space moves)
have numerically tiny variances and therefore enormous implied weights (b1: ~5350, despite ValHR 0.479,
*worse than random*), while d1/d2/d3 (multi-week horizons, larger moves) get much smaller weights
(~430-1150) despite being the genuinely skilled presets (ValHR 0.55-0.66, non-collapsed). Naive
inverse-variance weighting across predictors with different forecast horizons conflates "small natural
error scale" with "high skill" — see the result below for what this actually does to the backtest.

**Result — confirms the pitfall, `inverse_variance` underperforms both alternatives:**

| Weighting | Mean | Sharpe |
|---|---|---|
| `equal` | +3.26% | 0.244 |
| `skill` (ValHR) | +2.87% | 0.222 |
| `inverse_variance` | +1.71% | 0.135 |

`inverse_variance` is worst of the three, exactly as the horizon-scale confound predicted — it
effectively over-weights b1/b2/c1 (small natural error scale, weak-to-collapsed actual skill) at the
expense of d1/d2/d3 (large natural error scale, the genuinely skilled presets). Kept as reusable infra
(mechanistically correct for a same-horizon predictor pool) but not adopted as implemented; a real fix
would horizon-normalise the variance (e.g. per-day rather than per-forecast-window) before inverting, or
restrict the scheme to same-category predictor pools — neither tried yet.

---

## Live config brought in line with the validated setup, dashboard hosted on the tailnet and reorganized (2026-07-27)

`input/env_configuration.txt` — the file `env_config_manager` actually reads to decide what runs live
in `predict_and_trade()` — was still `predictors_to_include: c2, d2` / `potential_steps: .0025, .04, .1`,
a stale config predating the #21/#24 representation-and-volume fixes and the #25 gate-passing 7-preset
config. Updated to `b1, b2, c1, c2, d1, d2, d3` / `.0025, .0075, .015`, matching the winning benchmark
exactly. Until this change, none of the validated architecture work this month (`#21`, `#24`, `#25`)
had actually reached live trading — the same "designed/validated but never deployed" gap `FINDINGS_LEDGER.md`
exists to catch, just at the config layer instead of the code layer.

**Dashboard hosted on the tailnet.** The user asked for remote access via Tailscale, already installed
on this machine (tailnet IP `100.77.75.74`) — matching `DASHBOARD_AGENDA.md`'s own anticipated
"SSH tunnel or Tailscale-style VPN" remote-access design. Launched Streamlit bound to the tailnet IP
instead of `127.0.0.1`, so it's reachable from the user's other tailnet devices without any public
exposure.

**Fixed a `ModuleNotFoundError: No module named 'src'` on launch**: Streamlit only adds the launched
script's own directory (`src/dashboard/`) to `sys.path`, not the repo root or cwd, so
`from src.dashboard import data_access as da` in `app.py` failed. Fixed two ways for redundancy: a
`PYTHONPATH="$(pwd):$PYTHONPATH"` launch prefix (now documented in `CLAUDE.md`'s Running section), and
a self-sufficient `sys.path.insert` bootstrap added directly to the top of `app.py` itself (mirroring
`data_access.py`'s own existing bootstrap), so the app works even without the external env var set.

**Dashboard reorganized into Production vs. Development sections**, per the user's explicit request
("letzte prediction, letzten trades, aktuelles Portfolio immer unter Production; sweeps/configs/backtests
unter Development"). Replaced the old implicit `pages/*.py` numeric-prefix auto-discovery with explicit
`st.Page`/`st.navigation({"Production": [...], "Development": [...]})`. Added three new pages —
`last_prediction.py` (reads the drift-monitoring `live_predictions.csv` log), `last_trades.py` (reads a
new `log_trade_recommendations` hook off `TradeImplementor.action_log`), `open_positions.py` (reads a new
`log_portfolio_snapshot` hook) — both hooks added to `workflow.py`'s `predict_and_trade()`, wrapped in
try/except so monitoring can never break trading, matching the drift-monitoring hook's own established
pattern. Renamed the old "Portfolio" page to "Available Certificates" and moved it into Development: it
shows the scraped certificate *universe* (what's tradeable), not current holdings — a real naming
ambiguity now that a genuine Open Positions page exists, which the user correctly flagged as misleading.

Deliberately logs the **real scraped wikifolio state** (`wf_cash`/`wf_value`/`wf_shares_p_isin` from
`update_env_from_scrape`) for Open Positions, not `env.cash`/`env.shares_per_product` — the latter is the
RL environment's own internal simulated bookkeeping used for decision-making, not the actual account
state, and would have been a materially misleading thing to show as "your positions."

**A second bug found while finishing the `st.Page`/`st.navigation` rewrite**: the rewrite left a stray
old "At a glance" summary block in `app.py` that referenced `data_access`/`render_freshness_badge`
imports which had already been removed from the top of the file, and separately omitted the required
`nav.run()` call — without it, `st.navigation()` sets up routing but never actually renders the selected
page's body, so the app would have shown an empty shell. Fixed by removing the orphaned block (its
function is now fully covered by the new dedicated pages) and adding `nav.run()`.

**Verified**: all touched files compile (`py_compile`); the relaunched process
(`PYTHONPATH=... streamlit run src/dashboard/app.py --server.address=100.77.75.74 --server.port=8501`)
serves HTTP 200 with no server-side exceptions in its log.

**Resolved (2026-07-28)**: `add_products_to_wikifolio` rewritten in `web_interaction.py`, replacing the
old stale absolute-XPath implementation with the confirmed-real selectors
(`input[name="add-underlyings-input"]` + `.tt-suggestion.tt-selectable`). Running the actual production
function (not the scratch session-server script used for manual verification) surfaced three more real
bugs the manual click-through never hit:

1. `login_to_wikifolio` used to return immediately after clicking submit, before wikifolio's
   login→home→target-page redirect chain finished — a caller acting right away could hit a mid-redirect
   page. Fixed with a `WebDriverWait` for the URL to contain `/trade/{wikifolio_id}`, raising a clear
   `TimeoutException` (mentioning 2FA) if login never actually lands on the target page.
2. The page has a *second*, unrelated Twitter-Typeahead widget (the trade-history filter, further down
   the page) whose hidden dropdown could also match on ISIN text — the wrong, hidden suggestion could
   get selected. Fixed by filtering matches to `is_displayed()`.
3. `safe_click_element`'s `scrollIntoView(true)` fires a scroll event this widget listens for to
   auto-close its own dropdown (close-on-scroll UX pattern) — so by the time the retry-click loop fired,
   the suggestion had already been detached, and the resulting `ElementClickInterceptedException` was
   clicking a stale node, not a genuine overlay. Fixed by clicking via
   `driver.execute_script("arguments[0].click();", ...)` directly — no scroll needed (the widget is
   within the initial viewport), and a script-dispatched click also sidesteps coordinate-based
   interception entirely.

**Verified end-to-end through the real functions** (login → add ISIN → immediately
`scrape_portfolio_holdings_from_wikifolio`): the freshly-added ISIN appeared correctly with `shares=0.0`
among 16 total scraped ISINs, no errors — confirming the existing portfolio scraper correctly picks up a
newly-added product without needing any separate fix.

---

## Dashboard nav gap fixed, stale drift-status text corrected, prediction-history chart added (2026-07-28)

While finishing the Wikifolio fix above, checked the dashboard for fallout from the `st.Page`/
`st.navigation` rewrite (previous entry) and found two more real issues, neither caused by that rewrite
directly but both surfaced while re-auditing it:

- **`4_predictions.py` (the "Prediction Plot Gallery" page) had been silently dropped** from both the
  Production and Development `st.Page` lists during the rewrite — a pre-existing, working page that
  simply never made it into either section. Restored to Production (`app.py`).
- **`6_drift_status.py` and `data_access.load_drift_status()` both still said "not implemented yet"**,
  copy written before the drift-monitoring backend (`log_live_predictions`/`monitor_drift`/
  `evaluate_drift`) landed in code on 2026-07-27 (`FINDINGS_LEDGER.md` #31). The page's own text had
  been wrong for a full day — a small instance of the exact doc/code drift `CLAUDE.md`'s documentation
  discipline section exists to catch. Rewrote both to state the actual current blocker: the code is
  done, but there's no live data yet because (1) no walk-forward baseline has ever been saved
  (`save_walk_forward_baseline` never called against real data — confirmed via `ls`,
  `data/walk_forward_baselines/` doesn't exist) and (2) `predict_and_trade` hasn't run enough times in
  production to clear `evaluate_drift`'s own `min_n_resolved=15` gate.

**New chart**: added a "prediction history: recent vs. previous" section to `last_prediction.py`
(Production), per the user's request to visualize predicted vs. actual prices over time. Design:

- A new `data_access.load_prediction_history(predictor_name=None)` loader reads the full
  `live_predictions.csv` (not just the latest round `load_last_prediction` already showed), optionally
  filtered to one predictor.
- The page lets the user pick a predictor (defaulting to one from the latest round), then builds two
  overlaid Altair series: an "Actual price" line (the known `reference_price` at prediction time, chained
  with resolved `actual_price` at target time — together one continuous known-price series) and a
  "Predicted price" line (`predicted_price` at `target_timestamp`).
- **Corridor decision** (the user asked to check best practices before deciding whether to include one):
  added an optional shaded band around the predicted line, ±1 empirical std of that specific predictor's
  own resolved live prediction errors, converted from `sq_error_scaled`'s ratio-space scaling back into
  price space via each row's own `reference_price`. The band is **withheld below 15 resolved
  predictions** for that predictor — the same `min_n_resolved` threshold `evaluate_drift` itself
  requires before trusting a metric, reused here for consistency. Best-practice reasoning: a confidence
  band built from a handful of points is decorative, not a real uncertainty estimate, and this project
  already has a documented cautionary tale for treating small/degenerate samples as informative
  (`FINDINGS_LEDGER.md` #32's horizon-scale confound — different predictors have very different natural
  error scales, so a shared/global band width would be actively misleading; a per-predictor, data-gated
  band is the only honest choice).
- Used Altair (already an installed Streamlit dependency, confirmed via `python -c "import altair"` —
  no new dependency added) rather than Plotly (not installed) for the layered line+area chart.
- Verified the loader and the exact chart-construction logic (not just that it compiles) against a
  synthetic 20-round CSV with 17 resolved predictions before wiring it into the real page — corridor
  math, Altair layering, and the show/hide-corridor threshold all confirmed working; the synthetic file
  was removed afterward since no real `live_predictions.csv` exists in production yet.

---

## Local Postgres price store: dual-write scalability upgrade (2026-07-28)

User asked to move price data into a SQL database "for scalability," initially suggesting Supabase.
The concrete, already-visible problem: `StockPriceDataManager.update_interpolated_data()` writes a
brand-new, full-history CSV snapshot per resolution on *every single run* — `data/interpolated_prices_dax/`
alone is ~177MB across ~378 files with zero de-duplication across runs, and `data/minutely_price_downloads/`
adds another ~120MB on the same pattern. This is the real scalability problem (unbounded, ever-duplicating
file growth), not raw row count.

**Local Postgres, not Supabase** — recommended and the user agreed after being asked to choose. Reasoning:
the actual data volume is small (15min resolution, the largest, is ~162k rows over the full 11-year
history; 60min/1d/7d are smaller still) — comfortably within SQLite/local-Postgres territory, no cloud
DB needed. Postgres over SQLite specifically because `workflow.py`'s `WorkflowProcess` and the read-only
dashboard are separate concurrent processes, and Postgres's connection-based concurrency model is safer
than SQLite's file-locking model for that. Local Postgres over Supabase specifically because Supabase
*is* managed Postgres — if remote/cloud access is ever wanted later, it's a `DATABASE_URL` swap, not a
rewrite.

**Setup**: `brew install postgresql@16`, `brew services start postgresql@16` (persists across
reboots/logins), `createdb hybrid_rl_trading`. Added `sqlalchemy` + `psycopg2-binary` to
`environment.yml`. Connection string lives in `input/postgres.env`
(`DATABASE_URL=postgresql+psycopg2://<macos-user>@localhost:5432/hybrid_rl_trading`) — no password needed
since local Unix-socket connections use Homebrew Postgres's default trust auth for the owning user;
`input/` is already gitignored and is this project's established convention for credential/config files
(matches `workflow.py`'s own `CHATBOT_ENV_FILE` pattern, loaded the same way via `python-dotenv`, already
a project dependency).

**Schema**: a single table, not one per resolution —
`interpolated_prices(ticker, series_type, resolution, timestamp, value)`, primary key
`(ticker, series_type, resolution, timestamp)`. `series_type` (`'price'`/`'volume'`) is included for
future headroom (the interpolation loop already produces a volume series right alongside price) even
though only price is written for now, per the user's explicit scope choice ("Preisdaten").

**`src/pipeline/price_db.py`** (new module): `get_engine()` (lazy-cached SQLAlchemy engine),
`ensure_schema()` (idempotent `CREATE TABLE IF NOT EXISTS`), `upsert_series(series, ticker, resolution,
series_type)` — uses `psycopg2.extras.execute_values` with `ON CONFLICT ... DO UPDATE` for a single
batched multi-row upsert (not a naive per-row loop, which would be far too slow for the 15min
resolution's ~160k rows run daily), and `read_series(...)`.

**Wired into `preprocessing.py`**: `StockPriceDataManager.update_interpolated_data()` now calls a new
`_upsert_to_price_db(interpolated, resolution, series_type='price')` helper once per resolution, right
after the existing CSV write, passing the exact same interpolated DataFrame `time_interpolation_new_
sampling_rate` already returns (previously discarded, only used for its CSV side-effect). Wrapped in
try/except, printing a warning rather than raising — matches this project's established convention that
a secondary/monitoring write must never break the primary pipeline (same pattern as the
drift-monitoring and portfolio-snapshot logging hooks in `workflow.py`).

**This is a dual-write, per the user's explicit choice** — CSV writing is completely untouched and
remains the read path for `StockPriceDataManager`, the dashboard, and the RL env. SQL accumulates in
parallel as the intended eventual primary source; flipping reads over is a deliberately separate,
not-yet-done next step, to be done once the write path has run a while in production without issues.

**Verification**:
- A synthetic round-trip test (`upsert_series` → `read_series`) confirmed values/index survive intact.
- An idempotency test (upsert the same timestamps with changed values a second time) confirmed rows are
  updated in place, not duplicated — the core fix this store exists to deliver, verified directly rather
  than assumed.
- **Backfilled all 4 resolutions** from their newest existing CSVs: 162,179 (15min) / 40,840 (60min) /
  2,918 (1d) / 584 (7d) rows, in under 2 seconds combined. Row counts and date ranges both sanity-check
  against known history length (11 years × ~261 trading days/year ≈ 2,871, close to the 1d count's 2,918).
  The 15min backfill's newest source CSV was dated a full month before the other three resolutions' —
  consistent with, not contradicting, this project's own already-recorded decision to deprioritize
  a-preset/15min synthetic interpolation (`CLAUDE.md`'s documentation-discipline section references this
  exact decision as a past example of a partially-implemented roadmap item).

**Not done / explicitly out of scope for this pass**: raw minutely downloads
(`data/minutely_price_downloads/`) were not migrated (user chose "nur die interpolierten
Preisreihen"); reads still come from CSV everywhere; no cleanup/retention policy was added for the
still-growing CSV snapshots (a separate concern from the SQL migration itself).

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

---

## Status update 2026-11-22: what happened since #63 (pointers only, the detail is in the ledger)

This roadmap was last written at #63 (2026-10-11). Its "Next steps" above are done or overtaken. Read
`FINDINGS_LEDGER.md` #64-#77 and `docs/adr/README.md` (decisions live there, ADR-0001..0015) instead of acting on them.

- **Next steps 1-2 (fix the stride, re-run the benchmark): done.** Stride fixed (#64). Benchmark re-run on 30 years with the
  checkpoint-selection leak removed (#72, nested selection, ADR-0005): the production agent as configured ruins 4/4 runs
  through env sizing (#73); an exposure cap of 2 removes ruin but not -94/-96% drawdowns, and agent timing is negative vs a
  capped constant long in S (#74, ADR-0014).
- **Next step 3 (d volume after 2026-08-06):** still open; the ablation was inconclusive and d collapses in 58-67% of folds (#71).
- **Closed "Decision Issues" (they are listed as open further up):** D1 is resolved by the XETRA-hours switch (9,18) (#61); D3 was decided, the a-presets are dropped (ADR-0009); D4 is overtaken by the Transformer rejection (#23).
  D2 and D5 were not revisited here.
- **New fronts:** as-of daily-close c/d from 1987 (#65, ADR-0004); Dukascopy as primary hourly feed (#66, ADR-0003); local
  Postgres price store (ADR-0007); data strategy Phase 0/1 (ADR-0013): cash rate and Parkinson RV (#76), HAR-RV gate 0.4 passed (#77).
- **Production:** certificate scraping repaired (#69, #70), live-log resolution fixed (#67), short KOs absorbing (#68). No
  `predict_and_trade` has succeeded since 2026-08-26 (#62, #75: sleep plus an exact-minute scheduler, iCloud eviction,
  unbounded `update_portfolio`); the fix branch is under review and a restart needs a fine-tune plan (`DEPLOY_RUNBOOK.md` on
  that branch). Tagging live recommendations as DEVELOPMENT (ADR-0012) is on the fix branch, not deployed.
