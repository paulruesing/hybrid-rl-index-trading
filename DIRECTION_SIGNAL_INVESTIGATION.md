# Direction-Signal Investigation & Fix Design — hybrid-rl-index-trading

Elaborated by Fable (root-cause + planning pass, 2026-07-06) for direct handoff to a coding agent. Companion to `STAGE_B_VALIDATION_AGENDA.md` (whose B1 loss sweep produced the finding this document investigates), `PHASE1_IMPLEMENTATION_AGENDA.md` (landed) and `PHASE2_IMPLEMENTATION_AGENDA.md` (§3f is superseded in part by Part I below — see F5).

**Trigger:** every B1 configuration (λ_dir × weight_decay, 4 presets) collapsed to a constant-direction predictor (`Pred-Up Share` ∈ {0.0, 1.0}) with hit-rate exactly equal to the constant-direction base rate. Part I reports what a code-and-data investigation (not just reasoning) found the cause to be; Part II designs the fixes, re-prioritised by those findings.

**Method note:** everything in Part I marked *[measured]* was computed against the real repo data (interpolated price CSVs of 2026-06-21, covering 2014-10-23 → 2026-06-18) and the real Stage A checkpoints in `data/saved_models/lstm/`, on the exact Phase-1 honest split (`validation_split=0.2`, `gap_size=RW+FH`). Diagnostic scripts are reproducible from the descriptions; none of them are committed (they are throwaway, like sweep models).

Line numbers refer to the files as of this writing; navigate by symbol name once they drift.

---

# Part I — Root-cause findings (ranked by strength of evidence)

## F1. CONFIRMED, primary: full representation collapse — every model is a bias-only constant emitter, and always was (including Stage A)

This is not "the model looked at the data and concluded up is safest." The models **never learned to use the input at all.**

*[measured]* Each Stage A bootstrap checkpoint was loaded (`LSTMPredictor(preset_type=..., model_load_file_path=...)`) and fed its real validation windows plus adversarial probes:

| Preset | target std (final-step ratio) | prediction std | std ratio pred/tgt | corr(pred, tgt) | output response to time-reversed window | to ±2% superimposed ramp |
|---|---|---|---|---|---|---|
| b1 | 0.01375 | 0.0000003 | **0.000** | 0.015 | 0.000000 | 0.000000 |
| c1 | 0.01938 | 0.00001 | **0.000** | 0.035 | 0.000003 | 0.000005 |
| d1 | 0.03351 | 0.00012 | **0.004** | 0.221 | 0.00005 | 0.00005 |
| d3 | 0.05063 | 0.00010 | **0.002** | 0.243 | 0.0008 | 0.00001 |

Output variance is 3–4 orders of magnitude below target variance. Time-reversing the input window, replacing it with a perfectly flat window of 1.0, or superimposing a ±2% trend ramp changes the output by ≤ 1e-4 (b1: bit-exactly zero). The `corr` values are noise (a near-constant output correlates spuriously; its R² vs targets is ≤ 0, i.e. never better than a constant).

**The constant each model emits is (a slightly shrunk) unconditional mean drift.** *[measured]* On the same split and the plain `loss_criterion`:

| Preset | model val loss | "predict per-step train mean" val loss | naive (1.0) val loss |
|---|---|---|---|
| b1 (60-min frame) | 1.1768 | 1.1746 | 1.1774 |
| c1 | 2.0510 | 2.0574 | 2.0683 |
| d1 | 6.9673 | 7.0483 | 7.1448 |
| d3 | 14.618 | 14.736 | 15.629 |

Model ≈ constant-train-mean to 3 significant figures, everywhere. The entire "model beats naive" margin in Stage A / B1 (`Val Loss vs Naive` 0.93–0.99) is exactly the drift term `E[t−1]²` — obtainable with zero conditional information. The margin *grows* with horizon (d3 0.93) only because drift grows with horizon.

**Consequence for prior conclusions:** Stage A's hit-rates were never evidence of directional skill. Each Stage A `ValHR` equals the val block's always-up share to float precision (b1 0.53846 = 7/13 of 2431; c1 0.54139; d1 0.55932; d3 0.69369 — cross-check the B1 CSVs' `Always-Up Val HR` column against the Stage A filenames in `data/saved_models/lstm/`). **FLAG: `RESEARCH_ROADMAP.md` L74 ("honest validation hit-rate sits at a real 54–69%, clearly above the 50% coin-flip... even when hit-rate shows real directional signal") is wrong and should be annotated** — that hit-rate was the drift base rate, not signal. Stage B §0's observation 1 ("hit-rate is well above 50%") inherits the same misreading; observation 2 (the d3 drift-mirage warning) was correct and is now confirmed for *all* presets, not just d3.

## F2. CONFIRMED: the base-rate skew is real, horizon-conditioned, and larger than the prompt's pooled estimate — but it is not what forced the collapse

*[measured]* Up-shares of the actual per-preset sample sets (`mean(Y[:, -1] > 1)`), which condition on `forecast_horizon` — P(up over FH steps) grows with FH under drift, so the pooled 1-step estimates (52.7/53.3/54.0%) underestimate what the models face:

| Preset | train up-share | val up-share (2024-02 → 2026-06) |
|---|---|---|
| b1 (true 60-min frame) | 0.524 | 0.530 |
| c1 (FH=3d) | 0.535 | 0.541 |
| c2 (FH=5d) | 0.550 | 0.554 |
| d1 (FH=2w) | 0.540 | 0.559 |
| d3 (FH=6w) | 0.581 | 0.694 |

53–58% train-side skew cannot mechanically force a 100% collapse of a *classifier* — but these models are not classifiers. Under MSE, the optimum for a model with no usable conditional signal is the unconditional mean, which is > 1 at every horizon; "predict-up-always" is then a *side effect of regression toward a drifting mean*, not a class-imbalance artifact. The one flip anomaly (b1 λ=1.0/wd>0 → always-down at 45.7% HR, `Val Loss vs Naive` 1.05; d3 seed-0 λ=0 likewise) is consistent with this: near the bias-only solution the loss landscape is almost flat in the *choice* of constant (the input pathway contributes nothing), so which constant a run lands on is decided by init/optimiser noise, and a run can get stuck marginally below 1.0. Both flipped runs stopped at best-epoch ≤ 6 with *worse-than-naive* loss — degenerate minima, not inverse skill, exactly as the prompt suspected.

## F3. CONFIRMED (and sobering): simple price-alone baselines find no significant conditional signal on this val block either — the LSTM is not uniquely failing

*[measured]* Logistic regression on 7 standard causal TA features per window (1/3/full-window momentum, MA-short/MA-long ratio, realized vol, range position, trend slope), trained on the exact train split, evaluated on the exact val split; plus raw MA-crossover and momentum rules:

| Frame | LR train AUC | **LR val AUC** | MA-rule val hit | momentum-rule val hit | val base |
|---|---|---|---|---|---|
| c1 (RW15, FH3) | 0.552 | **0.531** | 0.503 | 0.477 | 0.541 |
| c (RW15, **FH1**) | 0.532 | **0.516** | 0.517 | 0.509 | 0.544 |
| c2 (RW40, FH5) | 0.548 | **0.521** | 0.397 | 0.462 | 0.554 |
| d1 (RW16, FH2) | 0.592 | **0.490** | 0.466 | 0.475 | 0.559 |
| d3 (RW48, FH6) | 0.680 | **0.480** | 0.694 (= collapse to base) | 0.676 | 0.694 |
| d (RW16, **FH1**) | 0.544 | **0.507** | 0.500 | 0.483 | 0.542 |
| b1 (true 60-min series) | 0.533 | **0.493** | 0.501 | 0.501 | 0.530 |

AUC SE at n≈600 is ±0.024, at n≈115 ±0.054 — **no val AUC clears 1 SE above 0.5 except c1's 0.531 (1.3 SE)**. Train AUCs of 0.55–0.68 that evaporate on val are textbook small-sample overfit (d especially). So on this specific 2.3-year val block, linear/TA-extractable direction signal is ≈ nil at every sampling rate and horizon tested.

**Literature calibration (expectation-setting, item 5 of the brief):** for next-day direction of a liquid developed-market index from *price history alone*, published results that survive honest out-of-sample evaluation cluster at AUC ≈ 0.50–0.55 and hit-rate edges of 0–3pp over the drift baseline; larger claims almost always trace to leakage, short lucky windows, or in-sample selection. Weekly horizons are, if anything, harder (fewer samples; the weekly lag-1 autocorrelation here is −0.10, a mild mean-reversion signal that is itself within noise at n≈600 weeks). **The honest ceiling for this project's price-only predictors is a val AUC in the low 0.5x's, i.e. a 1–3pp calibrated hit-rate edge — detectable only with base-rate-insensitive metrics and multi-fold evidence (Stage C), never by eyeballing raw hit-rate on one split.** "We found a small edge that needs cost-analysis (Stage D) to matter" and "we found an honest null" are both realistic, respectable outcomes; a 60%+ conditional hit rate is not.

## F4. RULED OUT as primary: horizon/compounding (item 2 of the brief)

Two independent tests:
1. *[measured]* A fresh c-category **FH=1** LSTM (RW15, seed 0, 60 epochs/patience 10 — the incumbent frame otherwise) collapses identically: prediction std 5e-5 vs target std 0.0116, Pred-Up Share 1.0, hit = base = 0.544, best epoch 5. The recursive multi-step rollout (`LSTMModel.forward` L516–521, which feeds predictions back) is not what destroys the signal — there is no signal at the first step either.
2. The FH=1 logistic probes above (c: 0.516, d: 0.507) show no 1-step edge for simple features.

Compounding uncertainty is real but second-order here. Do not spend the next iteration on 1-step reframing.

## F5. CONFIRMED as secondary mechanism: the λ_dir hinge could never have un-collapsed the models — and the optimiser environment (dropout, input scale) makes bias-only solutions a strong attractor

Why the hinge failed, verified against `DirectionalWeightedMSELoss` (pt_metrics.py L71–113): at a constant-up output `p ≈ 1.002`, the penalty `relu(−(p−1)(t−1))·10⁴` fires only on down-target samples (~46%) with gradient ∝ `|t−1|`, pushing *all* predictions uniformly down; MSE pushes them uniformly up toward the mean. The two forces balance at some slightly-lower constant — the hinge merely relocates the constant (or, at λ=1.0+wd, flips which degenerate basin wins — the observed anomaly). **A penalty that depends on the prediction can reshape which trivial fallback is cheapest; it cannot create input-dependence when no input-gradient direction reduces loss.** The prompt's working theory is confirmed, with one sharpening: it is not only that MSE is minimised at the unconditional mean — it is that *nothing in the composed objective rewards input-dependence*, so the input pathway atrophies entirely (F1's probes show zero input sensitivity, not weak input sensitivity).

Contributing optimisation conditions (item 6 of the brief), from code reading — each plausible as an *amplifier*, none testable as primary from existing logs alone:
- **Input scale/DC offset:** ratio-space inputs are `1.0 ± ~0.01` (hourly windows: ±~0.005). The pre-LSTM `linear_1` (1→64, default `use_pre_lstm_fc_layer=True`, L1496) sees a signal whose informative variance is ~1e-4 of its DC component; with zero-init biases and default Linear init, post-ReLU activations are ≈ constant vectors modulated at the 1% level. The network must amplify tiny deviations to use them; the bias-only solution requires no amplification. (Fix candidate: feed zero-centred scaled returns — Part II §6.)
- **`dropout=0.3`** between LSTM layers (L1494) injects activation noise that is *orders of magnitude larger than the informative input variance*. Any weak input-conditional gradient is buried; ignoring the input and emitting the bias is the variance-minimising response. Stage B deliberately froze dropout (§6a); that decision should be revisited for one ablation axis (Part II §7).
- **Early convergence:** best epochs 4–29 across B1 (median ~10 for c/d); ReduceLROnPlateau (patience 5) + early stopping (patience 10) end training quickly once the bias basin is reached — the loss can't improve because there *is* no accessible improvement, so this is symptom, not cause.
- **weight_decay had ≈ zero effect** at every tested magnitude (B1 rows for wd 0 vs 1e-3 differ in the 4th decimal of val loss): expected, since gradients from the `target_scale=100` loss dwarf `wd·θ` at these magnitudes over ≤ 40 epochs. Not a bug; just an inert axis at this training length.

## F6. Answer to item 3 (normalisation): per-window ratio normalisation is not destroying the signal — but it defines a representation in which the model must *re-derive* every indicator from a short raw window

Verified mechanics: `normalise_windows` (preprocessing.py L54–75) divides X and Y by `X[:, -1]`; within-window *shape* — every momentum, volatility, and MA-relationship computable from the raw window — is preserved exactly (a scalar divisor changes no within-window ratio). F3's baselines were computed *from the normalised windows* and their features are well-defined, so the information is demonstrably still there post-normalisation. Two genuine limitations, distinct from a defect:
1. **The window horizon truncates context.** An MA(200d)-vs-price signal does not exist in a 15-day c1 window, in any representation. That is a *feature-engineering / window-geometry* fact (Stage B's B2 axis; roadmap Phase 3.2 multi-feature input), not a normalisation fact.
2. **The reference point is arbitrary but harmless:** dividing by the last value vs the window mean only re-anchors the DC offset (F5's issue); it does not distort shape.

So: keep the normalisation; fix the *scale/centering* of what the network ingests (Part II §6), and treat "give the model longer-horizon context features" as the Stage-C-era experiment it already is in the roadmap.

## F7. NEW BUG (flag loudly): the entire post-Phase-1 b-category ran on the wrong price series — 15-minute data mislabeled as hourly

**`StockPriceDataManager.b_interp_prices` (preprocessing.py L288–294) filters files by `self.env_sampling_rate_str` instead of `self.b_sampling_rate_str`.** `env_sampling_rate_str` (L236–240) resolves from `env_sampling_rate_minutes`, which production sets to **15** (`workflow.py` L79). Consequence: `b_interp_prices` returns the **15-min** interpolated file whenever the environment runs at 15-min sampling.

*[measured, decisive]* The B1 b1 sweep sidecar (`output/stage_b_sweeps/2026-07-06 09_16_13 ... .constants.json`) records the price series as 15-min-spaced (`16:00, 16:15, 16:30, 16:45, ...`), and the b1 rows show 9,669 train / 2,431 val samples — exactly 4× the true hourly frame (2,374/607, *[measured]*), because the `hour == 16` mask (`create_rolling_window_view` L608–611) keeps four 15-min rows per day. Affected consumers (all resolve through the same property): Stage A's b1/b2 bootstrap (`PredictorManager._resolve_price_series` L2240–2248 → `train_fresh_predictors`), the B1 b1 sweep (`STAGE_B_CATEGORY_FRAME['b']` predictors.py L2560), and the production weekly fine-tune path for b-presets.

Semantics of what was actually trained: "b1" windows spanned **10.5 hours** (42×15min), horizons **3.5 hours** (14×15min), with 4 near-duplicate samples per day whose windows overlap 97% — so the reported `Val HR SE` (±1.0pp, from n=2431) overstates the effective evidence by ~2× (effective independent n ≈ 608). None of Part I's conclusions change (the collapse evidence in F1 was re-derived on the *true* 60-min series), but **every recorded b-category number (Stage A table rows b1/b2, B1 b1 CSV) describes a different task than the preset intends. Fix and re-measure before any b-category Stage B work.**

Related data-quality context (bounds what b-category can ever deliver): the 60-min and 15-min series are `interpolate(method='time')` outputs (`time_interpolation_new_sampling_rate` L540) over anchor points that are ~daily for most of history. *[measured]* ~50% of consecutive hourly steps lie on the same linear segment overall (2015: 51%; 2025: 23%, as scraped intraday anchors became available). Two implications: (a) most intra-day "hourly" structure is synthetic — the b-category's information content is barely more than c's; (b) interpolated points between anchor t₋₁ and anchor t *embed the future anchor t* — a window value timestamped 15:00 partially encodes the 16:00+ anchor, i.e. mild look-ahead inside b-windows (irrelevant to the collapsed models, but it biases any *future, working* b-model's evaluation optimistically). This is the roadmap's Phase 3.1 (real intraday data) dependency, restated with measurements: **b-category results cannot be fully trusted until real intraday data lands, even after the F7 file-selection fix.**

## F8. The user's regime-transition hypothesis: weakly supported, not dismissable, and now testable — build the metric

*[measured]* On val, defining transition days as MA-crossover state flips (sign of `mean(last RW/4 of window) / mean(window) − 1` differing from the previous sample) and, separately, top-20% |final move| days:

- c1: MA-flip days (n=47): **MA-rule hit 63.8%** (base-up there: 42.6%, so the *edge over the subset's best constant* is ~+6pp) vs 49.2% on continuation days (n=557). The same rule is worthless on aggregate (50.3%) — precisely the dilution pattern the user hypothesised.
- Large-move subsets show elevated LR AUC in several frames (c2: 0.62, d1: 0.62, d-FH1: 0.73) vs ~0.48–0.53 aggregate — but n = 23–24 per subset (SE ≈ 0.13), so individually insignificant; the *consistency of direction* across frames is what makes this worth a designed test rather than a shrug.
- Caution rows exist too: c1 top-20% LR AUC 0.489; b1 shows nothing anywhere; d3 has 1 flip in its whole val block (48-week MAs barely ever cross — the metric needs a min-n guard).

Verdict: aggregate hit-rate/AUC can structurally hide skill concentrated in ~8% of samples (47/604), and there are consistent hints such concentration exists at the c/d frames. This does **not** rescue the current models (F1: they emit constants — they have no conditional behaviour to concentrate anywhere); it changes what the *evaluation* must be able to see before we conclude anything from the next round of models. Part II §5 specifies the metric.

## Summary ranking

| # | Explanation | Verdict | Evidence class |
|---|---|---|---|
| F1 | Bias-only representation collapse (input pathway unused) | **Confirmed, primary** | checkpoint probes, constant-loss match |
| F3 | Little-to-no extractable conditional signal on this split at these frames (honest ceiling: AUC ≈ low 0.5x) | **Confirmed** | LR/MA baselines, literature |
| F5 | MSE+hinge objective cannot reward input-dependence; dropout + DC-offset inputs amplify the bias attractor | **Confirmed (mechanism) / plausible (amplifiers)** | code analysis, B1 anomalies |
| F2 | Base-rate skew (horizon-conditioned, 53–69%) | Confirmed as *context*, not cause | measured base rates |
| F7 | b-category ran on wrong (15-min) series; intraday data ~half synthetic with mild look-ahead | **Confirmed, new bug** | sidecar + file forensics |
| F8 | Skill-concentration on transition days (user hypothesis) | Weakly supported, testable | subset baselines |
| F4 | Horizon/compounding washout | **Ruled out as primary** | FH=1 collapse + FH=1 probes |

---

# Part II — Fix design (re-prioritised by Part I)

## §0. What changes relative to the requested three items

The brief's three items are all built below, but Part I reorders them and adds two:

| Priority | Item | Why this order |
|---|---|---|
| P0 | §1: fix `b_interp_prices` (F7) + annotate stale claims | 3 lines; every future b measurement is wrong without it; zero risk |
| P1 | §2–§3: base-rate-insensitive diagnostics (AUC, balanced accuracy, collapse tripwire) + §5 transition-day metrics — *before* any new model code | You cannot evaluate item-1's classifier (or anything else) without them; they also retro-diagnose every future sweep row at ~zero cost. Requested item 3 + the F8 metric. |
| P2 | §4: direction classification head + class-balanced BCE + prior recalibration | Requested items 1 + 2 (merged: the balancing/recalibration only exist *for* the head) |
| P3 | §6–§7: input-representation option (F5/F6) and the revised B1′ sweep replacing Stage B's λ_dir axis | The two Job-1-motivated additions; B1′ is where everything above gets measured |

**Expectation to state up front (from F3):** the classifier head will most likely *also* find little conditional signal on this split — its calibrated output may hover near the prior for every sample. That is a *success of measurement*, not failure of implementation: an AUC of 0.50 reported honestly is the truth Stage A's 54–69% hit-rates obscured, and the head + diagnostics are exactly the instruments that make a real 1–3pp edge (or its absence) visible and Stage-C-testable. Do not judge the implementation by whether it "beats" anything on one split.

**Stage B consequence (explicit, per the scope boundary):** B1 is *answered* — λ_dir has no effect at any tested value; (λ\*, wd\*) = (0, 0) by default-to-simplest. But **do not proceed to B2 (geometry) under the current objective**: Stage B §3d's own contamination analysis warned that sweeping geometry under a collapse-prone objective ranks noise, and F1 shows the objective is fully collapse-prone. B2 is gated on B1′ (§7) producing a non-collapsed training signal to rank by. This extends Stage B's sequencing logic; it does not contradict its infrastructure — the harness, CSV persistence, and SE-aware ranking are reused unchanged below.

## §1. P0 — data fix and stale-claim annotations

1. **`preprocessing.py` L288–294, `b_interp_prices`:** replace `self.env_sampling_rate_str` with `self.b_sampling_rate_str` in the `file_title_keywords` list. (Compare with `c_interp_prices` L296–303, which correctly uses `self.c_sampling_rate_str` — this was a copy-paste slip from `env_interp_prices` L260–266.)
2. **Do not change `env_interp_prices` / `non_etf_env_interp_prices`** — their use of `env_sampling_rate_str` is correct (the RL environment genuinely runs at `env_sampling_rate_minutes`).
3. **Annotations (one-line edits, do not rewrite history):**
   - `RESEARCH_ROADMAP.md` L74: append a bracketed correction — the 54–69% val hit-rates were the always-up base rates of collapsed constant predictors (this document, F1); the "real directional signal" reading is retracted.
   - `STAGE_B_VALIDATION_AGENDA.md` §0 table: annotate that b1/b2 rows were measured on the 15-min series (F7) and all `Val HR` values equal the always-up base rate (F1).
4. **Re-bootstrap note:** the Stage A b1/b2 checkpoints in `data/saved_models/lstm/b_hourly_data/` were trained on 15-min data; after the fix they are mislabeled relics. Since they are constant-emitters anyway (F1), do not bother re-running Stage A for them now — b-category re-measurement happens in B1′ (§7), and the checkpoints get archived whenever the next bootstrap cycle runs. But **check `private/env_configuration.txt` / the running workflow** (operator task): the weekly `fine_tune_predictors` currently warm-starts b-models on 15-min data every Saturday; after the fix it will warm-start them on 60-min data with the same RW/FH — acceptable (they're constants), but the operator should know the b-preset recommendations were and remain drift-followers until B1′ concludes.

Verification: construct the production `StockPriceDataManager` (env rate 15) and assert `b_interp_prices.index[1] - b_interp_prices.index[0] == pd.Timedelta('1h')` and ~14 rows/day; assert a b1 `LSTMPredictor` built from it reports ~2,374 train samples (not ~9,669).

## §2. P1 — `src/pipeline/evaluation.py`: base-rate-insensitive metrics + transition-day diagnostics

New module (this is the name Phase 2 item 1.5 already reserves for the walk-forward harness — deliberately: these functions are the per-fold metrics that harness will call; note that in the module docstring). Pure numpy, stateless, no torch dependency, **no sklearn** (not installed in `rl_env` — verified; implement AUC directly):

```python
import numpy as np

def direction_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC with midrank tie handling. scores: any monotone direction score
    (predicted move p-1, or a classifier logit/probability). labels: bool/0-1 (target up).
    Returns np.nan if either class is absent."""
    scores = np.asarray(scores, dtype=float); labels = np.asarray(labels).astype(bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0: return np.nan
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    s = scores[order]; i = 0                      # midranks for ties (constant emitters tie 100%
    while i < len(s):                             #  -> AUC exactly 0.5, the collapse-honest value)
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        if j > i: ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def auc_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley-McNeil SE. ~0.024 for b/c val blocks (n~600), ~0.055 for d (n~115)."""
    a = 0.5 if np.isnan(auc) else auc
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a*(1-a) + (n_pos-1)*(q1-a*a) + (n_neg-1)*(q2-a*a)) / (n_pos*n_neg)))

def balanced_accuracy(pred_up: np.ndarray, labels: np.ndarray) -> float:
    """Mean of per-class accuracies; 0.5 for any constant predictor regardless of base rate."""
    pred_up = np.asarray(pred_up).astype(bool); labels = np.asarray(labels).astype(bool)
    if labels.all() or (~labels).all(): return np.nan
    return float(0.5 * (pred_up[labels].mean() + (~pred_up[~labels]).mean()))

def transition_masks(X: np.ndarray, ma_short_frac: float = 0.25) -> dict[str, np.ndarray]:
    """Operational 'regime transition' definitions over chronologically ordered samples (F8).
    ma_flip: within-window MA-crossover state (mean of last ma_short_frac*RW values vs whole-
    window mean) differs from the previous sample's state. First sample is never a flip.
    Returns {'ma_flip': bool (n,), 'ma_state': bool (n,)} -- large-move masks need Y, see
    subgroup_direction_report."""
    s = max(2, int(round(X.shape[1] * ma_short_frac)))
    state = X[:, -s:].mean(axis=1) / X.mean(axis=1) > 1.0
    flip = np.zeros(len(state), dtype=bool); flip[1:] = state[1:] != state[:-1]
    return {'ma_flip': flip, 'ma_state': state}

def subgroup_direction_report(scores, labels, X, Y, min_n: int = 20,
                              large_move_quantile: float = 0.8) -> dict:
    """Aggregate + per-subgroup direction metrics. Subgroups: ma_flip / continuation,
    large-move (top (1-q) of |Y[:,-1]-1|) / small-move. Any subgroup with n < min_n reports
    NaNs (d3's 48-week MA flips ~once per val block -- must not fake precision).
    Returns flat dict ready to merge into a sweep-row: keys like 'Dir AUC', 'Dir AUC SE',
    'Bal Acc', 'AUC ma_flip', 'n ma_flip', 'HR ma_flip', 'Base ma_flip', 'AUC large_move', ..."""
```

Implementation notes for the coding agent:
- `scores` is the *decoupling seam*: for today's regression models pass `predictions[:, -1] - 1.0`; for §4's classifier pass the logit. Same report code serves both — that is why diagnostics land before the head.
- Per-subgroup hit-rate must be reported **next to the subgroup base rate** (F8's c1 flip-days had base-up 0.43 — a 0.64 hit is +6pp edge *there* while 0.64 aggregate would be −5pp edge); include `edge = HR − max(base, 1−base)` per subgroup, mirroring Stage B §4.1.
- The chronological-ordering assumption (flip defined vs previous sample) holds because `create_train_validation_split` never shuffles — assert `Y_dates` monotonicity if dates are passed, else document.

## §3. P1 — plug the diagnostics into `NNPredictor` and the sweep harness (extend in place, all defaulted)

1. **`NNPredictor` properties** (predictors.py, next to `hit_rate_val` L1122 / `naive_hit_rate_val` L1137):
   ```python
   @property
   def direction_scores_val(self):
       """Direction score per val sample: classifier logit if a direction head exists (§4),
       else the regression's predicted final-step move. Consumed by evaluation.py metrics."""
       # §4 predictors override the first branch; base implementation:
       return self.predictions_val[:, -1] - 1.0   # predictions_val is (n, FH); FH=1 -> keep 2D upstream

   @property
   def dir_auc_val(self):
       return evaluation.direction_auc(self.direction_scores_val, self.Y_val[:, -1] > 1.0)

   @property
   def balanced_accuracy_val(self):
       return evaluation.balanced_accuracy(self.direction_scores_val > self._direction_threshold(),
                                           self.Y_val[:, -1] > 1.0)
   ```
   plus `prediction_std_ratio_val = float(np.std(self.predictions_val[:, -1]) / np.std(self.Y_val[:, -1]))` — **the collapse tripwire from F1**: < 0.1 means "constant emitter", full stop. `_direction_threshold()` returns 0.0 for regression scores and the recalibrated 0.5-equivalent for §4 heads. Edge case: `predictions_val` for FH=1 models comes back squeezed to 1-D from `LSTMModel.predict` (`outputs.squeeze(-1)` L565) — guard with `np.atleast_2d`-style handling as `plot_prediction_overview` already tolerates.
2. **Harness columns** (`predictor_parametrisation_loop`, inside the `record_naive_baseline` block L2506–2515 — same pattern, all `float(...)`-coerced):
   `Dir AUC`, `Dir AUC SE` (via `evaluation.auc_se`), `Bal Acc`, `Pred Std Ratio`, and the flattened `subgroup_direction_report` keys (`AUC ma_flip`, `n ma_flip`, `HR ma_flip`, `Base ma_flip`, `Edge ma_flip`, same for `continuation`, `large_move`, `small_move`). Gate the subgroup block behind a new defaulted kwarg `record_direction_diagnostics: bool = True` for cost symmetry with the existing switches (cost is trivial — all computed from `predictions_val` already in memory).
3. **`rank_stage_b_results`** (L2602): add `Dir AUC` (mean over repeats) and its repeat-adjusted SE to `_agg`; extend `_sig` so a config can qualify via *either* `HR edge ≥ 1·SE_HR` *or* `Dir AUC − 0.5 ≥ 1·SE_AUC` (record which); add flag `'collapsed-output'` when `Pred Std Ratio < 0.1` — subsumes and is stricter than the `Pred-Up Share` bounds check (a constant emitter can sit at Pred-Up Share 1.0 *or* accidentally near 0.5 if its constant is ≈ 1.0; the std ratio catches both). Keep the existing flags — they cost nothing and stay comparable with the B1 CSVs.
4. **Existing B1 CSVs:** cannot be retro-filled (per-sample predictions weren't persisted). Do not attempt; B1's conclusion needs no more precision than F1 already gives.

Verification (§2–§3): pinned unit tests — `direction_auc` on a hand-computed 6-sample case with ties; `direction_auc(constant, labels) == 0.5` exactly; `balanced_accuracy(always_up) == 0.5`; `subgroup_direction_report` with `min_n=20` on a 10-sample flip group returns NaNs; harness smoke run (2-config c-frame, 3 epochs) yields the new columns with float64 dtype; legacy call without new kwargs produces byte-identical old columns plus appended new ones (Stage B §2's compatibility discipline).

## §4. P2 — direction classification head, class-balanced BCE, prior recalibration

### 4a. Architecture decision: second head on the shared LSTM backbone, fed by the *encoder* state, not the recursive rollout

Rejected alternatives: (i) a fully separate classifier duplicates the entire training/early-stopping/harness stack for no representational gain; (ii) a per-forecast-step logit head conditions the classifier on the recursive magnitude rollout that F1/F4 showed collapses — the head would inherit the collapse. Chosen: one logit for the *final-step* direction, computed from the LSTM state after ingesting the input window (the first pass of the forecast loop), before any prediction feedback. This is the concrete decoupling of direction from magnitude: the magnitude path can stay timid/collapsed without dragging the direction logit with it, and the BCE gradient gives the shared backbone the input-dependent learning signal MSE never provided (F5) — the multi-task effect is the actual therapeutic mechanism here.

### 4b. `LSTMModel` changes (predictors.py L399–565)

1. `__init__` (L424): new params `use_direction_head: bool = False` threaded after `use_hidden_states_across_forecast_steps`. Construct
   ```python
   self.direction_head = nn.Linear((num_layers if use_final_hidden_state else 1) * hidden_layer_size, 1) \
       if use_direction_head else None       # same in_features expression as linear_2 (L463)
   ```
2. `forward` (L489): add kwarg `return_direction_logits: bool = False`. Inside the forecast loop, at `output_sequence_ind == 0`, after `temp_x` is formed (L554/L557), stash `encoder_features = temp_x`. After the loop:
   ```python
   if return_direction_logits:
       head = getattr(self, 'direction_head', None)   # getattr: old full-module pickles in
       # data/saved_models were serialised WITHOUT this attribute; nn.Module.__getattr__ raises
       # AttributeError for missing modules, so a plain self.direction_head would crash every
       # legacy checkpoint load-and-predict path. getattr-with-default keeps them loadable.
       if head is None:
           raise RuntimeError("Model has no direction head (use_direction_head=False or legacy checkpoint).")
       return outputs.squeeze(-1), head(encoder_features).squeeze(-1)   # ((B,S), (B,))
   return outputs.squeeze(-1)
   ```
   Default call signature unchanged ⇒ `predict` (L629), the RL env, and every legacy path untouched. `torch.compile` handles the boolean kwarg by guarding on it; if the compiled graph recompilation proves noisy on this machine, fall back to two thin wrapper methods — cosmetic either way.
3. `run_epoch` (L567): the criterion decides the path —
   ```python
   if isinstance(loss_criterion, metrics.DirectionBCEWeightedMSELoss):
       out, logits = self(x, return_direction_logits=True)
       loss = loss_criterion(out.contiguous(), y.contiguous(), direction_logits=logits)
   else:
       out = self(x)
       loss = loss_criterion(out.contiguous(), y.contiguous())
   ```
   Mirror in `TransformerModel.run_epoch` (L283) with a hard `raise NotImplementedError` in the composed branch — the Transformer is R3-gated (Stage B §6a); thread the constructor kwargs for signature symmetry (same rule as λ_dir, Stage B §1e) but do not implement its head.

### 4c. `pt_metrics.py` — `DirectionBCEWeightedMSELoss`

```python
class DirectionBCEWeightedMSELoss(WeightedMSELoss):
    """
    WeightedMSELoss on the regression outputs + lambda_cls * class-balanced BCE on a separate
    direction logit (final-step direction, label = target_final > 1). Unlike the retired
    DirectionalWeightedMSELoss hinge (which is a function of the regression output and is
    minimised by relocating a constant -- see DIRECTION_SIGNAL_INVESTIGATION.md F5), the BCE
    term acts on a dedicated head and is NOT minimised by any constant logit when pos_weight
    balances the classes: the balanced-BCE optimum for a no-signal model is p=0.5 with zero
    gradient only at the balanced prior, and any input-dependent improvement strictly reduces it.

    pos_weight = n_neg / n_pos computed on the TRAINING labels only (leakage discipline) and
    passed in by the caller (train_loss_criterion), never computed here (loss stays stateless).

    Composition note (Phase 2): RecencyWeightedMSELoss should be re-based onto this class when
    it lands (MRO: Recency(DirectionBCE(WeightedMSE))), per-sample weights multiplying BOTH terms.
    """
    def __init__(self, step_weights=None, target_scale: float = 100.0,
                 lambda_cls: float = 0.0, pos_weight: float = 1.0):
        super().__init__(step_weights=step_weights, target_scale=target_scale)
        self.lambda_cls = lambda_cls
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, predictions, targets, direction_logits=None):
        mse = super().forward(predictions, targets)
        if self.lambda_cls == 0 or direction_logits is None:
            return mse
        targets = targets if isinstance(targets, torch.Tensor) else torch.tensor(targets)
        labels = (targets[:, -1] > 1.0).float()
        return mse + self.lambda_cls * self.bce(direction_logits, labels)
```

Scale note (the λ_dir lesson from Stage B §1b, applied): BCE lives at ~0.69 while the scaled MSE lives at ~0.2 (b) to ~17 (d3) — a single λ_cls value has *category-dependent* relative strength. Do not normalise inside the loss (keeps it stateless/simple); instead sweep λ_cls per category (§7) and record it. λ_cls large is safe by construction: it can only starve the (already-collapsed) magnitude term, never reward a trivial direction output.

### 4d. `NNPredictor` / subclass threading

Constructor (L664, next to `lambda_dir` L689): `lambda_cls: float = 0.0`, `class_balanced: bool = True` (⇒ pos_weight from train labels; False ⇒ 1.0). Thread through `LSTMPredictor.__init__` (L1470; also pass `use_direction_head=self.lambda_cls > 0` into `LSTMModel` at the `lstm_model` property, L1636–1643) and `TransformerPredictor.__init__` (L1691) — symmetric signatures, per §4b.

`train_loss_criterion` (L1088): when `self.lambda_cls > 0`, return `DirectionBCEWeightedMSELoss(step_weights=<same linspace>, lambda_cls=self.lambda_cls, pos_weight=(1 - pi) / pi if self._class_balanced else 1.0)` where `pi = float(np.mean(self.Y_train[:, -1] > 1.0))`; cache `self._train_prior = pi` for §4f. Keep the existing `lambda_dir` branch for now (one release of coexistence), but **mark `lambda_dir` deprecated in its docstring citing F5** — B1 measured it inert; remove after B1′.

**Checkpoint/early-stopping decision (differs from the λ_dir asymmetry — justify carefully):** when `lambda_cls > 0`, the *validation* `run_epoch` (L1328–1329) also uses the composed criterion, so best-checkpoint/early-stop select for direction skill, not for the flattest constant. This does **not** violate the Stage B §1d.4 invariant's purpose: (a) the hinge had to be excluded from validation because the naive prediction trivially zeroes it — BCE has no such degeneracy (a naive/constant logit scores ln 2, not 0); (b) the *recorded* `Val Loss` in the harness comes from the recomputed `loss_val` property (L1112), which stays on the plain criterion — so cross-λ_cls comparability of the CSV columns and the naive-baseline comparison are preserved automatically (same mechanism as agenda §1d.5). Document this at the fork with a comment. The saved-filename `ValL` will describe the composed objective when λ_cls > 0 — same accepted cosmetic contamination as `TrainL` under λ_dir (Stage B §1d.5); the selection-relevant filename field remains `ValHR`.

### 4e. Class balancing: loss weighting, not resampling (decision + justification)

Inverse-prior `pos_weight` in the loss is chosen over resampling because: (i) zero plumbing — no `WeightedRandomSampler`, no `TimeSeriesDataset` change, no interaction with Phase 2's pending 3-tuple dataset plans (§3c of the Phase 2 agenda); (ii) exact and deterministic, whereas resampling adds sampling variance to already-noisy d-category runs (456 train samples); (iii) rolling-window samples are ~97% overlapping — duplicating minority-class windows would replicate near-identical rows, sharpening overfit (F3's d-category train-val AUC gap is already 0.1–0.2). At π ≈ 0.52–0.58 the weighting is mild (pos_weight 0.72–0.92); its purpose is not to fix a severe skew but to make "always emit the majority logit" a strictly non-optimal solution so collapse is no longer loss-minimal.

### 4f. Post-hoc prior recalibration (inference-time, training untouched)

With balanced training the head approximates the posterior under a 50/50 prior. Store `self._train_prior = pi` (train split only). Recalibrated probability for decisions and reporting:

```python
p_true(x) = sigmoid( z(x) + log(pi / (1 - pi)) )      # z = raw logit from the head
```

— a fixed logit shift (the Bayes prior-correction; equivalently a decision-threshold shift of `−log(π/(1−π))` on the raw logit). Apply it in exactly two places: (i) `predict()` (L1403) — when a direction head exists, compute `z` via a `return_direction_logits=True` forward and return `direction_probability` alongside the price-space predictions; derive `tendency` from `p_true > 0.5` instead of `predictions[-1] > input_values[-1]` (fallback to the legacy rule when no head — the RL env's observation contract is otherwise unchanged, potentials stay price-space); (ii) `direction_scores_val` / `balanced_accuracy_val` (§3) — score = raw logit (AUC is shift-invariant; the shift matters only for thresholded metrics, where `_direction_threshold()` returns the shifted 0.5-equivalent). **Do not use Platt scaling yet:** fitting a scaling on a held-out calibration slice spends samples the d-category cannot spare, and with a possible near-null signal there is nothing to scale; note it as the Stage-C-era upgrade (fit on walk-forward fold predictions, which are exactly the out-of-sample scores Platt needs). Record `Train Prior` and `pos_weight` as harness columns.

### 4g. Verification (§4)

1. **λ_cls=0 identity tripwire:** `train_loss_criterion is loss_criterion`; a seeded 3-epoch training is numerically identical to pre-change code (the §4b forward default path must be byte-equivalent).
2. **Pinned loss numbers:** `DirectionBCEWeightedMSELoss(lambda_cls=1, pos_weight=1)` with `direction_logits=zeros`, any targets ⇒ `plain_mse + ln 2` exactly. With `pos_weight=(1-π)/π` and a constant logit `z*` solving the balanced optimum, gradient w.r.t. z ≈ 0 only at `z* = 0` — assert numerically (this pins "always-up is no longer free").
3. **Old-checkpoint compatibility:** load every Stage A `.pt` via `PredictorManager.add_predictors_from_dir` and run one `predict()` — must not raise (the `getattr` guard); `direction_scores_val` must fall back to the regression score.
4. **Recalibration round-trip:** on synthetic no-signal data with π = 0.54, trained head ⇒ `p_true` ≈ 0.54 ± ε for all samples, balanced accuracy ≈ 0.5, AUC ≈ 0.5 — i.e. the honest-null case *reports as* an honest null through the whole stack.
5. **Collapse detection end-to-end:** train one c1 model with λ_cls = 0 (known collapser) and one with λ_cls = 4; the first must show `Pred Std Ratio < 0.1` + `collapsed-output` flag; check whether the second's logit std is materially nonzero (`np.std(logits) > 0.05`, say) — if it also collapses, that is a *finding to report*, not an implementation failure (see §0 expectation).

## §5. The regime-transition metric (F8) — how the user's hypothesis actually gets tested

Machinery is §2's `transition_masks` / `subgroup_direction_report`; this section fixes the *protocol* so the result is interpretable:

1. **Two operational transition definitions, reported separately, never merged:** (a) `ma_flip` — within-window MA-state flip vs previous sample (detectable *ex ante*: a trader would know it on the day); (b) `large_move` — top-20% |final-step move| (only knowable *ex post*: measures where skill would have mattered most, not a tradeable filter — label it as such in every table).
2. **The hypothesis test:** for a given model, H₁ is `AUC_transition > AUC_continuation`. With n_flip ≈ 47 (c1) the per-split power is poor; therefore (i) report the paired difference with a bootstrap CI (resample val samples, recompute both AUCs, 1,000 draws — cheap, numpy-only), and (ii) treat single-split results as directional evidence for Stage C, where the same report per walk-forward fold gives ~8 paired observations for a sign test. Wire nothing into any pass/fail gate yet.
3. **Guards:** `min_n=20` NaN rule (d3 has ~1 flip per val block — its transition cells must be blank, not misleading); subgroup edge always vs the *subgroup's* best constant (F8: flip-day base rates differ from aggregate by up to 13pp).
4. **Where it reports:** harness columns (§3.2) for sweeps; plus a small human-readable summary in the B1′ analysis notebook/`STAGE_B_SHORTLIST.md` if any model shows `Dir AUC > 0.5 + 1·SE` overall or in a subgroup.
5. **If confirmed later** (skill concentrates on transition days): the consequence is *not* a metric change but a product change — gating trade size on ex-ante transition indicators — which lands in agent/Stage-D territory (roadmap Phase 4.2 "regime + direction" is the natural home; cross-reference it).

## §6. Input-representation option (from F5/F6 — cheap, high-information ablation axis)

Add `input_representation: Literal['ratio', 'returns'] = 'ratio'` to `NNPredictor.__init__`, applied in `prepare_data` (L1156) *after* `normalise_windows`: `'returns'` ⇒ `X → np.diff(X, axis=1) * 100` (zero-centred, O(1)-scaled steps; window length becomes RW−1 — adjust the `predict()` input-length check L1427 and `TimeSeriesDataset` shape accordingly) while **Y stays ratio-space** (targets, loss, hit-rate, env contract all unchanged — this is an input-only transform, so `HitRateMetric`'s `features[:, -1]` reference must then come from a kept-alongside last-ratio column; simplest: `hit_rate_*` properties already pass `self.X_*` — have them pass a stored `self._X_last_ratio_*` (all-ones) instead when representation is `'returns'`; it is literally `np.ones(n)` by construction, document that). Rationale measured in F5: the informative variance reaching `linear_1` rises from ~1e-4 of DC to ~unit scale, removing the amplification burden that favours the bias solution. This is one sweep axis, not a commitment; if it shows nothing in B1′, retire it.

*(Deliberately **not** in scope: multi-feature inputs, long-MA context features, real intraday data — those are roadmap Phase 3.1/3.2 and would blur what B1′ measures.)*

## §7. B1′ — the revised loss-design sweep (replaces Stage B's retired λ_dir axis; gates B2)

Runs through `run_stage_b_sweep` unchanged (all new knobs are constructor kwargs — the same property of the harness that Stage B §2a relied on). Presets: c1, d1, d3 as before; **b1 only after §1's fix**, on the true 60-min series, with its cost re-estimated (true b1 has ~2,374 train samples, not 9,669 — expect ~150 s/config, not ~600 s).

Grid per preset (λ_dir axis retired; control row retained):

| Axis | Values | Why |
|---|---|---|
| `lambda_cls` | 0 (control), 1, 4, 16 | spans "BCE subordinate" → "BCE dominant" across the category MSE scales (§4c scale note) |
| `class_balanced` | True (False only for the λ_cls=4 cell, as a 1-cell probe) | balancing is presumed-on; measure its marginal effect once |
| `dropout` | 0.3, 0.0 | F5 amplifier test — already a constructor kwarg (L1494), zero plumbing |
| `input_representation` | 'ratio', 'returns' | §6 — only crossed with λ_cls ∈ {0, 4} to keep the grid at 2× not 2× full |

≈ (4 λ_cls × 2 dropout) + 1 balance-probe + (4 representation cells) ≈ 13 configs/preset; seeds: 3 for d1/d3, 2 for c1 (AUC ranking needs repeat noise control more than the HR ranking did). Cost from the Stage B scaling law: c1 ≈ 13×2×~35 s ≈ 15 min; d ≈ 13×3×2×~10 s ≈ 13 min; b1 ≈ 13×2×~150 s ≈ 1.3 h. **One evening, total.**

Ranking: primary `Dir AUC` (repeat-mean) with the §3.3 SE gate; secondary `HR edge` (kept for continuity with Stage B §4); hard flags `collapsed-output` (`Pred Std Ratio < 0.1` — regression side) and a new `collapsed-logit` (logit std < 0.05 — classifier side; add the logit std as a column). Decision rule for gating B2: **B2 proceeds under the best non-collapsed configuration if any config reaches `Dir AUC ≥ 0.5 + 1·SE` on c or d; if none does, B2 is pointless as designed** (ranking geometries by a metric that is 0.5-everywhere ranks noise — Stage B §3d's own argument) and the honest next move is the roadmap's Phase 3 data work (real intraday, multi-feature) rather than more geometry sweeps on a signal-free representation. Write that outcome into `STAGE_B_SHORTLIST.md` explicitly if it occurs — per F3 it is a live possibility, and per Stage B §7.6 a null is a valid, valuable result.

## §8. Explicit non-goals and boundary conditions

- **No Phase 2 items** (walk-forward, two-stage training, recency weighting, drift monitoring, cost evaluation). The §4c MRO note and §5.2's fold protocol are forward-compatibility comments only.
- **No `preset_type_dict` / production-config changes.** The direction head ships default-off (`lambda_cls=0` ⇒ byte-identical legacy behaviour); nothing deploys from B1′.
- **No Transformer head** (R3-gated); kwargs threaded for symmetry only.
- **No difficulty-aware reweighting** (Phase 2 §3f item 3) — still Stage-C-gated, and F1 makes it moot until collapse is solved.
- **No sklearn dependency** — evaluation.py is numpy-only (rl_env has no sklearn; adding a dependency for one AUC would be the wrong trade).
- **b-category numbers stay quarantined** until §1 lands; even then, interpret them under the F7 synthetic-intraday caveat until roadmap Phase 3.1 (real intraday data) exists.

## §9. Recommended order of operations (single list, commit-sized steps)

1. §1 `b_interp_prices` fix + annotations (commit).
2. §2 `evaluation.py` + unit tests (commit).
3. §3 predictor properties + harness/ranking columns; harness smoke test incl. legacy-compat check (commit).
4. §4b–4d model head + loss + threading; §4g verifications 1–3 (commit).
5. §4e/4f balancing + recalibration; §4g verifications 4–5 (commit).
6. §6 input-representation option (commit).
7. §7 B1′ sweep (results are CSVs in `output/stage_b_sweeps/`, not commits) → update `STAGE_B_SHORTLIST.md` with the B1′ verdict and the B2 go/no-go call.

---

## Appendix — corrections to prior documents surfaced by this investigation

| Document / location | Claim | Status |
|---|---|---|
| `RESEARCH_ROADMAP.md` L74, Phase 2 §2.2 | Bootstrap hit-rates 54–69% are "real directional signal" above coin-flip | **Retracted** — they equal the always-up base rate of constant emitters (F1) |
| `STAGE_B_VALIDATION_AGENDA.md` §0 obs. 1 | "hit-rate is well above 50%" as evidence of timid-but-skilled models | Same correction; the "timidity" was total collapse |
| `STAGE_B_VALIDATION_AGENDA.md` §0 cost anchors, §3 grids (b-category) | b sample counts / runtimes / SEs | Measured on the wrong 15-min series (F7); b1 truly has ~2,374 train samples and n_val ≈ 607 |
| `PHASE2_IMPLEMENTATION_AGENDA.md` §3f item 1 | Directional hinge penalty as the loss-side fix | **Superseded** — B1 measured it inert at every λ; mechanism in F5. §3f items 2 (weight decay: inert but harmless, keep the kwarg) and 3 (difficulty reweighting: still gated) unaffected |
| `CLAUDE.md` architecture overview | b-presets described as hourly-data predictors | Materially true only post-Phase-3.1; current hourly series is ~half synthetic interpolation of daily/scraped anchors (F7) |

---

## Addendum — P1–P4 architecture-improvement findings (2026-07-16 → 2026-07-18)

Per `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md`'s prioritised follow-on list, run after B1′/B2/Stage C landed. Outcomes recorded here per that proposal's and `VOLATILITY_AUXILIARY_HEAD_AGENDA.md`'s own instruction to log every gate result, positive or null.

- **P1 (returns-space recursive-feedback fix, `d20ef6e`): CONFIRMED, merged.** The multi-step rollout fed ratio-space predictions back into returns-space input windows — a systematically wrong, plausible-magnitude token at every step beyond the first. Fold-validated: **d (RW56/FH6/64×3)** improved from fold-mean 0.556 (1/4 folds collapsed) to **0.587 (0/4 collapsed)** — the cleanest collapse result in the project. **c (RW90/FH8/32×4)** improved from 0.564 (6/8 collapsed) to **0.592 (2/8 collapsed)**, despite a misleading single-split read that looked slightly negative. Both configs' current best-known settings are unchanged by anything below except where noted.
- **P2 (seed-ensembled direction scores): CONFIRMED, harness code merged (`42f8da9`).** Averaging per-sample direction scores across 5 seed-replicates before scoring AUC gave **c: +0.028 (effect/SE 2.62)**, **d: +0.019 (effect/SE 5.64)**, both well past the 1-SE gate — a genuine, zero-new-capacity reliability gain. `evaluation.ensemble_fold_dir_auc`/`aggregate_folds`' new `ensemble_dir_auc_mean` promote this from an ad-hoc scratchpad analysis into reusable Stage C harness code (5 pinned unit tests; a real-data cross-check reproduced the exact numbers above via the new code path). Still research-only — no model/training change, and *production* seed-committees (training K replicates per preset, checkpoint/filename schema, chatbot reporting) remain a separate, unstarted decision.
- **P3 (volatility-auxiliary head, `ee4c256`): merged; gate passed on a single split for c, but the gain did NOT survive fold validation.** λ_vol=4 measured +0.023 AUC (effect/SE 5.42, all 3 seeds) on the B2 single split for c — but the Stage C 8-fold re-check gave a **paired delta of −0.022 (effect/SE −0.76, only 3/8 folds positive)** and *more* collapsed folds (3/8 vs 2/8 at λ_vol=0). **This was a lucky single split, not a real improvement — exactly the failure mode Stage C exists to catch.** λ_vol=4 is NOT adopted for c. For **d**, P3's single-split gate never passed in the first place (λ_vol=1 significantly hurt, λ_vol=4 was flat) — the head does measurably learn volatility (Vol Corr 0.07–0.44 across both categories, confirming the mechanism itself works), but it only translated into a direction-AUC gain on one lucky c split, not a durable one. Net effect: **the code (the head, the loss class, `vol_corr_val`) stays merged as validated, reusable infrastructure; no config currently ships with λ_vol > 0.**
- **P4 (λ_cls / pure-classification re-guard): informative null, no config adopted.** At the validated post-P1 configs, scoring direction from the classifier head's logit (λ_cls=4, with or without the regression MSE term) beat the regression-micro-variation control on **mean** AUC for c (+0.016 to +0.051) but was **~3× less stable across seeds** — the opposite of a clean win. For d, the head-logit score was worse on both mean (−0.11 to −0.12) and stability. Confirms the proposal's own prediction: the head's *structure* was never the bottleneck, but loss-reweighting alone does not durably fix it either. The current production default (regression final-step move) remains the more reliable direction score.
- **P5 (causal-conv front-end): not run.** Lowest-priority item in the proposal; stopped here as a natural, well-justified point after P1–P4 all produced clear, honest, fold-checked answers.

**Net change to the two candidates' best-known configuration, post-addendum:** unchanged from P1's fold-validated result — **c: RW90/FH8, `returns`, 32×4, dropout 0, λ_cls 0, λ_vol 0. d: RW56/FH6, `returns`, 64×3, dropout 0, λ_cls 0, λ_vol 0.** Seed-ensembling (P2) remains the one open, unimplemented lever with a confirmed, fold-robust-in-spirit (measured at 5 seeds, not yet fold-crossed) positive effect.
