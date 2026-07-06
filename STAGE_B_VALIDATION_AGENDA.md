# Stage B Validation Agenda — hybrid-rl-index-trading

Elaborated by Fable (planning/teaching pass) for direct handoff to a coding agent. Companion to `PHASE1_IMPLEMENTATION_AGENDA.md` (all landed and verified) and `PHASE2_IMPLEMENTATION_AGENDA.md` (NOT yet implemented — and deliberately so: Stage B runs **before** Phase 2, because Phase 2's calibration constants — fine-tune windows, walk-forward fold sizes, recency half-life — are all derived from the current per-preset `rolling_window_size`/`forecast_horizon`. If Stage B changes those, Phase 2's calibration must be redone; better to learn that now than after Phase 2 is built).

**Scope:** a systematic hyperparameter sweep over (1) rolling window size, (2) forecast horizon, (3) LSTM architecture size, and (4) loss design (directional-agreement penalty weight `lambda_dir`, optimiser `weight_decay`), per sampling-rate category (b/c/d), evaluated on Phase 1's single honest chronological split. Output: a **shortlist of candidate configurations per category** — not a final decision. Robustness across folds (Stage C), cost-awareness (Stage D), and redundancy pruning (Stage E) come later.

All paths relative to repo root. Line numbers refer to the **post-Phase-1** files as of this writing — they will shift; navigate by symbol name.

Key files:
- `src/pipeline/predictors.py` — `NNPredictor` (`__init__` L662, inline `preset_type_dict` L702–716, `loss_criterion` property L1052–1059, `naive_loss_val`/`naive_hit_rate_val` L1081–1100, `run_training` L1231: optimiser L1238–1239, train/val `run_epoch` calls L1273–1277, best-checkpoint block L1292–1319, save-filename L1326–1328), `LSTMPredictor.__init__` (L1411: `hidden_lstm_layer_size=64`, `n_lstm_layers=3`, `dropout=0.3` at L1433–1435), `TransformerPredictor.__init__` (L1628), `LSTMModel.run_epoch` (L565), `TransformerModel.run_epoch` (L283), `PredictorManager` (`preset_type_dict` L1868–1876, `add_predictor` L1920, `_infer_preset_type` L2285, `train_fresh_predictors` L2180), `predictor_parametrisation_loop` (L2298–2356)
- `src/pipeline/pt_metrics.py` — `WeightedMSELoss` (L27, post-Phase-1 with `target_scale=100`), `HitRateMetric` (L8)
- `src/pipeline/preprocessing.py` — `normalise_windows` (L54), `create_rolling_window_view` (L568), `create_train_validation_split` (L640, with `gap_size`/`extra_arrays`)
- `src/workflow.py` — `pred_manager` init (L89, scans `SAVED_MODELS` recursively, `not_older_than_n_days=30`), env predictor selection via `predictors_to_include` (L107–110), per-preset chatbot toggles (L620–643), `fine_tune_predictors` (L365)

---

## 0. Ground truth: what Stage A established and what Stage B must answer

Stage A (the Phase-1 bootstrap run: fresh init, class-default LSTM 3 layers × 64 hidden, full history, honest split) produced:

| Preset | RW | FH | Val Loss | Naive Val Loss | Val HR | Epochs (best) |
|---|---|---|---|---|---|---|
| b1 | 42h | 14h | 0.2228 | 0.2232 | 53.8% | 35 (25) |
| b2 | 70h | 14h | 0.2226 | 0.2233 | 53.9% | 28 (18) |
| c1 | 15d | 3d | 2.050 | 2.068 | 54.1% | 24 (14) |
| c2 | 40d | 5d | 3.024 | 3.063 | 55.4% | 30 (20) |
| d1 | 16w | 2w | 7.218 | 7.145 | 55.9% | 47 (37) |
| d2 | 24w | 3w | 9.658 | 9.477 | 56.0% | 28 (18) |
| d3 | 48w | 6w | 16.702 | 15.629 | 69.4% | 14 (4) |

Three observations drive this agenda's design (not just its existence):

1. **The MSE-timidity pathology is live.** Loss barely beats naive (b/c) or loses to it (all d), while hit-rate is well above 50%. Squared error is minimised near the unconditional mean; "predicts ~no-change with a faint directional lean" and "learned nothing" are indistinguishable on loss alone. Consequence: **the sweep must rank on hit-rate, and the training objective itself should be given a directional term to tune** (§1) — sweeping geometry under a pathological objective risks selecting on noise (§3d).
2. **d3's 69.4% is probably drift, not skill — treat it as a warning, not a benchmark.** d3 reached its best epoch at 4 (of 14) on ~391 train samples, with *worse-than-naive* loss. The DAX has a strong long-run up-drift; at a 6-week horizon, a model that collapses to "always up" scores whatever fraction of 6-week periods were up in the val block — plausibly ~65–70%. `HitRateMetric` cannot distinguish that from conditional skill. Consequence: the harness must record two extra diagnostics per config — the **always-up baseline** (`mean(Y_val[:, -1] > 1)`) and the model's **prediction-up share** (`mean(predictions_val[:, -1] > 1)`) — and ranking uses hit-rate *edge over the best constant-direction predictor*, not raw hit-rate (§4). With these columns, Stage A's d3 anomaly becomes diagnosable instead of celebrated.
3. **Statistical resolution differs by an order of magnitude between categories.** Val blocks are ~580 samples (b/c) vs ~107–118 (d). Binomial SE at p≈0.5: ±2.1pp (b/c) vs ±4.8pp (d). Consequence: d-category sweeps need **seed repeats** (init/shuffle noise alone can swing a d hit-rate by several pp), and shortlisting thresholds must be SE-aware, not absolute (§4).

**CORRECTION (2026-07-06, `DIRECTION_SIGNAL_INVESTIGATION.md` F1/F7):** Observation 1's framing ("hit-rate is well above 50%" as evidence of a timid-but-skilled model) is wrong — checkpoint probing showed every Stage A model is a bias-only constant emitter (zero response to time-reversed windows, flat windows, or superimposed ramps). Every `Val HR` in the table above equals the val block's always-up base rate to float precision — not "timidity masking skill," but total collapse. Observation 2's d3 warning was correct and is now confirmed for *all* presets, not just d3. Additionally, the b1/b2 rows above were measured on the **15-minute** interpolated series, not hourly (`b_interp_prices` filtered by the wrong sampling-rate attribute — fixed in `DIRECTION_SIGNAL_INVESTIGATION.md` §1) — true b1 has ~2,374 train samples, not ~9,669, and a 10.5h/3.5h window/horizon, not 42h/14h, until re-measured. See that document for the full investigation and the revised fix (direction-classification head replacing the retired `lambda_dir` hinge).

**Cost anchor** (from the Stage A run, per the operator: c1 trained ~24 epochs in about a minute → **~2.5 s/epoch** at 3×64, ~2,270 train samples, RW+FH=18). The LSTM's sequential cost per sample is ∝ (RW + FH − 1) time steps (recursive multi-step with hidden-state reuse: first forecast step processes the full window, each further step one new step — `LSTMModel.forward` L510–537), ∝ layers, and ∝ hidden² (LSTM matmuls). Working scaling law used for all budgets below:

```
t_epoch ≈ 2.5 s × (n_train / 2270) × ((RW + FH) / 18) × (layers / 3) × (hidden / 64)²
```

Sanity check against Stage A: b1 → 2.5 × 1 × 56/18 ≈ 7.8 s/epoch → 35 epochs ≈ 4.5 min ✓ (b runs were the slow ones). d1 → 2.5 × (440/2270) × 1 ≈ 0.5 s/epoch → 47 epochs ≈ 25 s ✓. On top of per-epoch cost there is a fixed per-config overhead: `torch.compile` on first forward plus the hit-rate evaluation (`nn_model.predict` rebuilds a `batch_size=1, shuffle=False` loader — ~2,900 individual forwards for b/c ≈ 1–3 min per config when train-side metrics are on; §2 adds a switch to skip the train side).

### Implementation order

| Step | What | Why first/next |
|---|---|---|
| 1 | §1 loss plumbing (`DirectionalWeightedMSELoss`, `lambda_dir`, `weight_decay`) | Everything else sweeps over these knobs |
| 2 | §2 harness extension (`predictor_parametrisation_loop`) + defensive `add_predictor` fix | The sweep runner; verify on tiny runs before burning compute |
| 3 | §3 sweeps B1 → B2 → B3 (per category) | Staged order justified in §3d |
| 4 | §4/§5 ranking + shortlist artifact | Human review; handoff to Stage C |

Commit after steps 1 and 2 (code changes); sweep results (step 3) are CSVs in `output/`, not commits.

---

## 1. Minimal loss-design plumbing (decoupled from Phase 2 by construction)

### 1a. The decoupling argument, verified against the code

Phase 2's recency weighting (its agenda §3a–3e) needs **per-sample weights flowing through the data path**: `TimeSeriesDataset.__getitem__` returning 3-tuples, both `run_epoch` methods unpacking a third batch element, and a loss `forward(predictions, targets, sample_weights)` with a changed signature. None of that is needed here. The directional penalty is a function of `(predictions, targets)` only — the same two tensors `run_epoch` already passes to `loss_criterion` (`LSTMModel.run_epoch` L611, `TransformerModel.run_epoch` L329) — and `weight_decay` is a single `optim.Adam` kwarg. So Stage B's plumbing is:

- one new loss class in `pt_metrics.py` with the **same 2-argument `forward` signature** as `WeightedMSELoss` (drop-in for `run_epoch`, zero changes to `run_epoch`, `TimeSeriesDataset`, or any DataLoader);
- two new constructor parameters threaded through `NNPredictor` → `LSTMPredictor`/`TransformerPredictor` (the same pattern as `initial_lr`);
- a one-line fork in `run_training` (train epoch gets the composed criterion, validation epoch keeps the plain one) — this is the *same line* Phase 2 §3a independently identified as "the line that must fork", so Stage B's change is a strict subset of Phase 2's eventual change, not a divergence;
- one kwarg on the Adam construction.

When Phase 2 later lands, its `RecencyWeightedMSELoss` should **subclass `DirectionalWeightedMSELoss`** (MRO: `Recency(Directional(WeightedMSE))`) and its `train_loss_criterion` property should extend the one built here — note this in a comment so the Phase 2 implementer composes rather than duplicates. Nothing in Stage B blocks or presupposes that.

### 1b. FLAG — correction to Phase 2 §3f's penalty snippet (scale mismatch)

Phase 2 §3f sketches the penalty in **unscaled ratio space**: `relu(-(p - 1) * (t - 1))`, and suggests `lambda_dir` "of order 0.1–1.0× the MSE scale". Those two statements are inconsistent with the post-Phase-1 loss: `WeightedMSELoss` scales `(p − t)` by `target_scale=100` before squaring, so the MSE lives at ~0.2–17 (see Stage A table), while the unscaled hinge lives at ~|p−1|·|t−1| ≈ 1e-4. An unscaled penalty would need λ ≈ 1e3–1e5 to matter — un-interpretable and fragile. **Fix: apply the same `target_scale` inside the penalty**, i.e. penalise `relu(−((p−1)·100)·((t−1)·100))`. Both terms are then in "scaled-percent²" units, and λ ∈ [0.1, a few] means what §3f intended. Implement the scaled version; do not silently keep §3f's snippet.

### 1c. `pt_metrics.py` — `DirectionalWeightedMSELoss`

Add below `WeightedMSELoss`:

```python
class DirectionalWeightedMSELoss(WeightedMSELoss):
    """
    WeightedMSELoss plus a hinge-style directional-agreement penalty (training use only).

    In ratio space (per-window normalisation, reference == 1.0), the penalty for each element is
        relu( -((p - 1) * target_scale) * ((t - 1) * target_scale) )
    -- exactly zero when prediction and target move in the same direction (or either is flat),
    and growing with the product of the disagreeing magnitudes. It directly optimises the property
    the trading agent consumes (direction of potential), which plain MSE only rewards as an
    emergent side effect (MSE is minimised near the unconditional mean -> 'timid' predictions).

    NEVER use this for validation, early stopping, best-checkpoint selection, or anything compared
    against the naive-baseline diagnostics (NNPredictor.naive_loss_val / naive_hit_rate_val):
    the penalty is trivially zero for the naive 'no change' prediction (sign(1-1) == 0), so a
    metric that included it would make the naive baseline look artificially unbeatable on that
    term. See PHASE2_IMPLEMENTATION_AGENDA.md section 3f.

    Phase 2 note: RecencyWeightedMSELoss (per-sample recency weights, 3-argument forward) should
    subclass THIS class when it is implemented, so the two loss features compose.
    """
    def __init__(self, step_weights=None, target_scale: float = 100.0, lambda_dir: float = 0.0):
        super().__init__(step_weights=step_weights, target_scale=target_scale)
        self.lambda_dir = lambda_dir

    def forward(self, predictions, targets):
        mse = super().forward(predictions, targets)
        if self.lambda_dir == 0:
            return mse
        if not isinstance(predictions, torch.Tensor): predictions = torch.tensor(predictions)
        if not isinstance(targets, torch.Tensor): targets = torch.tensor(targets)
        # scaled moves relative to the ratio-space reference 1.0 -- same target_scale convention
        # as the parent MSE, so lambda_dir ~ O(0.1..few) is meaningful relative to the MSE term:
        pred_move = (predictions - 1.0) * self.target_scale
        target_move = (targets - 1.0) * self.target_scale
        penalty = torch.relu(-pred_move * target_move)          # (B, S); zero on sign agreement
        if self.step_weights is not None:                        # same per-step emphasis as the MSE
            penalty = penalty * self.step_weights.to(penalty.device)
        return mse + self.lambda_dir * torch.mean(penalty)
```

Design notes:
- **All forecast steps, not just the last.** `HitRateMetric` scores only the final step, but penalising every step gives a denser training signal and matches how the MSE term treats the sequence; the per-step `step_weights` (linspace 1→0.7) keep the emphasis profile identical between the two terms. This follows §3f's snippet (which also averaged over all steps).
- `lambda_dir=0` short-circuits to the parent — bit-identical behaviour, which is the regression tripwire in §7.
- The class is stateless w.r.t. data/dates (unlike recency weighting) — nothing to plumb through datasets.

### 1d. `NNPredictor` changes

1. **Constructor** (`__init__` L662): add
   ```python
   lambda_dir: float = 0.0,     # directional-agreement penalty weight (training objective only)
   weight_decay: float = 0.0,   # Adam L2 weight decay
   ```
   next to the other training parameters (near `initial_lr`, L686). Store as `self._lambda_dir` / `self._weight_decay`; add `self._train_loss_criterion = None` to the placeholder block (next to `self._loss_criterion = None`, L753). Expose read-only properties `lambda_dir` / `weight_decay` next to `initial_lr` (L1012–1014). If you add setters, they must reset `self._train_loss_criterion = None`; simplest is to make them read-only (the sweep always constructs fresh instances anyway).

2. **`forecast_step_loss_weight_range` setter** (L1046–1050): currently resets only `self._loss_criterion = None`. Also reset `self._train_loss_criterion = None` — otherwise changing the weight range after construction (which `fine_tune_predictors` does via `custom_step_loss_weight_range`) would leave a stale composed criterion with old step weights.

3. **New property**, directly below `loss_criterion` (L1052–1059):
   ```python
   @property
   def train_loss_criterion(self):
       """
       Criterion used ONLY for training epochs. Validation epochs, early stopping,
       ReduceLROnPlateau, best-checkpoint selection, loss_val/loss_train recomputation and the
       naive-baseline diagnostics all stay on the plain loss_criterion -- the directional penalty
       is trivially zero for the naive prediction and must never contaminate anything compared
       against it (PHASE2 agenda 3f). Phase 2's recency weighting will extend this same property.
       """
       if self.lambda_dir == 0:
           return self.loss_criterion       # identical object -> identical training behaviour
       if self._train_loss_criterion is None:
           self._train_loss_criterion = metrics.DirectionalWeightedMSELoss(
               step_weights=np.linspace(self.forecast_step_loss_weight_range[0],
                                        self.forecast_step_loss_weight_range[1],
                                        self.forecast_horizon),
               lambda_dir=self.lambda_dir)
       return self._train_loss_criterion
   ```

4. **`run_training`** (L1231):
   - Optimiser construction (L1238–1239) becomes:
     ```python
     optimiser = optim.Adam(self.nn_model.parameters(), lr=self.initial_lr, betas=(0.9, 0.98),
                            eps=1e-9, weight_decay=self.weight_decay)
     ```
     Keep Adam (not AdamW) — §3f's decided starting point; Adam's coupled L2 is fine at the 1e-5–1e-3 magnitudes swept here. If a future pass wants decoupled decay, that's a one-word swap, out of scope now.
   - Training epoch call (L1273–1275): `loss_criterion=self.loss_criterion` → `loss_criterion=self.train_loss_criterion`.
   - Validation epoch call (L1276–1277): **unchanged** (`self.loss_criterion`). This is the load-bearing asymmetry: `loss_val` feeds the plateau scheduler (L1285), best-checkpoint comparison (L1293), early stopping (L1304), the saved filename's `ValL` (L1328) — all must stay plain-MSE so they remain comparable across λ values and against the naive baseline.
   - **Store the best epoch**: in the checkpoint-improvement branch (L1293–1301), `best_epoch` is currently a local only. Add `self._best_epoch = best_epoch` after the loop (next to `self._loss_val = loss_val`, L1322–1323), plus a `best_epoch` property returning `self._best_epoch` (initialise `self._best_epoch = None` in the placeholder block). The sweep records it (§2) — convergence speed vs window size is itself a finding (see d3's best-epoch-4 collapse).

5. **Known cosmetic contamination — document, don't fix:** when `lambda_dir > 0`, the `loss_train` *local* in `run_training` (returned by the training `run_epoch`) includes the penalty term, so the progress bar's "Train loss" and the saved filename's `TrainL{...}` describe the composed objective while `ValL{...}` is plain MSE. This is acceptable (the filename's selection-relevant field is `ValHR`, and Stage B doesn't save sweep models anyway — §2e), but add a one-line comment at the filename construction so nobody later "fixes" ValL to match. The *recomputed properties* `loss_train`/`loss_val` (L1061–1069) are automatically clean: they call `self.loss_criterion(...)` on restored-best-weights predictions — this is what the harness records.

### 1e. Subclass threading

`LSTMPredictor.__init__` (L1411) and `TransformerPredictor.__init__` (L1628): add `lambda_dir: float = 0.0, weight_decay: float = 0.0` to both signatures (next to `initial_lr`) and forward them in both `super().__init__(...)` calls (L1450–1468 for LSTM). Both subclasses share `run_training`, so nothing else changes. The sweep only exercises LSTM (production is LSTM-only; the Transformer is gated behind the R3 audit), but the threading must be symmetric or the base-class defaults silently mask a missing kwarg.

### Verification (§1) — see also §7

1. **λ=0 identity (regression tripwire):** `DirectionalWeightedMSELoss(lambda_dir=0)(p, t)` returns *exactly* `WeightedMSELoss()(p, t)` (same float, `torch.equal` on the scalars) for random `p, t`. And `NNPredictor.train_loss_criterion is NNPredictor.loss_criterion` when `lambda_dir == 0` (identity, not just equality — guarantees the λ=0 code path is byte-for-byte the pre-Stage-B path).
2. **Pinned numbers** (no step weights, `target_scale=100`):
   - Agreement: `p = full((2,1), 1.02)`, `t = full((2,1), 1.01)` → penalty 0 → loss == plain MSE == `((0.01)·100)² = 1.0`.
   - Disagreement: `p = full((2,1), 0.99)`, `t = full((2,1), 1.01)` → MSE `= (0.02·100)² = 4.0`; penalty `= relu(−(−1)·(+1)) = 1.0`; with `lambda_dir=0.5` total `= 4.5`. Assert exactly.
   - Naive: `p = ones` → penalty term contributes 0 for any target (pins the "naive is not penalised" property).
3. **Naive diagnostics uncontaminated:** instantiate two c1 predictors on the same series with `lambda_dir=0` and `lambda_dir=3.0` (no training needed) — `naive_loss_val` must be identical floats. Grep `run_training` to confirm the only `train_loss_criterion` consumer is the `is_training=True` call.
4. **weight_decay reaches the optimiser:** cheapest structural check — temporarily assert inside `run_training` that `optimiser.param_groups[0]['weight_decay'] == self.weight_decay`, run one tiny training, remove the assert. Behavioural check: train a tiny predictor 30 epochs with `weight_decay=0.0` vs `1.0` (absurdly strong, deliberately); the sum of parameter absolute values must be markedly smaller in the second run.
5. **Training-side composition fires:** one c1 epoch with `lambda_dir=1.0` — training-epoch loss scalar must exceed a `lambda_dir=0` run's first-epoch loss on the same seed (penalty is non-negative and additive), while the validation-epoch scalar stays in the plain-MSE range.

---

## 2. Harness: extend `predictor_parametrisation_loop` in place

### 2a. Reuse decision — extend, don't wrap, don't rewrite

`predictor_parametrisation_loop` (predictors.py L2298–2356) already does the core job: it partitions its kwargs into grid axes (values that are `list`s) and constants, iterates `product(*grid_params.values())`, constructs `predictor_class(**model_kwargs)` per config (training fires in the constructor via `n_train_epochs`), and collects `loss_train/loss_val/hit_rate_train/hit_rate_val` into a sortable DataFrame. Because §1 makes `lambda_dir` and `weight_decay` constructor kwargs, **the new loss axes sweep through the existing mechanism with zero loop changes** — that alone settles reuse-vs-rewrite.

A wrapper is the wrong shape for the remaining gaps: crash-safe persistence, per-config error capture, and extra recorded metrics all live *inside* the per-config loop body — a wrapper would have to reimplement the loop to add them. So: extend the function in place, backwards-compatibly (all new parameters defaulted to current behaviour).

Two pre-existing traps the coding agent must know (behaviour of the *current* code, keep in mind when testing):
- **Grid detection is `isinstance(v, list)`** (L2313). A `tuple` is a constant; a `list` is an axis. So constants like `forecast_step_loss_weight_range` must be passed as tuples, and `price_series` (a `pd.Series`) is safely constant. Document this in the docstring — passing `forecast_step_loss_weight_range=[1, 0.7]` would silently sweep two scalar "configs" `1` and `0.7` and crash downstream.
- **Sweeping RW/FH requires `preset_type=None`.** `NNPredictor.__init__` L694–718: when `preset_type` is given, the inline preset dict **overrides** `rolling_window_size`/`forecast_horizon` kwargs entirely. Geometry sweeps must therefore pass no `preset_type` and instead supply the category's frame explicitly: `sampling_rate_minutes` (60 / 840 / 4200), `daily_prediction_hour=16`, `predict_before_daily_prediction_hour=True`. (For SR ≥ 60 the `predict_before` flag is inert — `create_rolling_window_view` L608–611 masks on `hour == 16` regardless — but pass it anyway for consistency with the presets.)

### 2b. New signature

```python
def predictor_parametrisation_loop(predictor_class: NNPredictor,
                                   evaluate_hit_rate=False,
                                   n_train_epochs: int = 50,
                                   early_stopping_patience: int = 15,
                                   sort_metric: Literal['Train Loss', 'Val Loss', 'Train HR', 'Val HR'] = None,
                                   print_progress: bool = True,
                                   # --- Stage B additions (all defaulted to legacy behaviour): ---
                                   n_repeats: int = 1,                  # seed repeats per config
                                   base_seed: int = None,               # torch/numpy seeding; None = no seeding (legacy)
                                   results_csv_path: Union[Path, str] = None,   # incremental crash-safe persistence
                                   record_naive_baseline: bool = True,  # naive/always-up baseline columns
                                   evaluate_train_metrics: bool = True, # False skips predictions_train (halves eval cost)
                                   catch_errors: bool = True,           # failed config -> error row, not crash
                                   **param_grid_and_constants):
```

### 2c. Loop-body changes

Per config (and per repeat `r` in `range(n_repeats)`):

1. **Seeding:** if `base_seed is not None`: `torch.manual_seed(base_seed + r)` and `np.random.seed(base_seed + r)` immediately before constructing the predictor. (Grep confirms **no seeding exists anywhere in `src/`** today — run-to-run variance is currently uncontrolled; this is what makes d-category rankings reproducible at all.) Record the seed in the row.
2. **Timing:** wrap construction+training in `time.perf_counter()`; record `Runtime s`.
3. **Error capture:** when `catch_errors`, wrap the construct-train-evaluate block in `try/except Exception as e` and on failure append a row with the config params, `Error=repr(e)`, and NaNs for all metrics, then `continue`. The realistic failure is `ValueError` from `create_train_validation_split` ("gap consumed the entire training set") for large RW+FH on the d-series — a multi-hour sweep must not die at config 37 of 72.
4. **Metric extraction** — all coerced to `float(...)` when appending (**pre-existing wart:** `hit_rate_train` returns `.item()` but `hit_rate_val` (L1077–1079) returns a live tensor; `loss_train`/`loss_val`/`naive_loss_val` return tensors too — without coercion the result frame holds `object` columns of tensors and the CSV serialises `tensor(0.5432)` strings):
   - `Train Loss`, `Train HR` — only when `evaluate_train_metrics` (skipping avoids the ~2,300-sample batch-1 `predictions_train` pass, the dominant fixed cost for b/c configs);
   - `Val Loss`, `Val HR` — as today (recomputed properties on restored best weights, plain criterion → **automatically uncontaminated by `lambda_dir`**, see §1d.5);
   - when `record_naive_baseline`: `Naive Val Loss` (= `temp_model.naive_loss_val`), `Val Loss vs Naive` (= Val Loss / Naive Val Loss — the cross-FH-comparable form, since absolute loss grows with horizon), `Naive Val HR` (near-0 by construction, recorded for completeness), **`Always-Up Val HR`** (= `float(np.mean(temp_model.Y_val[:, -1] > 1.0))`) and **`Pred-Up Share`** (= `float(np.mean(temp_model.predictions_val[:, -1] > 1.0))`) — the drift/collapse diagnostics from §0.2;
   - `Val HR SE` = `sqrt(hr·(1−hr)/n_val)`;
   - bookkeeping: `n Train Samples` (`len(temp_model.X_train)`), `n Val Samples`, `Val Start`/`Val End` (`Y_dates_val[0, -1]` / `Y_dates_val[-1, -1]` — the val block's calendar span shifts slightly as RW/FH change under a fixed fractional split; recording it lets a human spot regime-composition drift between configs, which Stage B tolerates and Stage C resolves), `Best Epoch` (`temp_model.best_epoch`, §1d.4), `Epochs Ran` (`temp_model.n_train_epochs`), `Seed`, `Repeat`, `Runtime s`, `Error` (empty on success).
5. **Incremental persistence:** if `results_csv_path` is set, append each completed row to the CSV immediately (`DataFrame([row]).to_csv(path, mode='a', header=not path.exists(), index=False)`). Additionally, write the **scalar** constants once to a JSON sidecar (`results_csv_path.with_suffix('.constants.json')`) — skip non-serialisable constants (`pd.Series`, `Path`) but record their `repr` truncated; this makes every sweep CSV self-describing months later.
6. `sort_metric` handling, column assembly, and the returned frame stay as today (new columns appended after the existing ones so any existing notebook consumers keep working).

### 2d. `run_stage_b_sweep` driver — thin, next to the loop

Add to the same "Predictor parametrisation auxiliary functions" section a small per-category convenience that encodes the fixed frame so sweep invocations (from a notebook or `python -c`) can't misconfigure it:

```python
STAGE_B_CATEGORY_FRAME = {
    #        sampling_rate_minutes, series attribute on StockPriceDataManager
    'b': (60,          'b_interp_prices'),
    'c': (60 * 14,     'c_interp_prices'),
    'd': (60 * 14 * 5, 'd_interp_prices'),
}

def run_stage_b_sweep(category: Literal['b', 'c', 'd'], data_manager: StockPriceDataManager,
                      results_csv_path: Union[Path, str],
                      n_train_epochs: int = 60, early_stopping_patience: int = 10,
                      n_repeats: int = 1, base_seed: int = 0,
                      **grid_and_constants) -> pd.DataFrame:
    """Stage B sweep wrapper: fixes the category frame (sampling rate, prediction hour, series),
    forces hit-rate + naive-baseline recording, and forwards grids/constants to
    predictor_parametrisation_loop. Pass lists to sweep, scalars/tuples as constants.
    Never pass model_save_directory (sweep models are throwaway -- see agenda §2e)."""
    sr, series_attr = STAGE_B_CATEGORY_FRAME[category]
    if 'model_save_directory' in grid_and_constants:
        raise ValueError("Stage B sweep models must not be saved (PredictorManager would rank/deploy them).")
    return predictor_parametrisation_loop(
        LSTMPredictor, evaluate_hit_rate=True, sort_metric='Val HR',
        n_train_epochs=n_train_epochs, early_stopping_patience=early_stopping_patience,
        n_repeats=n_repeats, base_seed=base_seed, results_csv_path=results_csv_path,
        record_naive_baseline=True, catch_errors=True,
        sampling_rate_minutes=sr, daily_prediction_hour=16,
        predict_before_daily_prediction_hour=True,
        price_series=getattr(data_manager, series_attr),
        **grid_and_constants)
```

Do **not** wire anything into `workflow.py`'s `function_schedule` or `request_map` — Stage B is a manually-run offline study, like Phase 2's quarterly walk-forward. Results CSVs go to a new `output/stage_b_sweeps/` directory (matches the `output/` convention for analysis artifacts; create it in the driver with `mkdir(parents=True, exist_ok=True)`).

### 2e. Two guard rails about saved models (one is a latent crash bug — fix it)

1. **Sweep models are never saved.** The loop never sets `model_save_directory`, so `run_training` skips `save_model_file` — keep it that way (the driver's explicit `raise` above). Reason beyond tidiness: `workflow.py` L89 scans `data/saved_models/` recursively and ranks by filename `ValHR`; a sweep model landing there could be **deployed**.
2. **FLAG — latent bug in `PredictorManager.add_predictor` (L1920), fix defensively as part of Stage B.** For a `.pt` file whose `SR/RW/FH` match no preset, `_infer_preset_type` (L2285) returns `None`, and L1945–1951 then calls `inferred_preset_type.lower()` → `AttributeError`. Today no such files exist; Stage B makes them likely (anyone hand-saving a promising sweep model "just to keep it" would **crash `workflow.py` at import time**, since `pred_manager` is built at module level). Fix: after inference, `if inferred_preset_type is None: print(f"Skipping {file_name}: SR/RW/FH match no known preset."); return`. Three lines, protects production, and is a prerequisite for the eventual Stage-C/D outcome anyway (when presets are redefined, *old* models' RW/FH will stop matching and would hit the same crash — see §6b).

### Verification (§2)

1. **Smoke run:** `run_stage_b_sweep('c', dm, csv_path, n_train_epochs=3, rolling_window_size=[10, 15], forecast_horizon=3, lambda_dir=0.0, weight_decay=0.0)` → returns a 2-row frame; CSV exists with all §2c columns; `.constants.json` sidecar exists; every metric column has dtype `float64` (not `object` — the tensor-coercion check).
2. **Error-row path:** include an impossible geometry, e.g. `rolling_window_size=[15, 10000]` — the second config must produce a row with a populated `Error` column and NaN metrics, and the loop must continue to completion.
3. **Seed determinism:** run the same 1-config sweep twice with `base_seed=42`, `n_train_epochs=5` — `Val Loss` identical to ~1e-6 (CPU LSTM training is deterministic under fixed seeds; if `torch.compile` introduces nondeterminism on this machine, document the observed delta rather than asserting exact equality).
4. **Uncontamination:** two 1-config sweeps differing only in `lambda_dir` (0 vs 3.0), same seed — `Naive Val Loss` columns identical; `Val Loss` is plain MSE in both (should be same order of magnitude, not λ-inflated).
5. **Legacy compatibility:** call the loop exactly as an old notebook would (no new kwargs) — behaviour and columns unchanged apart from the appended new columns.
6. **`preset_type` trap tripwire:** assert in the smoke run that `n Train Samples` *changes* between RW=10 and RW=15 rows (if a `preset_type` accidentally leaks into the kwargs, RW is overridden and the counts would be identical).

---

## 3. Sweep design per category

### 3a. Axes and grids

All sweeps: LSTM only, `dropout=0.3` (class default — deliberately not an axis; see §6), `batch_size=32`, `n_train_epochs=60`, `early_stopping_patience=10` (Stage A best epochs were ≤ 37, so 60 with patience 10 cannot truncate anything real; patience 10 matches the production fine-tune convention rather than the class-default 30, saving ~20 wasted epochs per run), `validation_split=0.2`.

**Geometry grids** (RW/FH in *rows* of the category's series: hours for b, days for c, weeks for d). Incumbents are marked — every incumbent geometry is a grid point, so Stage A's configurations are re-measured under identical harness conditions and serve as the reference rows:

| Category | RW grid | FH grid | Configs |
|---|---|---|---|
| b (hourly; 14 rows = 1 trading day) | 28, **42**ᵇ¹, 56, **70**ᵇ², 98, 140 (= 2, 3, 4, 5, 7, 10 days) | 7, **14**ᵇ¹ᵇ², 28 (= ½, 1, 2 days) | 18 |
| c (daily) | 8, **15**ᶜ¹, 25, **40**ᶜ², 60, 90 | 2, **3**ᶜ¹, **5**ᶜ², 8 | 24 |
| d (weekly) | 8, **16**ᵈ¹, **24**ᵈ², 36, **48**ᵈ³, 64 | 1, **2**ᵈ¹, **3**ᵈ², **6**ᵈ³ | 24 |

Grid-width rationale: each RW grid spans roughly ×5 around the incumbents (down to windows short enough to test "is most of the window dead weight?" and up to windows long enough to test "is the model context-starved?"), on an approximately geometric spacing — wide enough to *reject* the current values, which is the point; a ±20% grid would only ever re-confirm them. FH grids extend one step below and above the incumbent range; note that changing FH changes the *product semantics* (what horizon the RL environment's "potential" refers to), so FH candidates that win must be flagged in the shortlist for a deliberate human decision, not silently adopted.

Data-cost guard (why the grids stop where they do): sample count ≈ (rows − RW − FH) with the Phase-1 gap costing a further RW+FH *samples*. Worst cells: d RW64+FH6 → ~521 samples − 104 val − 70 gap → ~347 train (fine); b RW140+FH28 → gap 168 samples ≈ 8 months discarded (fine at ~2,900 samples; the split guard raises if anyone pushes further). No grid cell can trigger the `train_end <= 0` ValueError on the current ~11.7y history — but the harness catches it anyway (§2c.3).

**Loss-design grids:**

- `lambda_dir` ∈ {0.0, 0.5, 1.0, 3.0}. With the §1b scaling, the penalty term is commensurate with the MSE: typical scaled target moves are |t·100−100| ≈ √naive-loss ≈ 1.4 (c1) to 4 (d3), and *timid* predictions make the realised penalty much smaller than its ceiling — so λ up to 3 is "strong encouragement", not domination. λ=0 is the control and must always be in the grid (it is also the exact pre-Stage-B code path, §1c).
- `weight_decay` ∈ {0.0, 1e-4, 1e-3}. Decades apart on purpose: at ≤60 epochs, 1e-5 is indistinguishable from 0 and would waste a third of the axis. 1e-3 is the "strong regularisation" probe, most interesting for the data-starved d-category.

**Architecture grid** (B3 only): `hidden_lstm_layer_size` ∈ {32, 64, 128} × `n_lstm_layers` ∈ {2, 3, 4}, plus **one 256×4 spot-check per category** — that is the pre-Phase-1 production architecture, and Stage B should answer explicitly whether abandoning it for the 64×3 default cost anything (nobody ever compared them under an honest split).

### 3b. Why a full cross-product is intractable (the numbers)

Full cross per category = geometry × loss × architecture ≈ 24 × 12 × 9 ≈ **2,600 runs**. Using the §0 scaling law, a c-category run averages ~1.5–4 min (train + eval overhead), b ~5–12 min, d ~1 min. The c-category alone would be ~4–7 days of compute; b would be weeks. Not happening on a laptop CPU — hence the staged search below, which lands at **~350 runs ≈ 3 overnight sessions total**.

### 3c. Staged order: B1 (loss) → B2 (geometry) → B3 (architecture + guards)

**B1 — loss knobs at incumbent geometry, default architecture.**
Grid: λ × wd = 4 × 3 = 12 configs, run on four representative presets: **b1, c1, d1, d3** (d gets two: d1 is the mildest worse-than-naive case, d3 the pathological one — both must inform the d-category choice; c2/b2/d2 add cost, not information, at this stage). d-presets: `n_repeats=3` (±4.8pp SE demands it); b1/c1: single seed.
Cost: b1 12 × ~6.5 min ≈ 1.3h · c1 12 × ~2.5 min ≈ 0.5h · d 12 × 2 presets × 3 seeds × ~1 min ≈ 1.2h → **≈ 3h**.
Output: per-category defaults **(λ\*, wd\*)** — chosen by the §4 criteria, with the d-category choice requiring agreement in direction between d1 and d3 (if they disagree, prefer d1's winner and note the conflict: d3's metrics are the least trustworthy, per §0.2).

**B2 — geometry at (λ\*, wd\*), default architecture (64×3).**
Grids from §3a. d-category: `n_repeats=3` throughout; b/c: single seed (±2.1pp SE is tolerable for shortlisting, and B3 adds repeats for finalists).
Cost: b 18 × ~7 min ≈ 2h · c 24 × ~3 min ≈ 1.2h · d 24 × 3 × ~1 min ≈ 1.2h → **≈ 4.5h**.
Output: **top-3 geometries per category** (by §4 ranking) + the incumbent geometries (kept even if outranked — they are the Stage-A baseline and Phase 2's calibration anchor).

**B3 — architecture × shortlisted geometries, plus guards.**
Per category: 3 geometries × 9 architecture cells (the 64×3 cell is already measured in B2 — 8 new each) + one 256×4 spot-check on the best geometry + **λ-guard**: the top geometry re-run at λ=0 (2 runs incl. a wd\*-only cell) to confirm the B1 loss choice didn't distort the geometry ranking (§3d, risk 1). Finalists (top ~3 overall per category) additionally get `n_repeats=3` for b/c (d already has repeats everywhere).
Cost: hidden² dominates — a 128-hidden b run is ~4× a 64-hidden one (~25–45 min); the b 256×4 spot-check alone is ~1–1.5h. Estimated: b ≈ 6–8h (overnight) · c ≈ 2h · d ≈ 2h → **≈ one long overnight + change**.

Operational note: these are laptop-CPU runs; use `caffeinate` (macOS) or an equivalent to prevent sleep, run categories sequentially (torch already parallelises across cores within a run — concurrent sweeps would contend), and rely on §2c.5's incremental CSVs to make any interruption resumable by pruning already-done configs from the grid.

### 3d. Why this order (contamination analysis — the prompt-level question)

Every staged search risks a bad held-fixed default corrupting an earlier stage's conclusion. The ordering above minimises the *expected* damage:

1. **Loss before geometry** — the non-obvious call, so here is the full argument. The alternative (geometry first, under plain MSE) directly re-runs the failure mode Stage A exposed: under a timidity-rewarding objective, many geometries collapse toward the mean and produce statistically indistinguishable val losses (b1 vs naive: 0.18% apart) and hit-rates dominated by init noise — the geometry sweep would then be *ranking noise*. The directional term exists precisely to spread configurations apart on the property we rank by. Additionally, B1 is the *cheap* stage (12 configs at fixed geometry) while B2 is the big one — you want the expensive sweep run once, under the best available objective. The residual risk — (λ\*, wd\*) tuned at incumbent geometry misranks distant geometries — is bounded by two facts: (a) the ranking metric (val hit-rate) is computed identically regardless of the training objective, so λ can only change *which model gets trained*, not *how it is scored*; and (b) B3's λ-guard re-checks the winner at λ=0. If the guard flips the winner-vs-incumbent ordering, that is a red-flag finding to surface, not silently absorb.
2. **Geometry before architecture.** Geometry determines the dataset itself (sample counts, gap size, val-block span) and shows the largest observed effect size (d1 vs d3: 13.5pp hit-rate at identical architecture); architecture at this scale is secondary (the 64×3 default and the old 256×4 both converged historically to similar-looking behaviour — under the *leaky* pipeline, admittedly, which is why B3 still checks). Also pure economics: architecture is the hidden²-expensive axis; crossing it with 3 geometries instead of 24 is an 8× saving exactly where runs are slowest. Residual risk: a geometry outside the top-3 that only shines at 128 hidden goes undetected. Accepted and documented — that interaction (more context exploitable by more capacity) is second-order, and Stage C's fold validation would have to re-run it anyway.
3. **Held-fixed defaults are the incumbents, not novelties.** B1 runs at the *current* RW/FH — the one configuration Stage A already characterised — so B1's λ effect sizes have a known-baseline interpretation ("does the directional term fix d1's worse-than-naive loss *at the geometry where we observed it*?").

### 3e. Concrete invocations (normative for grids; illustrative for style)

```python
from src.pipeline.preprocessing import StockPriceDataManager
from src.pipeline.predictors import run_stage_b_sweep
# data_manager = StockPriceDataManager(...)   # as workflow.py builds it (download dirs etc.)

OUT = Path('output/stage_b_sweeps')

# --- B1 (example: c1 representative) ---
run_stage_b_sweep('c', data_manager, OUT / filemgmt.file_title('Stage B1 c1 loss sweep', '.csv'),
                  rolling_window_size=15, forecast_horizon=3,          # incumbent c1 geometry (constants)
                  lambda_dir=[0.0, 0.5, 1.0, 3.0], weight_decay=[0.0, 1e-4, 1e-3])

# --- B2 (example: c category; LAMBDA_C / WD_C from B1's ranked results) ---
run_stage_b_sweep('c', data_manager, OUT / filemgmt.file_title('Stage B2 c geometry sweep', '.csv'),
                  rolling_window_size=[8, 15, 25, 40, 60, 90], forecast_horizon=[2, 3, 5, 8],
                  lambda_dir=LAMBDA_C, weight_decay=WD_C)

# --- B3 (example: c category; GEO_C = top-3 (RW, FH) from B2) ---
for rw, fh in GEO_C:
    run_stage_b_sweep('c', data_manager, OUT / filemgmt.file_title(f'Stage B3 c RW{rw} FH{fh} arch sweep', '.csv'),
                      rolling_window_size=rw, forecast_horizon=fh,
                      hidden_lstm_layer_size=[32, 64, 128], n_lstm_layers=[2, 3, 4],
                      lambda_dir=LAMBDA_C, weight_decay=WD_C)
```

(d-category calls add `n_repeats=3`. The b-category B1 call uses `rolling_window_size=42, forecast_horizon=14`.)

---

## 4. Ranking and shortlist criteria

Per configuration (averaging over repeats where present, with across-repeat std reported alongside):

1. **Primary: honest val hit-rate — as *edge*, not raw.** Define `HR edge = Val HR − max(Always-Up Val HR, 1 − Always-Up Val HR)`: the margin over the best constant-direction predictor on that exact val block. This single change de-fangs the d3-style drift mirage (§0.2): a collapsed always-up model scores edge ≈ 0 regardless of how impressive its raw hit-rate looks. Rank by edge; report raw HR next to it.
2. **Significance gate, SE-aware:** a config is *shortlist-eligible* only if `HR edge ≥ 1·SE` (SE = `Val HR SE`, ×1/√repeats when averaged), and marked **strong** if `≥ 2·SE`. Calibration reality-check against Stage A: b/c SE ≈ 2.1pp, so b1's 53.8% raw (edge unknown until always-up is measured) sits near the 1–2 SE boundary — expect few "strong" configs; that is honest, not a failure. Do not tighten the gate to 2 SE for eligibility: Stage C's multi-fold evidence is the real significance filter, and over-filtering on one split throws away candidates Stage C could have vindicated.
3. **Secondary context: `Val Loss vs Naive`** (< 1.0 wanted; it is the cross-FH-comparable loss form). Not a hard filter — §0.1 established that a genuinely skilled-but-timid model can sit at ≈1.0 — but a config that *wins on edge while losing badly on loss-vs-naive* (say > 1.05) earns a "magnitude-unreliable" note in the shortlist: its direction may be usable, its predicted magnitudes are not, which matters to the agent's leverage-selection logic downstream.
4. **Collapse diagnostic:** `Pred-Up Share` outside [0.15, 0.85] → flag "direction-collapsed". Collapsed configs are shortlist-ineligible even if edge sneaks past 1 SE (their edge is fragile — it inverts the moment the regime does).
5. **Convergence sanity:** `Best Epoch ≤ 2` (echoes of d3's best-epoch-4) → flag; the model barely trained, and its metrics are near-init noise.
6. **Diversity preference for the shortlist, not just top-k:** categories currently field 2–3 presets whose *point* is complementary horizons/windows. When assembling the per-category shortlist of **3–5 configurations**, prefer the best config per distinct geometry neighbourhood over five adjacent RW values of one winner (e.g. if RW=25/FH=3 wins, its RW=15 neighbour adds less than a strong RW=60/FH=5 entrant). Redundancy is formally Stage E's job — this is just avoiding a degenerate shortlist that gives Stage E nothing to choose between.
7. **Always include the incumbent(s)** as explicitly-labelled reference rows in the shortlist, whether or not they rank — Stage C must be able to answer "did the sweep's winner *beat the incumbent* across folds?", which requires the incumbent to be carried forward.

---

## 5. Output format and handoff artifact

1. **Raw results:** one CSV per sweep invocation in `output/stage_b_sweeps/` (filemgmt-dated names as in §3e), each with its `.constants.json` sidecar. These are the audit trail; never overwritten (the dated `file_title` naming guarantees it).
2. **Shortlist artifact:** a single human-edited markdown file at repo root, `STAGE_B_SHORTLIST.md`, produced after B3 review — one table per category:

   | rank | RW | FH | hidden | layers | λ_dir | wd | Val HR (±SE) | HR edge | Loss vs Naive | Pred-Up | Best Epoch | flags | source CSV |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|

   plus, per category: the (λ\*, wd\*) decision from B1 with one sentence of justification, the incumbent reference rows, and any red flags from §3d's λ-guard or §4's diagnostics. This file is the **input contract for Stage C**: Stage C's walk-forward harness (Phase 2 item 1.5) takes each row's constructor kwargs verbatim (`rolling_window_size, forecast_horizon, hidden_lstm_layer_size, n_lstm_layers, lambda_dir, weight_decay` — all constructor-level by §1's design, which is why Stage C needs no new plumbing to evaluate them).
3. **No new `PredictorManager` tracking.** Its dict/filename-based tracking exists to select *deployable* models; Stage B produces no deployable models (§2e). Extending it to track sweep results would couple an offline study to the production selection path for zero benefit. The CSVs are the tracking.
4. **No `.pt` files.** If, after Stage C/D, a configuration is promoted, it gets trained for real via `train_fresh_predictors` (predictors.py L2180) under whatever preset definition is then decided — Stage B checkpoints are throwaway by design (different seeds/epoch budgets than a production bootstrap anyway).

---

## 6. Explicit non-goals (and one ripple analysis for later)

### 6a. Not in Stage B

- **Phase 2 item 1.5 (walk-forward harness):** Stage B evaluates on Phase 1's single honest chronological split only. Fold-robustness is Stage C, which consumes this agenda's shortlist.
- **Phase 2 item 2.1 (two-stage pretrain + fine-tune)** and the weekly-flow rework: untouched. Sweeps are fresh-init single-stage trainings.
- **Phase 2 item 2.2 §3a–3e (recency-weighting plumbing):** no `TimeSeriesDataset.sample_weights`, no 3-tuple batches, no `run_epoch` signature changes, no `RecencyWeightedMSELoss`. §1a proves Stage B's loss knobs don't need any of it; building it here would create exactly the Phase-2 dependency this stage was sequenced to avoid.
- **§3f item 3 (difficulty-aware reweighting):** explicitly excluded from the sweep grid — §3f itself gates it behind fold-variance validation ("do not ship this on a single honest split"), and Stage B *is* a single honest split. It becomes a Stage-C-era experiment.
- **Transformer sweeps:** production is LSTM-only; the Transformer carries the known `use_start_token=False` slicing bug and is gated behind the R3 audit. (The §1 parameters are still threaded through `TransformerPredictor` for signature symmetry.)
- **Dropout / batch size / LR axes:** held at defaults (0.3 / 32 / 1e-3). Adding them triples B3; if B3's train-vs-val gaps suggest dropout matters, note it for a follow-up, don't extend the grid mid-flight.
- **Changing `preset_type_dict` or any production configuration.** Stage B *measures*; the decision to redefine presets belongs after Stage C/D. See below for what that decision will touch.

### 6b. Ripple analysis: what redefining a preset will eventually touch (informational — do NOT do now)

Grounded in the greps for this agenda, so the eventual implementer starts with the map:
- `preset_type_dict` exists in **two places** that must stay in sync: inline in `NNPredictor.__init__` (predictors.py L702–716) and as an attribute in `PredictorManager.__init__` (L1868–1876). A redefinition edits both (or, better, finally hoists one shared module-level constant).
- **Old saved models become orphans that crash the manager** (until §2e.2's defensive fix lands — one more reason it's in Stage B's scope): their filename `SR/RW/FH` no longer match any preset, `_infer_preset_type` returns `None`, and pre-fix `add_predictor` raises during `workflow.py`'s module-level `pred_manager` construction. A preset redefinition therefore requires the same archive-and-bootstrap cycle as Phase 1 §7 (`data/saved_models_pre_*` sibling + `train_fresh_predictors`).
- `workflow.py` consumes preset *names* (`predictors_to_include` from `private/env_configuration.txt` L107–110, per-preset chatbot toggles L620–643, default tuples in `fine_tune_predictors`/`back_test_predictors`): if names (b1, c1, …) are kept and only their RW/FH meanings change, no workflow code changes — but the runtime config and any live models must be refreshed in one sitting (Phase 1 §7's continuity warning applies verbatim).
- **Phase 2's calibration constants** are all functions of RW/FH: the split gap, walk-forward fold sample counts (its §0 table), `FINETUNE_WINDOW_DAYS_PER_CATEGORY`, and the `'auto'` recency half-life. This dependency is *why Stage B runs first* — implementing Phase 2 against geometry that Stage B then invalidates would force a recalibration of all of it.

---

## 7. Cross-cutting verification (after §1 + §2 land, before B1 starts)

1. **End-to-end pin at λ=0:** re-run the c1 incumbent through the harness (`run_stage_b_sweep('c', ..., rolling_window_size=15, forecast_horizon=3, lambda_dir=0.0, weight_decay=0.0, n_train_epochs=60, base_seed=<any>)`) and compare against Stage A's c1 row (val loss ≈ 2.05, naive ≈ 2.068, HR ≈ 54%). Exact reproduction is impossible (Stage A was unseeded), but same ballpark on all three numbers confirms the harness measures the same quantity Stage A did. A large discrepancy (e.g. HR ~50% or loss ~2× off) means the harness constructs a different dataset than the preset path — check the `preset_type=None` frame kwargs first (§2a trap 2).
2. **Naive-baseline invariance across λ:** in B1's result CSVs, `Naive Val Loss` and `Always-Up Val HR` must be *constant within each preset's block* (same val set regardless of loss knobs; seeded repeats included). Any variation = a leak of training config into evaluation — stop and investigate.
3. **Drift-mirage check on d3 (hypothesis test from §0.2):** the incumbent d3 row should show `Pred-Up Share` near 1.0 and `HR edge` near 0 if the drift-collapse reading of Stage A's 69.4% is right. Either outcome is a finding: confirmed → Stage A's d3 number is retired as a skill claim; refuted → d3 has real conditional skill and its shortlist standing rises.
4. **Leakage tripwires stay green** (Phase 1 §8's properties, spot-checked on one sweep-constructed predictor per category with non-incumbent geometry): `X[:, -1] == 1.0` exactly; `Y_dates_train[-1][-1] < X_dates_val[0][0]`; `split_data()` deterministic.
5. **Budget calibration:** after B1's first preset block, compare actual `Runtime s` against §0's scaling-law estimates; if reality is > 2× the estimate, re-plan B2/B3 grid sizes *before* launching them (shrink the b-category architecture grid first — it dominates).
6. **Expectation-setting for the operator** (echoing Phase 1 §8.3): most configs will cluster within ~1–2 SE of each other; a sweep whose winner beats the incumbent by 1pp is a *normal* outcome, and "no config meaningfully beats the incumbents" is itself a valid, valuable Stage B result — it would green-light Phase 2 on the current presets with the loss knobs as the only carry-over.

---
---

# The Validation Hierarchy (standalone reference)

Five stages between "a model trained" and "a preset earns its place in production". Each stage kills a distinct failure mode; none substitutes for another. Requested this session as a one-page reference; lives here alongside Stage B's detail.

**Stage A — Honest single-split baseline. Status: DONE.** The Phase-1 bootstrap run: fresh-init default-architecture LSTMs for all 7 presets on the full history, evaluated on the fixed chronological split with an overlap gap, against the naive no-change baseline. It killed the *leakage* failure mode (the old ~97%-window-overlap random split inflated every historical metric) and produced this project's first trustworthy numbers (§0 table): hit-rates 54–69% with val losses at or below-parity with naive — exposing the MSE-timidity pathology and the untested status of every preset's geometry. Stage A says nothing about whether *other* configurations would be better; that is deliberate.

**Stage B — Configuration sweep on the honest split. Status: THIS DOCUMENT.** Systematic per-category sweep over window size, forecast horizon, architecture size, and loss design (directional penalty, weight decay), ranked primarily by hit-rate edge over constant-direction baselines with SE-aware gates. It kills the *never-validated-defaults* failure mode: the current RW/FH values and the 64×3 architecture predate the honest pipeline and may be relics of leaky evaluation. Output: a shortlist of 3–5 candidate configurations per category plus incumbent references (`STAGE_B_SHORTLIST.md`) — explicitly *not* a final decision, because one split can be lucky.

**Stage C — Fold-robustness of the shortlist. Status: BLOCKED on Phase 2 item 1.5 (walk-forward harness).** Re-evaluates every shortlisted configuration across multiple expanding-window folds (~8 six-month folds for b/c, ~4 twelve-month folds for d) and ranks by fold-mean *and* fold-to-fold variance. It kills the *lucky-split* failure mode: a config that won Stage B on one 2.3-year val block may owe its edge to one regime. Stage B's constructor-level knob design means the harness can evaluate shortlist rows without new plumbing. High fold dispersion is a finding (regime sensitivity), not just noise.

**Stage D — Economic viability after costs. Status: BLOCKED on Phase 2 item 2.4 (transaction-cost evaluation).** Filters Stage C survivors by whether their fold hit-rates clear the *break-even hit-rate* `p* = (Lo + C)/(W + Lo)` under the real cost stack (0.1%/side commission, empirical leverage-dependent issuer premium from the scraped portfolios, financing drag, KO-touch probability). It kills the *statistically-real-but-untradeable* failure mode: a 53% hit-rate config can be genuinely skilled and still lose money at the leverage and horizon it would actually be traded at. Output: per-config, per-leverage edge-after-costs — the single most decision-relevant table for what gets deployed.

**Stage E — Redundancy and diversification audit. Status: ONGOING (no dedicated tooling yet).** Among the survivors within a category, checks whether each retained variant adds information the others lack — e.g. are b1 (42h) and b2 (70h), whose Stage-A metrics are near-identical (53.8% vs 53.9%, losses within 0.1%), materially decorrelated in *when* they are right, or is one just compute and complexity cost? Concretely: correlation of per-sample hit/miss indicators and of predicted-move signs on shared val samples. It kills the *portfolio-bloat* failure mode: every redundant preset costs weekly fine-tune time, monitoring surface, and agent observation-space size. No blocker — it can be run on any stage's per-sample predictions — but it is only *decisive* on Stage C's fold predictions, so it runs continuously and concludes last.

Sequencing logic in one line: A gave honest numbers → B finds candidate configs (before Phase 2 calibrates against geometry B might change) → C confirms them across regimes (needs Phase 2's harness) → D confirms they pay for themselves (needs Phase 2's cost model) → E prunes the survivors into a lean production set.
