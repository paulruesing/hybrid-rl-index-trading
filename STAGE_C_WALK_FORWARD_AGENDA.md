# Stage C Walk-Forward Validation Agenda — hybrid-rl-index-trading

Elaborated by Fable (planning pass, 2026-07-09) for direct handoff to a coding agent. Companion to
`STAGE_B_VALIDATION_AGENDA.md` (whose "Validation Hierarchy" defines Stage C's role),
`B1PRIME_VALIDATION_AND_B2_DESIGN.md` (whose B2 sweep produced the shortlist evaluated here),
`DIRECTION_SIGNAL_INVESTIGATION.md` (whose F1 collapse finding dictates the per-fold diagnostics), and
`PHASE2_IMPLEMENTATION_AGENDA.md` §1 (the original item-1.5 walk-forward spec, which this document
**adapts and supersedes for the Stage C run** — that spec predates the direction-signal investigation
and the B1′/B2 sweeps, so its `FoldResult`, fold-construction mechanism, and default scope are all
revised below; its fold scheme and gap rule are retained).

**Scope:** implement the walk-forward fold harness in the existing `src/pipeline/evaluation.py` and run
it on the exact B2 shortlist (one candidate geometry per surviving category, plus all incumbent
presets as reference rows). Output: per-fold and aggregated CSVs answering, per category, "did the B2
winner beat the incumbent *across regimes*, without collapsing in any fold?" This kills the
*lucky-split* failure mode. It is explicitly **not** the full Phase 2 item-1.5 production-baseline run
(all presets, bounds file, drift wiring) — see §11 non-goals.

All paths relative to repo root. Line numbers refer to the files as of this writing (`predictors.py`
~3,180 lines); navigate by symbol name once they drift.

Key files:
- `src/pipeline/evaluation.py` — existing module (direction metrics: `direction_auc`, `auc_se`,
  `balanced_accuracy`, `transition_masks`, `subgroup_direction_report`). Its docstring already
  reserves it as the walk-forward harness's home ("these functions are the per-fold metrics that
  harness will call"). **All new Stage C code lands here.**
- `src/pipeline/predictors.py` — `NNPredictor.__init__` (L735: `validation_split=0.2` L749,
  `n_train_epochs=None` L758 "if set to some number, trains upon initialisation"),
  `LSTMPredictor.__init__` (L1779; **trains synchronously at the end of `__init__` when
  `n_train_epochs` is not None**, L1862–1867), `validation_split` setter (L1004, re-splits),
  `split_data` (L1448: `gap_size=RW+FH` L1468), `prediction_std_ratio_val` (L1376),
  `predictor_parametrisation_loop` (L2710: row assembly/column names to stay consistent with),
  `run_stage_b_sweep` (L2954), `STAGE_B_CATEGORY_FRAME` (L2946), `STAGE_B_INCUMBENTS` (L2979),
  `STAGE_B_CONFIG_KEYS` (L2989), `rank_stage_b_results` (L2994).
- `src/pipeline/preprocessing.py` — `create_train_validation_split` (L640: `n_val = int(n *
  validation_split)` L685 — **truncating**, load-bearing for §3c's rounding trick).
- `output/stage_b_sweeps/` — the B1′/B2/dropout CSVs this agenda's candidate set and cost anchors are
  measured from.

---

## 0. Ground truth: what Stage B concluded and what Stage C must now answer

### 0a. The B2 verdict (inputs to this run — do not re-derive, but do re-verify nothing drifted)

From `B1PRIME_VALIDATION_AND_B2_DESIGN.md` plus the B2 result CSVs
(`output/stage_b_sweeps/2026-07-07 22_19_04 Stage B2 {c,d} geometry sweep.csv` and the two
`2026-07-08 * dropout sweep *.csv` re-checks):

- **b-category: excluded.** No b1/b2 cell in either representation ever left the collapse tripwire
  (max Pred Std Ratio ≈ 0.05 across the whole B1′ investigation). b is not in Stage C.
- **d candidate:** `rolling_window_size=24, forecast_horizon=6, input_representation='returns',
  lambda_cls=0.0, dropout=0.0` — Dir AUC **0.635** (eff. SE ≈ 0.024, 5 repeats), Pred Std Ratio
  ≈ 0.29 (no collapse flags). The dedicated dropout re-sweep (0.0–0.5 at this geometry, cap 80)
  confirmed no dropout value beats 0.0 by a meaningful margin (best alternative 0.642 at 0.1 —
  within noise).
- **c candidate:** `rolling_window_size=90, forecast_horizon=8, input_representation='returns',
  lambda_cls=0.0, dropout=0.0` — Dir AUC **0.594** (eff. SE ≈ 0.0135, 3 repeats), Pred Std Ratio
  ≈ 0.18 (no collapse flags). Same dropout-sweep conclusion (best alternative 0.605 at 0.2,
  within ~1 SE — 0.0 stands on default-to-simplest).
- **Incumbent references** (Stage B agenda §4.7: incumbents are always carried forward so Stage C can
  answer "did the winner beat the incumbent across folds?"): `c1` (RW15/FH3), `c2` (RW40/FH5),
  `d1` (RW16/FH2), `d2` (RW24/FH3), `d3` (RW48/FH6) — all natively `input_representation='ratio'`
  in `preset_type_dict`. Representation decision in §6.
- **Known caveat to carry (B1′ §1.4.3):** the collapsed ratio incumbents post Dir AUC 0.59–0.65 on d
  from constant-emitter *micro*-variation. Stage C's fold evidence is exactly what decides whether
  that latent micro-signal or the returns models' honest variance is the more stable ranking signal.

### 0b. Expectations (so nobody misreads the output)

Per F3's literature calibration, the honest ceiling here is fold-mean Dir AUC in the low 0.5x–low
0.6x with visible fold dispersion. Likely outcomes, all respectable: (a) the winner holds ≥ 0.55
fold-mean with no collapsed folds and beats the incumbent's micro-AUC → promote-candidate for Stage D;
(b) the winner's single-split AUC was one lucky regime (high dispersion, some folds ≈ 0.5) → finding:
regime sensitivity, no promotion; (c) the collapsed incumbents' micro-AUC is as stable across folds as
the winner's honest AUC → finding: the representation case is unproven and Stage D's cost lens decides.
Raw hit-rate will vary strongly across folds because the fold base rates vary (the ~2022 fold contains
a genuine down-market) — that is the point, and why every fold records its own `Always-Up` share.

### 0c. Data density and fold arithmetic, recomputed for the new geometries

Interpolated history: 2014-10-23 → 2026-06-18 (~11.65y; latest files in
`data/interpolated_prices_dax/`). One sample per trading day (c, ~253/y) or per week (d, ~52/y);
sample count ≈ rows − (RW + FH); the split gap costs a further RW + FH *samples*.

Fold scheme (retained from the Phase 2 spec §1b, re-checked below): **expanding/anchored window**,
evaluation span = last ~4 years, **c: 8 folds × 182-day val windows (~126 samples each), d: 4 folds ×
365-day val windows (~52 samples each)**, gap = `rolling_window_size + forecast_horizon` sample rows
(Phase 1's rule — inserted automatically by `split_data`, nothing to plumb). Both categories cover the
same ~4-year calendar span (8 × 182d ≈ 4 × 365d ≈ 1,458d), so c and d fold boundaries are comparable.

Recomputed per-config arithmetic (fold 0 = oldest; RW90 is far larger than any c geometry the old
spec's table considered, so this check is not optional):

| Config | RW+FH (gap) | fold-0 series | fold-0 n_train | last-fold n_train | n_val/fold |
|---|---|---|---|---|---|
| c cand RW90/FH8 | 98 | ~8.2y ≈ 2,065 rows | ~1,743 | ~2,618 | ~126 |
| c1 RW15/FH3 | 18 | ″ | ~1,903 | ~2,778 | ~126 |
| c2 RW40/FH5 | 45 | ″ | ~1,849 | ~2,724 | ~126 |
| d cand RW24/FH6 | 30 | ~8.65y ≈ 451 rows | ~339 | ~497 | ~52 |
| d1 RW16/FH2 | 18 | ″ | ~363 | ~521 | ~52 |
| d2 RW24/FH3 | 27 | ″ | ~345 | ~503 | ~52 |
| d3 RW48/FH6 | 54 | ″ | ~291 | ~449 | ~52 |

Conclusions: (i) the old spec's fold counts/windows remain sound — even the worst cell (d3, fold 0,
~291 train samples) is comfortably above the `<50` guard, and c-RW90's fold-0 ~1,743 train samples is
within 10% of c1's; (ii) RW90's gap (98 samples ≈ 4.6 calendar months discarded per fold) is the one
materially new cost — acceptable, but record it (`train_end` vs `val_start` in each `FoldResult` makes
it visible); (iii) "first fold trains on ~7.7 years comfortably" still holds (~7.2y of train span for
c-RW90 after val+gap). Do not extend the evaluation span further back (earlier folds would train on
<6y; 2014–2019 is already inside every fold's training set).

---

## 1. Location and the import-cycle rule (checked, not assumed)

All Stage C code goes into **`src/pipeline/evaluation.py`** — planned since the direction-signal work
(module docstring). No new module, no naming conflict.

**Import direction (verified):** `predictors.py` L26 does `import src.pipeline.evaluation as
evaluation` at module level (consumed by `dir_auc_val`, the sweep loop's diagnostics, etc.).
`evaluation.py` currently imports only numpy. Therefore the harness **must not import
`predictors.py` (or torch, or `preprocessing.py`) at module level** — a module-level
`from src.pipeline.predictors import LSTMPredictor` would fail whenever `predictors` is imported
first (its L26 import returns the partially-initialised `evaluation` module; fine for the existing
attribute-access-at-call-time pattern, fatal for a `from`-import back into a module still executing).

Rule for the coding agent:
- Module level in `evaluation.py`: `numpy` (already), plus `pandas`, `dataclasses`, `json`, `time`,
  `pathlib` — none of these cycle.
- **Lazy (function-level) imports** inside `walk_forward_validate` / `run_stage_c_validation`:
  `torch` (seeding only) and `from src.pipeline.predictors import LSTMPredictor,
  TransformerPredictor, STAGE_B_CATEGORY_FRAME, STAGE_B_INCUMBENTS, STAGE_B_CONFIG_KEYS`.
  This also keeps `evaluation.py` cheap to import (the existing `tests/test_evaluation.py` and the
  sweep-loop consumers pay no torch/predictors cost).
- `evaluation.py` must still never import `workflow.py` (module-level side effects, `private/` reads).

Verification of the rule: `python -c "import src.pipeline.evaluation"` and
`python -c "import src.pipeline.predictors"` both succeed cold, and `pytest tests/test_evaluation.py`
passes unchanged, after the harness lands.

---

## 2. `FoldResult` — the adapted per-fold record (delta over the Phase 2 §1c sketch)

The old sketch recorded only `loss_val / hit_rate_val / naive_loss_val / final_step_mse`. Post-F1 that
is insufficient: **a fold that shows a good hit-rate but is a collapsed constant emitter riding that
fold's drift must be detectable per fold** — a collapse appearing in 1 of 4 folds is precisely the
regime sensitivity Stage C exists to catch. New normative dataclass (signatures normative, field order
free):

```python
# evaluation.py
from dataclasses import dataclass, field

COLLAPSE_PSR_THRESHOLD = 0.1   # F1 tripwire; same constant the sweep flags use


@dataclass
class FoldResult:
    fold: int                       # 0-based, oldest first
    seed: int                       # None if unseeded (discouraged)
    # boundaries (all realised, read back from the trained predictor, not the intended targets):
    train_end: 'pd.Timestamp'       # Y_dates_train[-1, -1] -- last target date any training sample sees
    val_start: 'pd.Timestamp'       # X_dates_val[0, 0]     -- first val input date
    val_end: 'pd.Timestamp'         # Y_dates_val[-1, -1]
    n_train: int
    n_val: int
    # legacy metrics (kept from the Phase 2 sketch; loss on the plain criterion, restored best weights):
    loss_val: float
    hit_rate_val: float
    naive_loss_val: float
    final_step_mse: float           # mean(((pred[:,-1] - Y[:,-1]) * 100)**2) -- future 2.3 consumer
    # base-rate context + edge (Stage B §4.1 -- fold base rates differ, esp. the 2022 fold):
    always_up_val: float            # mean(Y_val[:, -1] > 1)
    hr_edge_val: float              # hit_rate_val - max(always_up_val, 1 - always_up_val)
    # direction diagnostics (DIRECTION_SIGNAL_INVESTIGATION.md §2-§3 -- the delta over the old sketch):
    dir_auc: float                  # evaluation.direction_auc(predictor.direction_scores_val, ...)
    dir_auc_se: float               # evaluation.auc_se(...)
    bal_acc: float                  # evaluation.balanced_accuracy(...)
    pred_std_ratio: float           # predictor.prediction_std_ratio_val -- REUSE the property
                                    # (std(pred[:,-1]) / std(Y_val[:,-1]), NaN-guarded), do NOT
                                    # reimplement the formula here
    pred_up_share: float            # mean(predictions_val[:, -1] > 1.0) -- same definition as the
                                    # sweep loop's 'Pred-Up Share' column (predictors.py L2880)
    collapsed: bool                 # pred_std_ratio < COLLAPSE_PSR_THRESHOLD
    # training bookkeeping:
    n_epochs_ran: int
    best_epoch: int
    runtime_s: float
    # arrays kept for Stage D (cost eval) and Stage E (per-sample decorrelation) -- both consume
    # exactly these fold predictions per the Validation Hierarchy; persisted via §5's .npz option:
    predictions_val: 'np.ndarray' = field(repr=False, default=None)
    targets_val: 'np.ndarray' = field(repr=False, default=None)
    reference_prices_val: 'np.ndarray' = field(repr=False, default=None)
```

Notes:
- `dir_auc` uses `predictor.direction_scores_val` (the decoupling seam — regression move today, raw
  logit if a `lambda_cls>0` config is ever folded), so the harness needs no per-model-type branching.
- `pred_std_ratio` and `pred_up_share` deliberately reuse the exact definitions already in
  `predictors.py` (`prediction_std_ratio_val` property L1376; `Pred-Up Share` in the sweep loop
  L2880) — one formula, three consumers, no drift.
- The old sketch's `predictions_val`-family fields survive with the same rationale (Stage D input).

---

## 3. `walk_forward_validate` — signature, fold scheme, and the two-pass construction

### 3a. Signature (normative)

```python
def walk_forward_validate(config: dict,                       # constructor kwargs for one candidate row:
                                                              #   the STAGE_B_CONFIG_KEYS verbatim
                                                              #   (rolling_window_size, forecast_horizon,
                                                              #   hidden_lstm_layer_size, n_lstm_layers,
                                                              #   lambda_dir, weight_decay, lambda_cls,
                                                              #   class_balanced, dropout,
                                                              #   input_representation)
                          category: str,                      # 'c' | 'd' -- fixes frame + fold defaults
                          price_series: 'pd.Series',          # full interp series for the category
                          architecture: str = 'LSTM',         # 'LSTM' | 'Transformer' (symmetry only;
                                                              #   Transformer stays R3-gated, do not run)
                          n_folds: int = None,                # default: 8 for c, 4 for d
                          val_window_days: int = None,        # default: 182 for c, 365 for d
                          n_train_epochs: int = None,         # default: 60 for c, 80 for d (B2 §2.1 --
                                                              #   d-returns best epochs reached 49)
                          early_stopping_patience: int = 10,
                          seed: int = None,                   # torch+numpy seed applied before EACH fold's
                                                              #   pass-2 construction (repeats live in the
                                                              #   driver, one call per seed)
                          training_procedure: callable = None,# forward-compat hook (Phase 2 items 2.1/2.2):
                                                              #   None => fresh single-stage training (the
                                                              #   ONLY implemented behaviour now); when set,
                                                              #   construct with n_train_epochs=None and call
                                                              #   training_procedure(predictor, fold_series)
                          verbose: bool = True) -> list:      # list[FoldResult], oldest fold first
```

Fold-independence rule (unchanged from the old spec): every fold trains from fresh random init — never
warm-start fold k+1 from fold k, or fold-to-fold variance (the quantity Stage C measures) is
suppressed.

Early-stopping caveat (state in the docstring, carried from the old spec §1c): each fold's val block
serves both early-stopping/checkpoint selection and the fold's reported OOS metric. Mildly optimistic,
but it matches production behaviour (weekly fine-tune early-stops on its chronological tail); a nested
train/early-stop/test split would cut d folds (~52 samples) a third way — rejected.

### 3b. Fold boundaries

```python
val_window = pd.Timedelta(days=val_window_days)
series_end = price_series.index.max()
# fold k (0-based, oldest first):
val_end_k   = series_end - (n_folds - 1 - k) * val_window
val_start_k = val_end_k - val_window                 # intended calendar window (val_start_k, val_end_k]
fold_series = price_series[price_series.index <= val_end_k]
```

Val-membership definition: a sample belongs to fold k's val block iff its **final target date**
(`Y_dates[:, -1]`) falls in `(val_start_k, val_end_k]`. Contiguity/non-overlap across folds follows by
construction; §10 asserts it against realised dates anyway.

### 3c. The two-pass construction (the part a coding agent must not get wrong)

**Why the old spec's mechanism is broken:** Phase 2 §1c step 2 said "instantiate the predictor …
and set `predictor.validation_split = n_val / n` *before* training". But `LSTMPredictor.__init__`
(L1862–1867) **trains synchronously inside `__init__`** whenever `n_train_epochs` is not None — with
whatever `validation_split` the constructor received. There is no window to "instantiate then override
before training". Post-construction mutation of a trained predictor is also against every existing
call-site's pattern (construct-with-full-kwargs). Resolution: **two-pass construction.**

```python
# inside walk_forward_validate, per fold k (body illustrative, mechanism normative):
from src.pipeline.predictors import LSTMPredictor, TransformerPredictor, STAGE_B_CATEGORY_FRAME
import torch

predictor_cls = {'LSTM': LSTMPredictor, 'Transformer': TransformerPredictor}[architecture]
sr, _ = STAGE_B_CATEGORY_FRAME[category]
frame_kwargs = dict(sampling_rate_minutes=sr, daily_prediction_hour=16,
                    predict_before_daily_prediction_hour=True)
# NB: no preset_type is ever passed -- a preset would override RW/FH entirely (sweep-loop trap 2a).
# NB: model_save_directory stays at its default None -- fold models are throwaway and must never land
#     where PredictorManager could rank/deploy them.

# ---- PASS 1: probe (no training; n_train_epochs=None skips the auto-train branch) ----
probe = predictor_cls(price_series=fold_series, n_train_epochs=None, verbose=False,
                      **frame_kwargs, **config)          # same window/horizon/representation kwargs
n = len(probe.X)                                          # triggers prepare_data (milliseconds)
final_target_dates = pd.to_datetime(probe.Y_dates[:, -1])
n_val = int((final_target_dates > val_start_k).sum())     # samples resolving inside the val window
if n_val == 0:
    raise ValueError(f"fold {k}: no samples resolve after {val_start_k}")
# create_train_validation_split computes n_val = int(n * validation_split) -- TRUNCATING (L685).
# n_val / n can float-truncate to n_val - 1; the half-sample bump makes int() land exactly on n_val:
split_fraction = (n_val + 0.5) / n
del probe                                                 # discard -- the probe never trains

# ---- PASS 2: real fold predictor (training fires inside __init__, on the correct split) ----
if seed is not None:
    torch.manual_seed(seed); np.random.seed(seed)
predictor = predictor_cls(price_series=fold_series,
                          validation_split=split_fraction,
                          n_train_epochs=n_train_epochs if training_procedure is None else None,
                          early_stopping_patience=early_stopping_patience,
                          verbose=False,
                          **frame_kwargs, **config)
if training_procedure is not None:
    training_procedure(predictor, fold_series)            # 2.1/2.2 hook -- NOT implemented this pass

# ---- hard tripwires, always on (not only in tests) ----
assert len(predictor.X) == n, "probe and real fold disagree on sample count"
assert len(predictor.X_val) == n_val, "rounding trick failed -- check create_train_validation_split"
assert predictor.Y_dates_train[-1][-1] < predictor.X_dates_val[0][0], "train/val leakage"
```

Then record the `FoldResult` from post-training properties (`loss_val`, `hit_rate_val`,
`naive_loss_val`, `dir_auc_val` / `direction_scores_val` + `evaluation` metrics, `prediction_std_ratio_val`,
`predictions_val`, `Y_val`, `X_reference_prices_val`, `best_epoch`, `n_train_epochs`), coercing tensors
with `float(...)` exactly as `predictor_parametrisation_loop` does (L2865+ — tensor-poisoning wart).

Why the probe is trustworthy: pass 1 and pass 2 receive identical data-shaping kwargs
(`price_series`, frame, RW/FH, `input_representation`), and `prepare_data` is deterministic — so
`len(X)`, `Y_dates` are bit-identical across passes (assert #1 enforces it). The probe never touches
torch RNG (no training, no weight init consumed downstream — the pass-2 seed is applied *after* the
probe is discarded, so probe construction cannot perturb the seeded run).

Truncation beats index plumbing for the same reasons as the old spec §1c: every fold sees exactly what
a model trained at that date would have seen (windowing, gap, split recomputed on the truncated
series), and zero new parameters thread through `NNPredictor`/`create_train_validation_split`. The
per-fold `prepare_data` cost is milliseconds; the probe adds one more — negligible.

Structure the per-fold body as a pure function `_run_fold(fold_spec) -> FoldResult` so it can later be
dispatched to a `multiprocessing.Pool`; do **not** implement the pool now (torch already parallelises
across cores within a run).

---

## 4. `aggregate_folds` — fold statistics with collapse propagation

```python
def aggregate_folds(fold_results: list) -> dict:
    """Aggregate FoldResults for ONE config. Accepts multiple seeds per fold index: seed-repeats are
    averaged within each fold first, then statistics are taken ACROSS folds -- so 'fold std' measures
    regime dispersion, not seed noise (which is reported separately as seed_spread)."""
```

Normative output keys (values illustrative):

```python
{
  'n_folds': 8, 'n_runs': 16,                       # runs = folds x seeds
  # per-fold lists (seed-averaged, oldest first) -- raw values are signal, always surfaced:
  'fold_hit_rates': [...], 'fold_hr_edges': [...], 'fold_dir_aucs': [...],
  'fold_pred_std_ratios': [...], 'fold_always_up': [...],
  'fold_boundaries': [(train_end, val_start, val_end), ...],
  # across-fold stats (ddof=1):
  'hit_rate_mean': ..., 'hit_rate_std': ...,
  'hr_edge_mean': ..., 'hr_edge_std': ...,
  'dir_auc_mean': ..., 'dir_auc_std': ..., 'dir_auc_min_fold': ...,
  'loss_val_mean': ..., 'naive_loss_val_mean': ...,
  'final_step_mse_mean': ..., 'final_step_mse_std': ...,
  # seed noise, kept apart from fold dispersion (mean over folds of the across-seed std):
  'seed_spread_dir_auc': ..., 'seed_spread_hit_rate': ...,
  # collapse propagation -- the load-bearing delta:
  'collapsed_folds': [3],                            # fold indices where seed-mean PSR < 0.1
  'collapsed_fold_flags': [False, False, False, True, ...],   # per fold, aligned with the lists above
  'n_collapsed_folds': 1,
}
```

**Collapse rule (verbatim requirement):** no fold's `pred_std_ratio` may be silently ignored — a fold
with `pred_std_ratio < 0.1` is a collapsed fold and must be flagged in the output, not just averaged
in. Concretely: `collapsed_folds`/`n_collapsed_folds` are mandatory keys, the driver prints a loud
per-config warning line whenever `n_collapsed_folds > 0`, and the summary CSV carries the flag column
(§7). A config's `dir_auc_mean` is still computed over *all* folds (comparability), but a flagged
config is promotion-ineligible without explicit human sign-off. For the ratio incumbents, *every* fold
is expected to be collapsed (F1) — that is not an error; it is the honest description of the
production status quo the winner must beat (their fold hit-rate ≈ fold always-up share, HR edge ≈ 0).

No `save_walk_forward_baseline` / `load_latest_baseline` / bounds file in this pass — those belong to
Phase 2 item 2.3, out of scope (§11). The CSVs below are the persistence.

---

## 5. Driver: `run_stage_c_validation` + the exact candidate set

### 5a. Candidate set (normative — this is the run's scope, NOT "all presets")

Module-level constant in `evaluation.py` (pure data, no imports needed). Every value that is a
Stage B config key is spelled out so the rows are self-describing (B2's §2.3 lesson):

```python
STAGE_C_COMMON = dict(lambda_dir=0.0, weight_decay=0.0, lambda_cls=0.0, class_balanced=True,
                      hidden_lstm_layer_size=64, n_lstm_layers=3)

STAGE_C_CANDIDATES = {
    # --- B2 winners (the shortlist under test) ---
    'c_b2_winner':  dict(category='c', role='candidate', rolling_window_size=90, forecast_horizon=8,
                         input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
    'd_b2_winner':  dict(category='d', role='candidate', rolling_window_size=24, forecast_horizon=6,
                         input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
    # --- incumbents, native/production representation (the normative reference rows) ---
    'c1_incumbent': dict(category='c', role='incumbent', rolling_window_size=15, forecast_horizon=3,
                         input_representation='ratio', dropout=0.3, **STAGE_C_COMMON),
    'c2_incumbent': dict(category='c', role='incumbent', rolling_window_size=40, forecast_horizon=5,
                         input_representation='ratio', dropout=0.3, **STAGE_C_COMMON),
    'd1_incumbent': dict(category='d', role='incumbent', rolling_window_size=16, forecast_horizon=2,
                         input_representation='ratio', dropout=0.3, **STAGE_C_COMMON),
    'd2_incumbent': dict(category='d', role='incumbent', rolling_window_size=24, forecast_horizon=3,
                         input_representation='ratio', dropout=0.3, **STAGE_C_COMMON),
    'd3_incumbent': dict(category='d', role='incumbent', rolling_window_size=48, forecast_horizon=6,
                         input_representation='ratio', dropout=0.3, **STAGE_C_COMMON),
    # --- attribution arm (recommended, see §6; role='attribution', never promoted directly) ---
    # each incumbent geometry repeated with input_representation='returns', dropout=0.0
}
```

Incumbent `dropout=0.3` is the class default the presets actually train with in production — the
reference row must describe production, not the sweep's dropout choice. Geometry incumbency should be
cross-checked against `STAGE_B_INCUMBENTS` at driver start (cheap assert, catches preset drift).

### 5b. Driver signature and outputs

```python
def run_stage_c_validation(data_manager,                      # StockPriceDataManager (typed loosely to
                                                              #   keep the module import-light)
                           results_csv_path,                  # per-run rows, incremental/crash-safe
                           candidates: dict = None,            # default: STAGE_C_CANDIDATES; pass a
                                                              #   different dict to override scope
                           n_repeats_by_category: dict = None, # default {'c': 2, 'd': 3} (see §8)
                           base_seed: int = 0,
                           save_fold_predictions: bool = True, # one .npz per candidate next to the CSV
                                                              #   (Stage D/E consume fold predictions)
                           **walk_forward_overrides) -> 'tuple[pd.DataFrame, pd.DataFrame]':
    """Returns (per_run_frame, summary_frame). Writes:
       - <results_csv_path>:                one row per (candidate, fold, seed), appended incrementally
       - <results_csv_path stem>_summary.csv: one row per candidate, from aggregate_folds
       - <results_csv_path>.constants.json: sidecar (harness settings + candidate dict), B2 pattern
       - <stem>_<candidate>.npz:            fold predictions/targets/reference prices (if enabled)
    """
```

Behaviour: per candidate, resolve `price_series = getattr(data_manager,
STAGE_B_CATEGORY_FRAME[category][1])`, then for `r in range(n_repeats)`: call
`walk_forward_validate(..., seed=base_seed + r)` and append one CSV row per `FoldResult`
immediately (crash-safe, same `_write_incremental` discipline as the sweep loop — reuse column names
where they already exist: `Val Loss`, `Val HR`, `Naive Val Loss`, `Always-Up Val HR`,
`Pred-Up Share`, `Dir AUC`, `Dir AUC SE`, `Bal Acc`, `Pred Std Ratio`, `Best Epoch`, `Epochs Ran`,
`Runtime s`, `Error`, `n Train Samples`, `n Val Samples`, `Val Start`, `Val End`, `Seed`; new columns:
`Candidate`, `Role`, `Category`, `Fold`, `Train End`, `HR Edge`, `Final-Step MSE`, `Collapsed`, plus
all `STAGE_B_CONFIG_KEYS` values verbatim). Wrap each candidate in `try/except` → error rows, loop
continues (a multi-hour run must not die at candidate 5 of 12). Seeds are **paired** across candidates
and folds (`base_seed + r` everywhere) — seed becomes a blocking factor, reducing noise in the paired
winner-vs-incumbent differences.

Results directory: `output/stage_c_walk_forward/` (new, created by the driver; matches the
`output/stage_b_sweeps/` convention). **No `workflow.py` path constant, no schedule/request-map
wiring** — this is a manually-run offline study, invoked from a script/notebook with the
`StockPriceDataManager` built by copying `workflow.py`'s constructor kwargs verbatim, exactly like the
B2 invocation (`B1PRIME_VALIDATION_AND_B2_DESIGN.md` §2.4). One invocation per CSV path (fresh
timestamped `filemgmt.file_title('Stage C walk-forward', '.csv')` name).

```python
# run_stage_c.py -- illustrative invocation (run from repo root in rl_env, caffeinate -i)
from pathlib import Path
from src.pipeline.preprocessing import StockPriceDataManager
from src.pipeline.evaluation import run_stage_c_validation
import src.utils.file_management as filemgmt

data_manager = StockPriceDataManager(...)   # copy workflow.py L75-83 kwargs verbatim
OUT = Path('output/stage_c_walk_forward')
per_run, summary = run_stage_c_validation(
    data_manager, OUT / filemgmt.file_title('Stage C walk-forward', '.csv'))
print(summary.to_string())
```

---

## 6. Incumbent representation: 'ratio' only, or also 'returns'? (decision + reasoning)

**Recommendation: both — but with distinct, non-interchangeable roles.**

1. **Native 'ratio' rows are mandatory and normative.** The question Stage C must answer is "should
   production switch from the incumbent to the winner?", and production's incumbents run 'ratio' with
   dropout 0.3. Only ratio rows describe what deployment would actually do; the promotion comparison
   (§7) is winner-vs-*ratio*-incumbent. They also settle the B1′ §1.4.3 caveat with fold-level
   evidence: is the collapsed emitters' Dir-AUC micro-variation (0.59–0.65 on d, single split) stable
   across regimes, or was it itself a lucky-split artifact?
2. **'returns' incumbent rows (attribution arm) are recommended, cheap, and explicitly informational.**
   Without them, if `c_b2_winner` (RW90, returns) beats `c1` (RW15, ratio), the result confounds
   geometry and representation — "would returns alone, at the incumbent geometry, have sufficed?"
   stays unanswered across folds (B2 answered it only on the single split). The whole arm costs
   ~25 min (§9). Guard rail: attribution rows carry `role='attribution'` and are **never
   promotion candidates** — they are neither what production runs nor what B2 shortlisted; if one
   outshines the B2 winner across folds, that is a red-flag finding that re-opens B2's shortlist
   (surface it, don't silently adopt — same convention as Stage B §3d's λ-guard).

Not recommended: running the winners in 'ratio' as a fourth arm — B2 already measured those cells
(c RW90/FH8 ratio: Dir AUC 0.52, sub-tripwire; d RW24/FH6 ratio: collapsed micro-signal 0.65) and the
attribution question is answered more cleanly from the incumbent side; skipping it saves the single
most expensive redundant arm (another 8-fold RW90 chain).

---

## 7. Ranking and summary format (the human-facing deliverable)

The `_summary.csv` (one row per candidate) plus a short human-edited `STAGE_C_RESULTS.md` after
review. Summary columns, normative:

| Candidate | Role | Cat | Repr | RW | FH | Dir AUC fold-mean | Dir AUC fold-std | Dir AUC min-fold | seed-spread | HR fold-mean | HR fold-std | HR-edge fold-mean | collapsed folds | PSR fold-mean | per-fold AUCs (list) | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

Requirements:
1. **Fold-mean AND fold-to-fold std for both hit-rate and Dir AUC** — dispersion is a finding (regime
   sensitivity), never hidden behind a mean. The raw per-fold lists ship in the CSV and get printed.
2. **Collapse flags are first-class:** any candidate with `n_collapsed_folds > 0` shows the flagged
   fold indices in its row and triggers a printed warning. Expected pattern: ratio incumbents flagged
   in ~all folds (honest status quo); a *winner* flagged in any fold is promotion-blocking without
   human sign-off.
3. **The winner-vs-incumbent comparison, laid out explicitly** — because all configs within a category
   share identical fold calendar windows, use *paired per-fold differences*. Per (winner, incumbent)
   pair within each category:
   `Δ_k = dir_auc_winner,k − dir_auc_incumbent,k` (seed-averaged), reporting `mean(Δ)`, `std(Δ)`,
   and the sign count ("winner ahead in 6/8 folds"). Same for HR edge. Print a compact block per
   category, e.g.:

   ```
   c: c_b2_winner vs c1_incumbent   Dir AUC Δ = +0.041 ± 0.02 (ahead 7/8 folds)   HR edge Δ = +0.9pp (5/8)
      c_b2_winner vs c2_incumbent   ...
   ```
4. **Promotion guidance (encode as printed verdict, decision stays human):** a winner is a
   *promote-candidate for Stage D* only if (i) zero collapsed folds; (ii) paired Dir-AUC Δ vs every
   same-category ratio incumbent is positive in the majority of folds AND `mean(Δ) ≥ 1·` its paired
   SE (`std(Δ)/√n_folds`); (iii) `dir_auc_min_fold` ≥ 0.5 − 1·(per-fold AUC SE) — a fold genuinely
   below coin-flip is a regime hole to surface. With 8 (c) / 4 (d) folds these are coarse gates by
   design — Stage C produces evidence, not an automated decision.
5. **FH-semantics flag (carried from Stage B §3a):** both winners change forecast horizon
   (c: FH8 vs incumbents' 3/5; d cand FH6 matches d3 but not d1/d2). A promoted FH changes what the
   RL environment's "potential" means — flag in the summary for a deliberate human decision, never
   silently adopt.

---

## 8. Seed repeats per fold: yes — 2 for c, 3 for d (decision + justification)

Stage B used repeats to estimate seed variance at fixed data; Stage C's folds vary the data axis. The
question is whether repeats still add enough to justify cost. **They do, at small counts:**

- **Measured seed spread is the same order as the effects being resolved.** B2's across-seed Dir-AUC
  std: d ≈ 0.02–0.07 (typ. ~0.05), c ≈ 0.002–0.02. With 1 seed/fold and only 4 d-folds, a single
  unlucky init in one fold moves the fold-mean by ~0.012 and, worse, masquerades as regime
  sensitivity in the fold-std — the exact statistic Stage C exists to measure. Repeats let
  `aggregate_folds` separate within-fold seed spread from across-fold dispersion.
- **The cost is trivial here** (§9): the whole repeated core set is ~1h. This is not Stage B, where
  repeats multiplied a 350-run grid; it multiplies 12 configs × few folds.
- **Counts:** d gets 3 (seed noise largest, folds fewest, runs cheapest — seed-SE on the fold mean
  ≈ 0.05/√3 ≈ 0.03); c gets 2 (seed noise already ≤ per-fold AUC SE ≈ 0.024; the second seed is a
  cheap guard against one bad init in the expensive RW90 chain, not a precision play).
- Seeds are paired across candidates/folds (§5b), so repeats also tighten the paired Δ comparisons.

---

## 9. Cost estimate (from measured Stage B/B2 runtimes, fold-scaled)

Measured single-split anchors, pulled from the `Runtime s` columns of the actual CSVs (means over
non-error rows; caps: c 60 epochs, d 80):

| Frame | Source CSV | mean | max |
|---|---|---|---|
| c RW15 (B1′ c1) | `2026-07-07 09_44_45 … c1 sweep` | 24.4 s | 40.8 s |
| c RW40 (B2 c, all FH) | `2026-07-07 22_19_04 … c geometry` | 46.8 s | 128.2 s |
| c RW90 (B2 c, all FH) | ″ | 82.9 s | 148.3 s |
| c RW90/FH8 returns cell (B2) | ″ | 121.3 s | — |
| c RW90/FH8 returns (dropout re-sweep, dropout 0.0) | `2026-07-08 09_26_38 …` | 139.0 s | 235.7 s (any dropout) |
| d RW16 (B1′ d1) | `2026-07-07 09_55_09 …` | 4.6 s | 7.4 s |
| d RW24 (B2 d) | `2026-07-07 22_19_04 … d geometry` | 6.2 s | 17.0 s |
| d RW24/FH6 (dropout re-sweep) | `2026-07-08 09_21_21 …` | 8.3–13.7 s | 20.7 s |
| d RW48 (B1′ d3 / B2 d) | ″ | 9.5–14.9 s | 33.1 s |

**Fold scaling — do not multiply single-split runtime by fold count naively, and note it cuts both
ways:** fold cost ≈ single-split cost × (fold n_train / single-split n_train). Early folds train on
*less* data than the B2 runs (fold 0 ≈ 0.8×), but **later folds train on more** — the B2 split gave
20% of samples to validation, while a fold's val block is only ~126 (c) / ~52 (d) samples, so the last
fold's n_train is ≈ 1.2× the B2 run's (§0c table). Across an expanding 8- or 4-fold chain the factors
average ≈ 1.0, so **per-config cost ≈ n_folds × measured single-split runtime**, with the *last* folds
dominating.

Per-config chains (mean-based, ranges to max-based in parentheses):

| Config | folds × t | per seed | × seeds | total |
|---|---|---|---|---|
| c_b2_winner (RW90/FH8 ret) | 8 × ~130 s | ~17 min | × 2 | **~35 min** (worst ~55 min) |
| c1_incumbent (RW15) | 8 × ~20 s | ~2.7 min | × 2 | ~5.5 min |
| c2_incumbent (RW40) | 8 × ~47 s | ~6.3 min | × 2 | ~13 min |
| d_b2_winner (RW24/FH6 ret) | 4 × ~9 s | ~36 s | × 3 | ~2 min |
| d1 / d2 / d3 incumbents | 4 × 5/6/12 s | 20–48 s | × 3 | ~5 min all three |
| **Core set (7 configs)** | | | | **≈ 1.0 h (range 0.7–1.6 h)** |
| Attribution arm (5 incumbent geometries in returns) | c: 2 × ~9 min · d: 3 × ~2.5 min | | | **≈ +25 min** |

**Grand total ≈ 1.5 h (comfortably one evening even at max-anchors + smoke tests, `caffeinate`d,
sequential, crash-safe via incremental CSV).** Budget check after the first candidate completes:
if realised `Runtime s` exceeds the estimate by >2×, re-plan (drop the attribution arm first — it is
the only optional block).

---

## 10. Verification steps (for the implementer, before trusting any numbers)

1. **Fold-boundary tripwires, always on** (asserts inside the harness, §3c): per fold,
   `Y_dates_train[-1][-1] < X_dates_val[0][0]`; `len(X_val) == n_val` (rounding trick); probe/pass-2
   sample-count equality.
2. **Contiguous, non-overlapping val coverage:** fold k's intended `val_end` equals fold k+1's
   `val_start` (calendar, by construction), and — against *realised* dates — fold k+1's first val
   final-target date is strictly after fold k's last val final-target date. Assert both.
3. **Monotonic n_train:** strictly increasing across folds (expanding window); `n_val` ≈ 126 (c) /
   ≈ 52 (d) per fold, within a few samples.
4. **Collapse handling:** unit-test `aggregate_folds` with a synthetic list containing one fold at
   `pred_std_ratio = 0.05` — `collapsed_folds` must name it and the driver must print the warning.
   No fold's `pred_std_ratio` may be silently ignored: a fold with `pred_std_ratio < 0.1` is a
   collapsed fold and must be flagged in the output, not just averaged in.
5. **Smoke test (cheap, run first):** `walk_forward_validate` on the `c1_incumbent` config with
   `n_folds=2, n_train_epochs=5` — completes in ~1–2 min, returns 2 `FoldResult`s with all fields
   populated and float-typed (no live tensors); driver smoke: same config through
   `run_stage_c_validation` with a 2-fold override → per-run CSV, `_summary.csv`, sidecar, and `.npz`
   all exist and round-trip through `pd.read_csv`/`np.load`.
6. **Determinism:** re-run one fold with the same seed — `loss_val` identical to ~1e-6 (Stage B's
   seeding check, §2 verification 3).
7. **Leakage sanity:** raw fold hit-rates should scatter roughly 0.45–0.65 (fold base rates vary —
   the ~2022 fold's always-up share sits below 0.5), and HR edges near 0 ± a few pp. Any fold with
   raw HR > 0.7 or HR edge > +10pp is a leakage-regression suspect — investigate (check the
   truncation boundary and the gap actually applied) before celebrating.
8. **Expected-pattern checks on the real run:** ratio incumbents collapse in ~every fold
   (PSR ≈ 0.00–0.05, HR ≈ fold always-up share) — if an incumbent fold shows PSR > 0.1, something
   changed vs B1′/B2, investigate. Winners' fold PSR should sit near their B2 values (~0.2–0.3) in
   at least the late folds (whose train sets resemble B2's).
9. **Import hygiene:** `python -c "import src.pipeline.evaluation"` (fast, no torch),
   `python -c "import src.pipeline.predictors"`, and `pytest tests/test_evaluation.py` all pass.

---

## 11. Explicit non-goals (do not design or implement in this pass)

- **Phase 2 item 2.1 (two-stage pretrain/fine-tune):** not implemented. The `training_procedure`
  hook exists in the signature for forward-compatibility, but its only implemented behaviour is
  `None` → fresh single-stage training; **do not implement `two_stage_procedure_factory`.**
- **Phase 2 item 2.2 (recency-weighted loss):** untouched.
- **Phase 2 item 2.3 (drift monitoring / bounds file / chatbot alert):** no
  `save_walk_forward_baseline`, no `load_latest_baseline`, no bounds JSON, no alerting.
- **Phase 2 item 2.4 (transaction-cost evaluation):** not built here; the persisted fold predictions
  (`.npz`) are its future input, nothing more.
- **No changes to `workflow.py` at all** — no new path constants, no `WALK_FORWARD_BASELINES`
  directory, no `function_schedule` or `request_map` wiring.
- **No b-category runs** (never left collapse in any representation — B1′ §1.6; data quality gated on
  roadmap Phase 3.1 anyway).
- **No Transformer runs** (`architecture='Transformer'` threaded for signature symmetry only; R3-gated).
- **No production/preset changes:** `preset_type_dict` untouched; fold models never saved
  (`model_save_directory=None` throughout); nothing deploys from Stage C.
- **No Platt/probability calibration** (the §4f note that walk-forward fold predictions are what Platt
  would need remains a note — persisting them is this pass's only contribution to it).
- **No fold-level parallelism** (keep `_run_fold` pure so a Pool can be added later; don't add it now).

---

## 12. Order of operations (commit-sized steps)

1. `FoldResult` + `COLLAPSE_PSR_THRESHOLD` + `aggregate_folds` in `evaluation.py`, with unit tests in
   `tests/test_evaluation.py` (incl. §10.4's synthetic collapsed fold) — commit.
2. `walk_forward_validate` (two-pass construction, tripwire asserts, lazy imports) + §10.5's harness
   smoke test — commit.
3. `STAGE_C_CANDIDATES` + `run_stage_c_validation` (incremental CSV, summary, sidecar, `.npz`) + §10.5
   driver smoke + §10.6 determinism check — commit.
4. Full run (core set, then attribution arm) → CSVs in `output/stage_c_walk_forward/` (not commits).
5. Human review → `STAGE_C_RESULTS.md` with the §7 comparison blocks, collapse flags, FH-semantics
   decisions, and the Stage D go/no-go per category.
