# Volatility-Auxiliary-Head Agenda — implementing P3 of the architecture proposal

Elaborated 2026-07-17 for direct handoff to a coding agent. Design reference:
`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §4 (the "should we, and why" — not restated here; the one-line
mechanism: give the shared encoder a *reliably learnable* input-dependent gradient (anti-F1-atrophy),
which the BCE head could not provide because direction itself is ~nil-signal (F3)). Pattern donors:
`DIRECTION_SIGNAL_INVESTIGATION.md` §4 (the head/loss/threading pattern this mirrors) and
`TRANSFORMER_DIRECTION_HEAD_AGENDA.md` (rigor template). Prerequisite **already landed**: P1's
returns-space rollout-feedback fix (`d20ef6e`), validated paired + fold-checked; the target configs
below are the post-P1, architecture-sweep-updated candidates:

- **c**: RW90 / FH8, `'returns'`, LSTM 32×4, dropout 0, λ_cls 0
- **d**: RW56 / FH6, `'returns'`, LSTM 64×3, dropout 0, λ_cls 0

Scope: one small linear head on `LSTMModel`, one loss class in `pt_metrics.py`, constructor
threading, one numpy helper + one diagnostic property, sweep-harness key registration. LSTM-only at
the model level (§4b). `lambda_vol=0` (the default everywhere) stays byte-identical to current
behaviour. Signatures are normative, bodies illustrative; line numbers are as of this writing —
navigate by symbol once they drift.

---

## §1. The vol target: formula, placement, justification

### 1a. Formula (normative)

`Y` is **always ratio-space**, shape `(n, FH)`, regardless of `input_representation` — verified in
`NNPredictor.prepare_data` (predictors.py L1529–1585): the `'returns'` transform touches only
`self._X` (`np.diff(self._X, axis=1) * 100.0`, both the volume and single-feature branches);
`self._Y` passes through `normalise_windows` untouched afterwards. Each `Y[:, i]` is the price at
forecast step `i+1` divided by the window's own last observed price, which is exactly 1.0 by Phase-1
per-window normalisation — the same implicit step-0 anchor P1's feedback fix uses
(`LSTMModel.forward` L648: `(outputs[:, 0] - 1.0) * 100` at `i == 1`). Since `log(1.0) == 0`, the
per-sample step log-returns and vol target are:

```python
step_log_returns = np.diff(np.log(Y), axis=1, prepend=0.0)          # (n, FH); prepend=0.0 == log(anchor 1.0)
vol_target = np.log(step_log_returns.std(axis=1, ddof=0) + VOL_TARGET_EPS)   # (n,)
```

`FH` step log-returns per sample (`prepend` restores the column `diff` consumes), then **log of
their std** — the "log-std of the FH target-path steps" of proposal §4, literally. Zero new data
plumbing: derivable from `Y` alone, so no `prepare_data`, `TimeSeriesDataset`, split, or dataloader
change of any kind.

### 1b. Why log-std, plain MSE, and `eps` (decisions + reasoning)

- **Log transform:** raw std is positive, right-skewed (≈ lognormal — the standard stylized fact);
  its MSE would be dominated by the high-vol tail. `log(std)` is roughly symmetric/normal-ish, so
  **plain MSE on the log-std** is the appropriate loss — no NLL, no asymmetric loss (§7).
- **`VOL_TARGET_EPS = 1e-4` floor:** a window whose FH target ratios are all equal (possible in the
  interpolated c/d series across flat anchor stretches) has std exactly 0 → `log(0) = -inf`. The
  floor must be (i) below any *genuine* per-step std — daily/weekly step log-returns run ~0.005–0.03,
  so genuine stds are ≥ ~1e-3 and `+1e-4` perturbs their log by < 10% of the target's own spread —
  yet (ii) not so tiny that a floored degenerate sample becomes a huge-residual outlier:
  `log(1e-4) ≈ -9.2` sits ~4.6 below the ~-4.6 bulk (vs -13.8 for `eps=1e-6`), keeping one degenerate
  window's squared residual O(20), not O(80). Pinned as a module constant (§3), not a tunable.
- **No train-set-derived normalisation** (the `pos_weight` question): `pos_weight` exists to remove a
  *degenerate optimum* (constant-majority logit); plain MSE on a real-valued target has no such
  degeneracy — the head's own bias absorbs the unconditional mean `log-std` (~-4.6 for c daily steps,
  ~-3.9 for d weekly steps) within a few gradient steps, so centering by a train statistic buys
  nothing and adds state to a deliberately stateless loss. Scale is likewise already fine without a
  `target_scale`-style constant: cross-sample spread of log-std ("vol-of-vol") is ~0.3–0.6, so a
  mean-predicting head scores MSE_vol ≈ 0.1–0.4 — same order as BCE's 0.69, one order below c's
  scaled price MSE (~2) and d's (~7–17). Exactly as with λ_cls (pt_metrics scale note, Stage B §1b),
  the category-dependent relative strength is handled by **sweeping λ_vol per category ({1, 4})**,
  never by normalising inside the loss.
- **Guard:** `lambda_vol > 0` requires `forecast_horizon >= 2` (FH=1 ⇒ single log-return ⇒ std ≡ 0 ⇒
  a constant `log(eps)` target that silently trains an inert head). Raise `ValueError` in
  `train_loss_criterion` when violated. Both candidates are FH 8/6 — the guard is a trap-remover,
  not a limitation.

### 1c. Placement: torch inside the loss + numpy twin in `evaluation.py`

Canonical training-side computation happens **inside the loss's `forward`, from `targets`** — the
exact precedent of `DirectionBCEWeightedMSELoss` deriving `labels = targets[:, -1] > 1.0` in-loss
(pt_metrics.py L151). Keeps the loss stateless and needs no third dataset tensor. Torch expression
(must match §1a numerically; `unbiased=False` == `ddof=0`):

```python
log_y = torch.log(targets)
step_log_returns = torch.diff(log_y, dim=1, prepend=torch.zeros_like(log_y[:, :1]))
vol_target = torch.log(step_log_returns.std(dim=1, unbiased=False) + self.vol_eps)   # (B,)
```

A numpy twin `realized_vol_target(Y, eps=1e-4)` (§1a verbatim) goes into `evaluation.py` — needed by
the `vol_corr_val` diagnostic (§4.4) and the verification plan (§5.2). `evaluation.py` is numpy-only
by convention (no torch import), so the eps constant is **duplicated** (defined as
`pt_metrics.VOL_TARGET_EPS`, mirrored as the helper's default) with a cross-reference comment and a
pinned torch-vs-numpy equality test (§5.2) guarding the duplication.

---

## §2. `LSTMModel` changes (predictors.py L526–842)

1. **`__init__`:** new param `use_vol_head: bool = False`, threaded after `use_direction_head`
   (L535). Construction mirrors the direction head exactly (L578–580) — same in_features because it
   consumes the identical encoder-state tensor:

   ```python
   self.use_vol_head = use_vol_head
   self.vol_head = nn.Linear((num_layers if use_final_hidden_state else 1) * hidden_layer_size, 1) \
       if use_vol_head else None
   ```

   Docstring entry: copy the `use_direction_head` entry (L517–522), mechanism sentence adapted:
   predicts realized log-std vol over the forecast horizon (ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §4)
   from the same pre-feedback encoder state; only read via `forward(..., return_vol_predictions=True)`.
   (`init_weights()` L584–602 matches on `bias`/`weight_ih`/`weight_hh` names only — the new Linear's
   weight keeps the PyTorch default init, same as `linear_2` and `direction_head`; no change.)

2. **`forward` (L604) — normative signature and return contract:**

   ```python
   def forward(self, x, return_direction_logits: bool = False, return_vol_predictions: bool = False):
   ```

   Returns, in order: `outputs (B, FH)` always; `direction_logits (B,)` appended iff
   `return_direction_logits`; `vol_predictions (B,)` appended iff `return_vol_predictions`. So:
   `(outputs)`, `(outputs, logits)`, `(outputs, vols)`, or `(outputs, logits, vols)` — the caller
   knows which tuple it asked for. **Backward compatibility is exact:** both flags default `False`
   (plain path byte-identical); the 2-tuple `(outputs, logits)` contract for
   `return_direction_logits=True` alone is unchanged, so every existing consumer —
   `LSTMModel.run_epoch` L778, `LSTMModel.predict` L827–828, `NNPredictor.predictions_val` L1363,
   `NNPredictor.predict` L1872 — is untouched (all pass the kwarg by keyword; none passes
   positionally past `x`, verified by grep).

   Implementation: widen the stash condition (L705) to
   `if output_sequence_ind == 0 and (return_direction_logits or return_vol_predictions): encoder_features = temp_x`
   — same tensor, same pre-recursive-feedback capture point, same F1/F4-decoupling argument as §4a.
   At the tail, mirror the direction head's `getattr` guard (L714–722) for `vol_head` (legacy
   checkpoints pickled without the attribute must raise the clean `RuntimeError`, not
   `AttributeError`), and build the tuple per the flag order above.

3. **`run_epoch` (L777) — dispatch redesign.** The new loss subclasses `DirectionBCEWeightedMSELoss`
   (§3), so the bare `isinstance` check would take the direction-logits path even at λ_cls=0 and
   crash on the missing direction head. Replace with flag-driven dispatch:

   ```python
   needs_logits = (isinstance(loss_criterion, metrics.DirectionBCEWeightedMSELoss)
                   and loss_criterion.lambda_cls > 0)
   needs_vol = (isinstance(loss_criterion, metrics.VolatilityAuxWeightedMSELoss)
                and loss_criterion.lambda_vol > 0)
   if needs_logits or needs_vol:
       result = self(x, return_direction_logits=needs_logits, return_vol_predictions=needs_vol)
       out, extra, i = result[0], {}, 1
       if needs_logits: extra['direction_logits'] = result[i]; i += 1
       if needs_vol: extra['vol_predictions'] = result[i]
       loss = loss_criterion(out.contiguous(), y.contiguous(), **extra)
   else:
       out = self(x)
       loss = loss_criterion(out.contiguous(), y.contiguous())
   ```

   Behaviour-preserving: the pipeline only ever builds `DirectionBCEWeightedMSELoss` with
   λ_cls > 0 (`train_loss_criterion`), so `needs_logits` reproduces the old branch exactly; the
   added `lambda_cls > 0` term is defensive tightening only.

4. **`LSTMModel.predict` (L798):** add `return_vol_predictions: bool = False`, mirroring the
   `return_direction_logits` accumulation/return pattern (both flags may be on ⇒ 3-tuple, same order
   as `forward`).

`NNPredictor.predict()` (live single-window inference, L1818) is deliberately **not** changed: the
vol prediction is a training-objective by-product; its production use (position sizing / Stage D
cost lens) is future work, per proposal §4.

---

## §3. Loss class (`pt_metrics.py`) and `train_loss_criterion`

### 3a. `VolatilityAuxWeightedMSELoss(DirectionBCEWeightedMSELoss)` — composition decision

A **third class layered on top of `DirectionBCEWeightedMSELoss`**, exactly the MRO shape its own
composition note anticipates (`Recency(DirectionBCE(WeightedMSE))` — Recency re-bases onto *this*
class when it lands: `Recency(VolAux(DirectionBCE(WeightedMSE)))`, per-sample weights multiplying
all terms). Rejected alternatives: modifying `DirectionBCEWeightedMSELoss` in place (churns a
validated class and its pinned verifications for no gain); a sibling class (forecloses the λ_cls×λ_vol
cell P4 may want, and would force `run_epoch` into a two-way type dispatch). Layering keeps one
linear chain, one kwargs-forward, and degrades cleanly: λ_cls=0 ⇒ the BCE branch is inert (parent
returns plain MSE), λ_vol=0 ⇒ pure parent behaviour.

```python
VOL_TARGET_EPS = 1e-4   # §1b; evaluation.realized_vol_target's default must mirror this

class VolatilityAuxWeightedMSELoss(DirectionBCEWeightedMSELoss):
    """... MSE + lambda_cls*BCE + lambda_vol*MSE_vol; vol target derived in-forward from ratio-space
    targets (log-std of horizon step log-returns, implicit step-0 anchor log(1.0)=0 -- §1). Stateless:
    no train-set statistic needed (real-valued MSE target has no pos_weight-style degenerate optimum;
    the head bias absorbs the unconditional mean). Deliberately NOT scale-normalised inside the loss
    (the lambda_cls scale-note convention); lambda_vol is swept per category. ..."""
    def __init__(self, step_weights=None, target_scale: float = 100.0,
                 lambda_cls: float = 0.0, pos_weight: float = 1.0,
                 lambda_vol: float = 0.0, vol_eps: float = VOL_TARGET_EPS):
        super().__init__(step_weights=step_weights, target_scale=target_scale,
                         lambda_cls=lambda_cls, pos_weight=pos_weight)
        self.lambda_vol = lambda_vol
        self.vol_eps = float(vol_eps)

    def forward(self, predictions, targets, direction_logits=None, vol_predictions=None):
        composed = super().forward(predictions, targets, direction_logits=direction_logits)
        if self.lambda_vol == 0 or vol_predictions is None:
            return composed
        if not isinstance(targets, torch.Tensor): targets = torch.tensor(targets)
        log_y = torch.log(targets.to(vol_predictions.device))
        step_log_returns = torch.diff(log_y, dim=1, prepend=torch.zeros_like(log_y[:, :1]))
        vol_target = torch.log(step_log_returns.std(dim=1, unbiased=False) + self.vol_eps)
        return composed + self.lambda_vol * torch.mean((vol_predictions - vol_target) ** 2)
```

`step_weights` do not apply to the vol term (per-sample scalar, not per-step) — note in docstring.

### 3b. `NNPredictor.train_loss_criterion` (predictors.py L1392)

New branch *above* the existing λ_cls branch, mirroring its construction block:

```python
if self.lambda_vol > 0:
    if self._train_loss_criterion is None:
        if self.forecast_horizon < 2:
            raise ValueError("lambda_vol > 0 requires forecast_horizon >= 2 (a 1-step horizon has "
                             "identically-zero realized vol -- the target degenerates to log(eps)).")
        pos_weight = 1.0
        if self.lambda_cls > 0:                                   # unchanged §4d/§4e machinery
            pi = float(np.mean(self.Y_train[:, -1] > 1.0))
            self._train_prior = pi
            pos_weight = (1.0 - pi) / pi if self.class_balanced else 1.0
        self._train_loss_criterion = metrics.VolatilityAuxWeightedMSELoss(
            step_weights=<same linspace>, lambda_cls=self.lambda_cls, pos_weight=pos_weight,
            lambda_vol=self.lambda_vol)
    return self._train_loss_criterion
```

λ_vol=0 falls through to the untouched λ_cls / λ_dir / plain branches (identity `train_loss_criterion
is loss_criterion` at all-λ-0 preserved).

**Validation-epoch decision (mirrors §4d's reasoning — argued, not assumed):** the composed criterion
is used for validation/checkpoint-selection epochs when λ_vol > 0, same as λ_cls. The retired hinge
was banned from validation because the naive 'no change' prediction *trivially zeroes* it; MSE_vol
has no such degeneracy — a constant vol prediction scores the target's full variance (best constant:
its mean, still > 0), so nothing naive-shaped gets a free pass. And the recorded `loss_val`/CSV
`Val Loss` recompute on the plain `loss_criterion` regardless (L1431–1433), so cross-λ comparability
is automatic — the same two-part argument as λ_cls. Concretely: `run_training` L1739 becomes
`val_criterion = self.train_loss_criterion if (self.lambda_cls > 0 or self.lambda_vol > 0) else
self.loss_criterion`; extend the ASYMMETRY comment block (L1727–1738) with one λ_vol sentence.

---

## §4. Constructor threading, caching, diagnostics, harness keys

1. **`NNPredictor.__init__` (L847):** `lambda_vol: float = 0.0` next to `lambda_cls` (L876), stored
   `self._lambda_vol`; read-only property `lambda_vol` next to `lambda_cls` (L1262). Placeholder
   `self._vol_predictions_val = None` next to `_direction_logits_val` (L953) — same
   single-invalidation-flag design (every reset site already clears `_predictions_val`; no new
   bookkeeping).
2. **`LSTMPredictor.__init__` (L1923):** accept + forward `lambda_vol` to `super().__init__` (next to
   `lambda_cls`, L1960/1987). `lstm_model` property (L2105): add `use_vol_head=self.lambda_vol > 0,`
   directly under `use_direction_head=self.lambda_cls > 0,` (L2110) — the exact mirror. `lambda_vol`
   is the single source of truth; no separate `use_vol_head` predictor attribute (same rule as the
   direction head). Note for §5.1: constructing the extra Linear when λ_vol > 0 changes the
   parameter-init RNG draw order vs a λ_vol=0 run at the same seed — expected and accepted (identical
   to the λ_cls and volume-feature precedents); the byte-identity claim is for λ_vol=0 only.
3. **`TransformerPredictor` — symmetry-only threading: YES** (decision). Accept + forward
   `lambda_vol` in `__init__` (L2160), with the "signature symmetry only, model-level head not
   implemented" comment style the λ_cls thread used pre-port. Two reasons this is not optional
   cosmetics: (a) `run_stage_c_validation` builds constructor kwargs from `STAGE_B_CONFIG_KEYS`
   verbatim — once `lambda_vol` joins that tuple (point 5), an unthreaded `TransformerPredictor`
   would crash on an unexpected kwarg the first time a Transformer walk-forward row runs; (b) the
   convention already proved its worth once (the Transformer head port found λ_cls pre-threaded and
   touched only the model class). **Mandatory companion guard:** `TransformerModel.run_epoch`
   (L404–414) must raise `NotImplementedError("Volatility-auxiliary head is not implemented for "
   "TransformerModel (VOLATILITY_AUXILIARY_HEAD_AGENDA.md; LSTM-only for now).")` when
   `isinstance(loss_criterion, metrics.VolatilityAuxWeightedMSELoss) and loss_criterion.lambda_vol > 0`.
   Without it, the criterion's `vol_predictions=None` default makes λ_vol **silently inert** on the
   Transformer — the worst failure shape (a sweep would record λ_vol cells that trained the control).
   The Transformer's own mean-pooled vol head is a future port following
   `TRANSFORMER_DIRECTION_HEAD_AGENDA.md`'s pattern, gated on this experiment's result.
4. **`predictions_val` (L1356) + new diagnostic:** extend the cached-predict branch to request what
   the config uses: both λ > 0 ⇒ `return_direction_logits=True, return_vol_predictions=True`
   (3-tuple), λ_cls only ⇒ unchanged, λ_vol only ⇒ `(preds, self._vol_predictions_val)`. New property
   `vol_corr_val`: `np.nan` when `lambda_vol == 0`; else Pearson r between `_vol_predictions_val`
   (populated via `predictions_val`) and `evaluation.realized_vol_target(self.Y_val)` (NaN-guard both
   stds > 0). This is the §4 mechanism readout — "did the vol head actually learn vol" — required to
   distinguish the multi-task-shortcut null ("vol learned, direction unmoved" ⇒ F3-ceiling evidence)
   from a plumbing failure ("vol not learned" ⇒ implementation/λ-scale problem).
5. **Sweep/Stage-C key registration (the `1fdb93c` bug class — do not let it recur).** Exactly three
   places, all in the SAME commit as the threading:
   - `STAGE_B_CONFIG_KEYS` (predictors.py L3144): append `'lambda_vol'` — without it the sweep
     harness neither records the axis per-row nor groups by it in `rank_stage_b_results`.
   - `STAGE_C_COMMON` (evaluation.py L581): add `lambda_vol=0.0` — `run_stage_c_validation`'s
     `config = {k: spec[k] for k in STAGE_B_CONFIG_KEYS}` KeyErrors on any candidate the moment the
     key joins `STAGE_B_CONFIG_KEYS`, which is precisely the `use_volume_feature` bug fixed in
     `1fdb93c`.
   - `predictor_parametrisation_loop`: `row['Vol Corr'] = float(temp_model.vol_corr_val)` (NaN-safe)
     in the `record_direction_diagnostics` block (L3037–3056), and `'Vol Corr'` appended to the
     error-row NaN column list (L3075–3081) so the CSV schema stays stable across error rows.

---

## §5. Verification & smoke-test plan (throwaway scripts, not committed; pinned where exact)

1. **λ_vol=0 byte-identical regression:** seeded (`torch.manual_seed` + `np.random.seed`) 3-epoch
   `LSTMPredictor` run pre- vs post-change, at BOTH `lambda_cls=0` and `lambda_cls=4` (the two legacy
   paths): final `loss_train`/`loss_val` floats and `predictions_val` arrays exactly equal
   (`np.array_equal`); at all-λ-0 additionally `train_loss_criterion is loss_criterion`. Holds by
   construction (no head constructed ⇒ identical RNG at init; untaken flag branches); if it fails,
   suspect accidental head construction — fix, don't rationalise.
2. **Hand-computed vol-target correctness:** tiny synthetic case, e.g.
   `Y = [[1.01, 1.02, 1.00], [1.00, 1.00, 1.00]]` — by hand: sample 1 step log-returns
   `[log 1.01, log(1.02/1.01), log(1.00/1.02)]`, target `log(std + 1e-4)`; sample 2 ⇒ exactly
   `log(1e-4)` (eps floor). Assert `evaluation.realized_vol_target` matches to 1e-12, and the loss's
   torch computation matches the numpy twin on this case plus a random `(64, 8)` ratio matrix
   (the duplication guard, §1c).
3. **Pinned loss values:** with `lambda_vol=1, lambda_cls=0` and `vol_predictions == vol_target`
   exactly ⇒ loss == plain `WeightedMSELoss` value exactly; with `vol_predictions = vol_target + 1`
   ⇒ plain + 1.0 exactly. With `lambda_cls=4, pos_weight=1, direction_logits=zeros, lambda_vol=0` ⇒
   reproduces the parent's pinned `mse + 4·ln 2` (subclass-doesn't-perturb-parent check).
4. **End-to-end training smoke:** c1 frame (RW15/FH3, `sampling_rate_minutes=60*14`, hidden 32,
   2 layers — the established cheap probe geometry), `'returns'`, `lambda_vol=4, lambda_cls=0`,
   8 epochs: trains without crashing; `vol_corr_val` finite; record (not assert) whether it is
   materially positive (vol clustering says it should be — if ≈ 0, that is a finding to chase before
   the §6 experiment, since the whole mechanism rests on vol being learnable).
5. **Diagnostic stack unaffected / still computable:** for run 4 also read `predictions_val`,
   `loss_val` (must recompute on the plain criterion), `hit_rate_val`, `dir_auc_val`,
   `balanced_accuracy_val`, `prediction_std_ratio_val` — all finite, and `direction_scores_val`
   falls back to the regression final-step move (λ_cls=0 ⇒ no logit path). For a λ_vol=0 control:
   `vol_corr_val` is NaN and every existing column is unchanged vs pre-change code (item 1 covers
   numerics; here assert schema — harness smoke run, 2 configs × 3 epochs, yields the old columns
   byte-identical plus `Vol Corr`).
6. **Guards fire:** FH=1 + `lambda_vol=4` ⇒ `ValueError` from `train_loss_criterion`;
   `TransformerPredictor(lambda_vol=4, ...)` ⇒ clean `NotImplementedError` on the first epoch;
   legacy Stage A checkpoint: plain `predict()` must not raise, and
   `forward(..., return_vol_predictions=True)` raises the clean `RuntimeError` (getattr guard).

Cost: all six are minutes each; < 1 hour total.

---

## §6. First validation experiment (pre-registered; run after §5 passes)

Paired single-split probe at the two validated post-P1 configs, **one `run_stage_b_sweep` call per
category, one question per CSV** (B1′ lesson), λ_cls pinned 0 so exactly one thing changes:

```python
run_stage_b_sweep('c', dm, results_csv_path=OUT / '<ts> stage_p3_lambda_vol_c.csv',
                  n_train_epochs=60, early_stopping_patience=10, n_repeats=3, base_seed=0,
                  rolling_window_size=90, forecast_horizon=8, input_representation='returns',
                  hidden_lstm_layer_size=32, n_lstm_layers=4, dropout=0.0,
                  lambda_cls=0.0, lambda_vol=[0, 1, 4])
run_stage_b_sweep('d', dm, results_csv_path=OUT / '<ts> stage_p3_lambda_vol_d.csv',
                  n_train_epochs=80, early_stopping_patience=10, n_repeats=5, base_seed=0,
                  rolling_window_size=56, forecast_horizon=6, input_representation='returns',
                  hidden_lstm_layer_size=64, n_lstm_layers=3, dropout=0.0,
                  lambda_cls=0.0, lambda_vol=[0, 1, 4])
```

`lambda_vol` passed as a *list* ⇒ swept axis, recorded per-row (and §4.5 makes it a config key).
Repeats/epochs mirror the P1 and volume experiments (c: 3, d: 5). Cost ≈ c 3×3×~2 min + d 3×5×~15 s
≈ **~20 min**.

**Gate (proposal §4, volume-agenda discipline):** a λ_vol cell must beat its paired λ_vol=0 arm by
**≥ 1 effective SE on Dir AUC** (paired per-seed deltas; mean ± std/√n, the volume-experiment
convention) **with no collapse-flag regression** (`Pred Std Ratio < 0.1` tripwire; a λ_vol arm must
not collapse where its control did not) in at least one category → that candidate goes to the
standard Stage C 8-fold (c) / 4-fold (d) chain before any further conclusion. Else: record the null
in `DIRECTION_SIGNAL_INVESTIGATION.md`'s running record and stop — no rescue sweeps, no extra λ
values (§0.3's burden of proof; the default expectation is "no AUC gain").

**Secondary read-outs to record either way** (all already columns after §4.5):
- `Pred Std Ratio` per arm — does the auxiliary task alone reduce collapse, before any AUC claim
  (the anti-atrophy mechanism's direct signature)?
- `Vol Corr` — separates the two null stories: vol learned + direction unmoved is the strongest
  evidence yet that F3's ceiling (not optimisation) binds, and reframes the roadmap toward Phase 3
  data work; vol *not* learned means the mechanism never engaged (λ scale, bug) and the null is
  uninformative about the ceiling.
- F8 subgroup columns (`AUC ma_flip`, `AUC large_move`, edges/n's) — proposal §4 predicts any gain
  concentrates on transition/large-move subsets; check the paired deltas there even if the aggregate
  gate fails (directional evidence only, n is small — no gate on subgroups).

---

## §7. Explicit non-goals

- **No Gaussian-NLL / heteroscedastic loss** — already rejected in proposal §4's variants discussion:
  NLL rescales the mean-path gradient by 1/σ² and lets the model "explain away" hard samples by
  widening σ — a new F5-shaped degenerate attractor — and at λ_cls=0 the mean path *is* the direction
  score, so NLL perturbs the scored quantity several ways at once. The aux head isolates the one
  wanted mechanism (input-dependent gradient) from the unwanted one (residual reweighting). NLL
  remains a possible follow-up with this experiment as its control.
- **No vol-based sample re-weighting** — contradicts F8 (skill concentrates in exactly the high-vol
  samples it would down-weight); stays gated per proposal §7 / Phase 2 §3f.
- **No Transformer model-level implementation** — symmetry threading + hard `run_epoch` guard only
  (§4.3); the mean-pooled-encoder vol head is a future port, gated on §6's result.
- **No geometry/architecture/λ-grid sweep with the vol head** — {0, 1, 4} at the two validated
  configs is the entire budget; anything more is the geometry-sweep-under-noise mistake (Stage B §3d).
- **No production/`preset_type_dict` changes, no `NNPredictor.predict()` vol output** — λ_vol ships
  default-0 (byte-identical, §5.1); the vol prediction's product use (position sizing, Stage D cost
  lens) is deliberately deferred.
- **No `lambda_dir` interaction** — the hinge stays deprecated; the new class does not compose with it.

## §8. Order of operations (commit-sized)

1. §3a loss class + `VOL_TARGET_EPS` + `evaluation.realized_vol_target`; §5.2/5.3 pinned checks (commit).
2. §2 `LSTMModel` head/forward/run_epoch/predict + §3b `train_loss_criterion` + `run_training`
   val-criterion condition + §4.1/4.2 threading + §4.4 caching/`vol_corr_val` (commit).
3. §4.3 Transformer symmetry thread + guard; §4.5 `STAGE_B_CONFIG_KEYS` + `STAGE_C_COMMON` +
   harness `Vol Corr` column — one commit, keys and threading together (the `1fdb93c` lesson).
4. §5 verification suite run; paste results into the commit message or this file's header (commit).
5. §6 experiment (CSVs in `output/stage_b_sweeps/`, not commits) → one-paragraph verdict in
   `DIRECTION_SIGNAL_INVESTIGATION.md`'s running record; Stage C fold check only if the gate passes.
