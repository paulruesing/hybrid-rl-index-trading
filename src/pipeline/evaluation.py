"""
Base-rate-insensitive direction diagnostics + transition-day subgroup metrics.

Rationale (DIRECTION_SIGNAL_INVESTIGATION.md, Part I / II §2): raw hit-rate cannot distinguish
"conditional directional skill" from "base-rate collapse" -- a constant emitter matching the DAX's
mild upward drift scores a hit-rate equal to the always-up base rate (53-69% by horizon), which the
project previously misread as real signal. The metrics here are the instruments that make that
distinction: AUC (rank-based, drift-invariant), balanced accuracy (0.5 for any constant predictor
regardless of base rate), a prediction-std collapse tripwire, and the F8 regime-transition subgroup
report (skill can concentrate in ~8% of samples and be invisible in the aggregate).

This module is intentionally pure numpy, stateless, and torch/sklearn-free (rl_env has no sklearn;
AUC is implemented directly via the Mann-Whitney statistic). It is the name Phase 2 item 1.5 reserves
for the walk-forward harness: these functions are the per-fold metrics that harness will call.

The `scores` argument is the decoupling seam -- for regression models pass predicted move (pred-1),
for the §4 classifier head pass the raw logit; the same report code serves both, which is why the
diagnostics land before any new model code.

The Stage C walk-forward harness (STAGE_C_WALK_FORWARD_AGENDA.md) also lives in this module -- its
per-fold record (`FoldResult`), fold aggregation (`aggregate_folds`), fold runner
(`walk_forward_validate`), and driver (`run_stage_c_validation`). To keep this module cheap to import
(no torch/predictors cost for the diagnostics above) and to avoid the `predictors -> evaluation` import
cycle, `torch` and `src.pipeline.predictors` are imported lazily *inside* the harness functions, never
at module level.

Stage D -- transaction-cost-aware evaluation (PHASE2_IMPLEMENTATION_AGENDA.md item 2.4, §5) also lives
here: `derive_premium_curve`, `premium_for_leverage`, `evaluate_signal_after_costs`, and
`transaction_cost_report`. Per §5a this is standalone analysis code that answers "is this signal worth
anything after realistic trading costs?" directly from a predictor's or Stage C fold's
predictions/targets arrays -- it never touches `RLTradingEnv`/`MultiProductAgent` (that would be
simulating the agent/portfolio, not scoring the signal). `src.pipeline.financial_products` is imported
lazily inside `derive_premium_curve` for the same import-light reason as the Stage C imports above;
`scipy.stats.norm` is a light, non-torch dependency and is imported at module level (scipy is listed in
environment.yml).
"""
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm


def direction_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Mann-Whitney AUC (probability a random up-sample outranks a random down-sample) with midrank
    tie handling.

    Parameters
    ----------
    scores : np.ndarray
        Any monotone direction score (predicted move p-1, or a classifier logit/probability).
    labels : array-like of bool/0-1
        True where the target moved up.

    Returns
    -------
    float
        AUC in [0, 1], or np.nan if either class is absent. A constant emitter ties on every pair,
        so its midrank AUC is exactly 0.5 -- the collapse-honest value.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    s = scores[order]
    i = 0                                             # midranks for ties (constant emitters tie 100%
    while i < len(s):                                 #  -> AUC exactly 0.5, the collapse-honest value)
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_se(auc: float, n_pos: int, n_neg: int) -> float:
    """
    Hanley-McNeil standard error of an AUC estimate.

    ~0.024 for b/c val blocks (n~600), ~0.055 for d (n~115). Returns np.nan if either class is empty.
    A NaN AUC is treated as 0.5 for the purpose of the SE magnitude (used only to size the noise floor).
    """
    if n_pos <= 0 or n_neg <= 0:
        return np.nan
    a = 0.5 if (auc is None or np.isnan(auc)) else float(auc)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a))
                         / (n_pos * n_neg)))


def balanced_accuracy(pred_up: np.ndarray, labels: np.ndarray) -> float:
    """
    Mean of per-class accuracies (0.5 * (TPR + TNR)).

    Returns 0.5 for any constant predictor regardless of base rate -- the property that makes it a
    collapse-honest counterpart to raw hit-rate. np.nan if either class is absent.
    """
    pred_up = np.asarray(pred_up).astype(bool)
    labels = np.asarray(labels).astype(bool)
    if labels.all() or (~labels).all():
        return np.nan
    return float(0.5 * (pred_up[labels].mean() + (~pred_up[~labels]).mean()))


def realized_vol_target(Y: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Numpy twin of pt_metrics.VolatilityAuxWeightedMSELoss's in-forward vol target (§1a).

    Log-std of the forecast horizon's step log-returns, with the implicit step-0 anchor log(1.0) = 0
    (Phase-1 per-window normalisation makes each window's last observed price exactly 1.0, so Y is
    always ratio-space regardless of input_representation). Used by NNPredictor.vol_corr_val and the
    §5.2 verification.

    Parameters
    ----------
    Y : np.ndarray
        Ratio-space forecast targets, shape (n_samples, forecast_horizon).
    eps : float, default 1e-4
        Floor added before the log (§1b). MUST mirror pt_metrics.VOL_TARGET_EPS -- the value is
        duplicated here only because this module is torch-free by convention; the duplication is
        guarded by the pinned torch-vs-numpy equality test (§5.2).

    Returns
    -------
    np.ndarray
        Per-sample realized log-std vol target, shape (n_samples,).
    """
    Y = np.asarray(Y, dtype=float)
    log_y = np.log(Y)
    # prepend=0.0 restores the column np.diff consumes and encodes the anchor log(1.0)=0; ddof=0
    # (population std) == torch's unbiased=False so the two implementations agree bit-for-bit:
    step_log_returns = np.diff(log_y, axis=1, prepend=0.0)
    return np.log(step_log_returns.std(axis=1, ddof=0) + eps)


def transition_masks(X: np.ndarray, ma_short_frac: float = 0.25) -> dict:
    """
    Operational 'regime transition' definitions over chronologically ordered samples (F8).

    Parameters
    ----------
    X : np.ndarray
        Rolling-window inputs, shape (n_samples, window_len), in ratio space (X[:, -1] == 1.0).
        NOTE: for the 'returns' input representation (§6) X is a differenced window, in which the
        MA-state has no clean interpretation -- the transition subgroups are only meaningful for the
        default 'ratio' representation. The computation is guarded against division-by-zero either way.
    ma_short_frac : float, default 0.25
        Fraction of the (trailing) window used as the short MA.

    Returns
    -------
    dict
        {'ma_flip': bool (n,), 'ma_state': bool (n,)}. ma_flip[i] is True when sample i's within-window
        MA-crossover state (mean of the last ma_short_frac*window values vs the whole-window mean)
        differs from sample i-1's state. The first sample is never a flip. Chronological ordering is
        assumed (create_train_validation_split never shuffles). Large-move masks need Y -- see
        subgroup_direction_report.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 3: X = X[..., 0]  # multi-feature X: MA-flip masks are defined on the price channel (§5.1)
    s = max(2, int(round(X.shape[1] * ma_short_frac)))
    with np.errstate(divide='ignore', invalid='ignore'):
        state = X[:, -s:].mean(axis=1) / X.mean(axis=1) > 1.0
    flip = np.zeros(len(state), dtype=bool)
    flip[1:] = state[1:] != state[:-1]
    return {'ma_flip': flip, 'ma_state': state}


def _subgroup_stats(scores, labels, pred_up, mask, min_n) -> dict:
    """Per-subgroup AUC / n / hit-rate / base rate / edge-over-best-constant. NaNs when n < min_n."""
    n = int(mask.sum())
    if n < min_n:
        return {'AUC': np.nan, 'n': n, 'HR': np.nan, 'Base': np.nan, 'Edge': np.nan}
    sub_labels = labels[mask]
    base_up = float(sub_labels.mean())
    base = max(base_up, 1.0 - base_up)                # the subgroup's own best constant predictor
    hr = float((pred_up[mask] == sub_labels).mean())  # fraction of correct direction calls
    return {'AUC': direction_auc(scores[mask], sub_labels), 'n': n, 'HR': hr,
            'Base': base, 'Edge': hr - base}          # edge vs the subgroup's best constant (F8)


def subgroup_direction_report(scores, labels, X, Y, min_n: int = 20,
                              large_move_quantile: float = 0.8, threshold: float = 0.0) -> dict:
    """
    Aggregate + per-subgroup direction metrics, flattened for merging into a sweep-row.

    Subgroups (F8): ma_flip vs continuation (within-window MA-state flip vs the previous sample,
    detectable *ex ante* -- a tradeable filter); large_move vs small_move (top (1-q) of
    |Y[:, -1] - 1|, only knowable *ex post* -- measures where skill would have mattered, NOT a
    tradeable filter). Any subgroup with n < min_n reports NaNs (d3's 48-week MA flips ~once per val
    block; the metric must not fake precision).

    Parameters
    ----------
    scores, labels : array-like
        Direction score per sample and the up-labels (target final move > 1).
    X : np.ndarray
        Ratio-space input windows (for the MA-flip transition masks).
    Y : np.ndarray
        Ratio-space targets, shape (n, forecast_horizon); final step defines the move magnitude.
    min_n : int, default 20
        Minimum subgroup size below which cells are NaN.
    large_move_quantile : float, default 0.8
        The |move| quantile above which a sample is 'large_move'.
    threshold : float, default 0.0
        Score threshold for the up/down decision (pred_up = scores > threshold). 0.0 for regression
        scores (pred - 1); for the §4 classifier head the caller passes the recalibrated
        0.5-equivalent logit shift (see NNPredictor._direction_threshold). AUC is threshold-invariant;
        only the thresholded HR/Base/Edge/Bal Acc cells depend on it.

    Returns
    -------
    dict
        Flat dict: 'Dir AUC', 'Dir AUC SE', 'Bal Acc', and for each subgroup g in
        (ma_flip, continuation, large_move, small_move): 'AUC {g}', 'n {g}', 'HR {g}', 'Base {g}',
        'Edge {g}'.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)
    Y = np.asarray(Y, dtype=float)
    pred_up = scores > threshold

    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    dir_auc = direction_auc(scores, labels)
    report = {'Dir AUC': dir_auc,
              'Dir AUC SE': auc_se(dir_auc, n_pos, n_neg),
              'Bal Acc': balanced_accuracy(pred_up, labels)}

    tm = transition_masks(X)
    ma_flip = tm['ma_flip']
    continuation = ~ma_flip
    move = np.abs(Y[:, -1] - 1.0)
    cutoff = np.quantile(move, large_move_quantile) if len(move) else np.nan
    large_move = move >= cutoff
    small_move = ~large_move

    for name, mask in (('ma_flip', ma_flip), ('continuation', continuation),
                       ('large_move', large_move), ('small_move', small_move)):
        stats = _subgroup_stats(scores, labels, pred_up, mask, min_n)
        for stat, value in stats.items():
            report[f'{stat} {name}'] = value
    return report


# ---------------------------------------------------------------------------------------------------
# Stage C walk-forward validation (STAGE_C_WALK_FORWARD_AGENDA.md)
# ---------------------------------------------------------------------------------------------------

COLLAPSE_PSR_THRESHOLD = 0.1   # F1 collapse tripwire; the same constant the Stage B sweep flags use.


@dataclass
class FoldResult:
    """
    Per-fold record produced by ``walk_forward_validate`` for one (config, fold, seed) run.

    Post-F1 the Phase 2 sketch's four fields (loss/hit-rate/naive/final-step MSE) are insufficient: a
    fold showing a good hit-rate can be a collapsed constant emitter riding that fold's drift, and a
    collapse appearing in only some folds is exactly the regime sensitivity Stage C exists to catch.
    Hence the direction diagnostics and the ``collapsed`` flag are recorded per fold, not just averaged.

    All boundary fields are the *realised* boundaries read back from the trained predictor (not the
    intended calendar targets), so the gap actually discarded per fold (``train_end`` vs ``val_start``)
    is visible in the record.

    Notes
    -----
    ``dir_auc`` consumes ``predictor.direction_scores_val`` (the decoupling seam: regression move today,
    raw classifier logit if a ``lambda_cls > 0`` config is ever folded), so the harness needs no
    per-model-type branching. ``pred_std_ratio`` and ``pred_up_share`` reuse the exact definitions in
    ``predictors.py`` (``prediction_std_ratio_val`` property; ``Pred-Up Share`` in the sweep loop) -- one
    formula, three consumers, no drift. The ``predictions_val`` family is kept for Stage D (cost eval)
    and Stage E (per-sample decorrelation), persisted via the driver's ``.npz`` option.
    """
    fold: int                       # 0-based, oldest first
    seed: int                       # None if unseeded (discouraged)
    # boundaries (realised, read back from the trained predictor):
    train_end: 'pd.Timestamp'       # Y_dates_train[-1, -1] -- last target date any training sample sees
    val_start: 'pd.Timestamp'       # X_dates_val[0, 0]     -- first val input date
    val_end: 'pd.Timestamp'         # Y_dates_val[-1, -1]
    n_train: int
    n_val: int
    # legacy metrics (loss on the plain criterion, restored best weights):
    loss_val: float
    hit_rate_val: float
    naive_loss_val: float
    final_step_mse: float           # mean(((pred[:, -1] - Y[:, -1]) * 100) ** 2)
    # base-rate context + edge (fold base rates differ, esp. the 2022 fold):
    always_up_val: float            # mean(Y_val[:, -1] > 1)
    hr_edge_val: float              # hit_rate_val - max(always_up_val, 1 - always_up_val)
    # direction diagnostics (DIRECTION_SIGNAL_INVESTIGATION.md §2-§3 -- the delta over the old sketch):
    dir_auc: float                  # evaluation.direction_auc(direction_scores_val, ...)
    dir_auc_se: float               # evaluation.auc_se(...)
    bal_acc: float                  # evaluation.balanced_accuracy(...)
    pred_std_ratio: float           # predictor.prediction_std_ratio_val (reused property, NaN-guarded)
    pred_up_share: float            # mean(predictions_val[:, -1] > 1.0)
    collapsed: bool                 # pred_std_ratio < COLLAPSE_PSR_THRESHOLD
    # training bookkeeping:
    n_epochs_ran: int
    best_epoch: int
    runtime_s: float
    # arrays kept for Stage D / Stage E (persisted via the driver's .npz option):
    predictions_val: 'np.ndarray' = field(repr=False, default=None)
    targets_val: 'np.ndarray' = field(repr=False, default=None)
    reference_prices_val: 'np.ndarray' = field(repr=False, default=None)


def _across_std(values) -> float:
    """Sample std (ddof=1) that stays finite for a single element (returns 0.0 rather than NaN)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    return float(np.nanstd(values, ddof=1))


def ensemble_fold_dir_auc(fold_results_same_fold: list) -> tuple:
    """
    Seed-ensembled direction AUC for ONE fold (ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §3, P2).

    Averages each seed's per-sample direction score BEFORE computing AUC, then scores the AUC once
    on the averaged score -- distinct from (and generally more powerful than) averaging each seed's
    own AUC value, which is what ``aggregate_folds``' ``fold_dir_aucs`` does. Averaging scores shrinks
    seed-specific noise (~sqrt(k) in the independent-error limit, less in practice since seed-
    replicates share architecture/data/training path and their errors are correlated) while leaving
    the shared signal component intact -- confirmed on real data at k=5: c +0.028 AUC (effect/SE
    2.62, 8 folds), d +0.019 (effect/SE 5.64, 4 folds), both well past the usual 1-SE gate.

    LIMITATION (only lambda_cls == 0 configs): the per-sample direction score is reconstructed here
    as ``predictions_val[:, -1] - 1.0`` (the regression path's final-step move), matching
    ``NNPredictor.direction_scores_val``'s fallback when ``lambda_cls == 0``. For a ``lambda_cls > 0``
    config the true direction score is the classifier head's logit, which ``FoldResult`` does not
    persist as a raw array (only the scalar ``dir_auc`` is kept) -- calling this on a lambda_cls > 0
    fold silently scores the wrong (regression) path. Both of this project's current best-known
    configs (c: RW90/FH8/32x4; d: RW56/FH6/64x3) use lambda_cls == 0, so this is not a live
    restriction today; it would need a raw-logit field on FoldResult to lift.

    Parameters
    ----------
    fold_results_same_fold : list of FoldResult
        Multiple seed-repeats of the SAME fold (same config, same fold index) -- e.g.
        ``[fr for fr in all_fold_results if fr.fold == k]``.

    Returns
    -------
    tuple of (float, float)
        ``(ensemble_dir_auc, ensemble_pred_std_ratio)`` for this fold. PSR uses the same collapse-
        tripwire definition as ``FoldResult.pred_std_ratio`` (std of the final-step prediction over
        std of the final-step target), computed on the ensembled score's implied prediction.

    Raises
    ------
    AssertionError
        If the seed-repeats' targets disagree (they must share the same fold/val block; only seed
        differs across the inputs).
    """
    if len(fold_results_same_fold) == 1:
        fr = fold_results_same_fold[0]
        return fr.dir_auc, fr.pred_std_ratio
    targets = fold_results_same_fold[0].targets_val
    for fr in fold_results_same_fold[1:]:
        if not np.array_equal(fr.targets_val, targets):
            raise AssertionError("targets differ across seeds -- not the same fold/config; "
                                 "ensemble_fold_dir_auc requires seed-repeats of one fold.")
    labels = targets[:, -1] > 1.0
    scores = np.mean([fr.predictions_val[:, -1] - 1.0 for fr in fold_results_same_fold], axis=0)
    ensemble_auc = direction_auc(scores, labels)
    target_std = float(np.std(targets[:, -1]))
    ensemble_psr = float(np.std(scores) / target_std) if target_std > 0 else np.nan
    return ensemble_auc, ensemble_psr


def aggregate_folds(fold_results: list) -> dict:
    """
    Aggregate ``FoldResult``s for ONE config into fold statistics with collapse propagation.

    Accepts multiple seeds per fold index: seed-repeats are averaged *within* each fold first, then
    statistics are taken *across* folds -- so 'fold std' measures regime dispersion, not seed noise
    (which is reported separately as ``seed_spread_*``). The raw seed-averaged per-fold lists are always
    surfaced (dispersion is a finding, never hidden behind a mean).

    Parameters
    ----------
    fold_results : list of FoldResult
        All runs for one config (folds x seeds), any order.

    Returns
    -------
    dict
        Per-fold seed-averaged lists (``fold_dir_aucs``, ``fold_hit_rates``, ...), across-fold means and
        stds (ddof=1), seed-spread terms, and the collapse-propagation keys ``collapsed_folds`` /
        ``collapsed_fold_flags`` / ``n_collapsed_folds``.

    Notes
    -----
    Collapse rule (verbatim requirement, §4): no fold's ``pred_std_ratio`` may be silently averaged in
    -- a fold whose *seed-mean* ``pred_std_ratio`` falls below ``COLLAPSE_PSR_THRESHOLD`` is named in
    ``collapsed_folds`` and flagged in ``collapsed_fold_flags``. ``dir_auc_mean`` is still computed over
    all folds (for comparability), but a flagged config is promotion-ineligible without human sign-off.
    """
    if not fold_results:
        raise ValueError("aggregate_folds received an empty fold_results list.")

    fold_indices = sorted({fr.fold for fr in fold_results})
    by_fold = {f: [fr for fr in fold_results if fr.fold == f] for f in fold_indices}

    def seed_mean(f, attr):
        return float(np.nanmean([float(getattr(fr, attr)) for fr in by_fold[f]]))

    def seed_std(f, attr):
        return _across_std([float(getattr(fr, attr)) for fr in by_fold[f]])

    fold_hit_rates = [seed_mean(f, 'hit_rate_val') for f in fold_indices]
    fold_hr_edges = [seed_mean(f, 'hr_edge_val') for f in fold_indices]
    fold_dir_aucs = [seed_mean(f, 'dir_auc') for f in fold_indices]
    fold_pred_std_ratios = [seed_mean(f, 'pred_std_ratio') for f in fold_indices]
    fold_always_up = [seed_mean(f, 'always_up_val') for f in fold_indices]
    fold_loss_val = [seed_mean(f, 'loss_val') for f in fold_indices]
    fold_naive_loss_val = [seed_mean(f, 'naive_loss_val') for f in fold_indices]
    fold_final_step_mse = [seed_mean(f, 'final_step_mse') for f in fold_indices]
    # boundaries are identical across seeds of a fold (same fold_series): take the first run's.
    fold_boundaries = [(by_fold[f][0].train_end, by_fold[f][0].val_start, by_fold[f][0].val_end)
                       for f in fold_indices]

    collapsed_fold_flags = [psr < COLLAPSE_PSR_THRESHOLD for psr in fold_pred_std_ratios]
    collapsed_folds = [f for f, flag in zip(fold_indices, collapsed_fold_flags) if flag]

    # seed-ensembled AUC per fold (P2, ensemble_fold_dir_auc): averages raw scores across seeds
    # BEFORE computing AUC, distinct from fold_dir_aucs' seed-mean-of-AUCs above. Defensive: requires
    # predictions_val/targets_val, which are always populated by walk_forward_validate but are an
    # optional FoldResult field (default None) for callers reconstructing results without them --
    # falls back to NaN per fold rather than raising, so this stays additive/non-breaking.
    fold_ensemble_dir_aucs, fold_ensemble_psrs = [], []
    for f in fold_indices:
        try:
            if any(fr.predictions_val is None or fr.targets_val is None for fr in by_fold[f]):
                raise ValueError("predictions_val/targets_val missing")
            auc, psr = ensemble_fold_dir_auc(by_fold[f])
        except (ValueError, AssertionError):
            auc, psr = np.nan, np.nan
        fold_ensemble_dir_aucs.append(auc)
        fold_ensemble_psrs.append(psr)

    # explicit all-NaN check avoids numpy's noisy "Mean of empty slice" RuntimeWarning on the
    # legitimate case where every fold is missing predictions_val/targets_val (np.errstate does not
    # suppress this particular warning -- it is raised via the warnings module, not the fp error state):
    _valid_ensemble_aucs = [x for x in fold_ensemble_dir_aucs if not np.isnan(x)]
    ensemble_dir_auc_mean = float(np.mean(_valid_ensemble_aucs)) if _valid_ensemble_aucs else np.nan
    ensemble_dir_auc_std = _across_std(_valid_ensemble_aucs)

    return {
        'n_folds': len(fold_indices),
        'n_runs': len(fold_results),
        # per-fold lists (seed-averaged, oldest first):
        'fold_hit_rates': fold_hit_rates,
        'fold_hr_edges': fold_hr_edges,
        'fold_dir_aucs': fold_dir_aucs,
        'fold_pred_std_ratios': fold_pred_std_ratios,
        'fold_always_up': fold_always_up,
        'fold_boundaries': fold_boundaries,
        # across-fold stats (ddof=1):
        'hit_rate_mean': float(np.nanmean(fold_hit_rates)),
        'hit_rate_std': _across_std(fold_hit_rates),
        'hr_edge_mean': float(np.nanmean(fold_hr_edges)),
        'hr_edge_std': _across_std(fold_hr_edges),
        'dir_auc_mean': float(np.nanmean(fold_dir_aucs)),
        'dir_auc_std': _across_std(fold_dir_aucs),
        'dir_auc_min_fold': float(np.nanmin(fold_dir_aucs)),
        # seed-ensembled AUC (P2): NaN per fold where predictions_val/targets_val were unavailable.
        'fold_ensemble_dir_aucs': fold_ensemble_dir_aucs,
        'fold_ensemble_pred_std_ratios': fold_ensemble_psrs,
        'ensemble_dir_auc_mean': ensemble_dir_auc_mean,
        'ensemble_dir_auc_std': ensemble_dir_auc_std,
        'loss_val_mean': float(np.nanmean(fold_loss_val)),
        'naive_loss_val_mean': float(np.nanmean(fold_naive_loss_val)),
        'final_step_mse_mean': float(np.nanmean(fold_final_step_mse)),
        'final_step_mse_std': _across_std(fold_final_step_mse),
        # seed noise, kept apart from fold dispersion (mean over folds of the across-seed std):
        'seed_spread_dir_auc': float(np.nanmean([seed_std(f, 'dir_auc') for f in fold_indices])),
        'seed_spread_hit_rate': float(np.nanmean([seed_std(f, 'hit_rate_val') for f in fold_indices])),
        # collapse propagation -- the load-bearing delta:
        'collapsed_folds': collapsed_folds,
        'collapsed_fold_flags': collapsed_fold_flags,
        'n_collapsed_folds': len(collapsed_folds),
    }


# Category defaults for the walk-forward fold scheme (§0c / §3a). c: 8 folds x 182-day val windows
# (~126 samples each); d: 4 folds x 365-day val windows (~52 samples each); both span the same last
# ~4 calendar years. Epoch caps match the B2 §2.1 anchors (d-returns best epochs reached 49).
_CATEGORY_FOLD_DEFAULTS = {
    'c': {'n_folds': 8, 'val_window_days': 182, 'n_train_epochs': 60},
    'd': {'n_folds': 4, 'val_window_days': 365, 'n_train_epochs': 80},
}


def walk_forward_validate(config: dict,
                          category: str,
                          price_series: 'pd.Series',
                          architecture: str = 'LSTM',
                          n_folds: int = None,
                          val_window_days: int = None,
                          n_train_epochs: int = None,
                          early_stopping_patience: int = 10,
                          seed: int = None,
                          training_procedure: 'callable' = None,
                          verbose: bool = True) -> list:
    """
    Expanding-window walk-forward validation of ONE predictor config across regime folds.

    Trains a fresh predictor per fold on an anchored (expanding) window ending at each fold's val
    window, evaluates on that window, and returns one ``FoldResult`` per fold (oldest first). The
    per-fold val block serves both early-stopping/checkpoint selection and the reported OOS metric --
    mildly optimistic, but it matches production (the weekly fine-tune early-stops on its chronological
    tail); a nested train/early-stop/test split would cut d's ~52-sample folds a third way and is
    rejected. Every fold trains from fresh random init: warm-starting fold k+1 from fold k would
    suppress the fold-to-fold variance that Stage C measures.

    Parameters
    ----------
    config : dict
        Constructor kwargs for one candidate row -- the ``STAGE_B_CONFIG_KEYS`` verbatim
        (rolling_window_size, forecast_horizon, hidden_lstm_layer_size, n_lstm_layers, lambda_dir,
        weight_decay, lambda_cls, class_balanced, dropout, input_representation). No ``preset_type`` and
        no ``model_save_directory`` -- a preset would override RW/FH, and fold models are throwaway.
    category : {'c', 'd'}
        Fixes the category frame (sampling rate) and the fold-scheme defaults.
    price_series : pd.Series
        Full interpolated price series for the category.
    architecture : {'LSTM', 'Transformer'}, default 'LSTM'
        Supported since TRANSFORMER_DIRECTION_HEAD_AGENDA.md landed (the Transformer direction head
        removed the R3 gate). Both paths route through architecture-agnostic predictor properties.
    n_folds, val_window_days, n_train_epochs : int, optional
        Fold-scheme overrides; default to the category values (c: 8 / 182 / 60, d: 4 / 365 / 80).
    early_stopping_patience : int, default 10
    seed : int, optional
        torch + numpy seed applied before EACH fold's pass-2 (training) construction. Seed repeats live
        in the driver (one call per seed).
    training_procedure : callable, optional
        Forward-compat hook (Phase 2 items 2.1/2.2). ``None`` (the only implemented behaviour) => fresh
        single-stage training inside ``__init__``. When set, the predictor is constructed untrained
        (``n_train_epochs=None``) and ``training_procedure(predictor, fold_series)`` is called instead.
    verbose : bool, default True

    Returns
    -------
    list of FoldResult
        One per fold, oldest first.

    Raises
    ------
    ValueError
        If a fold's val window catches no resolving samples.
    AssertionError
        On any tripwire failure (probe/real sample-count mismatch, rounding-trick failure, per-fold
        train/val leakage, non-monotonic n_train, or overlapping realised val windows).

    Notes
    -----
    Two-pass construction (§3c): ``LSTMPredictor.__init__`` trains synchronously whenever
    ``n_train_epochs`` is not None, so there is no window to "instantiate then override the split before
    training". Pass 1 constructs an *untrained* probe (``n_train_epochs=None``) purely to shape the data
    and count how many samples resolve inside the fold's val window; pass 2 constructs the real
    predictor with a ``validation_split`` chosen so ``create_train_validation_split``'s truncating
    ``int(n * validation_split)`` lands on exactly that count. The probe never touches the torch RNG, and
    the pass-2 seed is applied after it is discarded, so it cannot perturb the seeded run.
    """
    import torch
    from src.pipeline.predictors import (LSTMPredictor, TransformerPredictor,
                                          STAGE_B_CATEGORY_FRAME)

    if category not in _CATEGORY_FOLD_DEFAULTS:
        raise ValueError(f"category must be one of {list(_CATEGORY_FOLD_DEFAULTS)}, got {category!r}.")
    defaults = _CATEGORY_FOLD_DEFAULTS[category]
    n_folds = defaults['n_folds'] if n_folds is None else n_folds
    val_window_days = defaults['val_window_days'] if val_window_days is None else val_window_days
    n_train_epochs = defaults['n_train_epochs'] if n_train_epochs is None else n_train_epochs

    predictor_cls = {'LSTM': LSTMPredictor, 'Transformer': TransformerPredictor}[architecture]
    sr, _ = STAGE_B_CATEGORY_FRAME[category]
    # No preset_type (would override RW/FH); model_save_directory stays default None (throwaway models).
    frame_kwargs = dict(sampling_rate_minutes=sr, daily_prediction_hour=16,
                        predict_before_daily_prediction_hour=True)

    price_series = price_series.sort_index()
    val_window = pd.Timedelta(days=val_window_days)
    series_end = price_series.index.max()

    def _run_fold(fold_spec: dict) -> 'FoldResult':
        """Pure per-fold body (kept dispatchable to a multiprocessing.Pool later -- no Pool now)."""
        k = fold_spec['fold']
        val_start_k = fold_spec['val_start']
        fold_series = fold_spec['fold_series']
        t0 = time.perf_counter()

        # ---- PASS 1: probe (no training) -- shapes the data and counts val-window samples. ----
        probe = predictor_cls(price_series=fold_series, n_train_epochs=None, verbose=False,
                              **frame_kwargs, **config)
        n = len(probe.X)                                     # triggers prepare_data (milliseconds)
        final_target_dates = pd.to_datetime(probe.Y_dates[:, -1])
        n_val = int((final_target_dates > val_start_k).sum())
        if n_val == 0:
            raise ValueError(f"fold {k}: no samples resolve after {val_start_k}.")
        # create_train_validation_split uses n_val = int(n * validation_split) -- TRUNCATING; the +0.5
        # half-sample bump makes int() land exactly on n_val despite float truncation.
        split_fraction = (n_val + 0.5) / n
        del probe                                            # discard -- the probe never trains

        # ---- PASS 2: real fold predictor (training fires inside __init__, on the correct split). ----
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        predictor = predictor_cls(
            price_series=fold_series,
            validation_split=split_fraction,
            n_train_epochs=n_train_epochs if training_procedure is None else None,
            early_stopping_patience=early_stopping_patience,
            verbose=False, **frame_kwargs, **config)
        if training_procedure is not None:
            training_procedure(predictor, fold_series)       # 2.1/2.2 hook -- not implemented this pass

        # ---- hard tripwires, always on (§3c/§10.1) ----
        assert len(predictor.X) == n, "probe and real fold disagree on sample count"
        assert len(predictor.X_val) == n_val, \
            "rounding trick failed -- check create_train_validation_split"
        assert predictor.Y_dates_train[-1][-1] < predictor.X_dates_val[0][0], "train/val leakage"

        # metrics from post-training properties, coercing tensors to float (predictor_parametrisation_
        # loop's tensor-poisoning wart) and reusing predictor properties -- one formula, no drift.
        predictions_val = np.atleast_2d(np.asarray(predictor.predictions_val, dtype=float))
        targets_val = np.asarray(predictor.Y_val, dtype=float)
        labels = targets_val[:, -1] > 1.0
        n_pos, n_neg = int(labels.sum()), int((~labels).sum())
        dir_auc = direction_auc(predictor.direction_scores_val, labels)
        always_up = float(np.mean(labels))
        hit_rate = float(predictor.hit_rate_val)
        pred_std_ratio = float(predictor.prediction_std_ratio_val)
        final_step_mse = float(np.mean(((predictions_val[:, -1] - targets_val[:, -1]) * 100.0) ** 2))

        return FoldResult(
            fold=k, seed=seed,
            train_end=pd.Timestamp(predictor.Y_dates_train[-1, -1]),
            val_start=pd.Timestamp(predictor.X_dates_val[0, 0]),
            val_end=pd.Timestamp(predictor.Y_dates_val[-1, -1]),
            n_train=int(len(predictor.X_train)), n_val=int(len(predictor.X_val)),
            loss_val=float(predictor.loss_val), hit_rate_val=hit_rate,
            naive_loss_val=float(predictor.naive_loss_val), final_step_mse=final_step_mse,
            always_up_val=always_up, hr_edge_val=hit_rate - max(always_up, 1.0 - always_up),
            dir_auc=float(dir_auc), dir_auc_se=float(auc_se(dir_auc, n_pos, n_neg)),
            bal_acc=float(predictor.balanced_accuracy_val),
            pred_std_ratio=pred_std_ratio,
            pred_up_share=float(np.mean(predictions_val[:, -1] > 1.0)),
            collapsed=bool(pred_std_ratio < COLLAPSE_PSR_THRESHOLD),
            n_epochs_ran=int(predictor.n_train_epochs), best_epoch=int(predictor.best_epoch),
            runtime_s=time.perf_counter() - t0,
            predictions_val=predictions_val, targets_val=targets_val,
            reference_prices_val=np.asarray(predictor.X_reference_prices_val, dtype=float))

    results = []
    intended_val_starts, intended_val_ends = [], []
    for k in range(n_folds):
        val_end_k = series_end - (n_folds - 1 - k) * val_window
        val_start_k = val_end_k - val_window
        fold_series = price_series[price_series.index <= val_end_k]
        intended_val_starts.append(val_start_k)
        intended_val_ends.append(val_end_k)
        if verbose:
            print(f"  fold {k}/{n_folds - 1}: val window ({val_start_k.date()}, {val_end_k.date()}], "
                  f"series {len(fold_series)} rows", flush=True)
        fr = _run_fold({'fold': k, 'val_start': val_start_k, 'val_end': val_end_k,
                        'fold_series': fold_series})
        results.append(fr)

    # ---- cross-fold tripwires, always on (§10.2/§10.3) ----
    for k in range(1, n_folds):
        # intended calendar contiguity: fold k's val window starts exactly where fold k-1's ended.
        assert intended_val_starts[k] == intended_val_ends[k - 1], \
            f"fold {k} val window not contiguous with fold {k - 1}"
        # realised non-overlap: fold k's last val target strictly after fold k-1's (windows are
        # contiguous by construction, so strictly-increasing realised val_end proves no overlap).
        assert results[k].val_end > results[k - 1].val_end, \
            f"fold {k} realised val window overlaps fold {k - 1}"
        # expanding window => strictly more training samples each fold.
        assert results[k].n_train > results[k - 1].n_train, \
            f"n_train not strictly increasing at fold {k} (expanding-window violation)"

    return results


# ---------------------------------------------------------------------------------------------------
# Stage C driver + candidate set (§5)
# ---------------------------------------------------------------------------------------------------

# Constructor kwargs shared by every Stage C row (spelled out so each row is self-describing, B2 §2.3).
# use_volume_feature=False: STAGE_B_CONFIG_KEYS gained this key when multi-feature volume support
# landed (MULTI_FEATURE_VOLUME_AGENDA.md); every Stage C candidate is price-only, so it belongs here
# as a shared constant, not per-candidate -- its absence crashes run_stage_c_validation's
# `config = {k: spec[k] for k in STAGE_B_CONFIG_KEYS}` with a KeyError.
STAGE_C_COMMON = dict(lambda_dir=0.0, weight_decay=0.0, lambda_cls=0.0, class_balanced=True,
                      hidden_lstm_layer_size=64, n_lstm_layers=3, use_volume_feature=False,
                      lambda_vol=0.0)

# The exact Stage C scope (§5a) -- NOT "all presets". B2 winners (the shortlist under test), the
# native/production ratio incumbents (the normative reference the winner must beat), and the returns
# attribution arm (informational, never promoted -- §6). Incumbent dropout=0.3 is the class default
# the presets actually train with in production, so the reference row describes deployment, not the
# sweep's dropout choice. 'category' and 'role' are metadata (stripped before the constructor).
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
    # --- attribution arm: each incumbent geometry in 'returns' (§6); role='attribution', never promoted ---
    'c1_attribution': dict(category='c', role='attribution', rolling_window_size=15, forecast_horizon=3,
                           input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
    'c2_attribution': dict(category='c', role='attribution', rolling_window_size=40, forecast_horizon=5,
                           input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
    'd1_attribution': dict(category='d', role='attribution', rolling_window_size=16, forecast_horizon=2,
                           input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
    'd2_attribution': dict(category='d', role='attribution', rolling_window_size=24, forecast_horizon=3,
                           input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
    'd3_attribution': dict(category='d', role='attribution', rolling_window_size=48, forecast_horizon=6,
                           input_representation='returns', dropout=0.0, **STAGE_C_COMMON),
}

# Per-run CSV schema. Existing sweep column names are reused verbatim where they already exist (§5b) so
# a Stage C CSV reads like a Stage B one; the leading block is Stage C's new identity/diagnostic columns.
_STAGE_C_IDENTITY_COLS = ('Candidate', 'Role', 'Category', 'Fold', 'Seed')
_STAGE_C_METRIC_COLS = ('Train End', 'Val Start', 'Val End', 'n Train Samples', 'n Val Samples',
                        'Val Loss', 'Naive Val Loss', 'Val HR', 'Always-Up Val HR', 'HR Edge',
                        'Pred-Up Share', 'Dir AUC', 'Dir AUC SE', 'Bal Acc', 'Pred Std Ratio',
                        'Final-Step MSE', 'Collapsed', 'Best Epoch', 'Epochs Ran', 'Runtime s', 'Error')


def _stage_c_config_keys():
    """STAGE_B_CONFIG_KEYS, imported lazily to keep this module import-light."""
    from src.pipeline.predictors import STAGE_B_CONFIG_KEYS
    return STAGE_B_CONFIG_KEYS


def _fold_row(name: str, spec: dict, config: dict, fr: 'FoldResult') -> dict:
    """One per-run CSV row from a FoldResult, reusing the sweep loop's column names (§5b)."""
    row = {'Candidate': name, 'Role': spec['role'], 'Category': spec['category'],
           'Fold': fr.fold, 'Seed': fr.seed}
    for key in _stage_c_config_keys():
        row[key] = config[key]
    row.update({
        'Train End': str(fr.train_end), 'Val Start': str(fr.val_start), 'Val End': str(fr.val_end),
        'n Train Samples': fr.n_train, 'n Val Samples': fr.n_val,
        'Val Loss': fr.loss_val, 'Naive Val Loss': fr.naive_loss_val, 'Val HR': fr.hit_rate_val,
        'Always-Up Val HR': fr.always_up_val, 'HR Edge': fr.hr_edge_val,
        'Pred-Up Share': fr.pred_up_share, 'Dir AUC': fr.dir_auc, 'Dir AUC SE': fr.dir_auc_se,
        'Bal Acc': fr.bal_acc, 'Pred Std Ratio': fr.pred_std_ratio, 'Final-Step MSE': fr.final_step_mse,
        'Collapsed': fr.collapsed, 'Best Epoch': fr.best_epoch, 'Epochs Ran': fr.n_epochs_ran,
        'Runtime s': fr.runtime_s, 'Error': ''})
    return row


def _error_row(name: str, spec: dict, config: dict, error: str) -> dict:
    """A schema-complete error row (metrics NaN) so a failed candidate does not kill the run (§5b)."""
    row = {'Candidate': name, 'Role': spec['role'], 'Category': spec['category'],
           'Fold': np.nan, 'Seed': np.nan}
    for key in _stage_c_config_keys():
        row[key] = config[key]
    for col in _STAGE_C_METRIC_COLS:
        row.setdefault(col, np.nan)
    row['Error'] = repr(error)
    return row


def _summary_row(name: str, spec: dict, config: dict, agg: dict, error: str = '') -> dict:
    """One _summary.csv row per candidate (the §7 human-facing columns), from aggregate_folds."""
    fold_psrs = agg.get('fold_pred_std_ratios', [])
    return {
        'Candidate': name, 'Role': spec['role'], 'Category': spec['category'],
        'Repr': config['input_representation'],
        'RW': config['rolling_window_size'], 'FH': config['forecast_horizon'],
        'n Folds': agg.get('n_folds', np.nan), 'n Runs': agg.get('n_runs', np.nan),
        'Dir AUC fold-mean': agg.get('dir_auc_mean', np.nan),
        'Dir AUC fold-std': agg.get('dir_auc_std', np.nan),
        'Dir AUC min-fold': agg.get('dir_auc_min_fold', np.nan),
        'seed-spread Dir AUC': agg.get('seed_spread_dir_auc', np.nan),
        # P2 seed-ensembling (ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §3): NaN when n_repeats==1 or
        # predictions_val/targets_val were unavailable -- see ensemble_fold_dir_auc's docstring for
        # the lambda_cls==0-only limitation.
        'Ensemble Dir AUC fold-mean': agg.get('ensemble_dir_auc_mean', np.nan),
        'Ensemble Dir AUC fold-std': agg.get('ensemble_dir_auc_std', np.nan),
        'Per-Fold Ensemble Dir AUCs': agg.get('fold_ensemble_dir_aucs', []),
        'HR fold-mean': agg.get('hit_rate_mean', np.nan), 'HR fold-std': agg.get('hit_rate_std', np.nan),
        'HR-edge fold-mean': agg.get('hr_edge_mean', np.nan),
        'PSR fold-mean': float(np.nanmean(fold_psrs)) if fold_psrs else np.nan,
        'n Collapsed Folds': agg.get('n_collapsed_folds', np.nan),
        'Collapsed Folds': agg.get('collapsed_folds', []),
        'Per-Fold Dir AUCs': agg.get('fold_dir_aucs', []),
        'Per-Fold HRs': agg.get('fold_hit_rates', []),
        'Per-Fold PSRs': fold_psrs,
        'Error': error,
    }


def run_stage_c_validation(data_manager,
                           results_csv_path,
                           candidates: dict = None,
                           n_repeats_by_category: dict = None,
                           base_seed: int = 0,
                           save_fold_predictions: bool = True,
                           **walk_forward_overrides) -> 'tuple':
    """
    Drive the Stage C walk-forward study over a candidate set, crash-safe (§5b).

    For each candidate, resolves its category price series from ``data_manager``, runs
    ``walk_forward_validate`` once per seed repeat (paired ``base_seed + r`` across all candidates so
    seed is a blocking factor for the winner-vs-incumbent differences), appends one CSV row per fold
    immediately, then aggregates the repeats into a summary row. A failing candidate yields an error row
    and the loop continues -- a multi-hour run must not die at candidate 5 of 12.

    Parameters
    ----------
    data_manager : StockPriceDataManager
        Typed loosely to keep this module import-light; only its ``{c,d}_interp_prices`` attributes are
        read. Build it by copying ``workflow.py``'s constructor kwargs verbatim (offline study).
    results_csv_path : Path or str
        Per-run rows (one per candidate/fold/seed), appended incrementally.
    candidates : dict, optional
        Defaults to ``STAGE_C_CANDIDATES``. Pass a subset/superset to override scope.
    n_repeats_by_category : dict, optional
        Seed repeats per category (§8). Defaults to ``{'c': 2, 'd': 3}``.
    base_seed : int, default 0
    save_fold_predictions : bool, default True
        Write one ``.npz`` per candidate (fold predictions/targets/reference prices -- Stage D/E input).
    **walk_forward_overrides
        Forwarded to ``walk_forward_validate`` (e.g. ``n_folds``, ``n_train_epochs`` for a cheap run).

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        ``(per_run_frame, summary_frame)``. Also writes ``results_csv_path``, ``<stem>_summary.csv``,
        the ``.constants.json`` sidecar (harness settings + candidate dict, B2 pattern), and one
        ``<stem>_<candidate>.npz`` per candidate (if enabled).

    Notes
    -----
    Collapse propagation (§4): a candidate with ``n_collapsed_folds > 0`` triggers a loud printed
    warning and carries the flagged fold indices in its summary row. The ratio incumbents are *expected*
    to collapse in ~every fold (the honest production status quo the winner must beat), not an error.
    """
    from src.pipeline.predictors import STAGE_B_CATEGORY_FRAME, STAGE_B_INCUMBENTS, STAGE_B_CONFIG_KEYS

    candidates = STAGE_C_CANDIDATES if candidates is None else candidates
    n_repeats_by_category = {'c': 2, 'd': 3} if n_repeats_by_category is None else n_repeats_by_category
    results_csv_path = Path(results_csv_path)
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_csv_path = results_csv_path.with_name(f"{results_csv_path.stem}_summary.csv")

    # incumbency cross-check (cheap, catches preset drift): every incumbent/attribution geometry must
    # still be the preset STAGE_B_INCUMBENTS claims it is.
    for name, spec in candidates.items():
        if spec['role'] in ('incumbent', 'attribution'):
            geom = (spec['rolling_window_size'], spec['forecast_horizon'])
            expected = STAGE_B_INCUMBENTS.get(spec['category'], {}).get(geom)
            assert expected == name.split('_')[0], \
                f"{name}: geometry {geom} is not incumbent {name.split('_')[0]} in STAGE_B_INCUMBENTS " \
                f"(got {expected!r}) -- preset drift?"

    # self-describing sidecar (harness settings + full candidate dict), B2 pattern:
    sidecar = {'_harness_settings': {'base_seed': base_seed,
                                     'n_repeats_by_category': n_repeats_by_category,
                                     'save_fold_predictions': save_fold_predictions,
                                     'walk_forward_overrides': walk_forward_overrides},
               '_candidates': candidates}
    results_csv_path.with_suffix('.constants.json').write_text(
        json.dumps(sidecar, indent=2, default=str))

    def _write_incremental(row_dict):
        # append aligned to the existing header (positional to_csv would silently misalign columns if a
        # later row carried a different key set) -- same discipline as predictor_parametrisation_loop.
        row_df = pd.DataFrame([row_dict])
        if results_csv_path.exists():
            existing_cols = pd.read_csv(results_csv_path, nrows=0).columns
            extra = [c for c in row_df.columns if c not in existing_cols]
            if extra:
                print(f"Warning: dropping columns not in {results_csv_path.name}'s header: {extra}")
            row_df = row_df.reindex(columns=existing_cols)
        row_df.to_csv(results_csv_path, mode='a', header=not results_csv_path.exists(), index=False)

    per_run_rows, summary_rows = [], []
    for name, spec in candidates.items():
        category = spec['category']
        config = {k: spec[k] for k in STAGE_B_CONFIG_KEYS}
        price_series = getattr(data_manager, STAGE_B_CATEGORY_FRAME[category][1])
        n_repeats = n_repeats_by_category[category]
        print(f"\n=== Candidate {name} ({spec['role']}, cat {category}, "
              f"RW{config['rolling_window_size']}/FH{config['forecast_horizon']} "
              f"{config['input_representation']}), {n_repeats} seed(s) ===", flush=True)

        fold_results = []
        try:
            for r in range(n_repeats):
                seed = base_seed + r
                frs = walk_forward_validate(config, category, price_series, seed=seed,
                                            **walk_forward_overrides)
                for fr in frs:
                    row = _fold_row(name, spec, config, fr)
                    per_run_rows.append(row)
                    _write_incremental(row)
                fold_results.extend(frs)

            agg = aggregate_folds(fold_results)
            summary_rows.append(_summary_row(name, spec, config, agg))
            if agg['n_collapsed_folds'] > 0:
                note = " (expected for a ratio incumbent -- honest status quo)" \
                    if spec['role'] in ('incumbent',) else " -- promotion-BLOCKING without human sign-off"
                print(f"  !! COLLAPSE: {name} collapsed in {agg['n_collapsed_folds']} fold(s) "
                      f"{agg['collapsed_folds']} (PSR < {COLLAPSE_PSR_THRESHOLD}){note}", flush=True)

            if save_fold_predictions:
                arrays = {}
                for fr in fold_results:
                    tag = f"fold{fr.fold}_seed{fr.seed}"
                    arrays[f"{tag}_predictions"] = fr.predictions_val
                    arrays[f"{tag}_targets"] = fr.targets_val
                    arrays[f"{tag}_reference_prices"] = fr.reference_prices_val
                npz_path = results_csv_path.with_name(f"{results_csv_path.stem}_{name}.npz")
                np.savez(npz_path, **arrays)
        except Exception as e:
            per_run_rows.append(_error_row(name, spec, config, e))
            _write_incremental(per_run_rows[-1])
            summary_rows.append(_summary_row(name, spec, config, {}, error=repr(e)))
            print(f"  CANDIDATE {name} FAILED: {e!r}", flush=True)

    per_run_frame = pd.DataFrame(per_run_rows)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(summary_csv_path, index=False)
    return per_run_frame, summary_frame
