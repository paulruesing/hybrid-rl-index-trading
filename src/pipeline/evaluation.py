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
    dates_val: 'np.ndarray' = field(repr=False, default=None)  # per-sample as-of date
                                                                 # (X_dates_val[:, -1]),
                                                                 # WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md §1.3
    # checkpoint-selection scheme (FINDINGS_LEDGER.md #72); None on FoldResults pickled before the field
    # existed -- those all used 'same_window':
    selection: str = None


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


def stitch_fold_predictions(fold_results: list) -> pd.Series:
    """
    Concatenate one walk_forward_validate() call's FoldResults (single seed, oldest-fold-first --
    do NOT pass multiple seeds' results here un-averaged; see ensemble_fold_dir_auc for the
    seed-averaging convention this would need to follow first) into one continuous, time-indexed
    potential series.

    potential[dates_val[i]] = predictions_val[i, -1] - 1.0 for every sample in every fold
    (WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md §1.4's verified equivalence to
    RLTradingEnv.compute_predicted_potentials' convention), concatenated in fold order. Folds are
    contiguous by construction (walk_forward_validate's own cross-fold tripwires, above) so no
    gap-filling is needed -- only an assertion that this holds for the specific fold_results passed
    in, since this function does not re-derive it.

    Parameters
    ----------
    fold_results : list of FoldResult
        Output of one walk_forward_validate() call (a single seed). Every element must have
        dates_val/predictions_val populated -- raises AssertionError otherwise, naming the first
        offending fold, rather than silently producing a shorter series.

    Returns
    -------
    pd.Series
        Index: pd.DatetimeIndex of as-of dates (sorted, strictly increasing -- asserted, not assumed).
        Values: potential (predictions_val[:, -1] - 1.0), float.

    Raises
    ------
    AssertionError
        If any fold is missing dates_val/predictions_val, or if the concatenated date index is not
        strictly increasing (would indicate fold_results were not passed in fold order, or came from
        different walk_forward_validate calls with inconsistent boundaries).
    """
    dates, potentials = [], []
    for i, fr in enumerate(fold_results):
        assert fr.dates_val is not None and fr.predictions_val is not None, \
            f"fold {fr.fold} (position {i}): dates_val/predictions_val not populated -- re-run " \
            f"walk_forward_validate with the FoldResult.dates_val change."
        dates.append(pd.to_datetime(fr.dates_val))
        potentials.append(fr.predictions_val[:, -1] - 1.0)
    all_dates = pd.DatetimeIndex(np.concatenate(dates))
    all_potentials = np.concatenate(potentials)
    assert all_dates.is_monotonic_increasing, \
        "concatenated as-of dates are not strictly increasing -- fold_results not in fold order, " \
        "or from inconsistent walk_forward_validate calls (WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md §1.2/§4.2)."
    return pd.Series(data=all_potentials, index=all_dates, name='potential')


# Category defaults for the walk-forward fold scheme (§0c / §3a). c: 8 folds x 182-day val windows
# (~126 samples each); d: 4 folds x 365-day val windows (~52 samples each); both span the same last
# ~4 calendar years. Epoch caps match the B2 §2.1 anchors (d-returns best epochs reached 49).
_CATEGORY_FOLD_DEFAULTS = {
    'c': {'n_folds': 8, 'val_window_days': 182, 'n_train_epochs': 60},
    'd': {'n_folds': 4, 'val_window_days': 365, 'n_train_epochs': 80},
}

WALK_FORWARD_SELECTIONS = ('nested', 'same_window')
_NESTED_CLASSES = {}


def _nested_selection_class(predictor_cls):
    """
    Subclass of ``predictor_cls`` whose ``run_training`` early-stops/selects on an inner train slice.

    While training runs, ``dataloader_train`` serves train samples ``[0, n_tr - n_in - gap)`` and
    ``dataloader_val`` serves ``[n_tr - n_in, n_tr)``: a selection slice the size of the scored val split
    at the end of the training data, separated from the fit slice by ``gap = forecast_horizon`` samples so
    no fit target overlaps a selection target. Early stopping, best-weight restore and the plateau LR
    scheduler therefore never see the scored val split (FINDINGS_LEDGER.md #72). Outside training the
    loaders, and every ``*_val`` property, refer to the real val split as usual.

    Parameters
    ----------
    predictor_cls : type
        ``LSTMPredictor`` or ``TransformerPredictor`` (both inherit ``NNPredictor.run_training``).

    Returns
    -------
    type
        Cached subclass; each instance records ``nested_selection = (n_train, n_inner_sel, n_inner_fit)``.

    Raises
    ------
    ValueError
        At training time, if the train split is too small for fit slice > selection slice.
    """
    if predictor_cls in _NESTED_CLASSES:
        return _NESTED_CLASSES[predictor_cls]
    from torch.utils.data import DataLoader, Subset

    class _Nested(predictor_cls):
        _inner = False
        nested_selection = None

        def run_training(self, *args, **kwargs):
            n_tr, n_in, gap = len(self.X_train), len(self.X_val), int(self.forecast_horizon)
            if n_tr - n_in - gap <= n_in:
                raise ValueError(f"train split too small for nested selection ({n_tr} train, {n_in} val, "
                                 f"gap {gap}); use selection='same_window' or fewer/shorter folds.")
            self._inner_fit = list(range(0, n_tr - n_in - gap))
            self._inner_sel = list(range(n_tr - n_in, n_tr))
            self.nested_selection = (n_tr, n_in, len(self._inner_fit))
            self._inner = True
            try:
                return super().run_training(*args, **kwargs)
            finally:
                # predictions cached during training were computed on the inner loaders -- drop them so
                # predictions_val/loss_val/hit_rate_val recompute on the real val split.
                self._inner = False
                self._predictions_val = self._predictions_train = None

        @property
        def dataloader_train(self):
            if self._inner:
                return DataLoader(Subset(self.dataset_train, self._inner_fit), batch_size=self.batch_size,
                                  shuffle=True)
            return super().dataloader_train

        @property
        def dataloader_val(self):
            if self._inner:
                return DataLoader(Subset(self.dataset_train, self._inner_sel), batch_size=self.batch_size,
                                  shuffle=False)
            return super().dataloader_val

    _Nested.__name__ = _Nested.__qualname__ = f"NestedSelection{predictor_cls.__name__}"
    _NESTED_CLASSES[predictor_cls] = _Nested
    return _Nested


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
                          selection: str = 'nested',
                          verbose: bool = True) -> list:
    """
    Expanding-window walk-forward validation of ONE predictor config across regime folds.

    Trains a fresh predictor per fold on an anchored (expanding) window ending at each fold's val
    window, evaluates on that window, and returns one ``FoldResult`` per fold (oldest first). By default
    (``selection='nested'``) early stopping, best-weight restore and the LR scheduler run on an inner slice
    at the end of each fold's training data, so the scored val block is never seen during training.
    ``selection='same_window'`` is the pre-2026-10-25 behaviour, where the scored val block also selects the
    checkpoint. That leaks the block's labels: for near-collapsed models the restored epoch is "the output
    level that best fits this window's drift" (corr of fold-mean prediction with the fold's own mean target
    0.56-0.94 vs ~0 under nested; FINDINGS_LEDGER.md #72). Keep it only to reproduce old results. Every fold trains from fresh random init: warm-starting fold k+1 from fold k would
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
        Under ``selection='nested'`` the inner-slice loaders apply to any ``run_training`` call it makes.
    selection : {'nested', 'same_window'}, default 'nested'
        Checkpoint-selection scheme (see above). Recorded on every ``FoldResult.selection``.
    verbose : bool, default True

    Returns
    -------
    list of FoldResult
        One per fold, oldest first.

    Raises
    ------
    ValueError
        If a fold's val window catches no resolving samples, ``selection`` is unknown, or (nested) a
        fold's train split is too small for the inner slice.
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

    if selection not in WALK_FORWARD_SELECTIONS:
        raise ValueError(f"selection must be one of {WALK_FORWARD_SELECTIONS}, got {selection!r}.")
    predictor_cls = {'LSTM': LSTMPredictor, 'Transformer': TransformerPredictor}[architecture]
    if selection == 'nested':
        predictor_cls = _nested_selection_class(predictor_cls)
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
        if selection == 'nested':
            assert predictor.nested_selection is not None, "nested selection did not run"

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
            reference_prices_val=np.asarray(predictor.X_reference_prices_val, dtype=float),
            dates_val=np.asarray(predictor.X_dates_val[:, -1]),
            selection=selection)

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


# ---------------------------------------------------------------------------------------------------
# Stage D -- transaction-cost-aware evaluation (PHASE2_IMPLEMENTATION_AGENDA.md item 2.4, §5)
# ---------------------------------------------------------------------------------------------------
#
# Cost model decided in §5b -- restated here because it is the one place the original roadmap turned
# out to be wrong: the roadmap wanted empirical bid/ask spreads from the scraped portfolio CSVs
# (data/portfolios/*Scraped Certificate Set*.csv). Those columns do not exist. What the CSVs DO carry,
# via KOCertificate, is `risk_premium` -- the issuer's constant absolute markup over intrinsic value
# (`price_series = intrinsic_value_series + risk_premium`, financial_products.py's `price_series`
# property). That premium is real money, paid on entry and not recovered at exit or knock-out -- a
# genuine holding cost -- but it is NOT the bid-ask spread. Extending
# `web_interaction.fetch_future_info_from_boerse_fra` to scrape true spreads would upgrade this proxy;
# it is a deliberate follow-up (§7), not built here. The per-round-trip cost used below is therefore:
#   2 * commission_rate                                  (RLTradingEnv's own friction floor: buys at
#                                                          `price * (1 + commission_rate)` L501, sells
#                                                          at `price * (1 - commission_rate)` L561)
# + premium_for_leverage(curve, L)                        (the leverage-scaling component, from
#                                                          derive_premium_curve)
# + financing_rate_pa * (L - 1) * h / 365                 (financing drag, derived below)
# + P_KO(L, h)                                             (knock-out risk, §5e)

_PREMIUM_OUTLIER_GUARD = 0.10   # rel_premium above this is a bad-scrape guard, not a real cost (§5c.3).
_BUSINESS_DAY_MINUTES = 60 * 14   # 14h trading day (8:00-22:00) -- matches predictors.py's preset tables.


def derive_premium_curve(portfolio_dir: Path, underlying_price_series: pd.Series,
                         leverage_bins=(1, 2, 3, 4, 5, 7, 10)) -> pd.DataFrame:
    """
    Empirical, leverage-bucketed KO-certificate issuer-premium curve from scraped portfolio snapshots.

    For every ``"...Scraped Certificate Set...csv"`` file in ``portfolio_dir`` (the
    ``filemgmt.file_title`` naming convention -- ``"YYYY-MM-DD HH_MM_SS <title>.csv"``; the
    ``"Artificial"`` set from ``KOCertificateSet.initialise_products_from_leverage`` is skipped, it has
    no real premium), loads the certificates via ``KOCertificateSet.load_from_csv`` and reads off each
    certificate's leverage and relative premium (``risk_premium / price``) AT the scrape timestamp
    parsed from the filename (nearest-prior lookup via ``Series.asof``, since the underlying price
    series need not carry the exact scrape instant).

    Caveat (§5b -- the reason this function exists instead of a bid/ask lookup): the roadmap originally
    wanted real bid/ask spreads from these CSVs. They are not present -- only ``risk_premium``, the
    issuer's constant absolute markup over intrinsic value. That IS a real, paid-once holding cost
    (entry premium is not recovered at exit or knock-out), which is why it is used here as the
    leverage-scaling cost component -- but it is NOT the bid-ask spread; true-spread scraping is a
    deliberate follow-up (§7), not built here.

    Parameters
    ----------
    portfolio_dir : Path
        Directory to glob (``data/portfolios/`` in production).
    underlying_price_series : pd.Series
        Index-scaled underlying price series (same scale as the certificates' stored base prices) --
        e.g. ``data_manager.non_etf_env_interp_prices``, exactly as ``workflow.py`` loads it for the
        same ``KOCertificateSet.load_from_csv`` call. Must cover, by EXACT label, every certificate's
        ``date_base_price_tuple``/``date_base_price_tuple2`` anchor dates (``KOCertificate.
        base_price_series`` looks these up via ``date_index.get_loc``, which requires an exact match),
        and must extend at least up to each file's scrape timestamp for the ``asof`` price/leverage
        lookup.
    leverage_bins : tuple of float, default (1, 2, 3, 4, 5, 7, 10)
        Bucket edges for ``pd.cut`` (right-closed, e.g. ``(1, 2]``).

    Returns
    -------
    pd.DataFrame
        One row per leverage bucket (including empty ones, so thin buckets stay visible to the
        operator): columns ``leverage_bucket`` (``pd.Interval``), ``n``, ``median_rel_premium``,
        ``mean_rel_premium``, ``p90_rel_premium``. If no files match or no points survive the filters,
        returns a zero-row frame with the same columns.

    Notes
    -----
    Per-certificate filters (§5c.3), applied before bucketing: knocked-out certificates (``leverage ==
    0``, per ``KOCertificate.leverage_series``'s ``is_ko_series`` zeroing) and ``rel_premium >
    0.10`` (bad-scrape guard) are dropped. The median is the curve ``premium_for_leverage`` reads
    downstream -- scrapes contain outliers, and premium is expected to *increase* with leverage
    (roughly constant in absolute terms while price shrinks as leverage grows).
    """
    portfolio_dir = Path(portfolio_dir)
    underlying_price_series = underlying_price_series.sort_index()
    columns = ['leverage_bucket', 'n', 'median_rel_premium', 'mean_rel_premium', 'p90_rel_premium']

    records = []
    for file in sorted(portfolio_dir.glob("*Scraped Certificate Set*.csv")):
        if "Artificial" in file.name:
            continue
        try:
            scrape_ts = pd.Timestamp(datetime.strptime(file.name[:19], '%Y-%m-%d %H_%M_%S'))
        except ValueError:
            print(f"Warning: {file.name!r} does not match the filemgmt.file_title timestamp "
                 f"convention -- skipping.")
            continue

        from src.pipeline.financial_products import KOCertificateSet   # import-light (§ module docstring)
        try:
            cert_set = KOCertificateSet.load_from_csv(str(file),
                                                      underlying_price_series=underlying_price_series)
        except Exception as e:
            print(f"Warning: could not load {file.name!r}: {e!r} -- skipping.")
            continue

        for product in cert_set.ko_certificates:
            try:
                price = product.price_series.asof(scrape_ts)
                leverage = product.leverage_series.asof(scrape_ts)
            except Exception as e:
                print(f"Warning: {file.name!r} isin={product.isin!r}: {e!r} -- skipping certificate.")
                continue
            if price is None or leverage is None or pd.isna(price) or pd.isna(leverage):
                continue
            if leverage == 0:                                      # KO breached (§5c.3)
                continue
            rel_premium = product.risk_premium / price
            if rel_premium > _PREMIUM_OUTLIER_GUARD:                # bad-scrape guard (§5c.3)
                continue
            records.append({'leverage': float(leverage), 'rel_premium': float(rel_premium)})

    if not records:
        return pd.DataFrame(columns=columns)

    points = pd.DataFrame.from_records(records)
    points['leverage_bucket'] = pd.cut(points['leverage'], bins=leverage_bins)
    grouped = points.groupby('leverage_bucket', observed=False)['rel_premium']
    curve = grouped.agg(n='count', median_rel_premium='median', mean_rel_premium='mean',
                        p90_rel_premium=lambda s: s.quantile(0.90)).reset_index()
    return curve[columns]


def premium_for_leverage(curve: pd.DataFrame, L: float) -> float:
    """
    Bucket-median relative premium for leverage ``L``, falling back to the nearest populated bucket.

    §5c.5: the live portfolio is concentrated at low leverage, so high-leverage buckets may be thin or
    empty; rather than returning NaN (which would silently zero out the cost term downstream), fall back
    to the closest bucket (by interval midpoint) that has at least one point.

    Parameters
    ----------
    curve : pd.DataFrame or None
        Output of ``derive_premium_curve``. ``None`` or empty returns ``0.0`` -- the explicit "no
        premium data available" case, under which the caller's cost model degrades to commission +
        financing + KO only.
    L : float
        Leverage to look up.

    Returns
    -------
    float
        Relative premium (fraction of certificate price), or ``0.0`` if no bucket has any data.
    """
    if curve is None or curve.empty:
        return 0.0
    populated = curve[(curve['n'] > 0) & curve['median_rel_premium'].notna()]
    if populated.empty:
        return 0.0
    for _, row in populated.iterrows():
        if L in row['leverage_bucket']:
            return float(row['median_rel_premium'])
    # fallback for L outside every bucket (e.g. exactly at the leftmost bucket's open boundary, such as
    # L=1.0 against a (1,2] bucket -- found 2026-07-27): .apply on a Categorical-dtype column can return
    # a Series that still carries categorical dtype, which breaks float subtraction below. Force a plain
    # float array first.
    mids = pd.Series([float(iv.mid) for iv in populated['leverage_bucket']], index=populated.index)
    nearest = (mids - L).abs().idxmin()
    return float(populated.loc[nearest, 'median_rel_premium'])


def _business_days_per_step(preset_type: str) -> float:
    """
    Business days spanned by ONE forecast-horizon column, from a preset/candidate name's category.

    Looks up the category letter's ``sampling_rate_minutes`` from ``predictors.STAGE_B_CATEGORY_FRAME``
    (imported lazily, § module docstring) rather than duplicating the constant, and divides by
    ``_BUSINESS_DAY_MINUTES``. Keyed on the leading category letter alone (constant within a category
    regardless of RW/FH), which lets one lookup serve both legacy preset labels (``'c1'``, ``'d3'``, ...)
    and Stage C candidate names (``'c_b2_winner'``, ``'d3_incumbent'``, ...) -- both start with their
    category letter.
    """
    if not preset_type:
        raise ValueError("preset_type must be a non-empty string starting with 'b', 'c', or 'd'.")
    from src.pipeline.predictors import STAGE_B_CATEGORY_FRAME
    category = preset_type.strip().lower()[0]
    if category not in STAGE_B_CATEGORY_FRAME:
        raise ValueError(f"preset_type {preset_type!r} must start with one of "
                         f"{sorted(STAGE_B_CATEGORY_FRAME)} (the category letter); got {category!r}.")
    sampling_rate_minutes, _ = STAGE_B_CATEGORY_FRAME[category]
    return sampling_rate_minutes / _BUSINESS_DAY_MINUTES


def _ko_touch_probability(L: float, h: float, daily_sigma: float) -> float:
    """
    Reflection-principle touch probability (§5e): P(driftless random walk touches ``-1/L`` within ``h``
    days) = ``2 * Phi(-(1/L) / (daily_sigma * sqrt(h)))``.

    A KO certificate at leverage ``L`` is knocked out when the underlying touches the base price -- a
    drawdown of ``1/L`` from entry (exactly, at zero premium: ``L = U / price ~= U / ((U-B)) => distance
    = (U-B)/U = 1/L``). This proxy only needs the driftless-random-walk + reflection-principle
    assumption; it is not a pricing model.

    Returns 0.0 for degenerate inputs (``L <= 0``, ``h <= 0``, or ``daily_sigma <= 0`` -- the last is
    also the documented "no volatility assumed => no knock-out risk priced" escape hatch).

    Sanity anchors (pinned in tests/test_evaluation.py): ``P_KO(1, h)`` ~= 0 for any reasonable ``h``
    (100% buffer to the base price); ``P_KO(5, 42)`` at ``daily_sigma=0.01`` ~= 0.002 (small for c-preset
    horizons, material only for d3's ~6-week horizon at higher leverage).
    """
    if L is None or L <= 0 or h <= 0 or daily_sigma is None or daily_sigma <= 0:
        return 0.0
    z = -(1.0 / L) / (daily_sigma * np.sqrt(h))
    return float(2.0 * _norm.cdf(z))


def evaluate_signal_after_costs(predictions: np.ndarray, targets: np.ndarray,
                                preset_type: str,
                                leverage_categories=(1., 2., 3., 4., 5.),
                                premium_curve: pd.DataFrame = None,
                                daily_sigma: float = None,
                                commission_rate: float = 0.001,
                                financing_rate_pa: float = 0.03,
                                ) -> pd.DataFrame:
    """
    Per-trade P&L simulation in ratio space, scored against the break-even hit rate (§5d-§5f).

    All quantities are per unit stake, ratio space (post Phase 1: ``targets[:, -1]`` is the realised
    end-of-horizon ratio, ``predictions[:, -1]`` the predicted one). Per sample ``i`` and leverage ``L``::

        u_i     = targets[i, -1] - 1                     # realised underlying return over the horizon
        s_i     = sign(predictions[i, -1] - 1)            # signal direction (s_i == 0 samples are
                                                          #  excluded from every direction, incl. pooled)
        gross_i = clip(L * s_i * u_i, min=-1.0)           # leveraged return; floored at -100% (the KO
                                                          #  structure caps loss at the stake -- losses
                                                          #  beyond that are priced separately below)
        net_i   = gross_i - round_trip_cost(L) - ko_cost(L)

    with ``round_trip_cost(L) = 2*commission_rate + premium_for_leverage(curve, L) +
    financing_rate_pa*(L-1)*h/365`` and ``ko_cost(L) = P_KO(L, h)`` (§5e -- knock-out is total loss of
    stake, so the touch probability doubles as the cost in ratio units).

    Financing term derivation (grounded, not hand-waved -- §5d): the issuer raises the base price by
    ``financing_rate_pa`` p.a. (``KOCertificate.enforce_base_price_increase_per_annum``, the
    ``abs_increase_pa=.03`` production call in workflow.py), so the certificate loses ``dB * ratio`` of
    value per unit time; relative to the certificate price ``(U-B)*ratio`` with ``B = U*(1-1/L)``, that
    is ``financing_rate_pa*(L-1)/365`` per day.

    ``h`` -- the holding horizon -- is ``predictions.shape[1]`` (the forecast-horizon column count)
    converted to business days via the preset/candidate's category cadence (see
    ``_business_days_per_step``: c-category steps are 1 business day each, d-category 5, b-category
    1/14). Per §5d this is used directly as "days" in both the financing and KO terms (the roadmap's own
    accepted simplification -- business-day count instead of calendar-day count; the term is small at
    these horizons either way).

    ``daily_sigma`` caveat: §5e's derivation assumes a caller with access to the underlying price series
    ("std of daily log returns over the trailing 60 trading days of the c-series"), but this function's
    normative signature (deliberately, per the agenda) takes no price series -- only predictions/targets.
    When ``daily_sigma`` is ``None`` this function therefore falls back to a per-business-day sigma
    implied by ``targets`` itself: the flattened step-to-step log return across every sample and step
    (same log-step convention as ``realized_vol_target``), rescaled from per-step to per-business-day via
    the category cadence (variance scales with time under the random-walk assumption ``_ko_touch_
    probability`` already uses). This is a conservative, self-contained proxy -- callers that have a
    fold-appropriate trailing realised vol (the walk-forward harness does) should pass it explicitly.

    Parameters
    ----------
    predictions, targets : np.ndarray
        Ratio-space, shape ``(N, forecast_horizon)``. Only the final column is used (the resolved,
        final-step move -- Phase 1's convention throughout this module).
    preset_type : str
        A legacy preset label (``'b1'`` ... ``'d3'``) or a Stage C candidate name (``'c_b2_winner'``,
        ...) -- only its leading category letter is used (see ``_business_days_per_step``).
    leverage_categories : tuple of float, default (1., 2., 3., 4., 5.)
        Leverage values to simulate a round trip at.
    premium_curve : pd.DataFrame, optional
        Output of ``derive_premium_curve``. ``None`` => zero premium cost (documented caveat).
    daily_sigma : float, optional
        Trailing realised daily (business-day) volatility of log returns. ``None`` => the ``targets``-
        implied fallback above.
    commission_rate : float, default 0.001
        Matches ``RLTradingEnv``'s convention exactly (buy at ``price*(1+commission_rate)``, sell at
        ``price*(1-commission_rate)`` -- rl_environments.py); round trip is ``2*commission_rate``.
    financing_rate_pa : float, default 0.03
        Matches the production ``enforce_base_price_increase_per_annum(abs_increase_pa=.03)`` call.

    Returns
    -------
    pd.DataFrame
        One row per (leverage, direction in {'long', 'short', 'pooled'}) -- ``leverage_categories`` rows
        times 3. Columns: ``preset, L, direction, n_signals, p, W, Lo, spread_cost, financing_cost,
        ko_prob, expected_net_per_trade, p_breakeven, edge, tradeable``. ``p`` is the leveraged hit rate
        (``mean(gross_i > 0)`` -- leverage does not change sign, so this equals the directional hit
        rate); ``W``/``Lo`` are win/loss magnitudes; ``p_breakeven = (Lo + C) / (W + Lo)`` with
        ``C = spread_cost + financing_cost + ko_prob``; ``edge = p - p_breakeven``;
        ``tradeable = edge > 0``. A direction with zero surviving signals (``n_signals == 0`` -- e.g. an
        all-flat predictor) reports ``NaN`` for every derived metric and ``tradeable = False``, never a
        division error. ``Lo == 0`` (no losing samples in the subset) is a legitimate, finite case:
        ``p_breakeven`` reduces to ``C / W``.

    Notes
    -----
    **Interpretation guard**: ``expected_net_per_trade`` here is per-signal-per-horizon and assumes ONE
    round trip per signal at full stake; the live agent trades thresholds and partial positions, so this
    is a *signal quality* metric, not a portfolio P&L forecast. Its job is exactly the roadmap's: "this
    preset needs > p_breakeven hit rate to be worth trading after costs" -- compare against the
    walk-forward ``hit_rate_mean``/``hit_rate_lower_bound`` per preset (``aggregate_folds``), which is
    the single most decision-relevant table Phase 2 produces.
    """
    predictions = np.atleast_2d(np.asarray(predictions, dtype=float))
    targets = np.atleast_2d(np.asarray(targets, dtype=float))
    if predictions.shape != targets.shape:
        raise ValueError(f"predictions {predictions.shape} and targets {targets.shape} must have the "
                         f"same shape.")

    business_days_per_step = _business_days_per_step(preset_type)
    h = predictions.shape[1] * business_days_per_step

    if daily_sigma is None:
        # targets-implied fallback -- see the docstring caveat above.
        step_log_returns = np.diff(np.log(np.clip(targets, 1e-6, None)), axis=1, prepend=0.0)
        step_sigma = float(np.std(step_log_returns))
        daily_sigma = step_sigma / np.sqrt(business_days_per_step) if business_days_per_step > 0 \
            else step_sigma

    u = targets[:, -1] - 1.0
    s = np.sign(predictions[:, -1] - 1.0)

    rows = []
    for L in leverage_categories:
        gross = np.clip(L * s * u, a_min=-1.0, a_max=None)
        spread_cost = 2.0 * commission_rate + premium_for_leverage(premium_curve, L)
        financing_cost = financing_rate_pa * (L - 1.0) * h / 365.0
        ko_prob = _ko_touch_probability(L, h, daily_sigma)
        round_trip_cost = spread_cost + financing_cost
        total_cost = round_trip_cost + ko_prob * 1.0
        net = gross - total_cost

        for direction, mask in (('long', s > 0), ('short', s < 0), ('pooled', s != 0)):
            n_signals = int(mask.sum())
            if n_signals == 0:
                p = w = lo = expected_net = p_breakeven = edge = np.nan
                tradeable = False
            else:
                g = gross[mask]
                win, loss = g > 0, g <= 0
                p = float(win.mean())
                w = float(g[win].mean()) if win.any() else np.nan
                lo = float(-g[loss].mean()) if loss.any() else 0.0   # Lo=0 (no losses) is finite, §5f.3
                expected_net = float(net[mask].mean())
                denom = w + lo
                if not np.isnan(denom) and denom != 0:
                    p_breakeven = float((lo + total_cost) / denom)
                    edge = p - p_breakeven
                    tradeable = bool(edge > 0)
                else:
                    p_breakeven = edge = np.nan
                    tradeable = False

            rows.append({
                'preset': preset_type, 'L': L, 'direction': direction, 'n_signals': n_signals,
                'p': p, 'W': w, 'Lo': lo, 'spread_cost': spread_cost,
                'financing_cost': financing_cost, 'ko_prob': ko_prob,
                'expected_net_per_trade': expected_net, 'p_breakeven': p_breakeven,
                'edge': edge, 'tradeable': tradeable,
            })

    return pd.DataFrame(rows, columns=['preset', 'L', 'direction', 'n_signals', 'p', 'W', 'Lo',
                                       'spread_cost', 'financing_cost', 'ko_prob',
                                       'expected_net_per_trade', 'p_breakeven', 'edge', 'tradeable'])


def transaction_cost_report(fold_results_per_preset: dict, **kwargs) -> pd.DataFrame:
    """
    Convenience driver: runs ``evaluate_signal_after_costs`` on walk-forward fold predictions per preset.

    Parameters
    ----------
    fold_results_per_preset : dict
        ``{preset_label: [FoldResult, ...]}`` -- e.g. one list of ``walk_forward_validate`` results per
        Stage C candidate or legacy preset. Each preset's fold predictions/targets are concatenated
        across folds (more OOS samples across regimes, per §5a) before the per-trade simulation.
    **kwargs
        Forwarded to ``evaluate_signal_after_costs`` (``leverage_categories``, ``premium_curve``,
        ``daily_sigma``, ``commission_rate``, ``financing_rate_pa``).

    Returns
    -------
    pd.DataFrame
        The concatenated per-(preset, L, direction) report across all presets. Also printed in full
        (§5f: "the quarterly operator may paste the summary into the chat manually" -- no chatbot wiring
        here, no cron). Presets whose folds carry no ``predictions_val``/``targets_val`` (the optional,
        default-``None`` ``FoldResult`` fields) are skipped with a warning rather than crashing the
        whole report.
    """
    reports = []
    for preset, fold_results in fold_results_per_preset.items():
        usable = [fr for fr in fold_results
                 if getattr(fr, 'predictions_val', None) is not None
                 and getattr(fr, 'targets_val', None) is not None]
        if not usable:
            print(f"Warning: preset {preset!r} has no fold predictions_val/targets_val available -- "
                 f"skipping.")
            continue
        predictions = np.concatenate([np.atleast_2d(fr.predictions_val) for fr in usable], axis=0)
        targets = np.concatenate([np.atleast_2d(fr.targets_val) for fr in usable], axis=0)
        reports.append(evaluate_signal_after_costs(predictions, targets, preset_type=preset, **kwargs))

    report = pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()
    with pd.option_context('display.max_rows', None, 'display.width', 160):
        print(report.to_string(index=False))
    return report


# ============================================================================================
# Stage E -- live drift monitoring (PHASE2_IMPLEMENTATION_AGENDA.md item 2.3, §4). Logic lives here;
# workflow.py's monitor_drift() is a thin wrapper supplying live objects (data_manager, chatter). This
# split mirrors Stage C/D above: evaluation.py stays import-light and independently testable, workflow.py
# owns scheduling/side-effects only. 2026-07-27: this is the piece that was designed but never built --
# `DASHBOARD_AGENDA.md`'s drift-status page and `data/prediction_tracking/drift_checks.csv` have been
# waiting on it.
# ============================================================================================

def save_walk_forward_baseline(results_per_preset: dict, directory: Path, procedure_label: str) -> Path:
    """
    Persist walk-forward fold aggregates (one `aggregate_folds()` dict per preset) as the baseline
    `monitor_drift` compares live metrics against.

    Parameters
    ----------
    results_per_preset : dict
        `{preset_type: aggregate_folds(fold_results)}` -- as produced by a `walk_forward_validate` +
        `aggregate_folds` pass over the presets currently in production.
    directory : Path
        Directory to write into (`workflow.py`'s `WALK_FORWARD_BASELINES`); created if missing.
    procedure_label : str
        e.g. `'fresh'` or `'two_stage_recency'` -- records which training procedure produced the
        checkpoints these bounds describe. `monitor_drift` refuses to compare against a baseline whose
        procedure differs from current production (§1d) -- prevents a stale-procedure comparison.

    Returns
    -------
    Path
        The written file's path.
    """
    import src.utils.file_management as filemgmt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {'created': pd.Timestamp.now().isoformat(), 'procedure': procedure_label,
              'presets': results_per_preset}
    file_path = directory / filemgmt.file_title('Walk-Forward Baseline', dtype_suffix='.json')
    with open(file_path, 'w') as f:
        json.dump(payload, f, indent=2, default=str)
    return file_path


def load_latest_baseline(directory: Path) -> dict:
    """
    Load the most recently-written walk-forward baseline JSON from `directory`.

    Returns
    -------
    dict or None
        `{'created': ..., 'procedure': ..., 'presets': {...}}`, or `None` if `directory` doesn't exist
        or has no baseline file yet (the explicitly-required "no baseline" edge case, §4d) -- callers
        must not treat this as an error.
    """
    import src.utils.file_management as filemgmt
    directory = Path(directory)
    try:
        file_path = filemgmt.most_recent_file(directory, suffix_to_consider='.json')
    except (ValueError, FileNotFoundError):
        return None
    with open(file_path) as f:
        return json.load(f)


_PREDICTION_LOG_COLUMNS = ('prediction_timestamp', 'predictor_name', 'preset_type', 'architecture',
                          'reference_price', 'predicted_price', 'predicted_ratio', 'target_timestamp',
                          'resolved', 'actual_price', 'actual_ratio', 'hit', 'sq_error_scaled')


def log_live_predictions(pred_price_dict: dict, predictor_instances: list, tracking_file: Path) -> int:
    """
    Append one row per predictor to the live-prediction log (§4a), for later resolution by
    `resolve_live_predictions`.

    Parameters
    ----------
    pred_price_dict : dict
        `{predictor.name: (predictor_input, predicted_price_series)}` -- `RLTradingEnv.
        compute_predicted_prices()`'s own return shape. A predictor whose rolling window couldn't be
        filled that day is already absent from this dict (compute_predicted_prices skips it) and is
        silently skipped here too, matching that upstream behaviour.
    predictor_instances : list
        The env's predictor instances, for `.name`/`.preset_type`/architecture attribution.
    tracking_file : Path
        `data/prediction_tracking/live_predictions.csv` in production. Created (with header) on first
        write.

    Returns
    -------
    int
        Number of NEW rows written (0 if every predictor's row for this timestamp was already logged --
        idempotent on `(prediction_timestamp, predictor_name)`, since `predict_and_trade` is also
        invocable via chatbot and must not double-log).
    """
    tracking_file = Path(tracking_file)
    tracking_file.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if tracking_file.exists():
        # parse_dates, then .apply(str) element-wise (NOT .astype(str)) -- to_csv drops the
        # time-of-day component for midnight timestamps, and critically, Series.astype(str) on a
        # datetime64 column uses its own vectorised formatter that ALSO drops a redundant all-midnight
        # time component, while str() on an individual fresh Timestamp scalar always includes it. Using
        # astype(str) here would keep silently defeating the dedupe key even after parse_dates.
        existing = pd.read_csv(tracking_file, usecols=['prediction_timestamp', 'predictor_name'],
                               parse_dates=['prediction_timestamp'])
        existing_keys = set(zip(existing['prediction_timestamp'].apply(str), existing['predictor_name']))

    new_rows = []
    for predictor in predictor_instances:
        if predictor.name not in pred_price_dict:
            continue  # rolling window not fillable yet for this predictor today
        predictor_input, predicted_series = pred_price_dict[predictor.name]
        prediction_timestamp = predictor_input.index.max()
        key = (str(prediction_timestamp), predictor.name)
        if key in existing_keys:
            continue
        reference_price = float(predictor_input.iloc[-1])
        predicted_price = float(predicted_series.iloc[-1])
        new_rows.append({
            'prediction_timestamp': prediction_timestamp, 'predictor_name': predictor.name,
            'preset_type': predictor.preset_type, 'architecture': type(predictor).__name__,
            'reference_price': reference_price, 'predicted_price': predicted_price,
            'predicted_ratio': predicted_price / reference_price,
            'target_timestamp': predicted_series.index.max(),
            'resolved': False, 'actual_price': np.nan, 'actual_ratio': np.nan,
            'hit': np.nan, 'sq_error_scaled': np.nan,
        })

    if not new_rows:
        return 0
    new_df = pd.DataFrame(new_rows, columns=_PREDICTION_LOG_COLUMNS)
    new_df.to_csv(tracking_file, mode='a', header=not tracking_file.exists(), index=False)
    return len(new_rows)


_SCALE_GUARD = (0.5, 2.0)  # plausible actual/reference ratio range for any horizon we predict


def resolve_live_predictions(tracking_file: Path, price_resolver) -> int:
    """
    Resolve every unresolved logged prediction whose `target_timestamp` has passed (§4b step 1),
    rewriting `tracking_file` in place.

    Parameters
    ----------
    tracking_file : Path
        The log `log_live_predictions` writes to.
    price_resolver : callable
        `price_resolver(preset_category: str, target_timestamp) -> float or None`. Must return the
        actual (interpolated) price at/near `target_timestamp` for that category's series (e.g. via
        `series.asof(target_timestamp)`), or `None` if no acceptably-close match exists (a staleness
        guard -- e.g. reject a match more than one sampling interval away) so the row is left unresolved
        and retried next check, rather than resolved against a stale or missing value. Kept as an
        injected callable (not a `data_manager` import) to keep this module import-light and testable
        without a live data manager.

    Returns
    -------
    int
        Number of rows newly resolved this call.
    """
    tracking_file = Path(tracking_file)
    if not tracking_file.exists():
        return 0
    df = pd.read_csv(tracking_file, parse_dates=['prediction_timestamp', 'target_timestamp'])
    # explicit object dtype for the columns resolution writes into -- 'resolved'/'hit' start as bool
    # False mixed with NaN (object/float64 depending on how pandas inferred the freshly-read column),
    # and later assigning a Python bool into that column raises a FutureWarning (silent downcast) on
    # current pandas and will be a hard error in a future version.
    for col in ('resolved', 'actual_price', 'actual_ratio', 'hit', 'sq_error_scaled'):
        df[col] = df[col].astype(object)
    now = pd.Timestamp.now()
    n_resolved = 0
    for idx, row in df.iterrows():
        if bool(row['resolved']):
            continue
        if row['target_timestamp'] > now:
            continue
        preset_category = str(row['preset_type'])[0]
        actual_price = price_resolver(preset_category, row['target_timestamp'])
        if actual_price is None or not np.isfinite(actual_price):
            continue  # leave unresolved, retry next check (staleness guard / gap in the series)
        actual_ratio = actual_price / row['reference_price']
        if not (_SCALE_GUARD[0] < actual_ratio < _SCALE_GUARD[1]):
            # reference and actual are on different price scales (ETF-era rows ~47 vs. the pure-DAX
            # series ~25,000 since #61): resolve as unscoreable instead of counting a fake hit/miss
            df.loc[idx, ['resolved', 'actual_price', 'actual_ratio', 'hit', 'sq_error_scaled']] = \
                [True, actual_price, np.nan, np.nan, np.nan]
            n_resolved += 1
            continue
        hit = bool(np.sign(row['predicted_ratio'] - 1.0) == np.sign(actual_ratio - 1.0))
        sq_error_scaled = float(((row['predicted_ratio'] - actual_ratio) * 100) ** 2)
        df.loc[idx, ['resolved', 'actual_price', 'actual_ratio', 'hit', 'sq_error_scaled']] = \
            [True, actual_price, actual_ratio, hit, sq_error_scaled]
        n_resolved += 1
    if n_resolved:
        df.to_csv(tracking_file, index=False)
    return n_resolved


def compute_live_drift_metrics(tracking_file: Path, as_of: pd.Timestamp = None, window_days: int = 30) -> dict:
    """
    Rolling live hit-rate/MSE per preset over resolved predictions in the trailing `window_days` (§4b
    step 2), keyed by `preset_type`.

    Returns
    -------
    dict
        `{preset_type: {'live_hit_rate': float, 'live_mse': float, 'n_resolved': int}}`. A preset absent
        from the log entirely is simply absent from this dict -- callers treat that like thin data.
    """
    tracking_file = Path(tracking_file)
    if not tracking_file.exists():
        return {}
    df = pd.read_csv(tracking_file, parse_dates=['prediction_timestamp', 'target_timestamp'])
    as_of = pd.Timestamp.now() if as_of is None else as_of
    window_start = as_of - pd.Timedelta(days=window_days)
    resolved = df[df['resolved'].astype(bool)
                 & (df['target_timestamp'] > window_start) & (df['target_timestamp'] <= as_of)]

    out = {}
    resolved = resolved[pd.to_numeric(resolved['hit'], errors='coerce').notna()]  # drop unscoreable rows
    for preset_type, group in resolved.groupby('preset_type'):
        out[preset_type] = {
            'live_hit_rate': float(pd.to_numeric(group['hit']).mean()),
            'live_mse': float(group['sq_error_scaled'].mean()),
            'n_resolved': int(len(group)),
        }
    return out


def evaluate_drift(live_hit_rate: float, n_resolved: int, baseline_entry: dict, prev_consecutive: int,
                   min_n_resolved: int = 15) -> dict:
    """
    Pure decision function (§4b step 3-4, unit-testable without any files) -- the trigger table this
    docstring's own verification requirement pins: below->below => alert on the 2nd; below->ok => reset;
    no-baseline => never alerts; thin data => `below_bound=None`, `consecutive_below` carried forward
    unchanged (neither confirmed-fine nor confirmed-drifting).

    Parameters
    ----------
    live_hit_rate : float
        This preset's rolling live hit rate (`compute_live_drift_metrics`'s `'live_hit_rate'`). Ignored
        if `baseline_entry` is `None` or `n_resolved < min_n_resolved`.
    n_resolved : int
        Resolved-prediction count backing `live_hit_rate`.
    baseline_entry : dict or None
        `baseline['presets'][preset_type]` (an `aggregate_folds()` dict, needs `hit_rate_mean`/
        `hit_rate_std`) -- or `None` if no baseline exists yet, the preset is absent from it, or its
        `procedure` doesn't match current production (the caller resolves all three cases to `None`
        before calling this, per §4d: a stale-procedure comparison is worse than none).
    prev_consecutive : int
        This preset's `consecutive_below` from the previous check (0 if none / first-ever check).
    min_n_resolved : int, default 15
        Below this many resolved predictions, skip the bound comparison entirely (§4d thin-data case).

    Returns
    -------
    dict
        `{'below_bound': bool or None, 'consecutive_below': int, 'alert': bool,
        'baseline_mean': float or None, 'baseline_std': float or None}`.
    """
    if baseline_entry is None:
        return {'below_bound': False, 'consecutive_below': 0, 'alert': False,
               'baseline_mean': None, 'baseline_std': None}
    baseline_mean = float(baseline_entry['hit_rate_mean'])
    baseline_std = float(baseline_entry['hit_rate_std'])
    if n_resolved < min_n_resolved:
        return {'below_bound': None, 'consecutive_below': prev_consecutive, 'alert': False,
               'baseline_mean': baseline_mean, 'baseline_std': baseline_std}
    below = bool(live_hit_rate < (baseline_mean - baseline_std))
    consecutive = (prev_consecutive + 1) if below else 0
    return {'below_bound': below, 'consecutive_below': consecutive, 'alert': consecutive >= 2,
           'baseline_mean': baseline_mean, 'baseline_std': baseline_std}
