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
"""
import numpy as np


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
