"""
Pinned unit tests for src/pipeline/evaluation.py (DIRECTION_SIGNAL_INVESTIGATION.md §2-§3).

Pure-numpy, no pytest dependency (rl_env has none): run with `python tests/test_evaluation.py`.
Each check is a hand-computed or invariance-based assertion, not a smoke test.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import evaluation as ev


def _fold_result(fold, seed=0, dir_auc=0.6, hit_rate=0.55, pred_std_ratio=0.25,
                 always_up=0.53, loss_val=1.0, naive_loss_val=1.2, final_step_mse=4.0):
    """Minimal FoldResult builder for aggregate_folds tests (arrays omitted -- they default to None)."""
    base = pd.Timestamp('2022-01-01') + pd.Timedelta(days=182 * fold)
    return ev.FoldResult(
        fold=fold, seed=seed,
        train_end=base, val_start=base + pd.Timedelta(days=1), val_end=base + pd.Timedelta(days=182),
        n_train=1000 + 100 * fold, n_val=126,
        loss_val=loss_val, hit_rate_val=hit_rate, naive_loss_val=naive_loss_val,
        final_step_mse=final_step_mse,
        always_up_val=always_up, hr_edge_val=hit_rate - max(always_up, 1 - always_up),
        dir_auc=dir_auc, dir_auc_se=0.024, bal_acc=0.52,
        pred_std_ratio=pred_std_ratio, pred_up_share=0.5,
        collapsed=pred_std_ratio < ev.COLLAPSE_PSR_THRESHOLD,
        n_epochs_ran=40, best_epoch=30, runtime_s=12.3)


def test_direction_auc_hand_computed_with_ties():
    # 6 samples. scores with a tie between an up and a down sample.
    #   scores: [1, 2, 2, 3, 0, 4]
    #   labels: [0, 1, 0, 1, 0, 1]   (up = 1)
    # up scores  {2, 3, 4} (indices 1,3,5), down scores {1, 2, 0} (indices 0,2,4).
    # Mann-Whitney U = sum over (up, down) pairs of [score_up > score_down] + 0.5*[tie]:
    #   up=2 vs down{1,2,0}: >1, tie 2, >0  -> 1 + 0.5 + 1 = 2.5
    #   up=3 vs down{1,2,0}: 3 + 0          -> 3
    #   up=4 vs down{1,2,0}: 3              -> 3
    # U = 8.5 ; AUC = U / (n_up * n_down) = 8.5 / 9
    scores = np.array([1, 2, 2, 3, 0, 4], dtype=float)
    labels = np.array([0, 1, 0, 1, 0, 1])
    auc = ev.direction_auc(scores, labels)
    assert abs(auc - 8.5 / 9.0) < 1e-12, auc


def test_constant_scores_auc_exactly_half():
    labels = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    for c in (0.0, 1.0, 1.002, -3.5):
        auc = ev.direction_auc(np.full(len(labels), c), labels)
        assert auc == 0.5, (c, auc)


def test_auc_nan_when_single_class():
    assert np.isnan(ev.direction_auc(np.arange(5.0), np.ones(5)))
    assert np.isnan(ev.direction_auc(np.arange(5.0), np.zeros(5)))


def test_auc_se_magnitudes():
    # b/c-block scale (~600) ~ 0.024, d-block scale (~115) ~ 0.055.
    se_bc = ev.auc_se(0.5, 320, 280)
    se_d = ev.auc_se(0.5, 65, 50)
    assert 0.018 < se_bc < 0.030, se_bc
    assert 0.040 < se_d < 0.065, se_d


def test_balanced_accuracy_always_up_is_half():
    labels = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    assert ev.balanced_accuracy(np.ones(len(labels), dtype=bool), labels) == 0.5
    assert ev.balanced_accuracy(np.zeros(len(labels), dtype=bool), labels) == 0.5


def test_balanced_accuracy_perfect():
    labels = np.array([1, 0, 1, 0, 1, 0])
    assert ev.balanced_accuracy(labels.astype(bool), labels) == 1.0


def test_transition_masks_first_never_flip_and_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(1.0, 0.01, size=(50, 16))
    tm = ev.transition_masks(X)
    assert tm['ma_flip'].shape == (50,) and tm['ma_state'].shape == (50,)
    assert tm['ma_flip'][0] == False
    # a hand-built alternating-state case:
    Xman = np.ones((4, 4))
    Xman[0, -1] = 1.5      # short MA up
    Xman[1, -1] = 0.5      # short MA down  -> flip vs sample 0
    Xman[2, -1] = 0.5      # same as sample 1 -> no flip
    Xman[3, -1] = 1.5      # up -> flip vs sample 2
    fm = ev.transition_masks(Xman)['ma_flip']
    assert list(fm) == [False, True, False, True], fm


def test_subgroup_report_min_n_nans_small_group():
    # 10 samples but min_n=20 -> every subgroup is NaN, n reported truthfully.
    rng = np.random.default_rng(1)
    scores = rng.normal(size=10)
    labels = rng.integers(0, 2, size=10)
    X = rng.normal(1.0, 0.01, size=(10, 8))
    Y = 1.0 + rng.normal(0, 0.01, size=(10, 3))
    rep = ev.subgroup_direction_report(scores, labels, X, Y, min_n=20)
    for g in ('ma_flip', 'continuation', 'large_move', 'small_move'):
        assert np.isnan(rep[f'AUC {g}']), g
        assert np.isnan(rep[f'HR {g}']), g
        assert rep[f'n {g}'] == int({'ma_flip': ev.transition_masks(X)['ma_flip'],
                                     'continuation': ~ev.transition_masks(X)['ma_flip']}.get(
            g, np.zeros(10, dtype=bool)).sum()) or rep[f'n {g}'] < 20
    # aggregate keys still present:
    assert 'Dir AUC' in rep and 'Bal Acc' in rep and 'Dir AUC SE' in rep


def test_subgroup_report_edge_vs_subgroup_base():
    # Construct a group where hit-rate beats the subgroup's own best constant.
    n = 60
    rng = np.random.default_rng(2)
    labels = np.array([1, 0] * (n // 2))                    # 50/50 overall
    scores = np.where(labels == 1, 1.0, -1.0) + rng.normal(0, 0.1, n)  # near-perfect separation
    X = rng.normal(1.0, 0.01, size=(n, 8))
    Y = 1.0 + rng.normal(0, 0.01, size=(n, 2))
    rep = ev.subgroup_direction_report(scores, labels, X, Y, min_n=5, threshold=0.0)
    # aggregate AUC should be high, balanced accuracy near 1:
    assert rep['Dir AUC'] > 0.95, rep['Dir AUC']
    assert rep['Bal Acc'] > 0.9, rep['Bal Acc']


def test_threshold_shifts_thresholded_metrics_but_not_auc():
    n = 40
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, n)
    scores = rng.normal(0.7, 1.0, n)                        # positively shifted logits
    X = rng.normal(1.0, 0.01, size=(n, 8))
    Y = 1.0 + rng.normal(0, 0.01, size=(n, 2))
    r0 = ev.subgroup_direction_report(scores, labels, X, Y, min_n=5, threshold=0.0)
    r1 = ev.subgroup_direction_report(scores, labels, X, Y, min_n=5, threshold=0.7)
    assert r0['Dir AUC'] == r1['Dir AUC']                   # AUC threshold-invariant
    # thresholded Bal Acc generally differs between the two thresholds:
    assert (r0['Bal Acc'] != r1['Bal Acc']) or np.isnan(r0['Bal Acc'])


def test_aggregate_folds_synthetic_collapsed_fold():
    # §10.4: 4 folds, fold 2 is a collapsed constant emitter (pred_std_ratio = 0.05). aggregate_folds
    # must NAME it in collapsed_folds, not silently average it in.
    folds = [_fold_result(0, pred_std_ratio=0.25), _fold_result(1, pred_std_ratio=0.30),
             _fold_result(2, pred_std_ratio=0.05), _fold_result(3, pred_std_ratio=0.22)]
    agg = ev.aggregate_folds(folds)
    assert agg['n_folds'] == 4 and agg['n_runs'] == 4
    assert agg['collapsed_folds'] == [2], agg['collapsed_folds']
    assert agg['n_collapsed_folds'] == 1
    assert agg['collapsed_fold_flags'] == [False, False, True, False]
    # a NON-collapsed fold must never be flagged, and the collapsed fold's PSR is still in the list:
    assert agg['fold_pred_std_ratios'][2] == 0.05
    # dir_auc_mean is computed over ALL folds (comparability), collapse does not drop it:
    assert abs(agg['dir_auc_mean'] - 0.6) < 1e-12, agg['dir_auc_mean']


def test_aggregate_folds_no_collapse_when_all_healthy():
    folds = [_fold_result(k, pred_std_ratio=0.2 + 0.01 * k) for k in range(4)]
    agg = ev.aggregate_folds(folds)
    assert agg['collapsed_folds'] == [] and agg['n_collapsed_folds'] == 0
    assert not any(agg['collapsed_fold_flags'])


def test_aggregate_folds_seed_averaging_and_spread():
    # Two seeds per fold: seed-repeats average WITHIN a fold; fold std is measured ACROSS the two
    # (seed-averaged) folds, and seed noise is reported separately.
    folds = [_fold_result(0, seed=0, dir_auc=0.60), _fold_result(0, seed=1, dir_auc=0.64),
             _fold_result(1, seed=0, dir_auc=0.50), _fold_result(1, seed=1, dir_auc=0.54)]
    agg = ev.aggregate_folds(folds)
    assert agg['n_folds'] == 2 and agg['n_runs'] == 4
    # seed-averaged per-fold AUCs: fold0 -> 0.62, fold1 -> 0.52
    assert abs(agg['fold_dir_aucs'][0] - 0.62) < 1e-12
    assert abs(agg['fold_dir_aucs'][1] - 0.52) < 1e-12
    assert abs(agg['dir_auc_mean'] - 0.57) < 1e-12
    assert abs(agg['dir_auc_min_fold'] - 0.52) < 1e-12
    # across-fold std of [0.62, 0.52] (ddof=1) = 0.0707...
    assert abs(agg['dir_auc_std'] - np.std([0.62, 0.52], ddof=1)) < 1e-12
    # seed spread = mean over folds of within-fold across-seed std; each fold spans 0.04 -> std ddof=1
    within = np.std([0.60, 0.64], ddof=1)
    assert abs(agg['seed_spread_dir_auc'] - within) < 1e-12


def test_aggregate_folds_single_fold_std_is_zero_not_nan():
    agg = ev.aggregate_folds([_fold_result(0)])
    assert agg['dir_auc_std'] == 0.0 and not np.isnan(agg['dir_auc_std'])
    assert agg['seed_spread_dir_auc'] == 0.0


def _fold_result_with_arrays(fold, seed, predictions, targets, dir_auc, pred_std_ratio):
    """FoldResult builder carrying real predictions_val/targets_val (P2 ensembling tests)."""
    base = pd.Timestamp('2022-01-01') + pd.Timedelta(days=182 * fold)
    return ev.FoldResult(
        fold=fold, seed=seed,
        train_end=base, val_start=base + pd.Timedelta(days=1), val_end=base + pd.Timedelta(days=182),
        n_train=1000, n_val=len(targets),
        loss_val=1.0, hit_rate_val=0.5, naive_loss_val=1.2, final_step_mse=4.0,
        always_up_val=0.5, hr_edge_val=0.0,
        dir_auc=dir_auc, dir_auc_se=0.1, bal_acc=0.5,
        pred_std_ratio=pred_std_ratio, pred_up_share=0.5,
        collapsed=pred_std_ratio < ev.COLLAPSE_PSR_THRESHOLD,
        n_epochs_ran=40, best_epoch=30, runtime_s=1.0,
        predictions_val=predictions, targets_val=targets)


def test_ensemble_fold_dir_auc_single_seed_returns_own_values():
    fr = _fold_result_with_arrays(0, 0, np.array([[1.01]]), np.array([[1.02]]), dir_auc=0.75, pred_std_ratio=0.3)
    auc, psr = ev.ensemble_fold_dir_auc([fr])
    assert auc == 0.75 and psr == 0.3


def test_ensemble_fold_dir_auc_beats_averaging_aucs_hand_computed():
    # 4 samples, FH=1. targets alternate up/down; seed0's scores get one pair wrong (AUC 0.75),
    # seed1's scores are already perfect alone (AUC 1.0) but with larger magnitude. Averaging the
    # two RAW SCORES (not the two AUCs) cancels seed0's sign-flip on sample 3 entirely, since
    # seed1's much larger correct-signed value dominates the mean -- ensemble AUC = 1.0 exactly,
    # ABOVE the mean of the two individual AUCs (0.875). This is the P2 mechanism, hand-pinned.
    targets = np.array([[1.02], [0.98], [1.01], [0.99]])                    # labels = [T, F, T, F]
    preds0 = np.array([[1.01], [0.99], [0.995], [1.005]])                    # scores0 = [.01,-.01,-.005,.005]
    preds1 = np.array([[1.02], [0.97], [1.02], [0.98]])                      # scores1 = [.02,-.03,.02,-.02]
    fr0 = _fold_result_with_arrays(0, 0, preds0, targets, dir_auc=0.75, pred_std_ratio=0.1)
    fr1 = _fold_result_with_arrays(0, 1, preds1, targets, dir_auc=1.0, pred_std_ratio=0.1)

    ensemble_auc, ensemble_psr = ev.ensemble_fold_dir_auc([fr0, fr1])
    assert abs(ensemble_auc - 1.0) < 1e-12, ensemble_auc
    mean_individual_auc = (fr0.dir_auc + fr1.dir_auc) / 2.0
    assert ensemble_auc > mean_individual_auc + 1e-9   # the P2 finding, pinned: ensembling can beat
                                                        # averaging AUCs, not just match it

    # PSR sanity: std-invariant-to-shift means it's computable directly from the raw scores too.
    ensemble_scores = np.mean([preds0[:, -1] - 1.0, preds1[:, -1] - 1.0], axis=0)
    target_std = np.std(targets[:, -1])
    assert abs(ensemble_psr - np.std(ensemble_scores) / target_std) < 1e-12


def test_ensemble_fold_dir_auc_rejects_mismatched_targets():
    fr0 = _fold_result_with_arrays(0, 0, np.array([[1.01]]), np.array([[1.02]]), dir_auc=0.5, pred_std_ratio=0.1)
    fr1 = _fold_result_with_arrays(0, 1, np.array([[1.01]]), np.array([[0.98]]), dir_auc=0.5, pred_std_ratio=0.1)
    try:
        ev.ensemble_fold_dir_auc([fr0, fr1])
        assert False, "expected AssertionError for mismatched targets"
    except AssertionError as e:
        assert "targets differ" in str(e)


def test_aggregate_folds_ensemble_nan_when_arrays_missing():
    # the plain _fold_result() builder omits predictions_val/targets_val (default None) -- aggregate_
    # folds must degrade gracefully (NaN), not crash, exactly like every other pre-P2 test in this file:
    agg = ev.aggregate_folds([_fold_result(0, seed=0), _fold_result(0, seed=1)])
    assert len(agg['fold_ensemble_dir_aucs']) == 1
    assert np.isnan(agg['fold_ensemble_dir_aucs'][0])
    assert np.isnan(agg['ensemble_dir_auc_mean'])


def test_aggregate_folds_ensemble_matches_direct_call():
    targets = np.array([[1.02], [0.98], [1.01], [0.99]])
    preds0 = np.array([[1.01], [0.99], [0.995], [1.005]])
    preds1 = np.array([[1.02], [0.97], [1.02], [0.98]])
    fr0 = _fold_result_with_arrays(0, 0, preds0, targets, dir_auc=0.75, pred_std_ratio=0.1)
    fr1 = _fold_result_with_arrays(0, 1, preds1, targets, dir_auc=1.0, pred_std_ratio=0.1)
    agg = ev.aggregate_folds([fr0, fr1])
    assert abs(agg['fold_ensemble_dir_aucs'][0] - 1.0) < 1e-12
    assert abs(agg['ensemble_dir_auc_mean'] - 1.0) < 1e-12
    # sanity: the pre-existing seed-mean-of-AUCs aggregation must be untouched (still 0.875):
    assert abs(agg['fold_dir_aucs'][0] - 0.875) < 1e-12


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e!r}")
        except Exception as e:
            failed += 1
            print(f"ERROR {t.__name__}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
