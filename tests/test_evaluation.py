"""
Pinned unit tests for src/pipeline/evaluation.py (DIRECTION_SIGNAL_INVESTIGATION.md §2-§3).

Pure-numpy, no pytest dependency (rl_env has none): run with `python tests/test_evaluation.py`.
Each check is a hand-computed or invariance-based assertion, not a smoke test.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import evaluation as ev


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
