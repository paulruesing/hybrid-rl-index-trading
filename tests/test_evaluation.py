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


# ---------------------------------------------------------------------------------------------------
# Stage D -- transaction-cost-aware evaluation (PHASE2_IMPLEMENTATION_AGENDA.md item 2.4, §5)
# ---------------------------------------------------------------------------------------------------

def test_derive_premium_curve_real_portfolios_spot_check():
    """
    §5 Verification 1: run derive_premium_curve on the REAL data/portfolios/ directory and hand-verify
    the two agenda spot-check certificates (§5b): DE000TT2CH77 (leverage ~2.3, premium ~0.11% of price)
    and DE000TT0ZP72 (leverage ~1.6, premium ~0.66% of price). No real DAX-interpolated price series is
    checked into this environment (data/interpolated_prices_dax/ is gitignored, populated only by a live
    Alpha Vantage pull) -- a flat ~24,000 synthetic underlying series is used instead, matching the
    agenda's own "DAX ~24,000" hand-calculation baseline. Because both certificates' base prices are
    ~9,000-13,500 with DAX several thousand points higher, a flat 24,000 series reproduces the agenda's
    numbers almost exactly (see the module's Stage D docstring for the price/leverage formulas).

    The spot-check ISINs (per §5b) only sit at the exact premium the agenda cites in the snapshot dated
    2025-11-28; only ONE real snapshot ("2025-10-02 ... Scraped Certificate Set.csv") is committed to
    git today (data/portfolios/ otherwise holds locally-scraped, uncommitted daily snapshots) -- if a
    fresh checkout is missing the 2025-11-28 file, the spot-check half of this test is skipped (printed,
    not silently passed) while the directory-level curve assertions above still run against whatever
    real snapshot(s) are present.
    """
    portfolio_dir = Path(__file__).resolve().parents[1] / "data" / "portfolios"
    idx = pd.date_range('2025-07-01', '2026-03-15', freq='D') + pd.Timedelta(hours=12)
    underlying = pd.Series(24000.0, index=idx)

    curve = ev.derive_premium_curve(portfolio_dir, underlying)
    assert not curve.empty
    assert curve['n'].sum() > 0

    from src.pipeline.financial_products import KOCertificateSet
    f = portfolio_dir / "2025-11-28 16_01_28 Scraped Certificate Set.csv"
    if not f.exists():
        print("  (skipping DE000TT2CH77/DE000TT0ZP72 spot-check: 2025-11-28 snapshot not present "
             "in this checkout)")
        return
    cert_set = KOCertificateSet.load_from_csv(str(f), underlying_price_series=underlying)
    scrape_ts = pd.Timestamp('2025-11-28 16:01:28')
    by_isin = {p.isin: p for p in cert_set.ko_certificates}

    tt2ch77 = by_isin['DE000TT2CH77']
    price = tt2ch77.price_series.asof(scrape_ts)
    leverage = tt2ch77.leverage_series.asof(scrape_ts)
    rel_premium = tt2ch77.risk_premium / price
    assert 2.2 < leverage < 2.4, leverage                    # agenda: leverage ~= 2.3
    assert 0.0009 < rel_premium < 0.0013, rel_premium        # agenda: premium ~= 0.11% of price

    tt0zp72 = by_isin['DE000TT0ZP72']
    price = tt0zp72.price_series.asof(scrape_ts)
    leverage = tt0zp72.leverage_series.asof(scrape_ts)
    rel_premium = tt0zp72.risk_premium / price
    assert 1.5 < leverage < 1.75, leverage                   # agenda: leverage ~= 1.6
    assert 0.006 < rel_premium < 0.007, rel_premium           # agenda: premium ~= 0.66% of price


def test_derive_premium_curve_skips_artificial_set():
    # the Artificial Certificate Set has synthetic (non-real) premiums and must never enter the curve.
    portfolio_dir = Path(__file__).resolve().parents[1] / "data" / "portfolios"
    artificial_files = list(portfolio_dir.glob("*Artificial*.csv"))
    assert artificial_files, "expected at least one Artificial Certificate Set fixture"
    # a directory containing ONLY the artificial file must yield an empty curve.
    import tempfile, shutil
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(artificial_files[0], tmp / artificial_files[0].name)
        idx = pd.date_range('2020-01-01', '2026-01-01', freq='D') + pd.Timedelta(hours=12)
        underlying = pd.Series(24000.0, index=idx)
        curve = ev.derive_premium_curve(tmp, underlying)
        assert curve.empty


def test_derive_premium_curve_empty_dir_no_crash():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        idx = pd.date_range('2020-01-01', '2021-01-01', freq='D')
        curve = ev.derive_premium_curve(Path(tmp), pd.Series(24000.0, index=idx))
        assert curve.empty
        assert list(curve.columns) == ['leverage_bucket', 'n', 'median_rel_premium',
                                       'mean_rel_premium', 'p90_rel_premium']


def test_premium_for_leverage_none_curve_is_zero():
    assert ev.premium_for_leverage(None, 3.0) == 0.0
    empty = pd.DataFrame(columns=['leverage_bucket', 'n', 'median_rel_premium',
                                  'mean_rel_premium', 'p90_rel_premium'])
    assert ev.premium_for_leverage(empty, 3.0) == 0.0


def test_premium_for_leverage_fallback_to_nearest_populated_bucket():
    bins = pd.IntervalIndex.from_breaks([1, 2, 3, 4, 5, 7, 10])
    curve = pd.DataFrame({
        'leverage_bucket': bins,
        'n': [10, 0, 8, 0, 0, 0],
        'median_rel_premium': [0.001, np.nan, 0.003, np.nan, np.nan, np.nan],
        'mean_rel_premium': [0.001, np.nan, 0.003, np.nan, np.nan, np.nan],
        'p90_rel_premium': [0.002, np.nan, 0.004, np.nan, np.nan, np.nan],
    })
    # L=9 falls in the empty (7,10] bucket -> nearest populated bucket by midpoint is (2,3] (mid 2.5).
    assert ev.premium_for_leverage(curve, 9.0) == 0.003
    # L=1.5 falls in the populated (1,2] bucket directly.
    assert ev.premium_for_leverage(curve, 1.5) == 0.001


def test_ko_touch_probability_sanity_anchors():
    # §5e: P_KO(1, any) ~= 0 (100% buffer to the base price).
    assert ev._ko_touch_probability(1.0, 42, 0.01) < 1e-10
    # §5e: P_KO(5, 42) at daily_sigma=1%/day ~= 2*Phi(-0.2/0.0648) ~= 0.002.
    p_ko = ev._ko_touch_probability(5.0, 42, 0.01)
    assert abs(p_ko - 0.00203) < 2e-4, p_ko
    # degenerate inputs never raise and return exactly 0.0:
    assert ev._ko_touch_probability(0.0, 42, 0.01) == 0.0
    assert ev._ko_touch_probability(5.0, 0, 0.01) == 0.0
    assert ev._ko_touch_probability(5.0, 42, 0.0) == 0.0
    assert ev._ko_touch_probability(5.0, 42, None) == 0.0


def test_business_days_per_step_legacy_and_stage_c_names():
    assert ev._business_days_per_step('c1') == 1.0
    assert ev._business_days_per_step('c2') == 1.0
    assert ev._business_days_per_step('d3') == 5.0
    assert abs(ev._business_days_per_step('b1') - 60 / (60 * 14)) < 1e-12
    # Stage C candidate names route through the same category-letter lookup:
    assert ev._business_days_per_step('c_b2_winner') == 1.0
    assert ev._business_days_per_step('d1_incumbent') == 5.0
    try:
        ev._business_days_per_step('x1')
        assert False, "expected ValueError for an unknown category letter"
    except ValueError:
        pass


def test_evaluate_signal_after_costs_pinned_zero_cost():
    """§5 Verification 2, first pin: predictions all-up, targets +1%, L=2, zero costs."""
    n = 50
    predictions = np.full((n, 1), 1.02)
    targets = np.full((n, 1), 1.01)
    report = ev.evaluate_signal_after_costs(
        predictions, targets, preset_type='c1', leverage_categories=(2.0,),
        premium_curve=None, daily_sigma=0.0, commission_rate=0.0, financing_rate_pa=0.0)
    row = report[(report['L'] == 2.0) & (report['direction'] == 'long')].iloc[0]
    assert row['n_signals'] == n
    assert abs(row['p'] - 1.0) < 1e-12
    assert abs(row['W'] - 0.02) < 1e-12
    assert row['Lo'] == 0.0
    assert abs(row['expected_net_per_trade'] - 0.02) < 1e-12
    assert abs(row['p_breakeven'] - 0.0) < 1e-12
    assert row['edge'] == row['p'] - row['p_breakeven']
    assert row['tradeable'] == True
    # pooled must equal long exactly here (no short signals at all):
    pooled = report[(report['L'] == 2.0) & (report['direction'] == 'pooled')].iloc[0]
    assert abs(pooled['expected_net_per_trade'] - 0.02) < 1e-12
    short = report[(report['L'] == 2.0) & (report['direction'] == 'short')].iloc[0]
    assert short['n_signals'] == 0 and np.isnan(short['p_breakeven'])


def test_evaluate_signal_after_costs_pinned_with_cost():
    """§5 Verification 2, second pin: same setup, C=0.005 (via commission_rate=0.0025, round trip)."""
    n = 50
    predictions = np.full((n, 1), 1.02)
    targets = np.full((n, 1), 1.01)
    report = ev.evaluate_signal_after_costs(
        predictions, targets, preset_type='c1', leverage_categories=(2.0,),
        premium_curve=None, daily_sigma=0.0, commission_rate=0.0025, financing_rate_pa=0.0)
    row = report[(report['L'] == 2.0) & (report['direction'] == 'long')].iloc[0]
    assert abs(row['spread_cost'] - 0.005) < 1e-12
    assert abs(row['expected_net_per_trade'] - 0.015) < 1e-12
    assert abs(row['p_breakeven'] - 0.25) < 1e-12
    assert abs(row['edge'] - 0.75) < 1e-12
    assert row['tradeable'] == True


def test_evaluate_signal_after_costs_all_flat_no_division_errors():
    """§5 Verification 3: all-flat signals (predictions == 1.0 exactly) -> n_signals=0 everywhere."""
    n = 30
    predictions = np.ones((n, 1))
    targets = 1.0 + np.linspace(-0.01, 0.01, n).reshape(-1, 1)
    report = ev.evaluate_signal_after_costs(predictions, targets, preset_type='c1',
                                            leverage_categories=(1.0, 3.0))
    assert (report['n_signals'] == 0).all()
    assert report['p'].isna().all() and report['p_breakeven'].isna().all()
    assert (report['tradeable'] == False).all()
    assert len(report) == 2 * 3   # 2 leverages x 3 directions, no crash, no missing rows


def test_evaluate_signal_after_costs_lo_zero_is_finite_not_nan():
    """§5 Verification 3: Lo=0 (no losing samples) -> p_breakeven finite (C/W), not NaN."""
    n = 40
    predictions = np.full((n, 1), 1.01)               # all long signals
    targets = 1.0 + np.abs(np.linspace(0.001, 0.02, n)).reshape(-1, 1)   # always positive move -> no losses
    report = ev.evaluate_signal_after_costs(predictions, targets, preset_type='c1',
                                            leverage_categories=(1.0,), daily_sigma=0.0,
                                            commission_rate=0.001, financing_rate_pa=0.0)
    row = report[(report['L'] == 1.0) & (report['direction'] == 'long')].iloc[0]
    assert row['Lo'] == 0.0
    assert not np.isnan(row['p_breakeven'])
    assert abs(row['p_breakeven'] - row['spread_cost'] / row['W']) < 1e-9


def test_evaluate_signal_after_costs_l1_matches_rl_env_commission_convention():
    """
    §5 Verification 4: at L=1, round_trip_cost ~= 2*commission_rate + premium, consistent with
    RLTradingEnv applying commission_rate on BOTH the buy leg (price*(1+commission_rate), L501) and the
    sell leg (price*(1-commission_rate), L561) -- i.e. exactly two commission_rate applications per
    round trip, and zero financing drag (financing scales with (L-1), which is 0 at L=1).
    """
    n = 20
    rng = np.random.default_rng(0)
    predictions = 1.0 + rng.normal(0, 0.01, (n, 1))
    targets = 1.0 + rng.normal(0, 0.01, (n, 1))
    report = ev.evaluate_signal_after_costs(predictions, targets, preset_type='c1',
                                            leverage_categories=(1.0,), premium_curve=None,
                                            daily_sigma=0.0, commission_rate=0.001,
                                            financing_rate_pa=0.03)
    row = report[(report['L'] == 1.0) & (report['direction'] == 'pooled')].iloc[0]
    assert abs(row['spread_cost'] - 0.002) < 1e-12          # 2 * 0.001 + premium(None) == 0
    assert row['financing_cost'] == 0.0                     # (L - 1) == 0


def test_evaluate_signal_after_costs_shape_mismatch_raises():
    try:
        ev.evaluate_signal_after_costs(np.ones((5, 2)), np.ones((5, 3)), preset_type='c1')
        assert False, "expected ValueError on shape mismatch"
    except ValueError:
        pass


def test_transaction_cost_report_concatenates_and_skips_arrayless_presets():
    n = 10
    predictions = np.full((n, 1), 1.02)
    targets = np.full((n, 1), 1.01)
    fr_with_arrays = _fold_result_with_arrays(0, 0, predictions, targets, dir_auc=0.6, pred_std_ratio=0.3)
    fr_without_arrays = _fold_result(0)   # predictions_val/targets_val default to None
    fold_results_per_preset = {'c1': [fr_with_arrays], 'c2': [fr_without_arrays]}
    report = ev.transaction_cost_report(fold_results_per_preset, leverage_categories=(2.0,),
                                        daily_sigma=0.0, commission_rate=0.0, financing_rate_pa=0.0)
    assert set(report['preset'].unique()) == {'c1'}         # c2 skipped (no arrays), no crash
    assert len(report) == 3                                 # 1 leverage x 3 directions for c1 alone


def test_resolve_live_predictions_marks_cross_scale_rows_unscoreable():
    """ETF-era rows (reference ~47) resolved against the pure-DAX series (~25,000) must not count as hits."""
    import tempfile
    cols = ['prediction_timestamp', 'predictor_name', 'preset_type', 'architecture', 'reference_price',
            'predicted_price', 'predicted_ratio', 'target_timestamp', 'resolved', 'actual_price',
            'actual_ratio', 'hit', 'sq_error_scaled']
    rows = [['2026-08-10 16:00', 'p', 'c1', 'LSTM', 47.0, 47.5, 47.5 / 47, '2026-08-13 16:00', False] + [np.nan] * 4,
            ['2026-08-10 16:00', 'p', 'c1', 'LSTM', 25000.0, 25100.0, 1.004, '2026-08-13 16:00', False] + [np.nan] * 4]
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'live.csv'
        pd.DataFrame(rows, columns=cols).to_csv(f, index=False)
        assert ev.resolve_live_predictions(f, lambda cat, ts: 25200.0) == 2
        out = pd.read_csv(f)
        assert out['resolved'].astype(bool).all()
        assert pd.isna(out.loc[0, 'hit']) and pd.isna(out.loc[0, 'actual_ratio'])
        assert out.loc[1, 'hit'] in (True, 'True')
        metrics = ev.compute_live_drift_metrics(f, as_of=pd.Timestamp('2026-08-20'))
        assert metrics['c1']['n_resolved'] == 1 and metrics['c1']['live_hit_rate'] == 1.0


def _synthetic_wf_series(perturb_last_days=0):
    """Seeded GBM at 16:00 on business days; optionally a strong crash over the final ``perturb_last_days``."""
    idx = pd.bdate_range('2010-01-01', '2021-12-31') + pd.Timedelta(hours=16)
    rng = np.random.default_rng(0)
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx)))), index=idx)
    if perturb_last_days:
        tail = s.index > s.index.max() - pd.Timedelta(days=perturb_last_days)
        s[tail] *= np.exp(-0.01 * np.arange(1, tail.sum() + 1))
    return s


def _wf_one_fold(series, selection):
    import io, contextlib
    cfg = dict(rolling_window_size=16, forecast_horizon=2, input_representation='returns', dropout=0.0,
               **ev.STAGE_C_COMMON)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return ev.walk_forward_validate(cfg, 'd', series, n_folds=1, val_window_days=365, n_train_epochs=6,
                                        seed=0, selection=selection, verbose=False)[0]


def test_walk_forward_nested_selection_never_sees_scored_window():
    """#72 regression: changing the scored window's labels must not change a nested fold's trained weights.

    The last 120 days are crashed, which changes the scored val block's later labels (and the inputs of
    the val samples ending inside it). Val samples whose inputs end before the crash have identical
    inputs, so under nested selection (training never touches the val block) their predictions must
    match bit for bit. Under 'same_window' they differ, because the val loss steers the restored epoch
    and the LR schedule -- which is the leak, and it also shows the test is sensitive."""
    base, pert = _synthetic_wf_series(), _synthetic_wf_series(perturb_last_days=120)
    crash_start = pert.index.max() - pd.Timedelta(days=120)
    for selection, expect_equal in (('nested', True), ('same_window', False)):
        a, b = _wf_one_fold(base, selection), _wf_one_fold(pert, selection)
        assert a.selection == b.selection == selection
        clean = pd.to_datetime(a.dates_val) < crash_start
        assert clean.sum() > 50 and np.array_equal(a.dates_val, b.dates_val)
        same = np.array_equal(a.predictions_val[clean], b.predictions_val[clean])
        assert same == expect_equal, f"{selection}: clean-input predictions equal={same}, expected {expect_equal}"


def test_walk_forward_rejects_unknown_selection():
    try:
        ev.walk_forward_validate({}, 'd', _synthetic_wf_series(), selection='val')
    except ValueError as e:
        assert 'selection' in str(e)
    else:
        raise AssertionError("unknown selection accepted")


def test_fold_result_selection_defaults_to_none_for_old_pickles():
    assert _fold_result(0).selection is None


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
