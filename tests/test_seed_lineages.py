"""
Seed ensembling for the live research signal (FINDINGS_LEDGER #28/#51): lineage refresh + ensemble construction.
Fakes only (no checkpoints, no training). Run: python tests/test_seed_lineages.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.seed_ensemble import SeedEnsemblePredictor
from src.pipeline import seed_lineages as sl


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, 4)
        self.linear_1 = torch.nn.Linear(4, 1)


class _Pred:
    def __init__(self, preset, seed=0, rw=42):
        torch.manual_seed(seed)
        self.name, self.preset_type, self.rolling_window_size = f"LSTM_{preset}_s{seed}", preset, rw
        self.forecast_horizon, self.sampling_rate_minutes = 3, 60
        self.daily_prediction_hour, self.predict_before_daily_prediction_hour = 16, None
        self.use_volume_feature, self.verbose = False, False
        self.lstm_model, self.trained, self.model_save_directory = _Net(), None, None
        self.prediction_std_ratio_val, self.hit_rate_val = 0.4, 0.55
        self.file_path = f"/x/2026-11-2{seed} 18_30_00 LSTM Model SR60 RW{rw} FH3 Layers3 Size64 TrainL1 ValL1 TrainHR0.5 ValHR0.55.pt"

    def run_training(self, custom_n_epochs=None, custom_early_stopping_patience=None):
        self.trained = (custom_n_epochs, custom_early_stopping_patience, self.model_save_directory)
        if self.model_save_directory is not None and Path(self.model_save_directory).is_dir():
            (Path(self.model_save_directory) / f"new_{self.name}.pt").write_text("w")      # a checkpoint was written

    def predict(self, *a, **k):
        return np.array([self.rolling_window_size * 1.0]), ["d"]


class _PM:
    def __init__(self, preds): self.preds = preds        # {preset: _Pred}
    def get_predictors_by_type_sorted(self, architecture, preset_type, return_instances, k_best):
        p = self.preds.get(preset_type)
        if p is None: return []
        return [p] if return_instances else [{"file_path": p.file_path}]


def test_reinitialise_weights_changes_all_weights_and_is_seeded():
    a, b = _Pred('b1', seed=0), _Pred('b1', seed=0)
    before = a.lstm_model.linear_1.weight.clone()
    n = sl.reinitialise_weights(a, seed=7); sl.reinitialise_weights(b, seed=7)
    assert n >= 2 and not torch.equal(before, a.lstm_model.linear_1.weight)
    assert torch.equal(a.lstm_model.linear_1.weight, b.lstm_model.linear_1.weight)       # same seed -> same init
    sl.reinitialise_weights(b, seed=8)
    assert not torch.equal(a.lstm_model.linear_1.weight, b.lstm_model.linear_1.weight)  # other seed -> other init


def test_seed_dirs_live_outside_saved_models():
    d = sl.seed_lineage_dirs(Path('/x/data'))
    assert [p.name for p in d] == ['seed1', 'seed2'] and all('saved_models_seeds' in str(p) and 'saved_models/' not in str(p) for p in d)


def test_refresh_bootstraps_missing_and_fine_tunes_existing_and_isolates_failures():
    with tempfile.TemporaryDirectory() as tmp:
        base = _PM({'b1': _Pred('b1'), 'c1': _Pred('c1'), 'd3': _Pred('d3')})
        existing = _Pred('c1', seed=5)
        loaded = []

        def load_manager(dm, directory, days):
            loaded.append(directory.name)
            return _PM({'c1': existing} if directory.name == 'seed1' else {})
        report = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1', 'c1', 'd3'], load_manager, patience=10, log=lambda m: None)
        assert report['seed1/c1'].startswith('fine-tuned') and existing.trained[:2] == (200, 10)
        assert report['seed1/b1'].startswith('bootstrapped') and report['seed2/c1'].startswith('bootstrapped')
        assert all(v.startswith(('fine-tuned', 'bootstrapped')) for v in report.values()), report
        assert report['seed1/d3'].startswith('bootstrapped') and report['seed2/d3'].startswith('bootstrapped')
        assert (Path(tmp) / 'saved_models_seeds' / 'seed1').is_dir() and (Path(tmp) / 'saved_models_seeds' / 'seed2').is_dir()


def test_failed_member_does_not_stop_the_others():
    with tempfile.TemporaryDirectory() as tmp:
        class _Bad(_Pred):
            def run_training(self, **k): raise RuntimeError("no data")
        base = _PM({'b1': _Bad('b1'), 'c1': _Pred('c1')})
        report = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1', 'c1'], lambda dm, d, n: _PM({}), log=lambda m: None)
        assert report['seed1/b1'].startswith('failed') and report['seed1/c1'].startswith('bootstrapped')


def test_build_live_predictors_ensemble_fallback_and_geometry_refusal():
    with tempfile.TemporaryDirectory() as tmp:
        for s in (1, 2): (Path(tmp) / sl.SEED_DIR_NAME / f"seed{s}").mkdir(parents=True)
        base = _PM({'b1': _Pred('b1'), 'c1': _Pred('c1'), 'd3': _Pred('d3', rw=24)})
        seeds = {'seed1': _PM({'b1': _Pred('b1', 1), 'c1': _Pred('c1', 1), 'd3': _Pred('d3', 1, rw=99)}),   # d3: geometry mismatch
                 'seed2': _PM({'b1': _Pred('b1', 2)})}                                                          # only b1
        preds, sizes = sl.build_live_predictors(base, None, Path(tmp), ['b1', 'c1', 'd3'], lambda dm, d, n: seeds[d.name])
        assert sizes == {'b1': 3, 'c1': 2, 'd3': 1}
        assert isinstance(preds[0], SeedEnsemblePredictor) and len(preds[0].members) == 3 and preds[0].name.endswith('+3seed')
        assert isinstance(preds[1], SeedEnsemblePredictor) and not isinstance(preds[2], SeedEnsemblePredictor)
        assert sl.describe_ensemble(sizes) == "Seed ensemble: b1 3/3, c1 2/3, d3 1/3"


def test_no_lineages_yet_means_plain_base_predictors():
    with tempfile.TemporaryDirectory() as tmp:
        base = _PM({'b1': _Pred('b1')})
        preds, sizes = sl.build_live_predictors(base, None, Path(tmp), ['b1'], lambda *a: None)
        assert sizes == {'b1': 1} and not isinstance(preds[0], SeedEnsemblePredictor)


def test_ensemble_drops_a_member_that_raises_or_returns_nan_and_survives():
    class _Raises(_Pred):
        def predict(self, *a, **k): raise RuntimeError("boom")
    class _Nan(_Pred):
        def predict(self, *a, **k): return np.array([np.nan]), ["d"]
    good = _Pred('b1', 1, rw=42); good2 = _Pred('b1', 2, rw=42)
    e = SeedEnsemblePredictor([good, _Raises('b1', 3, rw=42), _Nan('b1', 4, rw=42), good2])
    prices, dates = e.predict()
    assert prices.tolist() == [42.0] and len(e.last_dropped) == 2
    e_all = SeedEnsemblePredictor([_Raises('b1', 3, rw=42)])
    try:
        e_all.predict(); assert False
    except RuntimeError as err:
        assert "every member failed" in str(err)


def test_collapsed_bootstrap_is_excluded_and_reported_with_valhr():
    with tempfile.TemporaryDirectory() as tmp:
        base = _PM({'b1': _Pred('b1'), 'c1': _Pred('c1')})
        base.preds['c1'].prediction_std_ratio_val = 0.03           # below the ledger's 0.1 collapse tripwire
        report = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1', 'c1'], lambda dm, d, n: _PM({}), n=2, log=lambda m: None)
        assert report['seed1/b1'].startswith('bootstrapped (attempt 1, ValHR 0.5500') and 'PSR 0.400' in report['seed1/b1']
        assert report['seed1/c1'].startswith('excluded: collapsed') and 'ValHR 0.5500' in report['seed1/c1'] and '3 attempt(s)' in report['seed1/c1']
        seed_dir = Path(tmp) / sl.SEED_DIR_NAME / 'seed1'
        assert [f.suffix for f in seed_dir.iterdir() if 'c1' in f.name] == ['.collapsed']   # parked, never loaded
        assert [f.suffix for f in seed_dir.iterdir() if 'b1' in f.name] == ['.pt']


def test_collapsed_bootstrap_is_retried_with_a_new_seed_and_the_attempt_is_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        seeds_seen = []
        orig = sl.reinitialise_weights
        sl.reinitialise_weights = lambda inst, seed: seeds_seen.append(seed) or orig(inst, seed)
        try:
            class _FlakyBase(_PM):
                n = 0
                def get_predictors_by_type_sorted(self, architecture, preset_type, return_instances, k_best):
                    got = super().get_predictors_by_type_sorted(architecture, preset_type, return_instances, k_best)
                    if return_instances:                   # a fresh instance per call, like the real manager; first attempt collapses
                        p = _Pred(preset_type); _FlakyBase.n += 1
                        p.prediction_std_ratio_val = 0.02 if _FlakyBase.n <= 3 else 0.5
                        return [p]
                    return got
            base = _FlakyBase({'b1': _Pred('b1')})
            report = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1'], lambda dm, d, n: _PM({}), n=2, log=lambda m: None)
        finally:
            sl.reinitialise_weights = orig
        assert seeds_seen[:2] == [1000 * 1 + 0, 1000 * 1 + 0 + 100], seeds_seen
        assert report['seed1/b1'].startswith('bootstrapped (attempt 2')
    with tempfile.TemporaryDirectory() as tmp:       # always collapsing: all attempts used, then excluded
        base = _PM({'b1': _Pred('b1')}); base.preds['b1'].prediction_std_ratio_val = 0.01
        r = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1'], lambda dm, d, n: _PM({}), n=2, log=lambda m: None)
        assert r['seed1/b1'].startswith('excluded: collapsed') and f"{sl.BOOTSTRAP_ATTEMPTS} attempt(s)" in r['seed1/b1']


def test_seed_members_are_loaded_with_the_base_window():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / sl.SEED_DIR_NAME / 'seed1').mkdir(parents=True)
        seen = []
        sl.build_live_predictors(_PM({'b1': _Pred('b1')}), None, Path(tmp), ['b1'],
                                 lambda dm, d, n: seen.append(n) or _PM({}), n=2, max_age_days=10)
        assert seen == [10]


def test_member_listing_has_checkpoint_names_and_dates_and_marker_is_written_once():
    with tempfile.TemporaryDirectory() as tmp:
        for s_ in (1, 2): (Path(tmp) / sl.SEED_DIR_NAME / f"seed{s_}").mkdir(parents=True)
        base = _PM({'b1': _Pred('b1', 0)}); seeds = {'seed1': _PM({'b1': _Pred('b1', 1)}), 'seed2': _PM({'b1': _Pred('b1', 2)})}
        out = {}
        preds, sizes = sl.build_live_predictors(base, None, Path(tmp), ['b1'], lambda dm, d, n: seeds[d.name], members_out=out)
        text = sl.describe_members(out)
        assert text.count('(2026-11-2') == 3 and text.startswith('Ensemble members:') and 'b1:' in text
        marker = Path(tmp) / 'ensemble_series_start.json'
        assert sl.note_ensemble_series_start(marker, sizes) and not sl.note_ensemble_series_start(marker, sizes)
        assert '"first_ensemble_date"' in marker.read_text()
        assert not sl.note_ensemble_series_start(Path(tmp) / 'none.json', {'b1': 1})


def test_finish_fine_tune_hands_new_predictors_to_the_env_and_degrades_on_error():
    class _Env: predictor_instances = ['old']
    env, said, calls = _Env(), [], []
    sl.finish_fine_tune(lambda: calls.append('reload'), lambda: ['new'], env, said.append, lambda: "members listing")
    assert calls == ['reload'] and env.predictor_instances == ['new'] and said == ['members listing']
    env2, said2 = _Env(), []
    def boom(): raise RuntimeError("nope")
    sl.finish_fine_tune(lambda: None, boom, env2, said2.append)
    assert env2.predictor_instances == ['old'] and 'Could not hand the new predictors' in said2[0]


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
