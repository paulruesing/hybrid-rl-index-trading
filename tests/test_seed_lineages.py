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

    def run_training(self, custom_n_epochs=None, custom_early_stopping_patience=None):
        self.trained = (custom_n_epochs, custom_early_stopping_patience, self.model_save_directory)

    def predict(self, *a, **k):
        return np.array([self.rolling_window_size * 1.0]), ["d"]


class _PM:
    def __init__(self, preds): self.preds = preds        # {preset: _Pred}
    def get_predictors_by_type_sorted(self, architecture, preset_type, return_instances, k_best):
        p = self.preds.get(preset_type)
        return [p] if p is not None else []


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
        assert report['seed1/c1'] == 'fine-tuned' and existing.trained[:2] == (200, 10)
        assert report['seed1/b1'] == 'bootstrapped' and report['seed2/c1'] == 'bootstrapped'
        assert all(v in ('fine-tuned', 'bootstrapped') for v in report.values()), report
        assert report['seed1/d3'] == 'bootstrapped' and report['seed2/d3'] == 'bootstrapped'
        assert (Path(tmp) / 'saved_models_seeds' / 'seed1').is_dir() and (Path(tmp) / 'saved_models_seeds' / 'seed2').is_dir()


def test_failed_member_does_not_stop_the_others():
    with tempfile.TemporaryDirectory() as tmp:
        class _Bad(_Pred):
            def run_training(self, **k): raise RuntimeError("no data")
        base = _PM({'b1': _Bad('b1'), 'c1': _Pred('c1')})
        report = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1', 'c1'], lambda dm, d, n: _PM({}), log=lambda m: None)
        assert report['seed1/b1'].startswith('failed') and report['seed1/c1'] == 'bootstrapped'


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


def test_workflow_hands_new_predictors_to_env_after_fine_tune():
    src = (Path(__file__).resolve().parents[1] / 'src' / 'workflow.py').read_text()
    ft = src[src.index("def fine_tune_predictors("):src.index("def parametrize_predictors")]
    assert "refresh_seed_lineages(" in ft and "env.predictor_instances = _build_env_predictors()" in ft
    assert "predictor_instances=_build_env_predictors()" in src


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
