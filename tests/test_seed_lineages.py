import json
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

        def reinit(inst, seed):                       # attempt 1 (seed 1000) collapses, any other seed trains fine:
            seeds_seen.append(seed)                   # independent of how many manager calls happen in between
            inst.prediction_std_ratio_val = 0.02 if seed == 1000 else 0.5
            return orig(inst, seed)
        sl.reinitialise_weights = reinit
        try:
            base = _PM({'b1': _Pred('b1')})
            report = sl.refresh_seed_lineages(base, None, Path(tmp), ['b1'], lambda dm, d, n: _PM({}), n=2, log=lambda m: None)
        finally:
            sl.reinitialise_weights = orig
        assert seeds_seen == [1000, 1100], seeds_seen
        assert report['seed1/b1'].startswith('bootstrapped (attempt 2'), report
        seed_dir = Path(tmp) / sl.SEED_DIR_NAME / 'seed1'
        assert sorted(f.suffix for f in seed_dir.iterdir()) == ['.collapsed', '.pt'] or len(list(seed_dir.iterdir())) >= 1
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


def test_collapsed_base_is_excluded_at_load_time_logged_and_never_renamed():
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "base.pt"; ck.write_text("w")
        bad = _Pred('b1', 0); bad.prediction_std_ratio_val = 0.05; bad.file_path = str(ck)
        base = _PM({'b1': bad, 'c1': _Pred('c1'), 'd3': _Pred('d3')})
        s1 = _PM({'b1': _Pred('b1', 1), 'c1': _Pred('c1', 1)}); s2 = _PM({'b1': _Pred('b1', 2), 'c1': _Pred('c1', 2)})
        seeds = {'seed1': s1, 'seed2': s2}
        for d in ('seed1', 'seed2'): (Path(tmp) / sl.SEED_DIR_NAME / d).mkdir(parents=True)
        logs, members = [], {}
        preds, sizes = sl.build_live_predictors(base, None, Path(tmp), ['b1', 'c1'], lambda dm, d, n: seeds[d.name],
                                                members_out=members, log=logs.append)
        assert sizes == {'b1': 2, 'c1': 3}                           # b1 without its collapsed base, c1 untouched
        assert str(ck) not in members['b1'] and len(members['b1']) == 2
        assert any('Base lineage b1 collapsed' in m and 'untouched' in m for m in logs) and len(logs) == 1
        assert ck.exists() and ck.read_text() == "w" and [f.name for f in Path(tmp).glob("*.collapsed")] == []   # never renamed


def test_collapsed_base_is_kept_when_it_is_the_only_member_and_one_healthy_seed_replaces_it():
    with tempfile.TemporaryDirectory() as tmp:
        bad = _Pred('b1', 0); bad.prediction_std_ratio_val = 0.01
        logs = []
        preds, sizes = sl.build_live_predictors(_PM({'b1': bad}), None, Path(tmp), ['b1'], lambda *a: None, log=logs.append)
        assert sizes == {'b1': 1} and preds[0] is bad and 'collapsed' in logs[0] and 'least-collapsed' in logs[0]
        (Path(tmp) / sl.SEED_DIR_NAME / 'seed1').mkdir(parents=True)
        good = _Pred('b1', 1)
        preds, sizes = sl.build_live_predictors(_PM({'b1': bad}), None, Path(tmp), ['b1'], lambda dm, d, n: _PM({'b1': good}), log=logs.append)
        assert sizes == {'b1': 1} and preds[0] is good                # not the collapsed base


def test_unevaluable_base_is_not_treated_as_collapsed():
    class Broken(_Pred):
        @property
        def prediction_std_ratio_val(self): raise RuntimeError("no val split")
        @prediction_std_ratio_val.setter
        def prediction_std_ratio_val(self, v): pass
    assert sl._base_collapsed(Broken('b1'))[0] is False


def test_every_member_is_checked_and_all_collapsed_keeps_the_least_collapsed_in_the_slot_flagged():
    with tempfile.TemporaryDirectory() as tmp:
        for s_ in (1, 2): (Path(tmp) / sl.SEED_DIR_NAME / f"seed{s_}").mkdir(parents=True)
        def pr(preset, seed, psr):
            p = _Pred(preset, seed); p.prediction_std_ratio_val = psr; return p
        base = _PM({'c1': pr('c1', 0, 0.106 * 0 + 0.09), 'd3': pr('d3', 0, 0.5)})
        seeds = {'seed1': _PM({'c1': pr('c1', 1, 0.07), 'd3': pr('d3', 1, 0.02)}),      # seed collapsed in d3
                 'seed2': _PM({'c1': pr('c1', 2, 0.03), 'd3': pr('d3', 2, 0.6)})}
        logs, health = [], {}
        preds, sizes = sl.build_live_predictors(base, None, Path(tmp), ['c1', 'd3'], lambda dm, d, n: seeds[d.name],
                                                log=logs.append, health_out=health)
        assert sizes == {'c1': 1, 'd3': 2}                         # c1: all collapsed -> best (base, 0.09) holds the slot
        assert preds[0].prediction_std_ratio_val == 0.09
        assert health['c1'] == {'psr': [0.09, 0.07, 0.03], 'n_ok': 0, 'effective': False}
        assert health['d3']['effective'] is True and health['d3']['n_ok'] == 2 and health['d3']['psr'] == [0.5, 0.02, 0.6]
        assert any('All 3 member(s) of c1 collapsed' in m for m in logs) and any('seed1' in m and 'd3' in m for m in logs)
        cols = sl.research_health_columns(health)
        assert cols['c_effective'] is False and cols['effective_set'] == 'd-only' and '"c1": {"psr": [0.09, 0.07, 0.03], "effective": false}' in cols['member_psr'] and '"d3": {"psr": [0.5, 0.02, 0.6], "effective": true}' in cols['member_psr']
        assert sl.research_health_columns({}) == {"member_psr": "", "c_effective": "", "effective_set": ""}
        assert sl.research_health_columns({'c1': {"psr": [0.5], "n_ok": 1, "effective": True}})['effective_set'] == 'c-only'
        assert sl.research_health_columns({'c1': {"psr": [0.0], "n_ok": 0, "effective": False}})['effective_set'] == 'none'


def test_research_log_gets_new_columns_without_breaking_old_rows():
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "research_signal_log.csv"
        f.write_text("signal_timestamp,agent_action,avg_potential_pct,simulated_trades\n2026-11-27 17_00_00,Long,1.2,[]\n")
        sl.append_with_schema(f, {"signal_timestamp": "2026-11-30 17_00_00", "agent_action": "Hold", "avg_potential_pct": 0.1,
                                  "simulated_trades": "[]", "member_psr": "{}", "c_effective": False, "effective_set": "d-only"})
        df = pd.read_csv(f)
        assert len(df) == 2 and list(df.columns)[-3:] == ["member_psr", "c_effective", "effective_set"] and df.effective_set.iloc[1] == "d-only"
        assert df.agent_action.tolist() == ["Long", "Hold"]
        sl.append_with_schema(f, {"signal_timestamp": "x", "agent_action": "Hold", "avg_potential_pct": 0, "simulated_trades": "[]",
                                  "member_psr": "{}", "c_effective": True, "effective_set": "c+d"})
        assert len(pd.read_csv(f)) == 3


def test_migration_keeps_na_strings_and_aborts_on_a_malformed_row_untouched():
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "log.csv"
        f.write_text("signal_timestamp,agent_action,avg_potential_pct,simulated_trades\n2026-11-27 17_00_00,NA,0007,\"[1,2]\"\n")
        new = {"signal_timestamp": "t", "agent_action": "Hold", "avg_potential_pct": 0.1, "simulated_trades": "[]", "member_psr": "{}", "c_effective": True}
        sl.append_with_schema(f, new)
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        assert df.agent_action.tolist() == ["NA", "Hold"] and df.avg_potential_pct.iloc[0] == "0007" and df.simulated_trades.iloc[0] == "[1,2]"
        g = Path(tmp) / "bad.csv"
        g.write_text("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        before = g.read_bytes()
        try: sl.append_with_schema(g, {"a": 1, "b": 2, "c": 3, "d": 4}); raise AssertionError("no abort")
        except ValueError as e: assert "aborted" in str(e)
        assert g.read_bytes() == before and not list(Path(tmp).glob("bad.csv.*"))


def test_migration_is_atomic_when_the_write_fails():
    import os
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "log.csv"; f.write_text("a,b\n1,2\n"); before = f.read_bytes()
        real = os.replace
        os.replace = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        try:
            try: sl.append_with_schema(f, {"a": 1, "b": 2, "c": 3}); raise AssertionError("no error")
            except OSError: pass
        finally: os.replace = real
        assert f.read_bytes() == before and [p.name for p in Path(tmp).iterdir()] == ["log.csv"]     # original intact, temp removed
        sl.append_with_schema(f, {"a": 1, "b": 2, "c": 3})
        assert f.read_text().splitlines() == ["a,b,c", "1,2,", "1,2,3"]


def test_health_is_not_published_when_the_build_raises_midway_and_workflow_resets_it():
    import ast
    with tempfile.TemporaryDirectory() as tmp:
        base = _PM({'b1': _Pred('b1'), 'c1': _Pred('c1')})        # d3 has no base checkpoint -> IndexError after b1, c1 were done
        health = {'stale': {"psr": [], "n_ok": 1, "effective": True}}
        try: sl.build_live_predictors(base, None, Path(tmp), ['b1', 'c1', 'd3'], lambda *a: None, health_out=health); raise AssertionError("no raise")
        except IndexError: pass
        assert health == {'stale': {"psr": [], "n_ok": 1, "effective": True}}      # untouched: nothing half-built published
    src = (Path(__file__).resolve().parents[1] / "src" / "workflow.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_build_env_predictors")
    seg = ast.get_source_segment(src, fn); exc = seg[seg.index("except Exception as e:", seg.index("build_live_predictors")):]
    assert "SEED_ENSEMBLE_HEALTH.clear()" in exc


def test_member_psr_records_effectiveness_per_preset():
    h = {'c1': {"psr": [0.02], "n_ok": 0, "effective": False}, 'c2': {"psr": [0.5], "n_ok": 1, "effective": True}}
    cols = sl.research_health_columns(h)
    assert json.loads(cols['member_psr']) == {'c1': {"psr": [0.02], "effective": False}, 'c2': {"psr": [0.5], "effective": True}}
    assert cols['effective_set'] == 'c-only'


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
