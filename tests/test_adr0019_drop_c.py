"""ADR-0019 B: research signal = d1-d3, c1/c2 shadow-logged. Run: python tests/test_adr0019_drop_c.py"""
import ast, json, sys, tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import research_cutover as rc
from src.pipeline import seed_lineages as sl


def test_preset_split_is_in_code_no_config_edit_needed():
    cfg = ["c1", "c2", "d1", "d2", "d3"]                         # the runtime config as it is today
    assert rc.research_presets(cfg) == ["d1", "d2", "d3"] and rc.shadow_presets(cfg) == ["c1", "c2"]
    assert rc.research_presets(["d1", "d2"]) == ["d1", "d2"] and rc.shadow_presets(["d1", "d2"]) == []   # c removed from config: no shadow
    assert rc.presets_label(["d1", "d2", "d3"]) == "d1+d2+d3"


def test_cutover_marker_is_written_once():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "research_signal_cutover.json"
        assert rc.note_research_cutover(f, ["d1", "d2", "d3"], ["c1", "c2"], now=datetime(2026, 12, 7)) is True
        assert rc.note_research_cutover(f, ["d1"], [], now=datetime(2027, 1, 1)) is False        # never overwritten
        j = json.loads(f.read_text())
        assert j["first_run_without_c"] == "2026-12-07" and j["research_presets"] == ["d1", "d2", "d3"] and j["shadow_presets"] == ["c1", "c2"]


def test_presets_column_is_added_to_an_existing_log_with_blank_old_rows():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "research_signal_log.csv"
        f.write_text("signal_timestamp,agent_action,avg_potential_pct,simulated_trades\n2026-12-04 17_00_00,Hold,0.1,[]\n")
        row = {"signal_timestamp": "2026-12-07 17_00_00", "agent_action": "Hold", "avg_potential_pct": 0.2, "simulated_trades": "[]",
               "presets": rc.presets_label(["d1", "d2", "d3"])}
        row.update(sl.research_health_columns({p: {"psr": [0.3], "n_ok": 1, "effective": True} for p in ("d1", "d2", "d3")}))
        sl.append_with_schema(f, row)
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        assert df.presets.tolist() == ["", "d1+d2+d3"] and df.c_effective.iloc[1] == "" and df.effective_set.iloc[1] == "d-only"


def test_c_effective_is_blank_without_c_and_still_reported_with_c():
    assert sl.research_health_columns({"d1": {"psr": [0.3], "n_ok": 1, "effective": True}})["c_effective"] == ""
    both = {"c1": {"psr": [0.0], "n_ok": 0, "effective": False}, "d1": {"psr": [0.3], "n_ok": 1, "effective": True}}
    assert sl.research_health_columns(both)["c_effective"] is False


def test_threshold_agent_handles_three_presets_and_decides_like_five_for_equal_potentials():
    from src.pipeline.rl_agents import MultiProductAgent
    def agent(n):
        return MultiProductAgent(observation_types=["potential"] * n + ["cash", "holding"], observation_horizons_minute=[7 * 24 * 60] * n + [0, 0],
                                 n_leverage_categories=5, abs_potential_threshold_steps=[.04, .15, .7], include_open_leverage_category=False,
                                 potential_treshold_horizon_days=14)
    a3, a5 = agent(3), agent(5)
    for v in (0.01, 0.02, 0.1, 0.5, -0.01, -0.5):           # the decision depends on the MEAN potential, not on the slot count
        o3, o5 = a3.predict(np.array([v] * 3 + [1000.0, 0.0]))[0], a5.predict(np.array([v] * 5 + [1000.0, 0.0]))[0]
        assert o3 == o5, (v, o3, o5)
    assert a3.predict(np.array([0.5] * 3 + [1000.0, 0.0]))[0] != a3.predict(np.array([-0.5] * 3 + [1000.0, 0.0]))[0]
    try:
        a3.predict(np.array([0.5] * 5 + [1000.0, 0.0])); raise AssertionError("an observation with the old 5 slots must be rejected")
    except ValueError:
        pass


def test_compute_predicted_prices_can_evaluate_given_predictors_not_only_the_env_ones():
    from src.pipeline.rl_environments import RLTradingEnv
    idx = pd.date_range("2026-12-01", periods=3, freq="D")
    class P:
        def __init__(self, name): self.name = name
        def predict(self, x, dtype="numpy", **k): return np.array([1.0, 2.0]), idx[:2]
    fake = SimpleNamespace(predictor_instances=[P("env_pred")], get_predictor_input=lambda p, custom_timestamp=None: pd.Series([1.0], index=idx[:1]),
                           get_predictor_volume_input=lambda p, custom_timestamp=None: None)
    assert list(RLTradingEnv.compute_predicted_prices(fake)) == ["env_pred"]
    assert list(RLTradingEnv.compute_predicted_prices(fake, predictors=[P("shadow_c1")])) == ["shadow_c1"]


def _src(rel): return (ROOT / rel).read_text()


def _func(tree, name): return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def test_workflow_wiring_live_presets_exclude_shadow_and_shadow_logging_is_guarded():
    src = _src("src/workflow.py"); tree = ast.parse(src)
    assert "research_presets(_configured_presets())" in ast.get_source_segment(src, _func(tree, "_live_presets"))
    pt = ast.get_source_segment(src, _func(tree, "predict_and_trade"))
    i_main, i_shadow = pt.index("log_live_predictions(pred_price_dict"), pt.index("log_shadow_predictions()")
    assert i_main < i_shadow and "Shadow prediction logging failed" in pt        # separate try/except: never breaks the run
    ls = ast.get_source_segment(src, _func(tree, "log_shadow_predictions"))
    assert "predictors=shadows" in ls and "_shadow_presets()" in ls
    lr = ast.get_source_segment(src, _func(tree, "log_research_signal"))
    assert "'presets'" in lr and "note_research_cutover(" in lr
    ft = ast.get_source_segment(src, _func(tree, "fine_tune_predictors"))
    assert "_live_presets() if p in presets_to_include" in ft and "types_to_finetune=presets_to_include" in ft     # c still trains; seed lineages only for live research presets (R27: not b, not c)
    assert "describe_active_presets(" in ft                                                                # member listing names the active presets


def _identifiers(node) -> set:
    """ Names and attribute names actually used in the code (docstrings and comments don't count). """
    return ({n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            | {a.arg for n in ast.walk(node) if isinstance(n, ast.FunctionDef) for a in n.args.args})


def test_one_x_plan_path_does_not_depend_on_c_or_predictors():
    tree = ast.parse(_src("src/workflow.py"))
    ids = _identifiers(_func(tree, "send_one_x_recommendation")) | _identifiers(_func(tree, "log_production_plan"))
    sizing = _identifiers(ast.parse(_src("src/pipeline/production_sizing.py")))
    for forbidden in ("_live_presets", "_shadow_presets", "_configured_presets", "pred_manager", "predictor_instances", "agent", "SEED_ENSEMBLE_HEALTH"):
        assert forbidden not in ids and forbidden not in sizing, forbidden
    rest = {i for i in sizing | ids if i != "PREDICTION_TRACKING"}                  # the log directory, not a predictor
    assert not any("predict" in i.lower() or "preset" in i.lower() for i in rest), sorted(i for i in rest if "predict" in i.lower() or "preset" in i.lower())


def test_active_presets_line():
    assert rc.describe_active_presets(["d1", "d2", "d3"], ["c1", "c2"]) == "Research presets: d1, d2, d3 (shadow, logged only: c1, c2)"
    assert rc.describe_active_presets(["d1"], []) == "Research presets: d1"


def test_heute_card_shows_active_presets():
    from streamlit.testing.v1 import AppTest
    from src.dashboard import data_access as da
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "research_signal_log.csv"
        f.write_text("signal_timestamp,agent_action,avg_potential_pct,simulated_trades,presets\n"
                     "2026-12-04 17_00_00,Hold,0.1,[],\n2026-12-07 17_00_00,Hold,0.2,[],d1+d2+d3\n")
        da.RESEARCH_SIGNAL_CSV = f
        try: da.load_research_signal.clear()
        except Exception: pass
        at = AppTest.from_file(str(ROOT / "src" / "dashboard" / "pages" / "heute.py"), default_timeout=120).run()
        html = " ".join(str(m.value) for m in at.markdown)
        assert not at.exception, [str(e.value)[:150] for e in at.exception]
        assert "Aktive Presets" in html and "d1+d2+d3" in html and "ADR-0019" in html



def _write(d, name, text):
    f = Path(d) / name; f.write_text(text); return f


def _live_preds(path, rows):
    cols = "prediction_timestamp,predictor_name,preset_type,architecture,reference_price,predicted_price,predicted_ratio,target_timestamp,resolved,actual_price,actual_ratio,hit,sq_error_scaled\n"
    lines = [f"{ts},LSTM_{p},{p},LSTMPredictor,25000,{25000 * ratio},{ratio},{tgt},{res},{25000 * act if res else ''},{act if res else ''},{hit if res else ''},"
             for ts, p, ratio, tgt, res, act, hit in rows]
    path.write_text(cols + "\n".join(lines) + "\n")


def _point_dashboard(d, marker=True, presets_in_log=None):
    from src.dashboard import data_access as da
    da.ENV_CONFIGURATION = _write(d, "env_configuration.txt", "predictors_to_include --- c1, c2, d1, d2, d3\npotential_steps --- .04, .15, .7\n")
    da.RESEARCH_CUTOVER_JSON = Path(d) / "research_signal_cutover.json"
    if marker:
        da.RESEARCH_CUTOVER_JSON.write_text(json.dumps({"research_presets": ["d1", "d2", "d3"], "shadow_presets": ["c1", "c2"]}))
    da.RESEARCH_SIGNAL_CSV = Path(d) / "research_signal_log.csv"
    if presets_in_log is not None:
        da.RESEARCH_SIGNAL_CSV.write_text("signal_timestamp,agent_action,avg_potential_pct,simulated_trades,presets\n"
                                          f"2026-12-04 17_00_00,Hold,0.1,[],\n2026-12-07 17_00_00,Hold,0.2,[],{presets_in_log}\n")
    for fn in (da.load_ensemble_config, da.load_live_predictions, da.load_research_signal):
        try: fn.clear()
        except Exception: pass
    return da


def test_dashboard_ensemble_config_takes_members_from_marker_then_log_then_config():
    with tempfile.TemporaryDirectory() as d:
        da = _point_dashboard(d, marker=True)
        e = da.load_ensemble_config().data
        assert e["presets"] == ["d1", "d2", "d3"] and e["shadow"] == ["c1", "c2"] and e["split_source"] == "marker"
    with tempfile.TemporaryDirectory() as d:
        da = _point_dashboard(d, marker=False, presets_in_log="d1+d2+d3")
        e = da.load_ensemble_config().data
        assert e["presets"] == ["d1", "d2", "d3"] and e["shadow"] == ["c1", "c2"] and e["split_source"] == "log"
    with tempfile.TemporaryDirectory() as d:                               # before the cutover: all configured presets are members
        da = _point_dashboard(d, marker=False)
        e = da.load_ensemble_config().data
        assert e["presets"] == ["c1", "c2", "d1", "d2", "d3"] and e["shadow"] == [] and e["split_source"] == "config"


def test_heute_signal_je_modell_counts_three_members_and_labels_c_as_shadow():
    from streamlit.testing.v1 import AppTest
    with tempfile.TemporaryDirectory() as d:
        da = _point_dashboard(d, marker=True)
        now = pd.Timestamp.now().normalize().strftime("%Y-%m-%d %H:%M:%S"); tgt = (pd.Timestamp.now() + pd.Timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
        da.LIVE_PREDICTIONS_CSV = Path(d) / "live_predictions.csv"
        _live_preds(da.LIVE_PREDICTIONS_CSV, [(now, p, 1.01, tgt, False, 0, False) for p in ("c1", "c2", "d1", "d2", "d3")])
        at = AppTest.from_file(str(ROOT / "src" / "dashboard" / "pages" / "heute.py"), default_timeout=120).run()
        html = " ".join(str(m.value) for m in at.markdown)
        assert not at.exception, [str(e.value)[:150] for e in at.exception]
        assert "<b>3 von 3</b> Ensemble-Modellen" in html and "Schattenprotokoll" in html          # not "5 von 5"


def test_performance_tile_excludes_shadow_c_and_shows_it_separately():
    from streamlit.testing.v1 import AppTest
    with tempfile.TemporaryDirectory() as d:
        da = _point_dashboard(d, marker=True)
        old = (pd.Timestamp.now() - pd.Timedelta(days=20)).strftime("%Y-%m-%d %H:%M:%S"); tgt = (pd.Timestamp.now() - pd.Timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
        rows = [(old, "c1", 1.01, tgt, True, 1.02, True), (old, "c2", 1.01, tgt, True, 1.02, True),
                (old, "d1", 1.01, tgt, True, 0.99, False), (old, "d2", 1.01, tgt, True, 1.02, True)]
        da.LIVE_PREDICTIONS_CSV = Path(d) / "live_predictions.csv"; _live_preds(da.LIVE_PREDICTIONS_CSV, rows)
        at = AppTest.from_file(str(ROOT / "src" / "dashboard" / "pages" / "performance.py"), default_timeout=120).run()
        html = " ".join(str(m.value) for m in at.markdown)
        assert not at.exception, [str(e.value)[:150] for e in at.exception]
        assert "1 von 2 richtig" in html and "ohne Schatten c1, c2" in html                      # research presets only
        assert "Schatten (c1, c2)" in html and "2 von 2 richtig, nur Protokoll" in html            # c reported separately


def test_shadow_skip_note_is_one_line_a_day_and_silent_when_fine():
    st_ = {}
    day1, day2 = datetime(2026, 12, 7).date(), datetime(2026, 12, 8).date()
    assert rc.shadow_skip_note({}, day1, st_) is None
    n = rc.shadow_skip_note({"c1": "no checkpoint"}, day1, st_)
    assert n.startswith("[shadow skipped]") and "c1: no checkpoint" in n and "2026-12-07" in n
    assert rc.shadow_skip_note({"c1": "no checkpoint"}, day1, st_) is None            # same day, same problem: once
    assert rc.shadow_skip_note({"c1": "no checkpoint"}, day2, st_) is not None         # next day: again
    assert rc.shadow_skip_note({"c1": "no checkpoint", "c2": "stale checkpoint (40d)"}, day2, st_) is not None   # a new problem


def test_workflow_labels_shadow_drift_alerts_describe_text_and_skip_note():
    src = _src("src/workflow.py"); tree = ast.parse(src)
    md = ast.get_source_segment(src, _func(tree, "monitor_drift"))
    assert md.count("(Schatten)") == 2 and "SHADOW_PRESETS" in md                       # alert and the plain drift-check line
    dp = ast.get_source_segment(src, _func(tree, "describe_predictors_to_include"))
    assert "SHADOW-ONLY" in dp and "_shadow_presets()" in dp
    ls = ast.get_source_segment(src, _func(tree, "log_shadow_predictions"))
    assert "shadow_skip_note(" in ls and "stale checkpoint" in ls and "no checkpoint" in ls and "not fillable" in ls


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
