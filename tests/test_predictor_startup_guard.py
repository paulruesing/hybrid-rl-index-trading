"""
Pins the startup guard against zero loaded predictors (agent-02 C1, verified 2026-11-22: the 30-day
checkpoint-age filter in workflow.py left every preset empty, so `[...][0]` in the env construction
raised IndexError -> launchd KeepAlive crash loop).

Run with `python tests/test_predictor_startup_guard.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.processing_tools import missing_predictor_presets, hold_until_predictors_available


class FakeManager:
    def __init__(self, available):
        self.available = available

    def get_predictors_by_type_sorted(self, architecture, preset_type, return_instances):
        assert return_instances is False   # the guard must not instantiate models
        return [{"preset_type": preset_type}] if (architecture, preset_type) in self.available else []


def test_missing_presets_reported():
    m = FakeManager({("LSTM", "c1"), ("LSTM", "d1"), ("Transformer", "c2")})
    assert missing_predictor_presets(m, ["c1", "c2", "d1"]) == ["c2"]
    assert missing_predictor_presets(FakeManager(set()), ["c1", "d3"]) == ["c1", "d3"]


def test_nothing_missing_returns_immediately_without_alert():
    alerts = []
    n = hold_until_predictors_available([], recheck=lambda: 1 / 0, alert=alerts.append,
                                        sleep=lambda s: 1 / 0)
    assert n == 0 and alerts == []


def test_holds_alerts_once_and_resumes_when_checkpoints_appear():
    alerts, sleeps = [], []
    results = iter([["c1"], ["c1"], []])   # fine-tune lands during the 3rd hour
    n = hold_until_predictors_available(["c1", "d1"], recheck=lambda: next(results), alert=alerts.append,
                                        sleep=sleeps.append)
    assert n == 3 and alerts == [["c1", "d1"]] and sleeps == [3600, 3600, 3600]


def test_realerts_every_24h_while_blocked():
    alerts = []
    n = hold_until_predictors_available(["c1"], recheck=lambda: ["c1"], alert=alerts.append,
                                        sleep=lambda s: None, max_cycles=49)
    assert n == 49 and len(alerts) == 1 + 2   # immediate + after 24h + after 48h


def test_workflow_guard_runs_before_env_construction():
    src = (Path(__file__).resolve().parents[1] / "src" / "workflow.py").read_text()
    guard = src.index("hold_until_predictors_available(missing_predictor_presets(pred_manager, _live_presets()),")
    assert guard < src.index("env = RLTradingEnv(")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
