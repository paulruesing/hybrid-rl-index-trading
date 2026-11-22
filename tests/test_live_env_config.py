"""
Pins the live `RLTradingEnv(...)` call in `src/workflow.py` to the approved production config
(FINDINGS_LEDGER.md #74: exposure cap 2, approved 2026-11-22). workflow.py cannot be imported in a test
(its module level loads data, models and browsers), so the call is read statically via `ast`.
The cap's behaviour itself is covered by tests/test_env_exposure_cap.py.

Run with `python tests/test_live_env_config.py`.
"""
import ast
import sys
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / "src" / "workflow.py"


def _module_level_env_call():
    tree = ast.parse(WORKFLOW.read_text())
    calls = [n.value for n in tree.body
             if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "env" for t in n.targets)
             and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", None) == "RLTradingEnv"]
    assert len(calls) == 1, f"expected exactly one module-level `env = RLTradingEnv(...)`, found {len(calls)}"
    return {k.arg: k.value for k in calls[0].keywords}


def test_live_env_has_exposure_cap_2():
    kw = _module_level_env_call()
    assert "max_direction_exposure" in kw, "live env is uncapped (legacy sizing, #73 ruin)"
    assert ast.literal_eval(kw["max_direction_exposure"]) == 2.0


def test_live_env_keeps_default_trim_tolerance():
    # #74 was measured at exposure_trim_tolerance=0.25 (the default); a different value is a new config
    kw = _module_level_env_call()
    assert "exposure_trim_tolerance" not in kw or ast.literal_eval(kw["exposure_trim_tolerance"]) == 0.25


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
