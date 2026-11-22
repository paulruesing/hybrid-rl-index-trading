"""
Smoke test for scripts/fine_tune_predictors.py (dry-run only; the real fine-tune is never run here).
Pins: dry-run touches no files; the script's constants match the scheduled call in workflow.py; the
data_manager kwargs are sourced from workflow.py (no copy to drift).

Run with `python tests/test_fine_tune_script.py`.
"""
import ast
import importlib.util
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("ft", REPO / "scripts" / "fine_tune_predictors.py")
ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)


def _scheduled_fn():
    tree = ast.parse((REPO / "src" / "workflow.py").read_text())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fine_tune_predictors")


def test_constants_match_scheduled_call():
    fn = _scheduled_fn()
    src = ast.unparse(fn)
    # the 60-day window, now via the per-preset selection (reviewer R2b), same helper the script uses
    assert f"load_live_predictor_manager(data_manager, SAVED_MODELS, {ft.FINE_TUNE_WINDOW_DAYS})" in src
    assert f"train_epochs={ft.TRAIN_EPOCHS}" in src and f"early_stopping_patience=patience" in src
    defaults = {a.arg: d for a, d in zip(fn.args.args, fn.args.defaults)}
    assert ast.literal_eval(defaults["patience_tuple"]) == (ft.PATIENCE,)
    assert tuple(ast.literal_eval(defaults["presets_to_include"])) == ft.DEFAULT_PRESETS
    assert "architectures_to_finetune=['LSTM']" in src and ft.ARCHITECTURES == ["LSTM"]


def test_data_manager_kwargs_come_from_workflow():
    kw = ft.data_manager_kwargs_ast()
    assert kw["price_source"].value == "dukascopy_index" and kw["env_sampling_rate_minutes"].value == 60


def test_dry_run_reports_and_writes_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        for name in ("2026-11-20 10_00_00 LSTM Model SR840 RW15 FH3 Layers3 Size64 TrainL1 ValL1 TrainHR0.5 ValHR0.55.pt",):
            (models / name).write_bytes(b"not a real model")      # dry-run must only read the file NAME
        before = sorted(p.name for p in models.rglob("*"))
        buf = io.StringIO()
        with mock.patch.object(ft, "SAVED_MODELS", models), redirect_stdout(buf), \
             mock.patch("src.pipeline.predictors.torch.load", side_effect=AssertionError("model loaded in dry-run")):
            rc = ft.main(["--dry-run", "--presets", "c1", "d3"])
        out = buf.getvalue()
        assert "c1: 2026-11-20 10_00_00 LSTM Model" in out and "d3: NO CHECKPOINT" in out
        assert "DRY RUN: 1/2" in out and rc == 1
        assert sorted(p.name for p in models.rglob("*")) == before


def test_dry_run_never_builds_data_manager():
    with mock.patch.object(ft, "build_data_manager", side_effect=AssertionError("network path in dry-run")), \
         redirect_stdout(io.StringIO()):
        ft.main(["--dry-run", "--presets", "c1"])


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
