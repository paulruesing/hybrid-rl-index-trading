"""
Standalone fine-tune entry point (DEPLOY_RUNBOOK.md step 1.2; FINDINGS_LEDGER.md #75).

Why: `src/workflow.py` builds the data manager, loads predictors and constructs the env at import. With stale
checkpoints (newest 2026-10-11) importing it now HOLDS in the startup guard, so `fine_tune_predictors()` there is
unreachable exactly when it is needed. This script does the same fine-tune without importing workflow.py.

It mirrors the scheduled call, `src/workflow.py::fine_tune_predictors` (defaults: patience_tuple=(10,),
presets ("b1","b2","c1","c2","d1","d2","d3")):

    data_manager.update()
    temp_pred_manager = PredictorManager(data_manager=data_manager, initialisation_dir=SAVED_MODELS,
                                         recursive=True, not_older_than_n_days=60)
    temp_pred_manager.fine_tune_predictors(architectures_to_finetune=['LSTM'], types_to_finetune=presets,
                                           finetune_working_directory=WORKING_DIR_PREDICTORS,
                                           train_epochs=200, early_stopping_patience=10)

The `StockPriceDataManager(...)` kwargs are NOT copied: they are read from the module-level
`data_manager = StockPriceDataManager(...)` call in workflow.py by `ast`, so the two cannot drift
(tests/test_fine_tune_script.py pins this). Not replicated: `log_intraday_download_result` (workflow-only
tracking row) and the Telegram status chatter.

Checkpoint reproducibility: a re-run does NOT reproduce the same checkpoints. Training is unseeded and the
data runs to "now", so every run writes new, different files. After the real run the script lists the
checkpoint files written and exits 1 if any requested preset wrote none.

Usage (cwd = repo root, PYTHONPATH = repo root):
    python scripts/fine_tune_predictors.py --dry-run     # report only: touches no network, no model, no file
    python scripts/fine_tune_predictors.py               # the real fine-tune (long; needs approval, see runbook)
"""
import argparse
import ast
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

WORKFLOW = REPO / "src" / "workflow.py"
# Code always comes from this checkout; the DATA tree and input/ come from HYBRIDRL_ROOT if set (default: this
# checkout). That lets a reviewed branch worktree fine-tune against the live data without merging first.
# `src/pipeline/price_db.py` looks for input/postgres.env next to the CODE, so also export DATABASE_URL then.
ROOT = Path(os.environ.get("HYBRIDRL_ROOT", REPO))
DATA = ROOT / "data"
SAVED_MODELS = DATA / "saved_models"
WORKING_DIR_PREDICTORS = SAVED_MODELS / "working_dir_pred_manager"
DEFAULT_PRESETS = ("b1", "b2", "c1", "c2", "d1", "d2", "d3")
FINE_TUNE_WINDOW_DAYS = 60      # == workflow.fine_tune_predictors' temp_pred_manager
ARCHITECTURES = ["LSTM"]
TRAIN_EPOCHS, PATIENCE = 200, 10


def data_manager_kwargs_ast() -> dict:
    """ {kwarg: ast expression} of the module-level `data_manager = StockPriceDataManager(...)` in workflow.py. """
    tree = ast.parse(WORKFLOW.read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "data_manager" for t in node.targets)
                and isinstance(node.value, ast.Call)):
            return {k.arg: k.value for k in node.value.keywords}
    raise RuntimeError("data_manager = StockPriceDataManager(...) not found in workflow.py")


def build_data_manager(av_key: str = None):
    from src.pipeline.preprocessing import StockPriceDataManager
    namespace = {
        "AV_API_KEY": av_key if av_key is not None else (ROOT / "input" / "Alpha Vantage API Key.txt").read_text(),
        "DOWNLOADED_PRICES": DATA / "minutely_price_downloads",
        "INTERPOLATED_PRICES": DATA / "interpolated_prices_dax",
        "SCRAPED_RAW_DOWNLOADS": DATA / "scraped_raw_downloads_archive",
        "INTRADAY_PRICE_DOWNLOADS": DATA / "intraday_price_downloads_dax",
        "DAILY_PRICE_DOWNLOADS": DATA / "daily_price_downloads_dax",
    }
    kwargs = {k: eval(compile(ast.Expression(v), "<workflow.py>", "eval"), {}, namespace)
              for k, v in data_manager_kwargs_ast().items()}
    return StockPriceDataManager(**kwargs)


def source_manager(presets, data_manager=None):
    """
    PredictorManager over the checkpoints fine-tuning starts from: per preset those within the 60-day window, or
    its newest generation if none is that young (same selection as the live process,
    `processing_tools.select_live_checkpoints`), so this still works after 2026-12-10.
    Returns (manager, used_stale_fallback).
    """
    from src.pipeline.processing_tools import load_live_predictor_manager, preset_checkpoint_ages
    pm = load_live_predictor_manager(data_manager, SAVED_MODELS, FINE_TUNE_WINDOW_DAYS)
    ages = preset_checkpoint_ages(pm, list(presets))
    return pm, any(a is not None and a > FINE_TUNE_WINDOW_DAYS for a in ages.values())


def checkpoints(models_dir=None) -> set:
    return set(Path(models_dir or SAVED_MODELS).glob("**/*.pt"))


def written_by_preset(before: set, after: set, presets) -> dict:
    """ {preset: [new checkpoint file names]} for files in `after - before`, preset inferred from the file name. """
    from src.pipeline.predictors import PredictorManager
    pm = PredictorManager(data_manager=None)
    for f in sorted(after - before):
        pm.add_predictor(file_path=str(f))
    out = {p: [] for p in presets}
    for info in pm.predictors.values():
        if info["architecture"] == "LSTM" and info["preset_type"] in out:
            out[info["preset_type"]].append(Path(info["file_path"]).name)
    return out


def plan(presets, pred_manager) -> list:
    """ [(preset, checkpoint file name or None)]: what the fine-tune would start from (best val. HR within the window). """
    out = []
    for preset in presets:
        best = pred_manager.get_predictors_by_type_sorted(architecture="LSTM", preset_type=preset,
                                                          return_instances=False, k_best=1)
        out.append((preset, Path(best[0]["file_path"]).name if best else None))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="only report presets and source checkpoints")
    ap.add_argument("--presets", nargs="+", default=list(DEFAULT_PRESETS))
    ap.add_argument("--no-seed-lineages", action="store_true",
                    help="skip the extra seed lineages (research-signal ensemble, FINDINGS_LEDGER #28/#51)")
    ap.add_argument("--only-seed-lineages", action="store_true", help="refresh ONLY the extra seed lineages")
    ap.add_argument("--seed-n", type=int, default=3, help="members per preset incl. the base lineage (default 3, #28/#51)")
    ap.add_argument("--skip-update", action="store_true", help="skip data_manager.update() (trial runs: no network, no DB write)")
    ap.add_argument("--seed-root", type=Path, default=DATA,
                    help="directory holding saved_models_seeds/ (default: the data dir; use a scratch dir for trials)")
    args = ap.parse_args(argv)

    from src.pipeline.predictors import PredictorManager
    if args.dry_run:   # metadata only: no data manager, no model load, no network, no writes
        pm, stale = source_manager(args.presets)
        if stale:
            print(f"NOTE: no checkpoint inside the {FINE_TUNE_WINDOW_DAYS}-day window for some presets; "
                  f"using the newest available (stale fallback).")
        rows = plan(args.presets, pm)
        for preset, ckpt in rows:
            print(f"{preset}: {ckpt if ckpt else 'NO CHECKPOINT within %d days -> would be skipped/fail' % FINE_TUNE_WINDOW_DAYS}")
        missing = [p for p, c in rows if c is None]
        print(f"DRY RUN: {len(rows) - len(missing)}/{len(rows)} presets have a source checkpoint "
              f"(window {FINE_TUNE_WINDOW_DAYS}d); nothing was run.")
        return 1 if missing else 0

    data_manager = build_data_manager()
    if not args.skip_update:
        data_manager.update()
    pm, _ = source_manager(args.presets, data_manager=data_manager)
    if args.only_seed_lineages:
        return refresh_lineages(pm, data_manager, args)
    before = checkpoints()
    pm.fine_tune_predictors(architectures_to_finetune=ARCHITECTURES, types_to_finetune=args.presets,
                            finetune_working_directory=WORKING_DIR_PREDICTORS,
                            train_epochs=TRAIN_EPOCHS, early_stopping_patience=PATIENCE)
    written = written_by_preset(before, checkpoints(), args.presets)
    for preset in args.presets:
        print(f"{preset}: " + (", ".join(written[preset]) if written[preset] else "NO NEW CHECKPOINT"))
    none = [p for p in args.presets if not written[p]]
    print(f"{len(args.presets) - len(none)}/{len(args.presets)} presets wrote a checkpoint.")
    rc_seeds = 0 if args.no_seed_lineages else refresh_lineages(source_manager(args.presets, data_manager)[0], data_manager, args)
    return 1 if none else rc_seeds


def refresh_lineages(base_pm, data_manager, args) -> int:
    """ Refresh the extra seed lineages (mirrors workflow.fine_tune_predictors) and print the report + wall time. """
    import time
    from src.pipeline.processing_tools import load_live_predictor_manager
    from src.pipeline.seed_lineages import refresh_seed_lineages
    t0 = time.time()
    report = refresh_seed_lineages(base_pm, data_manager, args.seed_root, args.presets, load_live_predictor_manager,
                                   n=args.seed_n, patience=PATIENCE)
    for key, state in report.items():
        print(f"{key}: {state}")
    bad = [k for k, v in report.items() if v.startswith(("failed", "skipped"))]
    print(f"Seed lineages: {len(report) - len(bad)}/{len(report)} ok in {(time.time() - t0) / 60:.1f} min.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
