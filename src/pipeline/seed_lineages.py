"""
Seed ensembling for the LIVE research signal (FINDINGS_LEDGER #28 validated it, #51 built the wrapper).

ADR-0016 made the LSTM agent a research signal, and Paul asked it to use the best researched model. #28 measured
that averaging 3 independent seeds lifts d3's fold-mean direction AUC 0.593 -> 0.662, and #26 showed the agent's
edge is seed-sensitive (2 of 3 seeds clear the gate). So N = 3 members per preset: the existing live lineage
(seed 0) plus two independent lineages (seed 1, 2) that live in ``data/saved_models_seeds/seed{1,2}/``, OUTSIDE
``data/saved_models`` so the base ``PredictorManager`` (recursive over saved_models) never mixes them into
"best by validation hit rate" (that mix is what confounded #51: the single-seed arm was best-of-3).

Why separate lineages and not three fine-tunes of one checkpoint: the variance #28 averages away comes from
independent initialisations; warm-starting one checkpoint three times would give three near-copies.

A new lineage is bootstrapped by re-initialising the weights of a copy of the live checkpoint (same architecture,
``returns``/dropout 0, volume flag and geometry restored from the checkpoint, so nothing is re-specified here and
cannot drift), seeded per (seed, preset), then trained from scratch. Afterwards each lineage is fine-tuned weekly
like the base one. Failures degrade: a preset with fewer than 2 members runs as the plain base predictor.

Not claimed: #51 found the 3-seed ensemble WORSE than best-of-3-by-ValHR at the agent level (confounded). The
fair re-test is open. This adds the ensemble to the research signal only; the recommendation (1x long) does not
use it.
"""
from pathlib import Path
import json
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from src.pipeline.seed_ensemble import SeedEnsemblePredictor

SEED_ENSEMBLE_N = 3            # members per preset, as validated in #28 (3 seeds) and deployed in #51
SEED_DIR_NAME = "saved_models_seeds"
BOOTSTRAP_ATTEMPTS = 3          # a collapsed bootstrap is retried with a different seed (1000*s + i + 100*attempt)


def seed_lineage_dirs(data_dir: Path, n: int = SEED_ENSEMBLE_N) -> List[Path]:
    """ Directories of the EXTRA lineages (seed 1..n-1); seed 0 is the base live lineage in saved_models. """
    return [Path(data_dir) / SEED_DIR_NAME / f"seed{s}" for s in range(1, n)]


def reinitialise_weights(instance, seed: int) -> int:
    """
    Re-initialise every parameterised submodule of ``instance``'s network in place, seeded; return the count.

    Works on the (possibly torch.compile-wrapped) module the predictor holds. ``run_training`` builds its optimiser
    from the network's current parameters, so a reset followed by ``run_training`` is a from-scratch training.
    """
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    model = getattr(instance.lstm_model, '_orig_mod', instance.lstm_model)
    n_reset = 0
    for module in model.modules():
        if module is not model and hasattr(module, 'reset_parameters'):
            module.reset_parameters()
            n_reset += 1
    return n_reset


def _best(pm, preset: str):
    got = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=True, k_best=1)
    return got[0] if got else None


def _best_file(pm, preset: str) -> Optional[str]:
    """ Checkpoint path of the member `_best` would return (for the member listing). """
    got = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=False, k_best=1)
    return got[0]["file_path"] if got else None


def _is_collapsed(instance) -> (bool, float, float):
    """ Ledger collapse criterion (evaluation.COLLAPSE_PSR_THRESHOLD, #71): prediction std ratio on val < 0.1. """
    from src.pipeline.evaluation import COLLAPSE_PSR_THRESHOLD
    try:
        psr = float(instance.prediction_std_ratio_val)
        vhr = float(instance.hit_rate_val)
    except Exception:
        return True, float('nan'), float('nan')
    return (not np.isfinite(psr)) or psr < COLLAPSE_PSR_THRESHOLD, psr, vhr


def _collapse_threshold() -> float:
    from src.pipeline.evaluation import COLLAPSE_PSR_THRESHOLD
    return COLLAPSE_PSR_THRESHOLD


def _base_collapsed(instance) -> (bool, float):
    """
    Collapse check for a LIVE base checkpoint (same criterion as `_is_collapsed`). Unlike for a fresh bootstrap, an
    evaluation error means "unknown" and keeps the member: production checkpoints are never dropped on a doubt.
    """
    from src.pipeline.evaluation import COLLAPSE_PSR_THRESHOLD
    try:
        psr = float(instance.prediction_std_ratio_val)
    except Exception:
        return False, float('nan')
    return (np.isfinite(psr) and psr < COLLAPSE_PSR_THRESHOLD), psr


def refresh_seed_lineages(base_pm, data_manager, data_dir: Path, presets: Sequence[str], load_manager: Callable,
                          n: int = SEED_ENSEMBLE_N, train_epochs: int = 200, patience: int = 10,
                          log: Callable = print) -> Dict[str, str]:
    """
    Weekly refresh of the extra lineages: fine-tune a lineage's own newest checkpoint, or bootstrap it (re-initialised
    copy of the base live checkpoint, trained from scratch) when it has none for a preset.

    Parameters
    ----------
    base_pm : PredictorManager holding the base lineage (source of the architecture/config for bootstraps).
    load_manager : ``f(data_manager, directory, max_age_days) -> PredictorManager`` (workflow's stale-tolerant loader).

    Returns
    -------
    {"seed{s}/{preset}": "fine-tuned" | "bootstrapped" | "failed: <error>" | "skipped: no base checkpoint"}
    """
    report: Dict[str, str] = {}
    for s, seed_dir in enumerate(seed_lineage_dirs(data_dir, n), start=1):
        seed_dir.mkdir(parents=True, exist_ok=True)
        pm_s = load_manager(data_manager, seed_dir, 60)
        for i, preset in enumerate(presets):
            key = f"seed{s}/{preset}"
            try:
                instance = _best(pm_s, preset)
                bootstrap = instance is None
                if bootstrap:
                    if _best(base_pm, preset) is None:
                        report[key] = "skipped: no base checkpoint"; continue
                attempts = BOOTSTRAP_ATTEMPTS if bootstrap else 1
                for attempt in range(attempts):
                    if bootstrap:
                        instance = _best(base_pm, preset)       # a separate instance: the live one is never mutated
                        reinitialise_weights(instance, seed=1000 * s + i + 100 * attempt)   # new init per attempt
                    action = "bootstrapped" if bootstrap else "fine-tuned"
                    instance.model_save_directory = seed_dir
                    instance.verbose = False
                    before = set(seed_dir.glob("*.pt"))
                    instance.run_training(custom_n_epochs=train_epochs, custom_early_stopping_patience=patience)
                    collapsed, psr, vhr = _is_collapsed(instance)
                    if not collapsed:
                        report[key] = f"{action} (attempt {attempt + 1}, ValHR {vhr:.4f}, PSR {psr:.3f})"
                        break
                    for f in set(seed_dir.glob("*.pt")) - before:   # a constant emitter would dilute the ensemble: park it
                        f.rename(f.with_suffix(".pt.collapsed"))
                    log(f"Seed lineage {key} {action} attempt {attempt + 1} collapsed (PSR {psr:.3f}).")
                    report[key] = (f"excluded: collapsed after {action}, {attempt + 1} attempt(s) "
                                   f"(PSR {psr:.3f} < 0.1, ValHR {vhr:.4f})")
            except Exception as e:  # one failed member must not stop the others or the base fine-tune
                report[key] = f"failed: {e!r}"
                log(f"Seed lineage {key} failed: {e!r}")
    return report


def build_live_predictors(base_pm, data_manager, data_dir: Path, presets: Sequence[str], load_manager: Callable,
                          n: int = SEED_ENSEMBLE_N, max_age_days: int = 30, members_out: Optional[dict] = None,
                          log: Callable = print, health_out: Optional[dict] = None) -> (list, Dict[str, int]):
    """
    The env's predictor list: per preset a ``SeedEnsemblePredictor`` of the base best + each lineage's best, or the
    plain base predictor when fewer than 2 members exist or their geometry disagrees.

    Returns
    -------
    (predictors in ``presets`` order, {preset: n_members used}). ``max_age_days`` must be the window the base manager was
    loaded with, so base and seed members come from the same generation window. ``members_out``, if given, is filled with
    {preset: [checkpoint file paths of the members used]} for the post-refresh listing.

    Every member, the base lineage included, whose PSR is below the collapse threshold is left OUT of the ensemble
    (logged via ``log``); files are never renamed or touched. If EVERY member of a preset is collapsed, the least
    collapsed one keeps the slot (the env's observation shape and the agent need one input per preset) and the preset is
    marked not effective in ``health_out`` = {preset: {"psr": [...], "n_ok": k, "effective": bool}}.
    """
    local_health: Dict[str, dict] = {}     # published to health_out only if the whole build succeeds (R18)
    pms = [load_manager(data_manager, d, max_age_days) for d in seed_lineage_dirs(data_dir, n) if d.exists()]
    predictors, sizes = [], {}
    for preset in presets:
        base = _best(base_pm, preset)
        if base is None:
            raise IndexError(f"no base checkpoint for preset {preset!r}")
        files = [_best_file(base_pm, preset)] + [_best_file(pm, preset) for pm in pms]
        members = [base] + [m for m in (_best(pm, preset) for pm in pms) if m is not None]
        files = [f for f in files if f]
        # collapse check on EVERY member incl. the base lineage (R16b): excluded at load time only, files untouched
        checks = [_base_collapsed(m) for m in members]
        psrs = [c[1] for c in checks]
        keep = [i for i, c in enumerate(checks) if not c[0]]
        all_collapsed = not keep
        if all_collapsed:      # the env's observation has a fixed slot per preset: keep the least-collapsed member there
            finite = [i for i, v in enumerate(psrs) if np.isfinite(v)]
            keep = [max(finite, key=lambda i: psrs[i])] if finite else [0]
            log(f"All {len(members)} member(s) of {preset} collapsed (PSR {', '.join(f'{v:.3f}' for v in psrs)}): "
                f"keeping the least-collapsed one in its slot, flagged not effective.")
        elif len(keep) < len(members):
            for i, (col, v) in enumerate(checks):
                if col:
                    log(f"{'Base lineage' if i == 0 else f'Seed lineage seed{i}'} {preset} collapsed (PSR {v:.3f} < "
                        f"{_collapse_threshold():g}): excluded from the ensemble (checkpoint left untouched).")
        if health_out is not None:
            local_health[preset] = {"psr": [None if not np.isfinite(v) else round(float(v), 4) for v in psrs],
                                  "n_ok": 0 if all_collapsed else len(keep), "effective": not all_collapsed}
        members = [members[i] for i in keep]
        files = [files[i] for i in keep if i < len(files)]
        if len(members) > 1:
            try:
                predictors.append(SeedEnsemblePredictor(members))
                sizes[preset] = len(members)
                if members_out is not None: members_out[preset] = files
                continue
            except ValueError:       # geometry disagreement: refuse to blend, fall back to the first healthy member
                pass
        predictors.append(members[0])
        sizes[preset] = 1
        if members_out is not None: members_out[preset] = files[:1]
    if health_out is not None:
        health_out.clear(); health_out.update(local_health)
    return predictors, sizes


def describe_ensemble(sizes: Dict[str, int], n: int = SEED_ENSEMBLE_N) -> str:
    """ One-line status for Telegram / logs, e.g. 'Seed ensemble: b1 3/3, b2 3/3, d3 1/3'. """
    return "Seed ensemble: " + ", ".join(f"{p} {k}/{n}" for p, k in sizes.items())


def describe_members(members: Dict[str, List[str]]) -> str:
    """ Telegram listing: per preset the member checkpoint names with their dates (from the file name). """
    from src.pipeline.processing_tools import checkpoint_date
    lines = []
    for preset, files in members.items():
        parts = []
        for f in files:
            try: d = checkpoint_date(f).strftime('%Y-%m-%d')
            except Exception: d = '?'
            parts.append(f"{Path(f).name.split(' Layers')[0].replace(' LSTM Model', '')} ({d})")
        lines.append(f"{preset}: " + "; ".join(parts))
    return "Ensemble members:\n" + "\n".join(lines)


def note_ensemble_series_start(path: Path, sizes: Dict[str, int], now: Optional[datetime] = None) -> bool:
    """
    Record, once, the date the first multi-member ensemble went live. From that date live_predictions.csv carries
    ``...+Nseed`` predictor names (the base lineage's name was ``LSTM_<preset>_ValHR<x>``), so the monthly drift check
    compares a DIFFERENT model series from then on; its pre-/post-ensemble windows must not be pooled. Returns True if
    the marker was newly written.
    """
    path = Path(path)
    if path.exists() or not any(k > 1 for k in sizes.values()):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"first_ensemble_date": (now or datetime.now()).strftime('%Y-%m-%d'), "members": sizes,
                                "note": "live_predictions.csv predictor names get a '+Nseed' suffix from this date"}, indent=1))
    return True


def finish_fine_tune(reload_base: Callable, build_env_predictors: Callable, env, say: Callable,
                     members_provider: Callable = None) -> None:
    """
    The tail of the weekly fine-tune: reload the base manager, hand the env the NEW predictors (the env kept the old
    ones until a restart before this), and say which members it now uses.
    """
    reload_base()
    try:
        env.predictor_instances = build_env_predictors()
        if members_provider is not None:
            say(members_provider())
    except Exception as e:
        say(f"Could not hand the new predictors to the env: {e!r}")


def research_health_columns(health: Dict[str, dict]) -> dict:
    """
    Extra research_signal_log.csv columns: per-preset member PSR (json), and which preset categories carry signal.
    ``c_effective`` is False when every member of a c preset collapsed, and blank when no c preset is in the signal (ADR-0019 B); ``effective_set`` is e.g. 'c+d', 'd-only', 'c-only'
    or 'none' (empty health -> unknown, left blank).
    """
    if not health:
        return {"member_psr": "", "c_effective": "", "effective_set": ""}
    def eff(cat):
        ps = [h for p, h in health.items() if p.startswith(cat)]
        return bool(ps) and any(h["effective"] for h in ps)
    c, d = eff('c'), eff('d')
    label = "c+d" if c and d else "d-only" if d else "c-only" if c else "none"
    return {"member_psr": json.dumps({p: {"psr": h["psr"], "effective": h["effective"]} for p, h in health.items()}), "c_effective": c if any(p.startswith('c') for p in health) else "", "effective_set": label}


def append_with_schema(path: Path, row: dict) -> None:
    """
    Append a row to a CSV. If the file's header lacks some of the row's columns, migrate it first: everything is read as
    plain strings (no NA conversion), every old row must have exactly the header's field count (else ``ValueError`` and the
    file is left untouched, so columns are never shifted), and the migrated file is written to a temp file and swapped in
    with ``os.replace`` (atomic; the original survives a failed write).
    """
    import csv, os, tempfile
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        header, body = rows[0], rows[1:]
        bad = [i + 2 for i, r in enumerate(body) if len(r) != len(header)]
        missing = [c for c in row if c not in header]
        if missing:
            if bad:
                raise ValueError(f"{path.name}: migration aborted, line(s) {bad[:5]} do not have {len(header)} fields; file untouched")
            new_header = header + missing
            out_rows = [new_header] + [r + [""] * len(missing) for r in body] + [[str(row.get(c, "")) for c in new_header]]
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", newline="") as f:
                    csv.writer(f).writerows(out_rows); f.flush(); os.fsync(f.fileno())
                os.replace(tmp, path)
            except BaseException:
                try: os.unlink(tmp)
                except OSError: pass
                raise
            return
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow([str(row.get(c, "")) for c in header])
    else:
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(list(row)); w.writerow([str(v) for v in row.values()])
