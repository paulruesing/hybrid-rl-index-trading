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
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from src.pipeline.seed_ensemble import SeedEnsemblePredictor

SEED_ENSEMBLE_N = 3            # members per preset, as validated in #28 (3 seeds) and deployed in #51
SEED_DIR_NAME = "saved_models_seeds"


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
                if instance is not None:
                    action = "fine-tuned"
                else:
                    instance = _best(base_pm, preset)       # a separate instance: the live one is never mutated
                    if instance is None:
                        report[key] = "skipped: no base checkpoint"; continue
                    reinitialise_weights(instance, seed=1000 * s + i)
                    action = "bootstrapped"
                instance.model_save_directory = seed_dir
                instance.verbose = False
                instance.run_training(custom_n_epochs=train_epochs, custom_early_stopping_patience=patience)
                report[key] = action
            except Exception as e:  # one failed member must not stop the others or the base fine-tune
                report[key] = f"failed: {e!r}"
                log(f"Seed lineage {key} failed: {e!r}")
    return report


def build_live_predictors(base_pm, data_manager, data_dir: Path, presets: Sequence[str], load_manager: Callable,
                          n: int = SEED_ENSEMBLE_N) -> (list, Dict[str, int]):
    """
    The env's predictor list: per preset a ``SeedEnsemblePredictor`` of the base best + each lineage's best, or the
    plain base predictor when fewer than 2 members exist or their geometry disagrees.

    Returns
    -------
    (predictors in ``presets`` order, {preset: n_members used})
    """
    pms = [load_manager(data_manager, d, 60) for d in seed_lineage_dirs(data_dir, n) if d.exists()]
    predictors, sizes = [], {}
    for preset in presets:
        base = _best(base_pm, preset)
        if base is None:
            raise IndexError(f"no base checkpoint for preset {preset!r}")
        members = [base] + [m for m in (_best(pm, preset) for pm in pms) if m is not None]
        if len(members) > 1:
            try:
                predictors.append(SeedEnsemblePredictor(members))
                sizes[preset] = len(members)
                continue
            except ValueError:       # geometry disagreement: refuse to blend, fall back to the base lineage
                pass
        predictors.append(base)
        sizes[preset] = 1
    return predictors, sizes


def describe_ensemble(sizes: Dict[str, int], n: int = SEED_ENSEMBLE_N) -> str:
    """ One-line status for Telegram / logs, e.g. 'Seed ensemble: b1 3/3, b2 3/3, d3 1/3'. """
    return "Seed ensemble: " + ", ".join(f"{p} {k}/{n}" for p, k in sizes.items())
