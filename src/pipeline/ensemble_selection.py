"""
Principled construction of the predictor ensemble (2026-08-06).

Motivation
----------
Production runs all 7 presets (b1,b2,c1,c2,d1,d2,d3) with `weighting_scheme='equal'`, chosen because
it won the 2026-07-26 sweep (`FINDINGS_LEDGER.md` #25) -- but the *membership* of that set has never
been questioned, only its weighting. That matters because b1 sits at ValHR 0.479 (worse than random)
and the walk-forward bounds show only d1/d3 clearly above chance:

    preset   HR mean   mean-std   collapsed folds
    c1       0.532     0.469      9/16
    c2       0.543     0.472      9/16
    d1       0.574     0.508      6/8
    d2       0.548     0.471      2/8
    d3       0.634     0.533      2/8

Why individual skill is the WRONG criterion
-------------------------------------------
These predictors are averaged into one signal, so what matters is each member's *marginal*
contribution to the ensemble, not its solo accuracy. Krogh & Vedelsby's ambiguity decomposition makes
this precise: for an averaged ensemble,

    E_ensemble  =  E_avg  -  A_avg

where `E_avg` is the members' mean individual error and `A_avg` is their mean *ambiguity* (how much
they disagree with the ensemble). Adding a member that is individually mediocre but errs in a
different direction raises `A_avg` more than `E_avg`, and so *lowers* ensemble error -- this is the
formal version of "predictors compensating each other's weaknesses". The converse also holds: a
strong but redundant member (highly error-correlated with an existing one) adds almost no ambiguity
and can be dead weight.

Consequently a preset must not be dropped for a weak solo hit rate alone, nor kept for a strong one.
The decisive test is measured marginal contribution at the agent/backtest level.

Why the decision is made at the AGENT level
-------------------------------------------
The presets forecast over different horizons and cadences (b hourly, c daily, d weekly), so their
raw errors are not comparable and not even aligned on a shared time index. That mismatch is exactly
what invalidated naive inverse-variance weighting (`FINDINGS_LEDGER.md` #32: horizon-scale confound --
short-horizon presets got huge weights purely because their errors are numerically small). The agent
backtest sidesteps this because `MultiProductAgent` rescales every potential to a common
`potential_horizon_days` before averaging, so ΔMean/ΔSharpe is horizon-fair. Error-correlation
diagnostics here are therefore only reported *within* a category, where timestamps do align.

Methods implemented
-------------------
`leave_one_out_contributions` -- the decisive test: backtest the full set, then the set with each
member removed. A member's marginal contribution is `full - without_member`; a positive value means
removing it hurts, i.e. it earns its place.

`forward_stepwise_selection` -- Caruana et al. (2004), "Ensemble Selection from Libraries of Models":
start empty and greedily add whichever candidate most improves the objective, stopping when none
does. More robust than LOO when members are redundant (LOO can rate two mutually-redundant members as
individually worthless because each is covered by the other, and drop both).

`error_correlation_within_category` -- redundancy diagnostic: pairwise correlation of prediction
errors among same-category presets, on their shared timestamps.
"""
from typing import Callable, Sequence

import numpy as np
import pandas as pd


def error_correlation_within_category(errors_per_predictor: dict) -> pd.DataFrame:
    """
    Pairwise correlation of prediction errors, as a redundancy diagnostic.

    High positive correlation between two members means they fail on the same days -- they add little
    ambiguity to each other and one is likely redundant. Low or negative correlation is what
    "compensating each other's weaknesses" looks like numerically.

    Parameters
    ----------
    errors_per_predictor : dict
        `{predictor_name: pd.Series}` of signed prediction errors indexed by timestamp. Only
        pass predictors of the SAME category -- across categories the timestamps don't align and the
        error scales differ by horizon, which makes the correlation meaningless (see module docstring).

    Returns
    -------
    pd.DataFrame
        Correlation matrix over the timestamps the members share (pairwise-complete).
    """
    if not errors_per_predictor:
        return pd.DataFrame()
    return pd.DataFrame(errors_per_predictor).corr()


def _metrics_from_backtest(result_row: pd.Series) -> dict:
    """ Pull the two headline metrics this project gates on out of a backtest result row. """
    return {'Mean': float(result_row['Mean']), 'Sharpe': float(result_row['SharpeRatio'])}


def leave_one_out_contributions(predictors: Sequence, backtest_fn: Callable,
                                verbose: bool = True) -> pd.DataFrame:
    """
    Measure each member's marginal contribution by removing it and re-running the backtest.

    Parameters
    ----------
    predictors : sequence
        The full candidate ensemble (predictor instances).
    backtest_fn : callable
        `backtest_fn(subset) -> pd.Series` with at least `Mean` and `SharpeRatio`. Must hold every
        other config axis (thresholds, weighting, smoothing, holding period) fixed, so the only thing
        varying is ensemble membership.
    verbose : bool, optional
        Print progress -- these runs are minutes each.

    Returns
    -------
    pd.DataFrame
        One row per member: `removed`, `Mean_without`, `Sharpe_without`, `delta_Mean`, `delta_Sharpe`
        (full minus without: POSITIVE = the member earns its place), sorted worst-contribution first
        so drop candidates are at the top. The full-set reference is attached as `.attrs['full']`.
    """
    names = [p.name for p in predictors]
    if verbose:
        print(f"[LOO] full ensemble ({len(names)}): {names}")
    full = _metrics_from_backtest(backtest_fn(list(predictors)))
    if verbose:
        print(f"[LOO] full -> Mean {full['Mean']:+.4%}, Sharpe {full['Sharpe']:.4f}")

    rows = []
    for i, p in enumerate(predictors):
        subset = [q for j, q in enumerate(predictors) if j != i]
        m = _metrics_from_backtest(backtest_fn(subset))
        rows.append({'removed': p.name,
                     'Mean_without': m['Mean'], 'Sharpe_without': m['Sharpe'],
                     'delta_Mean': full['Mean'] - m['Mean'],
                     'delta_Sharpe': full['Sharpe'] - m['Sharpe']})
        if verbose:
            print(f"[LOO] without {p.name}: Mean {m['Mean']:+.4%} (Δ{rows[-1]['delta_Mean']:+.4%}), "
                  f"Sharpe {m['Sharpe']:.4f} (Δ{rows[-1]['delta_Sharpe']:+.4f})")

    out = pd.DataFrame(rows).sort_values('delta_Sharpe')
    out.attrs['full'] = full
    return out


def forward_stepwise_selection(predictors: Sequence, backtest_fn: Callable,
                               objective: str = 'Sharpe', min_gain: float = 0.0,
                               verbose: bool = True) -> dict:
    """
    Caruana-style greedy forward selection: start empty, repeatedly add the single candidate that most
    improves `objective`, stop when the best available addition gains less than `min_gain`.

    Preferred over leave-one-out when members may be mutually redundant: LOO evaluates each member
    against a set that still contains its redundant twin, so both can look worthless and both get
    dropped. Forward selection never has that blind spot because it builds up from nothing.

    Parameters
    ----------
    predictors : sequence
        Candidate pool.
    backtest_fn : callable
        As in `leave_one_out_contributions`.
    objective : {'Sharpe', 'Mean'}, optional
        Metric to greedily maximise. Defaults to 'Sharpe'.
    min_gain : float, optional
        Stop once no candidate improves the objective by more than this. `0.0` = stop when nothing
        helps at all. Raise it to demand a material (not noise-level) gain per member.
    verbose : bool, optional

    Returns
    -------
    dict
        `selected` (list of predictor instances, in the order chosen), `selected_names`, `path`
        (per-round DataFrame of the objective after each addition), and `n_backtests` actually run.
    """
    remaining = list(predictors)
    selected, path, n_runs = [], [], 0
    best_so_far = -np.inf

    while remaining:
        scored = []
        for cand in remaining:
            trial = selected + [cand]
            m = _metrics_from_backtest(backtest_fn(trial))
            n_runs += 1
            scored.append((m[objective], cand, m))
        scored.sort(key=lambda t: t[0], reverse=True)
        best_score, best_cand, best_metrics = scored[0]

        gain = best_score - best_so_far if np.isfinite(best_so_far) else np.inf
        if np.isfinite(best_so_far) and gain <= min_gain:
            if verbose:
                print(f"[FWD] stopping: best addition ({best_cand.name}) gains only {gain:+.4f} "
                      f"{objective} (<= min_gain={min_gain}).")
            break

        selected.append(best_cand)
        remaining.remove(best_cand)
        best_so_far = best_score
        path.append({'round': len(selected), 'added': best_cand.name,
                     'Mean': best_metrics['Mean'], 'Sharpe': best_metrics['Sharpe']})
        if verbose:
            print(f"[FWD] round {len(selected)}: +{best_cand.name} -> {objective} {best_score:.4f}")

    return {'selected': selected, 'selected_names': [p.name for p in selected],
            'path': pd.DataFrame(path), 'n_backtests': n_runs}


def summarise_recommendation(loo: pd.DataFrame, drop_threshold_sharpe: float = 0.0) -> dict:
    """
    Turn a leave-one-out table into a concrete keep/drop recommendation.

    A member is a drop candidate when removing it does NOT hurt -- i.e. its marginal Sharpe
    contribution is at or below `drop_threshold_sharpe`. Deliberately reports candidates rather than
    mutating any config: dropping several members at once is not the same experiment as dropping each
    alone (their contributions interact), so a multi-drop suggestion must be re-measured as its own
    subset before being adopted.

    Returns
    -------
    dict
        `keep`, `drop_candidates`, and `note`.
    """
    drop = loo[loo['delta_Sharpe'] <= drop_threshold_sharpe]['removed'].tolist()
    keep = [n for n in loo['removed'].tolist() if n not in drop]
    return {'keep': keep, 'drop_candidates': drop,
            'note': ("Contributions are measured one-at-a-time; dropping several members together is a "
                     "different configuration and must be re-backtested as its own subset before adoption.")}
