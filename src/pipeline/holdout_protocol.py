"""
Train / validation / test protocol for AGENT-CONFIG selection (2026-08-10).

The gap this closes
-------------------
Walk-forward validation (`evaluation.walk_forward_validate`) already gives honest out-of-sample
estimates **for the predictors** — each fold trains on the past and evaluates on the future. That part
of the pipeline has never been the problem.

The leak is one level up, at the **agent configuration**: thresholds, weighting scheme, preset
membership, smoothing half-life and minimum holding period were all chosen by running the full
11-year backtest across a grid and keeping the winner (`FINDINGS_LEDGER.md` #25/#27, 72 and 140
configs respectively). That selection saw every period it was later reported on. #30 flagged this
explicitly and left it undone; #50 then showed the consequence empirically — the one subset whose
paired-bootstrap CI excluded zero (`d1c2`) was precisely the one *chosen by forward selection on that
same data*, so its interval could not be read as an honest out-of-sample claim.

So: predictor skill is measured out-of-sample; **the config that turns predictions into trades is
not**. This module supplies the missing split.

Protocol
--------
Three contiguous, chronologically ordered periods — never shuffled, because financial data is
autocorrelated and regime-dependent, and a random split would leak future regimes into the past:

    |------------ TRAIN ------------|--- VALIDATION ---|--- TEST ---|

* **TRAIN** — what the predictors were fitted on.
* **VALIDATION** — where the config grid is searched. Every hyperparameter decision is made here and
  nowhere else.
* **TEST** — touched **exactly once**, with the single config validation selected. No grid, no
  "best of", no second look. If the test result disappoints, the honest response is to report it, not
  to re-tune and re-test: each extra peek converts the test set into another validation set.

`n_configs_evaluated` is recorded alongside the result so the multiple-comparisons burden is visible
rather than implicit — with ~140 configs a best-of result is expected to be optimistic by roughly a
standard error even under a pure null.
"""
from typing import Callable, Sequence

import numpy as np
import pandas as pd


def make_chronological_splits(index: pd.DatetimeIndex, train_frac: float = 0.6,
                              val_frac: float = 0.2) -> dict:
    """
    Split a datetime index into contiguous train/validation/test periods.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Full available period (use the env's price-series index).
    train_frac, val_frac : float
        Fractions of the span. Test gets the remainder. Defaults 60/20/20.

    Returns
    -------
    dict
        `{'train': (start, end), 'validation': (start, end), 'test': (start, end)}` as timestamps,
        with the boundaries reported so they can be quoted in any write-up.
    """
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError(f"invalid fractions: train={train_frac}, val={val_frac} (need train+val < 1).")
    idx = pd.DatetimeIndex(index).sort_values()
    n = len(idx)
    i_train, i_val = int(n * train_frac), int(n * (train_frac + val_frac))
    return {'train':      (idx[0],          idx[i_train - 1]),
            'validation': (idx[i_train],    idx[i_val - 1]),
            'test':       (idx[i_val],      idx[-1])}


def select_on_validation(configs: Sequence[dict], backtest_fn: Callable, period: tuple,
                         objective: str = 'Sharpe', verbose: bool = True) -> dict:
    """
    Search the config grid on the VALIDATION period only.

    Parameters
    ----------
    configs : sequence of dict
        Candidate agent configurations.
    backtest_fn : callable
        `backtest_fn(config, period) -> dict` with at least `objective` as a key.
    period : (start, end)
        Validation window.
    objective : str
        Metric to maximise.

    Returns
    -------
    dict
        `best_config`, `best_score`, `n_configs_evaluated`, and the full `results` table — the count
        is returned deliberately so the multiple-comparisons burden travels with the result.
    """
    rows = []
    for i, cfg in enumerate(configs, 1):
        metrics = backtest_fn(cfg, period)
        rows.append({**{f"cfg_{k}": v for k, v in cfg.items()}, **metrics})
        if verbose:
            print(f"  [val {i}/{len(configs)}] {objective}={metrics.get(objective, float('nan')):.4f}  {cfg}",
                  flush=True)
    table = pd.DataFrame(rows)
    best_i = int(table[objective].astype(float).idxmax())
    return {'best_config': configs[best_i], 'best_score': float(table.loc[best_i, objective]),
            'n_configs_evaluated': len(configs), 'results': table}


def evaluate_on_test(best_config: dict, backtest_fn: Callable, period: tuple,
                     validation_score: float, n_configs_evaluated: int,
                     objective: str = 'Sharpe') -> dict:
    """
    Evaluate the single validation-selected config on the TEST period. Call once.

    Returns
    -------
    dict
        Test metrics plus `validation_score`, `optimism` (validation minus test — the direct estimate
        of how much of the validation result was selection luck), and `n_configs_evaluated`.

    Notes
    -----
    A large positive `optimism` is the expected signature of overfitting the config grid, and is the
    number that decides whether the backtested edge was ever real. It is reported rather than
    hidden because it is the entire point of running this protocol.
    """
    metrics = backtest_fn(best_config, period)
    test_score = float(metrics.get(objective, float('nan')))
    return {**metrics, 'test_score': test_score, 'validation_score': float(validation_score),
            'optimism': float(validation_score) - test_score,
            'n_configs_evaluated': int(n_configs_evaluated), 'config': best_config}


def deflated_sharpe_hurdle(n_configs: int, n_observations: int, sharpe_std: float = None) -> float:
    """
    Expected maximum Sharpe from `n_configs` independent **pure-noise** configs — the bar a
    best-of-grid result must clear before it means anything (Bailey & Lopez de Prado's deflated-Sharpe
    intuition, in its simple form).

    With `n` observations the standard error of a Sharpe estimate is ~`sqrt(1/n)`; the maximum of `N`
    such draws grows like `sqrt(2 ln N)`. Searching 140 configs therefore manufactures an apparently
    positive Sharpe even when no config has any edge, which is exactly why #25/#27's best-of-72 and
    best-of-140 results cannot be read at face value.

    Returns
    -------
    float
        The Sharpe an in-sample winner must exceed to be interesting.
    """
    if n_configs < 1 or n_observations < 2:
        raise ValueError("n_configs >= 1 and n_observations >= 2 required.")
    se = sharpe_std if sharpe_std is not None else np.sqrt(1.0 / n_observations)
    return float(se * np.sqrt(2.0 * np.log(max(n_configs, 2))))
