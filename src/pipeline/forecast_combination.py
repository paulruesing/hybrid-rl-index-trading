"""
Analytic forecast combination for the predictor ensemble (2026-08-07).

Why analytic rather than more subset search
-------------------------------------------
Ensemble membership was measured by leave-one-out and Caruana forward selection
(`ensemble_selection.py`, `FINDINGS_LEDGER.md` #49). That works, but it searches a discrete space of
`2^7 - 1 = 127` subsets by re-running an 11-year backtest for each candidate, and every candidate is
scored on the *same* backtest it is selected against -- the in-sample-selection failure mode already
flagged in #30. Optimal linear combination of forecasts, by contrast, is a **solved convex problem**
with a closed-form/QP solution and far fewer effective degrees of freedom: instead of choosing among
127 subsets we estimate one weight vector, and a weight of zero *is* exclusion (so selection comes
out as a by-product rather than needing its own search).

The estimator
-------------
Classical minimum-variance forecast combination (Bates & Granger 1969, generalised to the correlated
case): with `Σ` the covariance matrix of the predictors' forecast **errors**,

    minimise   wᵀ Σ w      subject to   Σᵢ wᵢ = 1,  w ≥ 0

This is exactly the Markowitz minimum-variance portfolio with forecasts in place of assets, which is
why correlation matters: two predictors that err together are near-duplicates and the solution
down-weights them automatically, while a predictor that errs *differently* earns weight even if its
solo error is larger. That is the same "compensate each other's weaknesses" property the Krogh &
Vedelsby ambiguity decomposition describes in `ensemble_selection.py`, but obtained directly instead
of by search.

Two corrections are essential here, and both address failures this project has already recorded:

1. **Horizon normalisation.** `FINDINGS_LEDGER.md` #32 rejected naive inverse-variance weighting
   because raw error variance is horizon-dependent, not skill-dependent: b1 (1-day horizon) drew a
   weight of ~5350 purely because its ratio-space errors are numerically tiny, despite ValHR 0.479.
   Errors are therefore converted to a common per-horizon scale (the same rescaling
   `MultiProductAgent` applies to potentials) before any covariance is computed. Without this the
   estimator reproduces #32's bug in matrix form.

2. **Ledoit-Wolf shrinkage.** With 7 predictors the sample covariance has 28 free parameters
   estimated from limited, overlapping samples; inverting a noisy `Σ` is notoriously unstable and
   produces extreme, non-robust weights. Shrinking toward a structured target (constant-variance
   diagonal) is the standard fix and degrades gracefully to inverse-variance weighting as the
   shrinkage intensity approaches 1. Implemented directly (~20 lines) rather than pulling in
   scikit-learn, which is not a project dependency.

Scope note
----------
This optimises **forecast accuracy**, not trading Sharpe -- the map from combined potential to P&L is
non-linear (thresholds -> leverage buckets). So these weights are a principled input to the decision
layer, not a replacement for its threshold grid: expect to feed the resulting vector in as
`MultiProductAgent(weighting_scheme='explicit', ...)` and still tune thresholds separately.
"""
from typing import Optional

import numpy as np
import pandas as pd


def ledoit_wolf_shrinkage(errors: np.ndarray, target: str = "constant_variance") -> tuple:
    """
    Shrink a sample covariance matrix toward a structured target, with the shrinkage intensity
    estimated from the data (Ledoit & Wolf 2004).

    Parameters
    ----------
    errors : np.ndarray
        `(n_samples, n_predictors)` matrix of forecast errors (already horizon-normalised).
    target : {'constant_variance', 'diagonal'}, optional
        `'constant_variance'`: identity scaled by the mean variance -- the standard single-index
        target, appropriate when predictors are expected to be broadly comparable after
        normalisation. `'diagonal'`: keeps each predictor's own variance and shrinks only the
        off-diagonal (correlation) terms, which is the gentler choice when variances genuinely differ.

    Returns
    -------
    (np.ndarray, float)
        The shrunk covariance matrix and the estimated shrinkage intensity in [0, 1] (0 = pure sample
        covariance, 1 = pure target).
    """
    x = np.asarray(errors, dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    n, p = x.shape
    if n < 2:
        raise ValueError(f"need at least 2 samples to estimate a covariance, got {n}.")

    sample = (x.T @ x) / n

    if target == "constant_variance":
        mu = np.trace(sample) / p
        prior = mu * np.eye(p)
    elif target == "diagonal":
        prior = np.diag(np.diag(sample))
    else:
        raise ValueError(f"unknown target {target!r}.")

    # pi: sum of asymptotic variances of the sample covariance entries
    x2 = x ** 2
    phi_mat = (x2.T @ x2) / n - sample ** 2
    pi_hat = phi_mat.sum()
    # gamma: squared distance between sample covariance and the target
    gamma_hat = ((sample - prior) ** 2).sum()

    shrinkage = 0.0 if gamma_hat <= 0 else float(np.clip((pi_hat / n) / gamma_hat, 0.0, 1.0))
    return (1.0 - shrinkage) * sample + shrinkage * prior, shrinkage


def horizon_normalise_errors(errors_per_predictor: dict, horizons_days: dict,
                             reference_horizon_days: float, scaling: str = "linear") -> pd.DataFrame:
    """
    Put every predictor's errors on a common per-horizon scale before any covariance is computed.

    A 1-day forecast error and a 90-day forecast error are not comparable quantities: the short one is
    numerically smaller for reasons of horizon, not skill. Weighting on raw variance therefore
    systematically over-weights short-horizon predictors -- the exact confound that invalidated
    `FINDINGS_LEDGER.md` #32. Errors are scaled by `reference_horizon / own_horizon`, matching how
    `MultiProductAgent` rescales potentials to `potential_horizon_days`, so the covariance is taken
    over comparable units.

    Parameters
    ----------
    errors_per_predictor : dict
        `{predictor_name: pd.Series}` of signed forecast errors indexed by timestamp.
    horizons_days : dict
        `{predictor_name: forecast horizon in days}`.
    reference_horizon_days : float
        Common horizon to scale to (use `env.potential_horizon_days`).
    scaling : {'linear', 'sqrt'}, optional
        How a forecast (and hence its error) is assumed to extrapolate with horizon.

        `'linear'` (`reference/own`) matches what `MultiProductAgent` actually does to potentials, so
        it is the internally-consistent choice for reproducing the deployed decision layer. But it
        implies an error that grows proportionally with horizon, which systematically punishes
        short-horizon predictors and hands weight to whichever native horizon sits closest to the
        reference.

        `'sqrt'` (`sqrt(reference/own)`) matches how return *volatility* actually accumulates under a
        random walk (σ√t) and is the better-specified assumption for the error of an unbiased return
        forecast. The two disagree materially -- the choice is a modelling decision, not a detail --
        so both are exposed and the resulting weights should be compared rather than one silently
        assumed (2026-08-09).

    Returns
    -------
    pd.DataFrame
        Aligned, horizon-normalised errors (columns = predictors, rows = shared timestamps).
    """
    if scaling not in ("linear", "sqrt"):
        raise ValueError(f"scaling must be 'linear' or 'sqrt', got {scaling!r}.")
    scaled = {}
    for name, series in errors_per_predictor.items():
        h = float(horizons_days[name])
        if h <= 0:
            raise ValueError(f"horizon for {name!r} must be positive, got {h}.")
        ratio = float(reference_horizon_days) / h
        scaled[name] = series * (ratio if scaling == "linear" else np.sqrt(ratio))
    return pd.DataFrame(scaled).dropna()


def min_variance_weights(cov: np.ndarray, non_negative: bool = True) -> np.ndarray:
    """
    Solve `min wᵀΣw` s.t. `Σw = 1` (and optionally `w >= 0`).

    The unconstrained solution is closed-form (`Σ⁻¹1 / 1ᵀΣ⁻¹1`); the non-negativity constraint makes
    it a small QP, solved with SLSQP. Non-negativity is ON by default deliberately: unconstrained
    combination weights routinely go strongly negative on correlated forecasters, which amounts to
    betting *against* a predictor and is both hard to justify and notoriously unstable out of sample.

    Returns
    -------
    np.ndarray
        Weight vector summing to 1.
    """
    p = cov.shape[0]
    ones = np.ones(p)

    inv = np.linalg.pinv(cov)          # pinv, not inv: Σ can still be near-singular after shrinkage
    w_unconstrained = inv @ ones / (ones @ inv @ ones)
    if not non_negative:
        return w_unconstrained
    if (w_unconstrained >= -1e-12).all():
        return np.clip(w_unconstrained, 0.0, None) / np.clip(w_unconstrained, 0.0, None).sum()

    from scipy.optimize import minimize
    res = minimize(lambda w: w @ cov @ w, x0=ones / p, method="SLSQP",
                   bounds=[(0.0, 1.0)] * p,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"weight optimisation failed: {res.message}")
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def combine_forecasts(errors_per_predictor: dict, horizons_days: dict, reference_horizon_days: float,
                      shrinkage_target: str = "constant_variance", non_negative: bool = True,
                      min_weight_to_keep: float = 1e-4, scaling: str = "linear") -> dict:
    """
    End-to-end: horizon-normalise errors -> shrink the covariance -> solve for minimum-variance weights.

    Returns
    -------
    dict
        `weights` ({name: weight}), `shrinkage` (estimated intensity), `dropped` (names whose weight
        fell below `min_weight_to_keep` -- i.e. selection as a by-product of weighting),
        `error_correlation` (the normalised-error correlation matrix, as a redundancy diagnostic), and
        `n_samples`.
    """
    normalised = horizon_normalise_errors(errors_per_predictor, horizons_days, reference_horizon_days,
                                          scaling=scaling)
    names = list(normalised.columns)
    cov, shrinkage = ledoit_wolf_shrinkage(normalised.values, target=shrinkage_target)
    w = min_variance_weights(cov, non_negative=non_negative)

    weights = dict(zip(names, w))
    dropped = [n for n, v in weights.items() if v < min_weight_to_keep]
    return {"weights": weights, "shrinkage": shrinkage, "dropped": dropped, "scaling": scaling,
            "error_correlation": normalised.corr(), "n_samples": len(normalised)}
