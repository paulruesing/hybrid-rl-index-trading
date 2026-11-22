"""
Realised-variance estimators and a strictly point-in-time HAR-RV forecaster (block E2b/E2c).

Implements PHASE1_PLAN.md §1 and Amendment 1 items 5-7. Research code only: not imported by `workflow.py`.

Estimators
----------
- `parkinson_rv`: daily range variance (ln(H/L))² / (4 ln 2) from daily OHLC. Per Amendment 1 item 6 this
  is the **single estimator for segment L throughout**: rows before the first H != L day (^GDAXI:
  1993-12-14) are dropped, never back-filled with close-to-close. Days failing the range-sanity floor
  ((H-L)/C < 1e-4, H < max(O,C), L > min(O,C), non-positive prices) are NaN, not imputed.
- `hourly_rv`: sum of squared within-session log returns of hourly closes, per day. **Diagnostic only**
  (2012+ overlap vs Parkinson, `rv_overlap_diagnostic`). Nothing is calibrated on it.

HAR-RV (Corsi 2009)
-------------------
Regressors at day s (all known at the close of s): RV_d = rv[s], RV_w = mean rv[s-4..s],
RV_m = mean rv[s-21..s]. Target: mean rv[s+1..s+h] (h = 5 by default). Fitted by OLS, in logs by default
(`log=True`, with the exp(σ²/2) bias correction on the way back).

Point-in-time contract (pinned by `tests/test_vol_forecast.py`):
1. **Refit monthly, expanding.** At refit date R (the first trading day of each month), the training set is
   every feature row s with s <= R-1 *whose target is realised by R-1*, i.e. **the last h feature rows
   before R are dropped** (Amendment 1 item 5).
2. **Forecast for decision day t uses only rv through t-1** (Amendment 1 item 7: features from close
   <= t-1, execution at t). The coefficients are those of the latest refit R <= t. The forecast targets
   mean rv over t..t+h-1.
3. Changing any rv value at or after t cannot change the forecast for t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RANGE_FLOOR = 1e-4


# ---------------------------------------------------------------- estimators
def range_validity(ohlc: pd.DataFrame, floor: float = RANGE_FLOOR) -> pd.Series:
    """
    Range-sanity flags per day (Amendment 1 item 6).

    Parameters
    ----------
    ohlc : pd.DataFrame
        Columns Open, High, Low, Close (case-insensitive), daily index.
    floor : float
        Minimum relative range (H-L)/C for a day to count as a real range.

    Returns
    -------
    pd.Series
        True where the row is a usable range.
    """
    o, h, l, c = (_col(ohlc, k) for k in ("open", "high", "low", "close"))
    positive = (o > 0) & (h > 0) & (l > 0) & (c > 0)
    consistent = (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
    wide = (h - l) / c >= floor
    return (positive & consistent & wide).rename("valid")


def parkinson_rv(ohlc: pd.DataFrame, floor: float = RANGE_FLOOR) -> pd.Series:
    """
    Parkinson (1980) daily variance from High/Low, starting at the first day with H != L.

    Returns
    -------
    pd.Series
        Daily variance (not annualised), NaN on days failing `range_validity`.
    """
    h, l = _col(ohlc, "high"), _col(ohlc, "low")
    has_range = h != l
    if not has_range.any():
        raise ValueError("no day with High != Low")
    start = has_range.idxmax()
    rv = (np.log(h / l) ** 2) / (4.0 * np.log(2.0))
    rv = rv.where(range_validity(ohlc, floor))
    return rv.loc[start:].rename("rv_parkinson")


def hourly_rv(hourly_close: pd.Series) -> pd.Series:
    """
    Daily realised variance from hourly closes: sum of squared within-day log returns.
    The overnight return is excluded, matching the intraday-only Parkinson range. Diagnostic only.
    """
    s = hourly_close.dropna().sort_index()
    r = np.log(s).groupby(s.index.normalize()).diff().dropna()
    return (r ** 2).groupby(r.index.normalize()).sum().rename("rv_hourly")


def close_to_close_rv(close: pd.Series) -> pd.Series:
    """
    Squared daily log close-to-close return as a variance proxy (includes the overnight gap).

    Used only for the PHASE1_PLAN Amendment 3 item 2 **estimator sensitivity** (a HAR on this series over
    the full L segment, σ* in close-to-close units). A zero-return day gives rv = 0, and under `log=True`
    a forecast whose t-1 daily regressor is 0 is NaN; arms carry the last valid σ̂ forward (A3 item 4).
    """
    c = close.dropna().sort_index().astype(float)
    return (np.log(c).diff() ** 2).dropna().rename("rv_close_to_close")


def rv_overlap_diagnostic(rv_park: pd.Series, rv_hour: pd.Series) -> dict:
    """
    Compare Parkinson and hourly RV on their overlap (Amendment 1 item 6: reported, not a gate).

    Returns
    -------
    dict
        n, Pearson correlation of log RV, median ratio parkinson/hourly, and annualised mean vol of each.
    """
    j = pd.concat([rv_park, rv_hour], axis=1, join="inner").dropna()
    j = j[(j > 0).all(axis=1)]
    return {
        "n": int(len(j)),
        "start": str(j.index.min().date()) if len(j) else None,
        "end": str(j.index.max().date()) if len(j) else None,
        "corr_log_rv": float(np.corrcoef(np.log(j.iloc[:, 0]), np.log(j.iloc[:, 1]))[0, 1]) if len(j) > 2 else np.nan,
        "median_ratio_park_over_hourly": float((j.iloc[:, 0] / j.iloc[:, 1]).median()) if len(j) else np.nan,
        "ann_vol_parkinson": float(np.sqrt(TRADING_DAYS * j.iloc[:, 0].mean())) if len(j) else np.nan,
        "ann_vol_hourly": float(np.sqrt(TRADING_DAYS * j.iloc[:, 1].mean())) if len(j) else np.nan,
    }


# ---------------------------------------------------------------- HAR design
def har_design(rv: pd.Series, horizon: int = 5, week: int = 5, month: int = 22,
               min_frac: float = 0.8) -> pd.DataFrame:
    """
    HAR regressors per feature row s and the forward target, with target-realisation positions.

    Parameters
    ----------
    rv : pd.Series
        Daily variance on the trading-day index (NaN = invalid day, kept as a row).
    horizon : int
        Target is mean rv[s+1..s+horizon].
    week, month : int
        Window lengths of the weekly/monthly regressors.
    min_frac : float
        Minimum share of valid days inside a window for the mean to count.

    Returns
    -------
    pd.DataFrame
        Columns rv_d, rv_w, rv_m, target, pos (row position of s) and target_end_pos (= pos + horizon).
    """
    rv = rv.astype(float)
    df = pd.DataFrame({
        "rv_d": rv,
        "rv_w": rv.rolling(week, min_periods=int(np.ceil(min_frac * week))).mean(),
        "rv_m": rv.rolling(month, min_periods=int(np.ceil(min_frac * month))).mean(),
    })
    fwd = rv[::-1].rolling(horizon, min_periods=int(np.ceil(min_frac * horizon))).mean()[::-1].shift(-1)
    df["target"] = fwd
    df["pos"] = np.arange(len(rv))
    df["target_end_pos"] = df["pos"] + horizon
    return df


def training_rows(design: pd.DataFrame, refit_pos: int) -> pd.DataFrame:
    """
    Rows usable at a refit on trading day `refit_pos` (information = closes through refit_pos-1).

    A feature row s qualifies only if its target is fully realised by refit_pos-1, i.e.
    s + horizon <= refit_pos - 1. This drops the last `horizon` rows before the refit
    (Amendment 1 item 5).
    """
    rows = design[design["target_end_pos"] <= refit_pos - 1]
    return rows.dropna(subset=["rv_d", "rv_w", "rv_m", "target"])


def _transform(x, log: bool):
    return np.log(x) if log else x


def fit_har(rows: pd.DataFrame, log: bool = True) -> dict:
    """
    OLS fit of target on [1, rv_d, rv_w, rv_m] (in logs if `log`).

    Returns
    -------
    dict
        beta (4,), resid_var, n.
    """
    X = np.column_stack([np.ones(len(rows))] + [_transform(rows[c].values, log) for c in ("rv_d", "rv_w", "rv_m")])
    y = _transform(rows["target"].values, log)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    return {"beta": beta, "resid_var": float(resid @ resid / dof), "n": int(len(y))}


def har_forecast(rv: pd.Series, horizon: int = 5, log: bool = True, min_train: int = 250,
                 refit: str = "MS") -> pd.DataFrame:
    """
    Point-in-time HAR forecasts for every decision day t (see the module contract).

    Parameters
    ----------
    rv : pd.Series
        Daily variance on the trading-day index, e.g. from `parkinson_rv`.
    horizon : int
        Forecast horizon in trading days (target = mean rv over t..t+horizon-1).
    log : bool
        Fit in logs (default) and back-transform with exp(mu + resid_var/2).
    min_train : int
        Minimum training rows before the first refit produces coefficients.
    refit : str
        Refit calendar. 'MS' = first trading day of each calendar month.

    Returns
    -------
    pd.DataFrame
        Indexed by decision day t: `var_fcst` (daily variance), `vol_ann` (annualised σ̂),
        `log_fcst` (fitted mean of the log target before the exp(σ²/2) correction; NaN if `log=False`),
        `refit_date` (coefficients used), `n_train`, `info_date` (last rv date used = t-1).
        Rows before the first valid refit, or whose t-1 features are NaN, are NaN.
    """
    rv = rv.sort_index().astype(float)
    idx = rv.index
    design = har_design(rv, horizon=horizon)
    month_key = idx.to_period("M") if refit == "MS" else None
    if month_key is None:
        raise ValueError(f"unsupported refit calendar {refit!r}")
    refit_positions = np.flatnonzero(np.r_[True, month_key[1:] != month_key[:-1]])

    out = pd.DataFrame(index=idx, columns=["var_fcst", "vol_ann", "log_fcst", "refit_date", "n_train", "info_date"],
                       dtype=object)
    feat = design[["rv_d", "rv_w", "rv_m"]].values
    model = None
    model_date = None
    rp_iter = iter(list(refit_positions) + [len(idx)])
    next_refit = next(rp_iter)
    for t in range(len(idx)):
        if t == next_refit:
            rows = training_rows(design, t)
            if len(rows) >= min_train:
                model, model_date = fit_har(rows, log=log), idx[t]
            next_refit = next(rp_iter)
        if model is None or t == 0:
            continue
        x = feat[t - 1]  # features at s = t-1: closes through t-1 only
        if not np.isfinite(x).all() or (log and (x <= 0).any()):
            continue
        z = np.r_[1.0, _transform(x, log)] @ model["beta"]
        var = float(np.exp(z + 0.5 * model["resid_var"])) if log else float(max(z, 0.0))
        out.iloc[t] = [var, float(np.sqrt(TRADING_DAYS * var)), float(z) if log else np.nan,
                       model_date, model["n"], idx[t - 1]]
    out["var_fcst"] = out["var_fcst"].astype(float)
    out["vol_ann"] = out["vol_ann"].astype(float)
    out["log_fcst"] = out["log_fcst"].astype(float)
    return out


# ---------------------------------------------------------------- helpers
def _col(df: pd.DataFrame, name: str) -> pd.Series:
    for c in df.columns:
        if c.lower() == name:
            return df[c].astype(float)
    raise KeyError(name)
