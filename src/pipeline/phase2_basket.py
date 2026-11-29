"""
PHASE2_PLAN harness: Layer A (multi-index 1× base in EUR) and stage B0 (pooled signal diagnostics).
Research code only; not imported by `workflow.py`. The B overlay P&L is deliberately **not** implemented
(ADR-0017 option A2 is pending with Paul; trading-chief 2026-11-29).

Contract (PHASE2_PLAN §2-§5, Amendments P2-A1 and P2-A2):

- **Decision day** k_m = first Xetra (^GDAXI) trading day of month m.
- **Fill** of index i for month m = settled close of the first local trading day ≥ k_m. On a local holiday
  the fill moves forward, never to a stale earlier close (P2-A1.6).
- **Information** for every decision at k uses settled data of sessions dated ≤ k − 1 calendar day. That is
  one full session between information and fill, which is the A6 lag structure.
- **Window** m of index i runs from fill_i(k_m) to fill_i(k_{m+1}). All returns are monthly k-to-k; no daily
  statistic is ever computed from EUR-converted returns (reviewer note c).
- **FX:** local units per EUR = the last fixing **on or before** the fill date (reviewer note b). That is
  ECB 14:15 CET from 1999, and the Bundesbank Frankfurt fixing via 1.95583 DEM/EUR before (`aux_series`).
- **Total return:**
  - DAX (performance index) and S&P 500 (^SP500TR) are actual TR.
  - FTSE/N225 = price × the French country monthly dividend return, spread evenly over the local trading
    days of the month. Months after the French data end use the mean of its last 12 months.
- **Weights for month m** use only windows ≤ m−2. These end at k_{m−1}, which is before k_m − 1 day. Window
  m−1 ends at the fill on k_m, i.e. after the information cut-off, so it is excluded.
- **Signals (B0)** use only `rates.single_series_asof` (publication-lagged) rates, never realised ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.pipeline import rates
from src.pipeline import vol_forecast as vf

U4 = ("DAX", "SPX", "FTSE", "N225")
INDEX_META = {
    "DAX": dict(ticker="^GDAXI", tr="actual", ccy="EUR", country="de", ter=0.0009, ter_hedged=0.0009),
    "SPX": dict(ticker="^SP500TR", price_ticker="^GSPC", tr="actual", ccy="USD", country="us",
                ter=0.0007, ter_hedged=0.0020),
    "FTSE": dict(ticker="^FTSE", tr="french:uk", ccy="GBP", country="gb", ter=0.0007, ter_hedged=0.0030),
    "N225": dict(ticker="^N225", tr="french:japan", ccy="JPY", country="jp", ter=0.0009, ter_hedged=0.0019),
}


# ---------------------------------------------------------------- calendar
def decision_days(xetra_dates: pd.DatetimeIndex) -> pd.Series:
    """ First Xetra trading day of each calendar month, indexed by Period('M'). """
    d = pd.DatetimeIndex(xetra_dates).sort_values().unique()
    s = pd.Series(d, index=d.to_period("M"))
    return s.groupby(level=0).min()


def fill_dates(local_dates: pd.DatetimeIndex, k: pd.Series, max_gap_days: int = 7) -> pd.Series:
    """
    First local trading day on or after each decision day (never an earlier, stale close). NaT where k
    precedes the series' first date.

    Raises
    ------
    ValueError
        If a fill is more than `max_gap_days` after k (data hole rather than a holiday).
    """
    ld = pd.DatetimeIndex(local_dates).sort_values().unique()
    pos = ld.searchsorted(k.values, side="left")
    out = pd.Series(pd.NaT, index=k.index, dtype="datetime64[ns]")
    # k before the series starts (or after it ends) has no fill: NaT, not an error
    ok = (pos < len(ld)) & (pd.DatetimeIndex(k.values) >= ld[0])
    out[ok] = ld[pos[ok]]
    gap = (out - pd.DatetimeIndex(k.values)).dt.days
    bad = gap[gap > max_gap_days]
    if len(bad):
        raise ValueError(f"fill more than {max_gap_days} days after k: {bad.head().to_dict()}")
    return out


def info_dates(local_dates: pd.DatetimeIndex, k: pd.Series) -> pd.Series:
    """ Last local trading day dated ≤ k − 1 calendar day (the newest settled session usable at k). """
    ld = pd.DatetimeIndex(local_dates).sort_values().unique()
    pos = ld.searchsorted((pd.DatetimeIndex(k.values) - pd.Timedelta(days=1)).values, side="right") - 1
    out = pd.Series(pd.NaT, index=k.index, dtype="datetime64[ns]")
    ok = pos >= 0
    out[ok] = ld[pos[ok]]
    return out


# ---------------------------------------------------------------- total return and FX
def tr_from_price(price: pd.Series, div_monthly_pct: pd.Series = None, const_yield: float = None,
                  shift_pp: float = 0.0) -> pd.Series:
    """
    Synthetic daily TR level = price × cumulated dividend factor.

    Parameters
    ----------
    price : pd.Series
        Daily price-index closes (local trading days).
    div_monthly_pct : pd.Series, optional
        Monthly dividend return in % per month, stamped on the 1st (French with − without dividend).
        Months after its last observation use the mean of its last 12 observations.
    const_yield : float, optional
        Alternative: constant dividend yield in % p.a. (A5.1-style sensitivity).
    shift_pp : float
        Sensitivity shift in % p.a. added to the dividend return (floored at 0).

    Returns
    -------
    pd.Series
        TR level on the price index's dates; factor (1 + d_M)^(1/N_M) on each of month M's N_M trading days.
    """
    p = price.dropna().sort_index()
    months = p.index.to_period("M")
    if div_monthly_pct is not None:
        d = div_monthly_pct.copy()
        d.index = pd.DatetimeIndex(d.index).to_period("M")
        tail = float(d.iloc[-12:].mean())
        dm = pd.Series(d.reindex(months.unique()).values, index=months.unique())
        dm[dm.index > d.index.max()] = tail
        if dm.isna().any():
            raise ValueError(f"dividend series missing for months {list(dm[dm.isna()].index[:3])}")
        dm = dm / 100.0
    elif const_yield is not None:
        dm = pd.Series(const_yield / 100.0 / 12.0, index=months.unique())
    else:
        raise ValueError("need div_monthly_pct or const_yield")
    dm = (dm + shift_pp / 100.0 / 12.0).clip(lower=0.0)
    n = pd.Series(months).value_counts()
    daily = np.array([(1.0 + dm[m]) ** (1.0 / n[m]) for m in months])
    # the factor of day t accrues over (t-1, t]; the first day carries none
    daily[0] = 1.0
    return pd.Series(p.values * np.cumprod(daily), index=p.index, name=f"{price.name}_tr")


def fx_asof(fx: pd.Series, dates) -> pd.Series:
    """ Last fixing on or before each date (reviewer note b). NaN before the first fixing. """
    f = fx.dropna().sort_index()
    q = pd.DatetimeIndex(dates)
    pos = f.index.searchsorted(q, side="right") - 1
    return pd.Series(np.where(pos >= 0, f.values[np.clip(pos, 0, None)], np.nan), index=q)


def cash_window_return(rate_pct_daily: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """ Π(1 + r/36500) over calendar days in [start, end); `rate_pct_daily` is a calendar-daily % p.a. series. """
    r = rate_pct_daily.loc[start:end - pd.Timedelta(days=1)]
    if r.isna().any() or len(r) != (end - start).days:
        raise ValueError(f"cash rate incomplete for {start.date()}..{end.date()}")
    return float(np.prod(1.0 + r.values / 36500.0) - 1.0)


# ---------------------------------------------------------------- market container
@dataclass
class Market:
    """
    All inputs, already loaded. Index levels are TR (or synthetic TR) in local currency on local dates.
    `fx[ccy]` = units of ccy per EUR (raw fixings). Rates in % p.a.: `eur_cash_daily` = realised EUR rate per
    calendar day (P&L only); `local_cash_m[country]` / `long_m[country]` = raw OECD monthly series.
    """
    tr: dict
    price: dict
    fx: dict
    eur_cash_daily: pd.Series
    local_cash_m: dict
    long_m: dict
    xetra_dates: pd.DatetimeIndex
    spx_ohlc: pd.DataFrame = None
    vix: pd.Series = None
    meta: dict = field(default_factory=lambda: INDEX_META)


def calendar_daily(monthly_or_daily: pd.Series, start, end, freq: str) -> pd.Series:
    """ Realised rate on every calendar day in [start, end] (monthly: that month's average). P&L only. """
    days = pd.date_range(start, end, freq="D")
    return rates.single_series_realised(days, monthly_or_daily, freq)


def monthly_index_returns(mk: Market, indices=U4, hedged: bool = False) -> dict:
    """
    k-to-k monthly returns per index.

    Returns
    -------
    dict
        `eur` (months × indices, EUR total return; unhedged, or hedged = r_local − cash_local + cash_EUR, with
        the hedge cost taken in costs), `local`, `eur_cash` (EUR cash over the Xetra window k_m → k_{m+1}),
        `k` (decision days), `fill` (per-index fill dates).
    """
    k = decision_days(mk.xetra_dates)
    months = k.index[:-1]
    out_eur, out_loc, fills = {}, {}, {}
    cal0, cal1 = k.iloc[0] - pd.Timedelta(days=40), k.iloc[-1] + pd.Timedelta(days=10)
    for i in indices:
        lvl = mk.tr[i]
        f = fill_dates(lvl.index, k)
        fills[i] = f
        v = lvl.reindex(f.values).values
        loc = pd.Series(v[1:] / v[:-1] - 1.0, index=months)
        ccy = mk.meta[i]["ccy"]
        if ccy == "EUR":
            eur = loc.copy()
        elif not hedged:
            x = fx_asof(mk.fx[ccy], f.values).values          # local per EUR
            eur = pd.Series((v[1:] / x[1:]) / (v[:-1] / x[:-1]) - 1.0, index=months)
        else:
            lc = calendar_daily(mk.local_cash_m[mk.meta[i]["country"]], cal0, cal1, "M")
            ec = mk.eur_cash_daily
            vals = []
            for j, m in enumerate(months):
                a, b = f.iloc[j], f.iloc[j + 1]
                if pd.isna(a) or pd.isna(b):      # month before the index's data start: undefined, as unhedged
                    vals.append(np.nan)
                    continue
                vals.append(loc.iloc[j] - cash_window_return(lc, a, b) + cash_window_return(ec, a, b))
            eur = pd.Series(vals, index=months)
        out_eur[i], out_loc[i] = eur, loc
    ec = mk.eur_cash_daily
    eur_cash = pd.Series([cash_window_return(ec, k.iloc[j], k.iloc[j + 1]) for j in range(len(months))], index=months)
    return {"eur": pd.DataFrame(out_eur), "local": pd.DataFrame(out_loc), "eur_cash": eur_cash, "k": k,
            "fill": pd.DataFrame(fills)}


# ---------------------------------------------------------------- weights and simulation
def trailing_vol(r: pd.DataFrame, window: int = 36, skip: int = 1) -> pd.DataFrame:
    """
    σ used at month m = std of windows m−window−skip .. m−1−skip (default m−37 .. m−2), ddof=1.
    Total (not excess) EUR returns, so that no realised cash rate enters a decision.
    """
    return r.shift(1 + skip).rolling(window, min_periods=window).std(ddof=1)


def target_weights(arm: str, r_eur: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """ Target weights per month for 'D1', 'A_EW' or 'A_ER' (rows with any NaN input = not yet investable). """
    idx, cols = r_eur.index, r_eur.columns
    if arm == "D1":
        w = pd.DataFrame(0.0, index=idx, columns=cols)
        w["DAX"] = 1.0
        return w
    if arm == "A_EW":
        return pd.DataFrame(1.0 / len(cols), index=idx, columns=cols)
    if arm == "A_ER":
        inv = 1.0 / trailing_vol(r_eur, window)
        return inv.div(inv.sum(axis=1), axis=0)
    raise ValueError(arm)


@dataclass
class SimResult:
    returns: pd.Series
    gross_exposure: pd.Series
    turnover: pd.Series
    weights_start: pd.DataFrame


def simulate(target: pd.DataFrame, r: pd.DataFrame, cash: pd.Series, ter: dict, months, band: float = 0.02,
             commission: float = 0.001, half_spread: float = 0.0005, wrapper_fee_pa: float = 0.0,
             hedge_cost_pa: float = 0.0, hedged_ccys=()) -> SimResult:
    """
    Monthly portfolio with drift, a per-index no-trade band, costs and cash.

    Starts from 100% EUR cash at the first month of `months`, so every arm pays its initial purchase.
    Trade cost = Σ|Δw|·(commission + half_spread). TER and the hedge cost accrue as w·rate/12, and the
    wrapper fee as rate/12 on the whole portfolio.
    """
    months = pd.PeriodIndex(months)
    cols = list(target.columns)
    w = np.zeros(len(cols))
    ter_v = np.array([ter[c] for c in cols]) / 12.0
    hedge_v = np.array([hedge_cost_pa / 12.0 if c in hedged_ccys else 0.0 for c in cols])
    rets, gross, turn, wst = [], [], [], []
    for m in months:
        t = target.loc[m, cols].values.astype(float)
        if np.isnan(t).any():
            raise ValueError(f"target weights undefined at {m}")
        trade = np.abs(t - w) > band
        new_w = np.where(trade, t, w)
        dw = np.abs(new_w - w).sum()
        w = new_w
        ri = r.loc[m, cols].values.astype(float)
        rc = float(cash.loc[m])
        if np.isnan(ri).any() or np.isnan(rc):
            raise ValueError(f"returns undefined at {m}")
        gross_ret = float(w @ ri + (1.0 - w.sum()) * rc)
        net = gross_ret - dw * (commission + half_spread) - float(w @ (ter_v + hedge_v)) - wrapper_fee_pa / 12.0
        rets.append(net)
        gross.append(float(w.sum()))
        turn.append(float(dw))
        wst.append(w.copy())
        grown = w * (1.0 + ri)
        w = grown / (1.0 + gross_ret)
    return SimResult(pd.Series(rets, index=months), pd.Series(gross, index=months), pd.Series(turn, index=months),
                     pd.DataFrame(wst, index=months, columns=cols))


def vol_matched_target(target: pd.DataFrame, r_eur: pd.DataFrame, window: int = 36, skip: int = 1) -> pd.DataFrame:
    """
    D1_vm for a candidate: DAX weight k_m = min(1, σ_arm,m / σ_DAX,m), rest EUR cash. The weights are ex-ante:
    σ_arm,m = √(w_mᵀ Σ_m w_m), with w_m the candidate's target weights at m and Σ_m the covariance of index EUR
    returns over windows m−37 .. m−2, the same windows as `trailing_vol`. This makes it defined from the
    candidate's first month and uses no realised arm P&L.
    """
    rs = r_eur.shift(1 + skip)
    out = pd.DataFrame(0.0, index=target.index, columns=target.columns)
    kk = pd.Series(np.nan, index=target.index)
    for j, m in enumerate(target.index):
        pos = r_eur.index.get_loc(m)
        win = rs.iloc[max(0, pos - window + 1): pos + 1]
        w = target.loc[m].values.astype(float)
        if len(win) < window or win.isna().any().any() or np.isnan(w).any():
            continue
        cov = np.cov(win.values.T, ddof=1)
        sd_arm = float(np.sqrt(w @ cov @ w))
        sd_dax = float(np.sqrt(cov[list(target.columns).index("DAX")][list(target.columns).index("DAX")]))
        kk[m] = min(1.0, sd_arm / sd_dax)
    out["DAX"] = kk
    out.loc[kk.isna(), :] = np.nan
    return out


# ---------------------------------------------------------------- statistics
def sharpe(m: np.ndarray, c: np.ndarray) -> float:
    x = m - c
    sd = x.std(ddof=1)
    return float(np.sqrt(12) * x.mean() / sd) if sd > 0 else np.nan


def cvar5(m: np.ndarray, c: np.ndarray = None) -> float:
    k = max(1, int(np.floor(0.05 * len(m))))
    return float(np.sort(m)[:k].mean())


def max_dd(m: np.ndarray) -> float:
    w = np.cumprod(1.0 + m)
    w = np.r_[1.0, w]
    return float((w / np.maximum.accumulate(w) - 1.0).min())


def summary(m: pd.Series, c: pd.Series) -> dict:
    a, b = m.values, c.reindex(m.index).values
    g = np.prod(1 + a)
    return {"n_months": len(a), "start": str(m.index[0]), "end": str(m.index[-1]),
            "CAGR": float(g ** (12 / len(a)) - 1), "Sharpe_ann": sharpe(a, b), "vol_ann": float(a.std(ddof=1) * np.sqrt(12)),
            "maxDD": max_dd(a), "CVaR5_m": cvar5(a)}


def _boot_index(n: int, block: int, rng) -> np.ndarray:
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, nb)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n


def paired_bootstrap(a: np.ndarray, b: np.ndarray, stat, cash: np.ndarray = None, block: int = 6,
                     n_boot: int = 20000, seed: int = 0) -> dict:
    """
    Paired circular block bootstrap of stat(a) − stat(b) (same index semantics as
    `phase1_backtest.block_bootstrap_diff`), plus the bootstrap SE used for the noise hurdle.
    """
    n = len(a)
    c0 = np.zeros(n) if cash is None else cash
    rng = np.random.default_rng(seed)
    point = stat(a, c0) - stat(b, c0)
    d = np.empty(n_boot)
    for j in range(n_boot):
        ix = _boot_index(n, block, rng)
        d[j] = stat(a[ix], c0[ix]) - stat(b[ix], c0[ix])
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "se": float(np.nanstd(d, ddof=1)),
            "n_months": n}


def hurdle(se: float, n_configs: int = 6) -> float:
    """ Noise hurdle SE·√(2 ln N) with the realised bootstrap SE (P2-A1.3). """
    return float(se * np.sqrt(2 * np.log(n_configs)))


# ---------------------------------------------------------------- Layer-A gates (§5, P2-A1)
def gates_A(arm: dict, d1: dict, d1_vm: dict, cash: pd.Series, seg: dict, robust: dict, n_boot: int = 20000,
            n_configs: int = 6) -> dict:
    """
    GA1-GA4 for one candidate.

    Parameters
    ----------
    arm, d1, d1_vm : dict
        Primary-variant monthly net return Series (key 'r'), same months.
    seg : dict
        {'L_A': months, 'H0': months, 'S': months}.
    robust : dict
        name -> (arm_r, d1_r, cash) for GA4 variants (hedged, TR y−1 shift, wrapper fee ×1).
    """
    def sl(s, ms):
        return s.reindex(ms).values

    L, H0, S = seg["L_A"], seg["H0"], seg["S"]
    c = cash
    ga1 = paired_bootstrap(sl(arm["r"], L), sl(d1["r"], L), sharpe, sl(c, L), n_boot=n_boot)
    h = hurdle(ga1["se"], n_configs)
    ga1_pass = ga1["lo"] > 0 and ga1["point"] > h
    cv = paired_bootstrap(sl(arm["r"], L), sl(d1_vm["r"], L), lambda x, _: cvar5(x), n_boot=n_boot)
    dd_arm, dd_d1 = max_dd(sl(arm["r"], L)), max_dd(sl(d1["r"], L))
    ga2_pass = cv["point"] >= 0 and dd_arm >= dd_d1
    h0 = sharpe(sl(arm["r"], H0), sl(c, H0)) - sharpe(sl(d1["r"], H0), sl(c, H0)) if len(H0) else np.nan
    s_ = paired_bootstrap(sl(arm["r"], S), sl(d1["r"], S), sharpe, sl(c, S), n_boot=n_boot)
    ga3_pass = bool(np.isfinite(h0) and h0 >= 0 and s_["hi"] >= 0)
    rob = {}
    for name, (ar, dr, cc) in robust.items():
        rob[name] = sharpe(sl(ar, L), sl(cc, L)) - sharpe(sl(dr, L), sl(cc, L))
    ga4_pass = all(v >= 0 for v in rob.values())
    passed = bool(ga1_pass and ga2_pass and ga3_pass)
    return {"GA1": {**ga1, "hurdle": h, "pass": bool(ga1_pass)},
            "GA2": {"dCVaR5_vs_D1vm": cv, "maxDD_arm": dd_arm, "maxDD_D1": dd_d1, "pass": bool(ga2_pass)},
            "GA3": {"H0_dSharpe_point": float(h0), "H0_available": bool(len(H0)), "S": s_, "pass": ga3_pass},
            "GA4": {"dSharpe_points": rob, "pass": bool(ga4_pass)},
            "pass": passed, "provisional": bool(passed and (not ga4_pass or not len(H0)))}


def choose_A(g: dict, ew_vs_er: dict = None) -> str:
    """
    A_EW if it passes. A_ER only if A_EW fails, or if A_ER beats A_EW with CI > 0. Otherwise D1.
    A* = D1 for Layer B whenever the winner is only provisional (P2-A1.7); that is reported separately.
    """
    ew, er = g["A_EW"], g["A_ER"]
    if ew["pass"] and not (er["pass"] and ew_vs_er is not None and ew_vs_er["lo"] > 0):
        return "A_EW"
    if er["pass"]:
        return "A_ER"
    return "D1"


# ---------------------------------------------------------------- B0 signals (all ≤ k−1, as-of rates only)
def expanding_percentile(s: pd.Series, min_hist: int = 60) -> pd.Series:
    """ p_m = share of valid values j ≤ m with s_j ≤ s_m; NaN until `min_hist` earlier valid values exist. """
    v = s.values
    out = np.full(len(v), np.nan)
    hist = []
    for j, x in enumerate(v):
        if np.isfinite(x):
            if len(hist) >= min_hist:
                h = np.asarray(hist + [x])
                out[j] = float((h <= x).mean())
            hist.append(x)
    return pd.Series(out, index=s.index, name=s.name)


def _asof_value(s: pd.Series, dates) -> np.ndarray:
    s = s.dropna().sort_index()
    pos = s.index.searchsorted(pd.DatetimeIndex(dates), side="right") - 1
    return np.where(pos >= 0, s.values[np.clip(pos, 0, None)], np.nan)


def signal_vrp(mk: Market, k: pd.Series, horizon: int = 22, vix_only: bool = False) -> pd.Series:
    """
    B1: VIX²/10⁴ − (point-in-time cc/Parkinson variance ratio) × 252 × HAR-forecast S&P Parkinson variance.

    The value at decision k uses S&P sessions and VIX closes dated ≤ k − 1. The HAR forecast known at the
    close of session t is `har_forecast` row t+1, whose features end at t. The ratio is Σr²_cc / ΣRV_P over
    all days ≤ t on which both are valid (expanding, P2-A1.5). `vix_only` returns VIX²/10⁴ (the report-only
    control).
    """
    ohlc = mk.spx_ohlc.sort_index()
    t_info = info_dates(ohlc.index, k)
    vix2 = (_asof_value(mk.vix, t_info.values) / 100.0) ** 2
    if vix_only:
        return pd.Series(vix2, index=k.index, name="VIX2")
    rvp = vf.parkinson_rv(ohlc)
    known = vf.har_forecast(rvp.dropna(), horizon=horizon, log=True)["var_fcst"].shift(-1)  # known at close t
    rcc = vf.close_to_close_rv(ohlc["close"])
    j = pd.concat([rcc, rvp], axis=1, join="inner").dropna()
    ratio = (j.iloc[:, 0].cumsum() / j.iloc[:, 1].cumsum())
    f = _asof_value(known.dropna(), t_info.values)
    q = _asof_value(ratio, t_info.values)
    return pd.Series(vix2 - q * vf.TRADING_DAYS * f, index=k.index, name="VRP")


def rate_query_dates(k: pd.Series, xetra_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Query date for publication-lagged monthly rates at decision k: the **previous Xetra trading day**
    (P2-A2.2). It lies in month m−1, so with the M+2 rule the newest usable month is exactly m−3 in every
    month (P2-A1.6). Neither k − 1 calendar day nor k − 1 weekday works: both give m−2 when the 1st of
    the month is a weekday holiday (data audit 2026-11-29: 65 of 442 months).
    """
    return pd.DatetimeIndex(info_dates(xetra_dates, k).values)


def _rate_asof(q: pd.DatetimeIndex, s: pd.Series) -> np.ndarray:
    """ `rates.single_series_asof` that tolerates NaT query dates (first decision has no previous session). """
    out = np.full(len(q), np.nan)
    ok = ~pd.isna(q)
    if ok.any():
        out[ok] = rates.single_series_asof(q[ok], s, "M").values
    return out


def monthly_rate_signals(short_m: pd.Series, long_m: pd.Series, k: pd.Series,
                         xetra_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    B2 inputs at decision k: TS = long − short and RREL = short − its 12-month mean, built on the monthly
    observations and then publication-lagged (`rates.single_series_asof` at `rate_query_dates`, M+2 →
    newest month m−3).
    """
    j = pd.concat([short_m.rename("s"), long_m.rename("l")], axis=1, join="inner").dropna()
    ts = (j["l"] - j["s"]).rename("TS")
    rrel = (j["s"] - j["s"].rolling(12, min_periods=12).mean()).dropna().rename("RREL")
    q = rate_query_dates(k, xetra_dates)
    return pd.DataFrame({"TS": _rate_asof(q, ts), "RREL": _rate_asof(q, rrel)}, index=k.index)


def signal_rates(mk: Market, k: pd.Series, indices=U4, min_hist: int = 60) -> pd.DataFrame:
    """ B2 per index: p = mean(percentile(TS), percentile(−RREL)), own country. Returns p directly. """
    out = {}
    for i in indices:
        c = mk.meta[i]["country"]
        x = monthly_rate_signals(mk.local_cash_m[c], mk.long_m[c], k, mk.xetra_dates)
        out[i] = (expanding_percentile(x["TS"], min_hist) + expanding_percentile(-x["RREL"], min_hist)) / 2.0
    return pd.DataFrame(out)


def prior_month_excess(price: pd.Series, cash_m: pd.Series, k: pd.Series,
                       xetra_dates: pd.DatetimeIndex) -> pd.Series:
    """
    Price return between the last sessions ≤ k_{m−1} − 1 and ≤ k_m − 1, minus the as-of local cash rate
    (publication-lagged, at `rate_query_dates`) × days/365. Used for B3 (S&P) and C3 (own index); price, not TR, so
    no later-published dividend data enters (P2-A2).
    """
    e = info_dates(price.index, k)
    v = price.reindex(e.values).values
    r = v[1:] / v[:-1] - 1.0
    days = (e.values[1:] - e.values[:-1]).astype("timedelta64[D]").astype(float)
    q = rate_query_dates(k.iloc[1:], xetra_dates)
    rc = _rate_asof(q, cash_m)
    return pd.Series(np.r_[np.nan, r - rc / 100.0 * days / 365.0], index=k.index)


def signal_us_lead(mk: Market, k: pd.Series, own: bool = False, indices=U4, min_hist: int = 60) -> pd.DataFrame:
    """ B3 (own=False): S&P prior-month excess for non-US indices. C3 (own=True): own-index prior-month excess. """
    spx = prior_month_excess(mk.price["SPX"], mk.local_cash_m["us"], k, mk.xetra_dates)
    out = {}
    for i in indices:
        if i == "SPX":
            continue
        s = prior_month_excess(mk.price[i], mk.local_cash_m[mk.meta[i]["country"]], k, mk.xetra_dates) if own else spx
        out[i] = expanding_percentile(s, min_hist)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- B0 statistics (pooled, joint-month bootstrap)
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    rx = pd.Series(x[ok]).rank().values
    ry = pd.Series(y[ok]).rank().values
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() >= 3 else np.nan


def pooled_ic(p: pd.DataFrame, x: pd.DataFrame, months, block: int = 6, n_boot: int = 20000, seed: int = 0) -> dict:
    """
    Pooled IC of (p − 0.5) with next-window excess return x over an index × month panel.

    The bootstrap resamples **whole months jointly across all indices** (circular 6-month blocks; reviewer
    note a). "Excludes 0" is judged on the pre-registered (positive) side: lo > 0.
    """
    cols = [c for c in p.columns if c in x.columns]
    P = p.reindex(months)[cols].values - 0.5
    X = x.reindex(months)[cols].values
    n = len(months)
    point = _spearman(P.ravel(), X.ravel())
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for j in range(n_boot):
        ix = _boot_index(n, block, rng)
        d[j] = _spearman(P[ix].ravel(), X[ix].ravel())
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"spearman": point, "lo": float(lo), "hi": float(hi), "p_one_sided": float(np.mean(d <= 0)),
            "pearson": _pearson(P.ravel(), X.ravel()), "n_pairs": int(np.isfinite(P).ravel().__and__(np.isfinite(X).ravel()).sum()),
            "n_months": n, "indices": cols, "excludes_0_pre_registered_side": bool(lo > 0)}


def oos_forecasts(p: pd.DataFrame, x: pd.DataFrame, months, min_train_months: int = 60) -> pd.DataFrame:
    """
    Per-month pooled expanding forecasts for the Campbell–Thompson OOS R².

    The forecast for month m is a + b(p_m − 0.5), from an OLS on all index × month pairs of months ≤ m−2
    (window m−1 is not settled at k_m − 1). The benchmark is the pooled mean of the same pairs. It needs at
    least `min_train_months` training months with a valid pair.

    Returns
    -------
    pd.DataFrame
        Long format: month, index, forecast, benchmark, realised (only evaluable pairs).
    """
    cols = [c for c in p.columns if c in x.columns]
    P = p[cols] - 0.5
    X = x[cols]
    all_m = P.index
    rows = []
    for m in months:
        pos = all_m.get_loc(m)
        tr = all_m[:max(pos - 1, 0)]
        PP, XX = P.loc[tr].values, X.loc[tr].values
        okm_tr = np.isfinite(PP) & np.isfinite(XX)
        if okm_tr.any(axis=1).sum() < min_train_months:
            continue
        pp, xx = PP[okm_tr], XX[okm_tr]
        b = np.polyfit(pp, xx, 1)
        mu = xx.mean()
        for c in cols:
            pm, xm = P.at[m, c], X.at[m, c]
            if np.isfinite(pm) and np.isfinite(xm):
                rows.append((m, c, float(np.polyval(b, pm)), float(mu), float(xm)))
    return pd.DataFrame(rows, columns=["month", "index", "forecast", "benchmark", "realised"])


def pooled_oos_r2(p: pd.DataFrame, x: pd.DataFrame, months, min_train_months: int = 60) -> dict:
    """ Campbell–Thompson OOS R² of `oos_forecasts` vs the pooled expanding mean. """
    f = oos_forecasts(p, x, months, min_train_months)
    if f.empty:
        return {"oos_r2": np.nan, "n_eval_pairs": 0}
    sse_m = float(((f["realised"] - f["forecast"]) ** 2).sum())
    sse_b = float(((f["realised"] - f["benchmark"]) ** 2).sum())
    return {"oos_r2": float(1 - sse_m / sse_b) if sse_b > 0 else np.nan, "n_eval_pairs": int(len(f))}
