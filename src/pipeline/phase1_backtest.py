"""
Phase-1 arm backtest harness (block E3): implements PHASE1_PLAN.md §1/§3 with Amendments 1-3.

Research code only, not imported by `workflow.py`. **It must not be run on the real L/S segments before
trading-reviewer's R3b PASS is relayed** (the runner script enforces this with an explicit flag).

Time convention (A1.7, A3.3)
----------------------------
Everything runs on the daily close grid. A decision "at close k" uses closes, H/L and as-of rates of days
≤ k only, and fills at close k. In the #65 as-of convention this is decision day t = k+1 at 16:00, whose
as-of close is close(k), so it is the same thing. Knock-outs are checked from day k+1 on, every trading day,
against that day's Low (long) / High (short) (`barrier='lowhigh'`, A1.8) or its close (`'close'`, the
sensitivity view).

Products (synthetic, intrinsic value, absorbing KO, as in the #73 benchmark's `products_lh.py`)
--------------------------------------------------------------------------------------------
A long KO bought at price S with leverage b has base B = S(1 - 1/b) and value per unit (S - B). A short KO
has B = S(1 + 1/b) and value (B - S). The whole equity goes into one certificate, so exposure = b × equity
at the fill. The base drifts daily with the **realised** rate (A3.5): long dB/B = (r + spread)/252,
short dB/B = (r - spread)/252. Cash (the flat leg, b = 0) accrues the realised rate r. A 1× long has B = 0:
it is the index itself, with no financing. A KO sets the position's value to 0 (the issuer's residual
value is ignored; this is conservative).

Rebalancing / no-trade band
---------------------------
On the last trading day of each week, the target leverage is rounded to a bucket in {0, 1, ..., 5}
(|L*| < 0.5 → 0; sign = direction). The held certificate is rolled **only if its current bucket
round(S/|S-B|) differs from the target bucket**, or its direction differs, or it was knocked out. So
the band is ±0.5 leverage around the bucket. Interpretation note for the reviewer: comparing to the held
certificate's *current* bucket rather than the previous *target* keeps a drifting position (e.g. a 2× long
in a falling market) from silently compounding up to a knock-out.

Signals (as of close k)
-----------------------
- σ̂_HAR(k): `vol_forecast.har_forecast` row k+1, i.e. a forecast made with information through k.
  NaN carries forward the last valid value (A3.4).
- σ̂_EWMA(k): √(252 × EWMA_span60(rv)_k) of the *same* RV series (D5, A3.1).
- trend vote s(k): the share of lookbacks {21, 63, 126, 252} trading days whose excess log return
  log(C_k / C_{k-n}) − Σ as-of rate/252 is > 0 (A1.7: as-of rates for signals).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.pipeline import vol_forecast as vf

TD = 252
LOOKBACKS = (21, 63, 126, 252)
BUCKETS_MAX = 5
SELECTABLE_ORDER = ("D5", "T", "V", "VT")          # A1.2 choice order (simplest first)
RV_ARMS = ("V", "VT", "TLS", "D5")                 # arms re-run in the A3.2 estimator sensitivity


# ---------------------------------------------------------------- inputs
@dataclass
class Market:
    """
    Daily inputs on one trading-day index.

    Attributes
    ----------
    close, low, high : pd.Series
        Daily prices (as-of daily closes in L, #65).
    rate_asof_pct : pd.Series
        `rates.cash_rate_asof(index)['rate_pct']`, for signals only.
    rate_realised_pct : pd.Series
        `rates.cash_rate_realised(index)['rate_pct']`, for P&L accrual only.
    """
    close: pd.Series
    low: pd.Series
    high: pd.Series
    rate_asof_pct: pd.Series
    rate_realised_pct: pd.Series

    def __post_init__(self):
        idx = self.close.index
        for name in ("low", "high", "rate_asof_pct", "rate_realised_pct"):
            s = getattr(self, name)
            if not s.index.equals(idx):
                raise ValueError(f"{name} index differs from close index")


# ---------------------------------------------------------------- signals
def round_half_down(x: float) -> int:
    """ Nearest integer, with exact .5 rounding DOWN (A4.c): 0.5 -> 0, 1.5 -> 1, 1.51 -> 2. """
    return int(np.ceil(x - 0.5))


def bucketize(x: float) -> int:
    """ Signed bucket: round-half-down(|x|) capped at 5, with sign(x); |x| <= 0.5 or NaN -> 0. """
    if not np.isfinite(x):
        return 0
    return int(np.sign(x)) * int(min(BUCKETS_MAX, max(0, round_half_down(abs(x)))))


def apply_ako(bucket: int, sigma_ann: float, days: int = 5, p_max: float = 0.05) -> int:
    """
    A-KO rule (A4.b): step |bucket| down until P(KO within the holding period | σ̂) < p_max, down to 0.
    The direction is kept. NaN σ̂ leaves the bucket unchanged (σ̂ is forward-filled upstream, A3.4).
    """
    b = bucket
    while b != 0 and np.isfinite(sigma_ann) and p_ko_brownian(sigma_ann, b, days) >= p_max:
        b -= int(np.sign(b))
    return b


def sigma_har(rv: pd.Series, index: pd.DatetimeIndex, horizon: int = 5, log: bool = True) -> pd.Series:
    """
    σ̂ known at close k (annualised), from `har_forecast` row k+1. Non-positive or NaN forecasts carry the
    last valid value forward (A3.4). `log=False` is the level HAR of the A3.2 close-to-close sensitivity (A4.a).
    """
    f = vf.har_forecast(rv, horizon=horizon, log=log, min_train=250)["vol_ann"]
    f = f.where(f > 0)
    return f.shift(-1).reindex(index).ffill()


def sigma_ewma(rv: pd.Series, index: pd.DatetimeIndex, span: int = 60) -> pd.Series:
    """ D5's σ̂ known at close k: √(252 × EWMA_span(rv) through k), NaN carried forward. """
    return np.sqrt(TD * rv.ewm(span=span, adjust=False).mean()).reindex(index).ffill()


def trend_vote(close: pd.Series, rate_asof_pct: pd.Series, lookbacks=LOOKBACKS) -> pd.Series:
    """ Share of lookbacks with positive excess log return as of close k (NaN until the longest is available). """
    lc = np.log(close)
    cum_rate = (rate_asof_pct.fillna(0.0) / 100.0 / TD).cumsum()
    votes = []
    for n in lookbacks:
        excess = (lc - lc.shift(n)) - (cum_rate - cum_rate.shift(n))
        votes.append((excess > 0).astype(float).where(excess.notna()))
    return pd.concat(votes, axis=1).mean(axis=1, skipna=False).rename("trend_vote")


def arm_targets(market: Market, rv: pd.Series, sigma_star: float, arms=("V", "T", "VT", "TLS", "D1", "D4_cap", "D5"),
                har_log: bool = True) -> pd.DataFrame:
    """
    Signed raw target leverage L*(k) per arm, before bucketing (§1 table, A1-A3).

    D1 = constant 1, D4_cap = constant 2 (always-long top tier at cap 2.0), D5 = σ*/σ̂_EWMA (always long).
    """
    idx = market.close.index
    s_har = sigma_har(rv, idx, log=har_log) if any(a in arms for a in ("V", "VT", "TLS")) else None
    s_ew = sigma_ewma(rv, idx) if "D5" in arms else None
    vote = trend_vote(market.close, market.rate_asof_pct)
    out = {}
    for a in arms:
        if a == "V":
            out[a] = sigma_star / s_har
        elif a == "T":
            out[a] = (vote >= 0.5).astype(float).where(vote.notna())
        elif a == "VT":
            out[a] = sigma_star / s_har * vote
        elif a == "TLS":
            out[a] = sigma_star / s_har * (2 * vote - 1)
        elif a == "D1":
            out[a] = pd.Series(1.0, index=idx)
        elif a == "D4_cap":
            out[a] = pd.Series(2.0, index=idx)
        elif a == "D5":
            out[a] = sigma_star / s_ew
        else:
            raise ValueError(a)
    return pd.DataFrame(out, index=idx)


def weekly_rebalance_mask(index: pd.DatetimeIndex, weekday: int = 4) -> np.ndarray:
    """
    True on the last trading day with weekday <= `weekday` (0 = Mon .. 4 = Fri) in each ISO week, i.e. the
    target weekday, or the previous trading day if it is a holiday. A week with no trading day <= `weekday`
    has no decision. `weekday=4` is the frozen primary (A4.3); 0-3 are the R4 decision-day-shift extras.
    """
    iso = index.isocalendar()
    key = iso["year"].astype(int).values * 100 + iso["week"].astype(int).values
    wd = index.weekday.values
    mask = np.zeros(len(index), bool)
    elig = wd <= weekday
    for k in np.unique(key):
        pos = np.flatnonzero((key == k) & elig)
        if len(pos):
            mask[pos[-1]] = True
    return mask


def p_ko_brownian(sigma_ann: float, bucket: int, days: int = 5) -> float:
    """ Zero-drift Brownian-barrier P(KO within `days`) for a fresh |bucket|× certificate (A-KO diagnostic). """
    b = abs(bucket)
    if b <= 1 or not np.isfinite(sigma_ann) or sigma_ann <= 0:
        return 0.0
    from scipy.stats import norm
    d = -np.log(1 - 1 / b) if bucket > 0 else np.log(1 + 1 / b)
    return float(2 * norm.cdf(-d / (sigma_ann * np.sqrt(days / TD))))


# ---------------------------------------------------------------- simulation
@dataclass
class ArmResult:
    name: str
    equity: pd.Series
    leverage: pd.Series            # signed exposure / equity at each close
    target_bucket: pd.Series       # bucket chosen at each rebalance (NaN elsewhere)
    trades: int
    ko_events: list = field(default_factory=list)
    ruin: bool = False
    ako_binds: int = 0             # rebalances where the A-KO rule stepped the bucket down (A4.b)
    ruin_date: object = None


def simulate_arm(name: str, market: Market, raw_target: pd.Series, start, end=None, spread_pa: float = 0.025,
                 barrier: str = "lowhigh", trade_cost=lambda bucket: 0.0, sigma_for_pko: pd.Series = None,
                 initial_equity: float = 1.0, ako: bool = True, ruin_frac: float = 0.01,
                 commission: float = 0.0, signal_lag_days: int = 0, decision_weekday: int = 4) -> ArmResult:
    """
    Daily simulation of one arm from `start` (cash until the first rebalance on/after start) to `end`.

    Parameters
    ----------
    raw_target : pd.Series
        Signed raw target leverage at each close (from `arm_targets`). NaN -> flat.
    spread_pa : float
        Financing spread over the realised rate (A1.8: primary 2.5%).
    barrier : {'lowhigh', 'close'}
        KO detection on daily adverse extremes (primary) or closes (sensitivity).
    trade_cost : callable(bucket) -> float
        Entry issuer premium as a fraction of the certificate value bought (A4: #29 median curve).
        Default 0 (toy tests).
    commission : float
        Fraction of traded value paid on each side of a roll (exit of the old certificate, entry of the
        new one). A4: 0.001, the #73/#74 env's `commission_rate`.
    sigma_for_pko : pd.Series, optional
        σ̂ (as of close k) used by the A-KO rule. Required when `ako=True`, except for arms that never
        exceed 1× (D1).
    ako : bool
        Apply the A-KO step-down (A4.b). Primary: on for every arm.
    signal_lag_days : int
        Rows between the signal (target and A-KO σ̂) and the fill (A6, R4 conformity fix: 1 in every
        real run). With 0, the target computed at row i is filled at row i's price.
    decision_weekday : int
        See `weekly_rebalance_mask`.
    ruin_frac : float
        Ruin = equity below this share of the start equity (#73: 1%). From then on the arm stops trading and
        holds its remaining equity in cash.
    """
    if barrier not in ("lowhigh", "close"):
        raise ValueError(barrier)
    c, lo, hi = market.close, market.low, market.high
    idx = c.index
    sel = (idx >= pd.Timestamp(start)) & ((idx <= pd.Timestamp(end)) if end is not None else True)
    pos_idx = np.flatnonzero(sel)
    reb = weekly_rebalance_mask(idx, decision_weekday)
    if signal_lag_days < 0:
        raise ValueError("signal_lag_days must be >= 0")
    raw_target = raw_target.shift(signal_lag_days)
    if sigma_for_pko is not None:
        sigma_for_pko = sigma_for_pko.shift(signal_lag_days)
    r_real = market.rate_realised_pct.values / 100.0
    cash, qty, base, direction = initial_equity, 0.0, 0.0, 0
    eq, lev, tb = [], [], []
    trades, kos, ruin, binds, ruin_date = 0, [], False, 0, None
    for i in pos_idx:
        S = float(c.iloc[i])
        if eq:  # accrue from the previous close to this one
            cash *= 1 + r_real[i] / TD
            if direction != 0 and base > 0:
                # long base grows at r + spread (financing paid); short base moves at r - spread
                base *= 1 + (r_real[i] + direction * spread_pa) / TD
            # knock-out check on today's bar (absorbing)
            if direction != 0 and base > 0:
                adverse = (lo.iloc[i] if barrier == "lowhigh" else S) if direction > 0 else \
                    (hi.iloc[i] if barrier == "lowhigh" else S)
                if (direction > 0 and adverse <= base) or (direction < 0 and adverse >= base):
                    kos.append(idx[i])
                    qty, base, direction = 0.0, 0.0, 0
        value = qty * (S - base) if direction > 0 else (qty * (base - S) if direction < 0 else 0.0)
        equity = cash + value
        if not ruin and equity < ruin_frac * initial_equity:
            ruin, ruin_date = True, idx[i]
            cash, qty, base, direction = equity, 0.0, 0.0, 0      # liquidate, stop trading
        bucket_today = np.nan
        if reb[i] and not ruin:
            b = bucketize(float(raw_target.iloc[i]) if np.isfinite(raw_target.iloc[i]) else np.nan)
            if ako and (abs(b) > 1 or b < 0):
                if sigma_for_pko is None:
                    raise ValueError(f"{name}: A-KO needs sigma_for_pko")
                b2 = apply_ako(b, float(sigma_for_pko.iloc[i]))
                binds += int(b2 != b)
                b = b2
            bucket_today = b
            if direction != 0:
                cur_lev = S / abs(S - base) if S != base else np.inf
                cur = direction * round_half_down(cur_lev)
            else:
                cur = 0
            if cur != b:
                cash, qty, base, direction = cash + value * (1 - commission), 0.0, 0.0, 0
                if b != 0:
                    cash *= 1 - commission - trade_cost(b)
                    unit = S / abs(b)                       # = S - B (long) or B - S (short)
                    qty = cash / unit
                    base = S * (1 - 1 / abs(b)) if b > 0 else S * (1 + 1 / abs(b))
                    direction = int(np.sign(b))
                    cash = 0.0
                trades += 1
                value = qty * (S - base) if direction > 0 else (qty * (base - S) if direction < 0 else 0.0)
                equity = cash + value
        eq.append(equity)
        lev.append(direction * qty * S / equity if equity > 0 and direction != 0 else 0.0)
        tb.append(bucket_today)
    ix = idx[pos_idx]
    return ArmResult(name, pd.Series(eq, ix, name=name), pd.Series(lev, ix, name=name),
                     pd.Series(tb, ix, name=name), trades, kos, ruin, binds, ruin_date)


def run_arms(market: Market, rv: pd.Series, sigma_star: float, start, end=None,
             arms=("V", "T", "VT", "TLS", "D1", "D4_cap", "D5"), har_log: bool = True, **sim_kw) -> dict:
    """
    Targets plus simulation for a set of arms with one RV estimator and σ*.

    The A-KO rule uses the HAR σ̂ of the same RV series for every arm (one risk model for knock-out
    weighting, including T, D4_cap and D5, whose *targets* do not use HAR).
    """
    tg = arm_targets(market, rv, sigma_star, arms, har_log=har_log)
    s_har = sigma_har(rv, market.close.index, log=har_log)
    return {a: simulate_arm(a, market, tg[a], start, end, sigma_for_pko=s_har, **sim_kw) for a in arms}


# ---------------------------------------------------------------- metrics
def monthly_returns(equity: pd.Series) -> pd.Series:
    """ Month-end-to-month-end returns; the first (partial) month is dropped. """
    me = equity.groupby(equity.index.to_period("M")).last()
    return me.pct_change().iloc[1:]


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def cvar(m: np.ndarray, q: float = 0.05) -> float:
    """ Mean of the worst q share of monthly returns (higher = better). """
    k = max(1, int(np.floor(q * len(m))))
    return float(np.sort(m)[:k].mean())


def cagr(m: np.ndarray) -> float:
    g = np.prod(1 + m)
    return float(g ** (12 / len(m)) - 1) if g > 0 else -1.0


def sharpe_ann(m: np.ndarray, cash_m: np.ndarray) -> float:
    x = m - cash_m
    sd = x.std(ddof=1)
    return float(np.sqrt(12) * x.mean() / sd) if sd > 0 else np.nan


def summary(res: ArmResult, cash_monthly: pd.Series, score_months) -> dict:
    m = monthly_returns(res.equity).reindex(score_months)
    cm = cash_monthly.reindex(score_months).fillna(0).values
    eq = res.equity
    d = eq.pct_change().dropna()
    return {"n_months": int(m.notna().sum()), "CAGR": cagr(m.values), "Sharpe_ann": sharpe_ann(m.values, cm),
            "maxDD": max_drawdown(eq), "CVaR5_m": cvar(m.values),
            "ulcer": float(np.sqrt(((eq / eq.cummax() - 1) ** 2).mean())),
            "KO_events": len(res.ko_events), "ruin": res.ruin, "trades": res.trades,
            "time_in_market": float((res.leverage != 0).mean()),
            "mean_abs_leverage": float(res.leverage.abs().mean()),
            "realised_vol_ann": float(d.std() * np.sqrt(TD)), "ako_binds": res.ako_binds,
            "ruin_date": str(res.ruin_date) if res.ruin_date is not None else None}


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, stat, block: int = 6, n_boot: int = 20000,
                         seed: int = 0, cash: np.ndarray = None) -> dict:
    """
    Paired circular block bootstrap of stat(a) - stat(b) on aligned monthly returns.

    Returns
    -------
    dict
        point, lo (2.5%), hi (97.5%).
    """
    n = len(a)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    f = (lambda x, c: stat(x, c)) if cash is not None else (lambda x, c: stat(x))
    c0 = cash if cash is not None else np.zeros(n)
    point = f(a, c0) - f(b, c0)
    diffs = np.empty(n_boot)
    for j in range(n_boot):
        starts = rng.integers(0, n, nb)
        ix = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        diffs[j] = f(a[ix], c0[ix]) - f(b[ix], c0[ix])
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------- gates (A1.1-A1.4, A2, A3)
def evaluate_gates(L: dict, S: dict, cash_L: pd.Series, cash_S: pd.Series, months_L, months_S,
                   n_boot: int = 20000) -> dict:
    """
    Apply G1/G2/G4 per selectable arm, and G3 for VT, in L (G4 in S).

    Parameters
    ----------
    L, S : dict[str, ArmResult]
        Must contain D1 and the selectable arms.
    """
    def mret(res, months):
        return monthly_returns(res.equity).reindex(months).values

    d1L, d1S = mret(L["D1"], months_L), mret(S["D1"], months_S)
    cL, cS = cash_L.reindex(months_L).fillna(0).values, cash_S.reindex(months_S).fillna(0).values
    dd_d1 = max_drawdown(L["D1"].equity)
    out = {}
    for a in SELECTABLE_ORDER:
        if a not in L:
            continue
        x = mret(L[a], months_L)
        dd = max_drawdown(L[a].equity)
        cv = block_bootstrap_diff(x, d1L, cvar, n_boot=n_boot)
        g1 = (dd > -0.50) and (abs(dd) <= 0.75 * abs(dd_d1)) and (cv["lo"] > 0) and not L[a].ruin
        cg = block_bootstrap_diff(x, d1L, cagr, n_boot=n_boot)
        g2 = (cg["point"] >= -0.01) and (cg["hi"] >= 0)
        sh = block_bootstrap_diff(mret(S[a], months_S), d1S, sharpe_ann, n_boot=n_boot, cash=cS)
        g4 = sh["hi"] >= 0
        r = {"maxDD": dd, "maxDD_D1": dd_d1, "CVaR_vs_D1": cv, "CAGR_vs_D1": cg, "S_Sharpe_vs_D1": sh,
             "G1": bool(g1), "G2": bool(g2), "G4": bool(g4)}
        if a == "VT":
            g3s = {}
            for ref in ("V", "T"):
                g3s[ref] = block_bootstrap_diff(x, mret(L[ref], months_L), cvar, n_boot=n_boot)
            r["G3_vs"] = g3s
            r["G3"] = bool(all(v["lo"] > 0 for v in g3s.values()))
            r["pass"] = bool(g1 and g2 and g4 and r["G3"])
        else:
            r["pass"] = bool(g1 and g2 and g4)
        out[a] = r
    return out


def choose(gates: dict, provisional: dict) -> str:
    """
    Fixed choice rule (A1.2 + A1.3, as implemented; flagged for the reviewer): among non-provisional
    passes in the order D5 < T < V < VT, the simplest wins, except that a passing VT (which includes G3,
    beating both V and T on CVaR) supersedes. No pass -> 'D4_cap (status quo, ADR-0014)'.
    """
    ok = [a for a in SELECTABLE_ORDER if a in gates and gates[a]["pass"] and not provisional.get(a, False)]
    if not ok:
        return "D4_cap (status quo, ADR-0014)"
    return "VT" if "VT" in ok else ok[0]


def provisional_flags(gates_primary: dict, gates_sens: dict) -> dict:
    """ A3.2: a primary pass whose gate outcome flips under the close-to-close estimator is provisional. """
    flags = {}
    for a, g in gates_primary.items():
        if a in RV_ARMS and a in gates_sens:
            flags[a] = bool(g["pass"] and not gates_sens[a]["pass"])
        else:
            flags[a] = False
    return flags


def noise_hurdle_sharpe_ann(n_months: int, n_configs: int = 7) -> float:
    """ SE·√(2 ln N) for an annualised Sharpe, SE ≈ √(12/n_months) (#54). """
    return float(np.sqrt(12.0 / n_months) * np.sqrt(2 * np.log(n_configs)))


def load_acap_monthly(csv_path, column: str = "A_prod_equal") -> pd.Series:
    """
    A_cap contrast hookup: monthly returns of the #74 capped replay (`results_cap2/monthly_*.csv`).

    Caveat: produced by the #73/#74 env harness with its own cost model (constant 2.5% base drift, as in
    `products_lh.py`), not with this module's realised-rate accrual. It is a reported contrast only, never
    selectable (A1.4).
    """
    df = pd.read_csv(csv_path, parse_dates=["ts"]).set_index("ts")
    s = df[column]
    s.index = s.index.to_period("M")
    return s.rename(f"A_cap[{column}]")
