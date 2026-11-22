"""
PHASE1_PLAN §4 multi-market diagnostic, per Amendments 5 and 7 (committed e46ae8d before this script ran).
Diagnostic only: no gates, no trading decision. Run from the repo root:
    python "data/backtests/2026-11-22 phase1_section4_multimarket/scripts/run_section4.py"
Writes ../RESULTS.txt, ../results.json, ../resolved_config.json, ../monthly_returns.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.pipeline import phase1_backtest as pb, rates, price_db, vol_forecast as vf, market_indices as mi  # noqa: E402
from src.pipeline.preprocessing import build_asof_daily_series  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
DAX_RUN = ROOT / "data/backtests/2026-11-22 phase1_arms"
P1 = json.loads((DAX_RUN / "config.json").read_text())

INDICES = {  # ticker: (A5 dividend yield, rate series, L window?)
    "^GSPC": (0.0181, "us_callmoney_m", True),
    "^NDX": (0.009, "us_callmoney_m", True),
    "^N225": (0.017, "jp_callmoney_m", True),
    "^FTSE": (0.036, "gb_callmoney_m", True),
    "^STOXX50E": (0.033, "eur", False),
}
SIGMA = P1["sigma_star_parkinson"]
LAG = P1["signal_lag_days"]
assert SIGMA == 0.1409 and LAG == 1 and P1["decision_weekday"] == 4
NB = P1["bootstrap"]["n_boot"]
ARMS = ("T", "VT", "D1")


def premium(b):
    return P1["entry_premium_by_bucket"][str(abs(b))]


def ohlc(eng, ticker):
    df = mi.read(eng, ticker)[["open", "high", "low", "close"]].dropna(subset=["close"])
    df.columns = ["Open", "High", "Low", "Close"]
    return df


def sp500tr_ohlc(eng):
    g = ohlc(eng, "^GSPC")
    tr = mi.read(eng, "^SP500TR")["close"]
    j = g.join(tr.rename("tr"), how="inner")
    f = j["tr"] / j["Close"]
    return j[["Open", "High", "Low", "Close"]].mul(f, axis=0)


def synthetic_tr(df, y):
    t = (df.index - df.index[0]).days.values / 365.25
    return df.mul(np.exp(max(y, 0.0) * t), axis=0)


def asof_grid(df):
    out = {}
    for k in ("Open", "High", "Low", "Close"):
        a = build_asof_daily_series(df[k].fillna(df["Close"]))
        a.index = a.index.normalize()
        out[k] = a
    return pd.DataFrame(out)


def market_for(d, rate_key, src_all):
    idx = d.index
    if rate_key == "eur":
        ra = rates.cash_rate_asof(idx, src_all)["rate_pct"].values
        rr = rates.cash_rate_realised(idx, src_all)["rate_pct"].values
    else:
        s = src_all[rate_key]
        ra = rates.single_series_asof(idx, s, "M").values
        rr = rates.single_series_realised(idx, s, "M").values
    ra, rr = pd.Series(ra, idx).ffill(), pd.Series(rr, idx).ffill()
    assert ra.loc["1995-06-01":].notna().all() and rr.loc["1995-06-01":].notna().all()
    # H/L can be missing or degenerate on early rows: fall back to the close (no range -> invalid in RV)
    low = d["Low"].where(d["Low"].notna(), d["Close"])
    high = d["High"].where(d["High"].notna(), d["Close"])
    return pb.Market(d["Close"], low, high, ra, rr)


def bounds(idx, first, last):
    fp, lp = pd.Period(first, "M"), pd.Period(last, "M")
    start = idx[idx < fp.to_timestamp()][-1]
    end = idx[idx <= lp.to_timestamp(how="end")][-1]
    return start, end, pd.period_range(fp, lp, freq="M")


def run(m, rv, start, end):
    tg = pb.arm_targets(m, rv, SIGMA, ("T", "VT", "D1"))
    s_har = pb.sigma_har(rv, m.close.index)
    res = {a: pb.simulate_arm(a, m, tg[a], start, end, spread_pa=P1["spread_pa_primary"], barrier="lowhigh",
                              trade_cost=premium, sigma_for_pko=s_har, ako=True, ruin_frac=P1["ruin_frac"],
                              commission=P1["commission_per_side"], signal_lag_days=LAG, decision_weekday=4)
           for a in ARMS}
    cash = pb.simulate_arm("CASH", m, pd.Series(0.0, m.close.index), start, end, ako=False,
                           signal_lag_days=LAG, decision_weekday=4)
    return res, pb.monthly_returns(cash.equity)


def stats(res, cash_m, months):
    mr = {a: pb.monthly_returns(r.equity).reindex(months).values for a, r in res.items()}
    c = cash_m.reindex(months).fillna(0).values
    ok = ~np.isnan(mr["D1"])
    out = {"n_months": int(ok.sum())}
    for a in ("T", "VT"):
        x, b = mr[a][ok], mr["D1"][ok]
        out[f"{a}-D1"] = {"CVaR": pb.block_bootstrap_diff(x, b, pb.cvar, n_boot=NB),
                          "CAGR": pb.block_bootstrap_diff(x, b, pb.cagr, n_boot=NB),
                          "Sharpe": pb.block_bootstrap_diff(x, b, pb.sharpe_ann, n_boot=NB, cash=c[ok])}
        out[f"{a}_maxDD"] = pb.max_drawdown(res[a].equity)
        out[f"{a}_CAGR"] = pb.cagr(x)
    out["D1_maxDD"] = pb.max_drawdown(res["D1"].equity)
    out["D1_CAGR"] = pb.cagr(mr["D1"][ok])
    k = float((res["T"].leverage != 0).mean())
    matched = k * mr["D1"][ok] + (1 - k) * c[ok]
    out["T-matched"] = {"k": k, "CVaR": pb.block_bootstrap_diff(mr["T"][ok], matched, pb.cvar, n_boot=NB),
                        "CAGR": pb.block_bootstrap_diff(mr["T"][ok], matched, pb.cagr, n_boot=NB)}
    out["KO_events"] = {a: len(r.ko_events) for a, r in res.items()}
    out["ruin"] = {a: r.ruin for a, r in res.items()}
    return out, mr


def equal_risk(rets: pd.DataFrame, lookback=36):
    """ Inverse trailing-vol weights from months m-36..m-1 among indices with a full window. """
    vol = rets.rolling(lookback, min_periods=lookback).std().shift(1)
    w = (1 / vol).where(rets.notna())
    w = w.div(w.sum(axis=1), axis=0)
    port = (w * rets).sum(axis=1, min_count=1).where(w.notna().any(axis=1))
    return port, w


def main():
    eng = price_db.get_engine()
    src_all = {sid: rates.read_source(eng, sid) for sid in rates.SOURCES}
    dax_m = pd.read_csv(DAX_RUN / "monthly" / "monthly_returns.csv", index_col=0)
    dax_m.index = pd.PeriodIndex(dax_m.index, freq="M")
    variants = {"price": None}
    out, monthly, resolved = {}, {}, []
    for tk, (y, rk, has_L) in INDICES.items():
        for v in ("price", "tr_y-1", "tr_y", "tr_y+1"):
            raw = ohlc(eng, tk)
            if v != "price":
                yy = y + {"tr_y-1": -0.01, "tr_y": 0.0, "tr_y+1": 0.01}[v]
                raw = synthetic_tr(raw, yy)
            d = asof_grid(raw)
            m = market_for(d, rk, src_all)
            rv = vf.parkinson_rv(d)
            segs = {"S": ("2020-11", "2026-09")}
            if has_L:
                segs["L"] = ("1996-01", "2026-09")
            else:
                segs["long_for_weights"] = ("2009-01", "2026-09")
            for seg, (a, b) in segs.items():
                st, en, months = bounds(m.close.index, a, b)
                res, cash_m = run(m, rv, st, en)
                resolved.append({"ticker": tk, "variant": v, "segment": seg, "sim_start": str(st.date()), "sim_end": str(en.date()),
                                 "sigma_star": SIGMA, "signal_lag_days": LAG, "rate": rk, "dividend_yield": None if v == "price" else y + {"tr_y-1": -0.01, "tr_y": 0.0, "tr_y+1": 0.01}[v]})
                for arm, r in res.items():
                    monthly[f"{tk}|{v}|{seg}|{arm}"] = pb.monthly_returns(r.equity).reindex(months)
                if seg != "long_for_weights":
                    out[f"{tk}|{v}|{seg}"], _ = stats(res, cash_m, months)
    # ^SP500TR empirical check (actual TR), L and S
    d = asof_grid(sp500tr_ohlc(eng))
    m = market_for(d, "us_callmoney_m", src_all)
    rv = vf.parkinson_rv(d)
    for seg, (a, b) in {"L": ("1996-01", "2026-09"), "S": ("2020-11", "2026-09")}.items():
        st, en, months = bounds(m.close.index, a, b)
        res, cash_m = run(m, rv, st, en)
        out[f"^SP500TR|actual_tr|{seg}"], _ = stats(res, cash_m, months)
        for arm, r in res.items():
            monthly[f"^SP500TR|actual_tr|{seg}|{arm}"] = pb.monthly_returns(r.equity).reindex(months)

    # equal-risk portfolio vs DAX-only (A5.5 / A7.5)
    Lm = pd.period_range("1996-01", "2026-09", freq="M")
    Sm = pd.period_range("2020-11", "2026-09", freq="M")
    cashL = dax_m["L_primary_CASH"].reindex(Lm).fillna(0)
    port = {}
    hurdle = pb.noise_hurdle_sharpe_ann
    for v in ("price", "tr_y-1", "tr_y", "tr_y+1"):
        for arm in ("T", "VT"):
            cols = {"^GDAXI": dax_m[f"L_primary_{arm}"].reindex(Lm)}
            for tk, (_, _, has_L) in INDICES.items():
                key = f"{tk}|{v}|{'L' if has_L else 'long_for_weights'}|{arm}"
                cols[tk] = monthly[key].reindex(Lm)
            R = pd.DataFrame(cols)
            pL, w = equal_risk(R.drop(columns=["^STOXX50E"]))
            pS, wS = equal_risk(R)
            for name, p, months in (("L", pL, Lm), ("S", pS, Sm)):
                p = p.reindex(months)
                ok = p.notna().values
                x, dx, c = p.values[ok], R["^GDAXI"].reindex(months).values[ok], cashL.reindex(months).values[ok]
                port[f"{v}|{arm}|{name}"] = {"n": int(ok.sum()), "first": str(months[ok][0]),
                                             "Sharpe_port_minus_DAX": pb.block_bootstrap_diff(x, dx, pb.sharpe_ann, n_boot=NB, cash=c),
                                             "CVaR_port_minus_DAX": pb.block_bootstrap_diff(x, dx, pb.cvar, n_boot=NB),
                                             "Sharpe_port": pb.sharpe_ann(x, c), "Sharpe_DAX": pb.sharpe_ann(dx, c),
                                             "hurdle_N7": hurdle(int(ok.sum()), 7)}
    promising = {arm: all(port[f"{v}|{arm}|L"]["Sharpe_port_minus_DAX"]["point"] > port[f"{v}|{arm}|L"]["hurdle_N7"]
                          for v in ("tr_y-1", "tr_y", "tr_y+1"))
                 for arm in ("T", "VT")}
    res = {"per_index": out, "portfolio": port, "promising_A7_6": promising}
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (HERE / "resolved_config.json").write_text(json.dumps(resolved, indent=1))
    pd.DataFrame(monthly).to_csv(HERE / "monthly_returns.csv")

    f = lambda x: f"{x['point']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
    L = ["# §4 multi-market diagnostic (A5, A7; DIAGNOSTIC ONLY, no gates, no trading decision; unreviewed)", "",
         "Per index: T−D1 and VT−D1 (paired 6m block bootstrap), maxDD, T vs exposure-matched static D1+cash.", ""]
    for k, s in out.items():
        L.append(f"[{k}] n={s['n_months']} D1 CAGR {s['D1_CAGR']:.4f} maxDD {s['D1_maxDD']:.3f} | "
                 f"T CAGR {s['T_CAGR']:.4f} maxDD {s['T_maxDD']:.3f} | VT CAGR {s['VT_CAGR']:.4f} maxDD {s['VT_maxDD']:.3f}")
        for a in ("T", "VT"):
            L.append(f"    {a}-D1: CVaR {f(s[a+'-D1']['CVaR'])}  CAGR {f(s[a+'-D1']['CAGR'])}  Sharpe {f(s[a+'-D1']['Sharpe'])}")
        L.append(f"    T-matched (k={s['T-matched']['k']:.3f}): CVaR {f(s['T-matched']['CVaR'])}  CAGR {f(s['T-matched']['CAGR'])}"
                 f"  | KO {s['KO_events']} ruin {s['ruin']}")
    L += ["", "## Equal-risk portfolio vs DAX-only (Sharpe diff vs N=7 hurdle)"]
    for k, p in port.items():
        L.append(f"[{k}] n={p['n']} from {p['first']}: Sharpe port {p['Sharpe_port']:.3f} vs DAX {p['Sharpe_DAX']:.3f}; "
                 f"diff {f(p['Sharpe_port_minus_DAX'])} (hurdle {p['hurdle_N7']:.3f}); CVaR diff {f(p['CVaR_port_minus_DAX'])}")
    L += ["", f"A7.6 'promising' (L, all three TR yields, point > hurdle): {promising}"]
    (HERE / "RESULTS.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
