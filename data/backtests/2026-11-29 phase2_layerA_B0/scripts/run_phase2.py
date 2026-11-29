"""
PHASE2_PLAN Layer A + stage B0 runner (body + P2-A1 + P2-A2). The B overlay P&L is not built.

Modes:
  --resolve-only       load all data, build the market, write resolved_config.json (data spans, decision-day
                       counts, segment months, fill-lag counts). It computes NO return statistics and NO signal-return
                       relation, so it is safe to run before the harness review.
  --harness-reviewed   full run (Layer A gates + B0). Refuses to start without this flag (trading-chief 2026-11-29:
                       no result runs before the harness is reviewed).

DATABASE_URL must be set in the environment (or input/postgres.env present in the checkout).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline import aux_series as ax          # noqa: E402
from src.pipeline import market_indices as mi      # noqa: E402
from src.pipeline import phase2_basket as pb       # noqa: E402
from src.pipeline import rates                     # noqa: E402
from src.pipeline.price_db import get_engine       # noqa: E402

CFG = json.loads((OUT / "config.json").read_text())


# ---------------------------------------------------------------- loading
def load(engine, tr_shift_pp: float = 0.0) -> tuple[pb.Market, dict]:
    t = CFG["tickers"]
    # every series is cut at 1985-01-01: the French dividend data start 1975 and nothing before 1987-12 is used
    raw = {k: mi.read(engine, v).loc["1985-01-01":] for k, v in t.items()}
    aux = {sid: ax.read(engine, sid) for sid in ax.SOURCES}
    v1 = aux["v1x_stoxx"].copy()
    v1.loc[v1.index.isin(pd.to_datetime(CFG["data_cleaning"]["v1x_stoxx_nan"]))] = np.nan
    aux["v1x_stoxx"] = v1.dropna()
    aux["v2tx_stoxx"] = aux["v2tx_stoxx"].drop(pd.to_datetime(CFG["data_cleaning"]["v2tx_stoxx_drop"]), errors="ignore")

    def french_div(c):
        return (aux[f"fr_{c}_wdiv_m"] - aux[f"fr_{c}_xdiv_m"]).dropna()

    price = {"DAX": raw["DAX"]["close"], "SPX": raw["SPX_price"]["close"], "FTSE": raw["FTSE"]["close"],
             "N225": raw["N225"]["close"]}
    tr = {"DAX": raw["DAX"]["close"], "SPX": raw["SPX"]["close"],
          "FTSE": pb.tr_from_price(raw["FTSE"]["close"].rename("FTSE"), french_div("uk"), shift_pp=tr_shift_pp),
          "N225": pb.tr_from_price(raw["N225"]["close"].rename("N225"), french_div("japan"), shift_pp=tr_shift_pp)}
    fx = {c: ax.local_per_eur(c, aux) for c in ("USD", "GBP", "JPY")}
    cash_src = {sid: rates.read_source(engine, sid) for sid in ("de_callmoney_m", "eonia_d", "estr_d")}
    cal = pd.date_range("1987-01-01", pd.Timestamp.today().normalize(), freq="D")
    eur = rates.cash_rate_realised(cal, cash_src)["rate_pct"]
    eur.index = cal
    eur = eur.ffill()   # days after the last published fixing keep the last value (P&L only)
    local = {c: rates.read_source(engine, f"{c}_callmoney_m") for c in ("de", "us", "gb", "jp")}
    longr = {c: rates.read_source(engine, f"{c}_longrate_m") for c in ("de", "us", "gb", "jp")}
    # B1's HAR and its cc/Parkinson ratio use the full S&P H/L history from 1962 (first real H/L)
    ohlc = mi.read(engine, t["SPX_price"])[["open", "high", "low", "close"]].dropna()
    ohlc = ohlc[ohlc.index >= "1962-01-02"]
    mk = pb.Market(tr=tr, price=price, fx=fx, eur_cash_daily=eur, local_cash_m=local, long_m=longr,
                   xetra_dates=raw["DAX"].index, spx_ohlc=ohlc, vix=aux["vix_fred"])
    return mk, aux


def segment_months(R: pd.DataFrame, start_valid) -> dict:
    s = CFG["segments"]
    allm = R.index
    L = allm[(allm >= max(pd.Period(s["L_A_start"], "M"), start_valid))]
    return {"L_A": L, "H0": L[L <= pd.Period(s["H0_end"], "M")], "H1": L[L > pd.Period(s["H0_end"], "M")],
            "S": L[L >= pd.Period(s["S_start"], "M")]}


def last_full_month(R: pd.DataFrame, cash: pd.Series) -> pd.Period:
    ok = R.notna().all(axis=1) & cash.notna()
    return ok[ok].index.max()


# ---------------------------------------------------------------- Layer A
def run_arms(mk, hedged=False, ter_key="ter", wrapper_fee=0.0, ter_mult=1.0, half_spread=None, months=None):
    R = pb.monthly_index_returns(mk, hedged=hedged)
    r, cash = R["eur"], R["eur_cash"]
    ter = {k: v * ter_mult for k, v in CFG[ter_key].items()}
    hs = CFG["half_spread"] if half_spread is None else half_spread
    kw = dict(band=CFG["no_trade_band"], commission=CFG["commission"], half_spread=hs, wrapper_fee_pa=wrapper_fee,
              hedge_cost_pa=CFG["hedge_cost_pa"] if hedged else 0.0, hedged_ccys=("SPX", "FTSE", "N225") if hedged else ())
    out = {}
    for arm in ("D1", "A_EW", "A_ER"):
        tw = pb.target_weights(arm, r, CFG["vol_window_months"])
        out[arm] = pb.simulate(tw, r, cash, ter, months, **kw)
    for arm in ("A_EW", "A_ER"):
        tw = pb.vol_matched_target(pb.target_weights(arm, r, CFG["vol_window_months"]), r, CFG["vol_window_months"])
        out[f"D1_vm[{arm}]"] = pb.simulate(tw, r, cash, ter, months, **kw)
    return out, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve-only", action="store_true")
    ap.add_argument("--harness-reviewed", action="store_true")
    a = ap.parse_args()
    if not (a.resolve_only or a.harness_reviewed):
        sys.exit("refusing to run: pass --resolve-only, or --harness-reviewed once trading-reviewer has passed the harness")
    assert CFG["b_overlay_pnl"].startswith("NOT BUILT")
    assert CFG["n_configs"] == 6 and CFG["vol_skip_months"] == 1

    engine = get_engine()
    mk, aux = load(engine)
    R = pb.monthly_index_returns(mk)
    r, cash = R["eur"], R["eur_cash"]
    w_er = pb.target_weights("A_ER", r, CFG["vol_window_months"])
    first_valid = w_er.dropna().index.min()
    end = last_full_month(r, cash)
    r_ok = r.loc[:end]
    seg = segment_months(r_ok, first_valid)
    k = R["k"]
    fill = R["fill"]
    lag = {i: int(((fill[i] - pd.DatetimeIndex(k.values).to_series(index=k.index)).dt.days > 0).sum()) for i in fill.columns}
    resolved = {
        "config": CFG,
        "git_note": "run from worktree plan/phase2",
        "data_spans": {i: [str(mk.tr[i].index.min().date()), str(mk.tr[i].index.max().date())] for i in mk.tr},
        "fx_spans": {c: [str(v.index.min().date()), str(v.index.max().date())] for c, v in mk.fx.items()},
        "decision_days": [str(k.iloc[0].date()), str(k.iloc[-1].date()), int(len(k))],
        "first_A_ER_month": str(first_valid), "last_full_month": str(end),
        "segments": {s: [str(v[0]), str(v[-1]), int(len(v))] if len(v) else None for s, v in seg.items()},
        "fills_after_k_count": lag,
        "signal_lag_days": 1,
    }
    if seg["L_A"][0] != pd.Period(CFG["segments"]["L_A_start"], "M"):
        resolved["WARNING"] = f"L_A starts {seg['L_A'][0]}, not {CFG['segments']['L_A_start']} (data availability)"
    (OUT / "resolved_config.json").write_text(json.dumps(resolved, indent=2, default=str))
    print(json.dumps({kk: v for kk, v in resolved.items() if kk != "config"}, indent=2, default=str))
    if a.resolve_only:
        return

    # ---------------- Layer A (primary + GA4 robustness + report-only sensitivities)
    months = seg["L_A"]
    nb = CFG["bootstrap"]["n_boot"]
    prim, _ = run_arms(mk, months=months)
    hed, Rh = run_arms(mk, hedged=True, ter_key="ter_hedged", months=months)
    fee, _ = run_arms(mk, wrapper_fee=CFG["wrapper_fee_pa_robustness"], months=months)
    mk_s, _ = load(engine, tr_shift_pp=CFG["tr_shift_pp_robustness"])
    trs, _ = run_arms(mk_s, months=months)
    ter2, _ = run_arms(mk, ter_mult=2.0, months=months)
    c = cash.reindex(months)
    ch = Rh["eur_cash"].reindex(months)
    gates, summ = {}, {}
    for arm in ("A_EW", "A_ER"):
        robust = {"hedged": (hed[arm].returns, hed["D1"].returns, ch),
                  "tr_shift_-1pp": (trs[arm].returns, trs["D1"].returns, c),
                  "wrapper_fee_0.95": (fee[arm].returns, fee["D1"].returns, c)}
        gates[arm] = pb.gates_A({"r": prim[arm].returns}, {"r": prim["D1"].returns},
                                {"r": prim[f"D1_vm[{arm}]"].returns}, c, seg, robust, n_boot=nb,
                                n_configs=CFG["n_configs"])
    ew_vs_er = pb.paired_bootstrap(prim["A_ER"].returns.values, prim["A_EW"].returns.values, pb.sharpe, c.values, n_boot=nb)
    winner = pb.choose_A(gates, ew_vs_er)
    a_star = winner if (winner != "D1" and not gates[winner]["provisional"]) else "D1"
    for name, sims in (("primary", prim), ("hedged", hed), ("wrapper_fee", fee), ("tr_shift_-1pp", trs), ("ter_x2", ter2)):
        summ[name] = {arm: {s: pb.summary(res.returns.reindex(seg[s]), c) for s in ("L_A", "H0", "H1", "S") if len(seg[s])}
                      | {"mean_gross": float(res.gross_exposure.mean()), "turnover_pa": float(res.turnover.mean() * 12)}
                      for arm, res in sims.items()}

    # ---------------- B0 (report-only diagnostics, stage gate)
    LB = r_ok.index[r_ok.index >= pd.Period(CFG["segments"]["L_B_start"], "M")]
    x = r.sub(cash, axis=0)
    mh = CFG["b0"]["min_hist_months"]
    kk = R["k"].loc[r.index]

    def broadcast(p):
        return pd.DataFrame({i: p for i in r.columns})

    sig = {"B1": broadcast(pb.expanding_percentile(pb.signal_vrp(mk, kk, CFG["b0"]["har_horizon"]), mh)),
           "B2": pb.signal_rates(mk, kk, min_hist=mh),
           "B3": pb.signal_us_lead(mk, kk, own=False, min_hist=mh),
           "C3": pb.signal_us_lead(mk, kk, own=True, min_hist=mh),
           "VIX2": broadcast(pb.expanding_percentile(pb.signal_vrp(mk, kk, vix_only=True), mh))}
    for vid, sid in (("V2TX2", "v2tx_stoxx"), ("V1X2", "v1x_stoxx")):
        t_info = pb.info_dates(mk.xetra_dates, kk)
        v = pd.Series((pb._asof_value(aux[sid], t_info.values) / 100) ** 2, index=kk.index)
        v[pd.DatetimeIndex(t_info.values) < aux[sid].index.min()] = np.nan
        sig[vid] = broadcast(pb.expanding_percentile(v, mh))
    b0 = {}
    for name, p in sig.items():
        months_b = LB[p.reindex(LB).notna().any(axis=1).values]
        b0[name] = {**pb.pooled_ic(p, x, months_b, n_boot=nb), **pb.pooled_oos_r2(p, x, months_b, CFG["b0"]["oos_min_train_months"]),
                    "first_month": str(months_b[0]) if len(months_b) else None}
    # Holm step-down across B1-B3 (report only): adj_(j) = max_{i<=j} min(1, (3 - i) * p_(i))
    ps = sorted(((b0[s]["p_one_sided"], s) for s in ("B1", "B2", "B3")))
    running = 0.0
    for i, (pv, s) in enumerate(ps):
        running = max(running, min(1.0, (3 - i) * pv))
        b0[s]["p_holm"] = running
    b3c3 = None
    if b0["B3"]["excludes_0_pre_registered_side"]:
        b3c3 = "B3-C3 P&L comparison deferred to the B overlay stage (not built)"

    res = {"gates_A": gates, "A_EW_vs_A_ER_dSharpe": ew_vs_er, "choice_A": winner, "A_star_for_B": a_star,
           "summary": summ, "B0": b0, "B0_passes": [s for s in ("B1", "B2", "B3") if b0[s]["excludes_0_pre_registered_side"]],
           "B3_vs_C3_note": b3c3}
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({"choice_A": winner, "A_star": a_star, "B0_passes": res["B0_passes"]}, indent=2))


if __name__ == "__main__":
    main()
