"""
Phase-1 arm run (PHASE1_PLAN.md + Amendments 1-4), driven by ../config.json (frozen before the run).

Run from the repo root, only after trading-reviewer's R3b PASS:
    python "data/backtests/2026-11-22 phase1_arms/scripts/run_phase1.py" --r3b-pass

Writes ../resolved_config.json (per segment x run x arm, asserted against config.json), ../results.json,
../RESULTS.txt and ../monthly/*.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.pipeline import phase1_backtest as pb, rates, price_db, vol_forecast as vf  # noqa: E402
from src.pipeline.preprocessing import build_asof_daily_series  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CFG = json.loads((HERE / "config.json").read_text())

# A4 constants this runner was written against: any drift in config.json aborts the run.
EXPECTED = {"sigma_star_parkinson": 0.1409, "sigma_star_secondary_parkinson": 0.2114, "sigma_star_close_to_close": 0.184,
            "trend_lookbacks_td": [21, 63, 126, 252], "ruin_frac": 0.01, "barrier_primary": "lowhigh",
            "spread_pa_primary": 0.025, "commission_per_side": 0.001, "n_configs": 7,
            "selectable": ["D5", "T", "V", "VT"], "signal_lag_days": 1, "decision_weekday": 4}
LAG = None  # set from config in main()


def assert_config():
    for k, v in EXPECTED.items():
        assert CFG[k] == v, f"config drift: {k} = {CFG[k]!r}, expected {v!r}"
    assert tuple(CFG["trend_lookbacks_td"]) == pb.LOOKBACKS
    assert tuple(CFG["selectable"]) == pb.SELECTABLE_ORDER
    assert CFG["har"] == {"horizon": 5, "log_primary": True, "log_c2c_sensitivity": False, "min_train": 250, "refit": "MS"}
    assert CFG["ako"]["holding_days"] == 5 and CFG["ako"]["p_max"] == 0.05
    assert CFG["bootstrap"] == {"n_boot": 20000, "block_months": 6, "seed": 0}


def premium(bucket: int) -> float:
    return CFG["entry_premium_by_bucket"][str(abs(bucket))]


def load_market(zero_cash: bool = False):
    """
    A6: the fill/KO grid is the as-of daily series (`build_asof_daily_series`): row t (session t) holds the
    settled O/H/L/C of session t-1. Signals are lagged a further `signal_lag_days` rows in the simulation.
    """
    raw = pd.read_csv(ROOT / CFG["daily_file"], parse_dates=["date"]).set_index("date").sort_index()
    cols = {}
    for k in ("Open", "High", "Low", "Close"):
        a = build_asof_daily_series(raw[k])
        a.index = a.index.normalize()
        cols[k] = a
    d = pd.DataFrame(cols)
    assert (d["Close"].values == raw["Close"].shift(1).dropna().values).all(), "as-of grid misaligned"
    idx = d.index
    eng = price_db.get_engine()
    src = {sid: rates.read_source(eng, sid) for sid in rates.SOURCES}
    ra = rates.cash_rate_asof(idx, src)["rate_pct"]
    rr = rates.cash_rate_realised(idx, src)["rate_pct"]
    assert ra.notna().all() and rr.notna().all(), "rate gaps on trading days"
    rr_vals = np.zeros(len(idx)) if zero_cash else rr.values
    m = pb.Market(d["Close"], d["Low"], d["High"], pd.Series(ra.values, idx), pd.Series(rr_vals, idx))
    return d, m


def resolved(seg, run, arm, sigma_star, rv_name, har_log, barrier, spread, start, end, weekday, lag):
    return {"segment": seg, "run": run, "arm": arm, "sigma_star": sigma_star, "rv": rv_name, "har_log": har_log,
            "barrier": barrier, "spread_pa": spread, "commission_per_side": CFG["commission_per_side"],
            "entry_premium_by_bucket": CFG["entry_premium_by_bucket"], "ako": True, "ruin_frac": CFG["ruin_frac"],
            "lookbacks": list(pb.LOOKBACKS), "decision_day": CFG["decision_day"], "decision_weekday": weekday,
            "signal_lag_days": lag, "fill_price_definition": CFG["fill_price_definition"], "sim_start": str(start.date()),
            "sim_end": str(end.date())}


def run_set(m, rv, sigma_star, har_log, seg, run, start, end, arms, barrier="lowhigh", spread=0.025, rv_name="parkinson",
            weekday=4):
    tg = pb.arm_targets(m, rv, sigma_star, tuple(a for a in arms if a != "VT_sec"), har_log=har_log)
    if "VT_sec" in arms:
        tg["VT_sec"] = pb.arm_targets(m, rv, CFG["sigma_star_secondary_parkinson"], ("VT",), har_log=har_log)["VT"]
    s_har = pb.sigma_har(rv, m.close.index, log=har_log)
    out, cfgs = {}, []
    for a in arms:
        out[a] = pb.simulate_arm(a, m, tg[a], start, end, spread_pa=spread, barrier=barrier,
                                 trade_cost=premium, sigma_for_pko=s_har, ako=True,
                                 ruin_frac=CFG["ruin_frac"], commission=CFG["commission_per_side"],
                                 signal_lag_days=CFG["signal_lag_days"], decision_weekday=weekday)
        sig = CFG["sigma_star_secondary_parkinson"] if a == "VT_sec" else sigma_star
        cfgs.append(resolved(seg, run, a, sig, rv_name, har_log, barrier, spread, start, end, weekday,
                             CFG["signal_lag_days"]))
    cash = pb.simulate_arm("CASH", m, pd.Series(0.0, m.close.index), start, end, ako=False,
                           signal_lag_days=CFG["signal_lag_days"], decision_weekday=weekday)
    return out, pb.monthly_returns(cash.equity), cfgs


def seg_bounds(idx, seg):
    s = CFG["segments"][seg]
    first = pd.Period(s["score_start"], "M")
    last = pd.Period(s["score_end"], "M")
    start = idx[idx < first.to_timestamp()][-1]                 # last close before the first scored month
    end = idx[idx <= last.to_timestamp(how="end")][-1]
    return start, end, pd.period_range(first, last, freq="M")


def main():
    if "--r3b-pass" not in sys.argv:
        sys.exit("refusing: real L/S runs need trading-reviewer's R3b PASS (pass --r3b-pass)")
    assert_config()
    d, m = load_market()
    rv_p = vf.parkinson_rv(d)
    rv_c = vf.close_to_close_rv(d["Close"])
    prim_arms = ("V", "T", "VT", "TLS", "VT_sec", "D1", "D4_cap", "D5")
    results, resolved_all, monthly = {}, [], {}
    for seg in ("L", "S"):
        start, end, months = seg_bounds(m.close.index, seg)
        runs = {}
        runs["primary"] = run_set(m, rv_p, CFG["sigma_star_parkinson"], True, seg, "primary", start, end, prim_arms)
        runs["c2c_estimator"] = run_set(m, rv_c, CFG["sigma_star_close_to_close"], False, seg, "c2c_estimator", start, end,
                                        ("V", "VT", "TLS", "D5", "D1", "T"), rv_name="close_to_close")
        runs["barrier_close"] = run_set(m, rv_p, CFG["sigma_star_parkinson"], True, seg, "barrier_close", start, end,
                                        prim_arms, barrier="close")
        for sp in CFG["sensitivities_reported"]["spread_pa"]:
            runs[f"spread_{sp}"] = run_set(m, rv_p, CFG["sigma_star_parkinson"], True, seg, f"spread_{sp}", start, end,
                                           prim_arms, spread=sp)
        results[seg] = {"bounds": (str(start.date()), str(end.date()), str(months[0]), str(months[-1])), "runs": runs,
                        "months": months}
        for rn, (arms_res, cash_m, cfgs) in runs.items():
            resolved_all += cfgs
            for a, r in arms_res.items():
                monthly[f"{seg}_{rn}_{a}"] = pb.monthly_returns(r.equity).reindex(months)
            monthly[f"{seg}_{rn}_CASH"] = cash_m.reindex(months)

    # resolved config: write, then assert every arm ran with the frozen primary settings
    (HERE / "resolved_config.json").write_text(json.dumps(resolved_all, indent=1))
    for c in resolved_all:
        assert c["signal_lag_days"] == 1 and c["fill_price_definition"].startswith("asof_daily_close"), c
        if c["run"] == "primary":
            assert c["barrier"] == "lowhigh" and c["spread_pa"] == 0.025 and c["har_log"] is True and c["ako"]
            assert c["sigma_star"] == (0.2114 if c["arm"] == "VT_sec" else 0.1409)
        if c["run"] == "c2c_estimator":
            assert c["har_log"] is False and c["sigma_star"] == 0.184 and c["rv"] == "close_to_close"

    nb = CFG["bootstrap"]["n_boot"]
    L, S = results["L"], results["S"]
    gates = {}
    for rn in ("primary", "c2c_estimator"):
        gates[rn] = pb.evaluate_gates(L["runs"][rn][0], S["runs"][rn][0], L["runs"][rn][1], S["runs"][rn][1],
                                      L["months"], S["months"], n_boot=nb)
    prov = pb.provisional_flags(gates["primary"], gates["c2c_estimator"])
    winner = pb.choose(gates["primary"], prov)

    # ---- report-only extras (R4): 0% cash interest for T and D1; decision-weekday shift 0-4 at lag 1
    extras = {}
    d0, m0 = load_market(zero_cash=True)
    ex_runs = {}
    for seg in ("L", "S"):
        st, en, mo = seg_bounds(m0.close.index, seg)
        ex_runs[seg] = run_set(m0, vf.parkinson_rv(d0), CFG["sigma_star_parkinson"], True, seg, "extra_cash0", st, en, ("T", "D1"))
        resolved_all += ex_runs[seg][2]
    g0 = pb.evaluate_gates(ex_runs["L"][0], ex_runs["S"][0], ex_runs["L"][1], ex_runs["S"][1], L["months"], S["months"], n_boot=nb)
    extras["cash0"] = {"gates": g0, "summary": {f"{seg}|{a}": pb.summary(r, ex_runs[seg][1], results[seg]["months"])
                                              for seg in ("L", "S") for a, r in ex_runs[seg][0].items()}}
    extras["weekday_shift"] = {}
    for wd in CFG["report_only_extras"]["decision_weekday_shift"]:
        rs = {}
        for seg in ("L", "S"):
            st, en, mo = seg_bounds(m.close.index, seg)
            rs[seg] = run_set(m, rv_p, CFG["sigma_star_parkinson"], True, seg, f"extra_weekday{wd}", st, en,
                              ("V", "T", "VT", "D1", "D5"), weekday=wd)
            resolved_all += rs[seg][2]
        gw = pb.evaluate_gates(rs["L"][0], rs["S"][0], rs["L"][1], rs["S"][1], L["months"], S["months"], n_boot=nb)
        extras["weekday_shift"][wd] = {a: {"pass": g["pass"], "G1": g["G1"], "G2": g["G2"], "G4": g["G4"], "maxDD": g["maxDD"],
                                           "CVaR_vs_D1": g["CVaR_vs_D1"], "CAGR_vs_D1": g["CAGR_vs_D1"]} for a, g in gw.items()}
    (HERE / "resolved_config.json").write_text(json.dumps(resolved_all, indent=1))

    summ = {}
    for seg in ("L", "S"):
        R = results[seg]
        for rn, (arms_res, cash_m, _) in R["runs"].items():
            for a, r in arms_res.items():
                summ[f"{seg}|{rn}|{a}"] = pb.summary(r, cash_m, R["months"])
    # vol-matched D1 diagnostic (A1.9) and the 1999-2004 exclusion (reported only)
    diag = {}
    for seg in ("L", "S"):
        R = results[seg]
        arms_res, cash_m, _ = R["runs"]["primary"]
        d1m = pb.monthly_returns(arms_res["D1"].equity).reindex(R["months"])
        for a, r in arms_res.items():
            am = pb.monthly_returns(r.equity).reindex(R["months"])
            k = am.std() / d1m.std() if d1m.std() > 0 else np.nan
            vm = d1m * k
            diag[f"{seg}|volmatched_D1_for_{a}"] = {"scale": float(k), "CAGR": pb.cagr(vm.values),
                                                    "maxDD_monthly": float((np.cumprod(1 + vm) / np.maximum.accumulate(np.cumprod(1 + vm)) - 1).min())}
            if seg == "L":
                ex = CFG["sensitivities_reported"]["exclude_months"]
                keep = ~((R["months"] >= pd.Period(ex[0], "M")) & (R["months"] <= pd.Period(ex[1], "M")))
                cm = cash_m.reindex(R["months"]).fillna(0).values
                diag[f"L|excl_1999_2004|{a}"] = {"CAGR": pb.cagr(am.values[keep]), "Sharpe_ann": pb.sharpe_ann(am.values[keep], cm[keep]),
                                                  "CVaR5_m": pb.cvar(am.values[keep]), "n_months": int(keep.sum())}
    acap = {}
    for seg in ("L", "S"):
        for fpath in CFG["acap_files"][seg]:
            s = pb.load_acap_monthly(ROOT / fpath, CFG["acap_files"]["column"]).reindex(results[seg]["months"])
            acap[f"{seg}|{Path(fpath).name}"] = {"n": int(s.notna().sum()),
                                                 "CAGR": pb.cagr(s.dropna().values) if s.notna().any() else None}
    hurdle = {seg: pb.noise_hurdle_sharpe_ann(len(results[seg]["months"]), CFG["n_configs"]) for seg in ("L", "S")}

    out = {"gates": gates, "provisional": prov, "winner": winner, "summary": summ, "diagnostics": diag, "A_cap": acap,
           "report_only_extras": extras,
           "noise_hurdle_sharpe_ann": hurdle,
           "bounds": {seg: results[seg]["bounds"] for seg in ("L", "S")}}
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=str))
    (HERE / "monthly").mkdir(exist_ok=True)
    pd.DataFrame(monthly).to_csv(HERE / "monthly" / "monthly_returns.csv")

    def ci(x):
        return f"{x['point']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
    lines = ["# Phase-1 arm results, A6 rerun (PHASE1_PLAN A1-A6; signal_lag_days=1, as-of fills; reviewer review pending, NOTHING CONCLUDED)", "",
             f"L bounds {results['L']['bounds']}, S bounds {results['S']['bounds']}; noise hurdle (ann. Sharpe, N=7): "
             f"L {hurdle['L']:.3f}, S {hurdle['S']:.3f}", ""]
    for rn in ("primary", "c2c_estimator"):
        lines.append(f"## Gates, run = {rn}")
        for a, g in gates[rn].items():
            lines.append(f"{a}: G1 {g['G1']} (maxDD {g['maxDD']:.3f} vs D1 {g['maxDD_D1']:.3f}; CVaR-D1 {ci(g['CVaR_vs_D1'])}) | "
                         f"G2 {g['G2']} (CAGR-D1 {ci(g['CAGR_vs_D1'])}) | G4 {g['G4']} (S Sharpe-D1 {ci(g['S_Sharpe_vs_D1'])})"
                         + (f" | G3 {g['G3']} (CVaR VT-V {ci(g['G3_vs']['V'])}, VT-T {ci(g['G3_vs']['T'])})" if a == "VT" else "")
                         + f" => pass {g['pass']}")
        lines.append("")
    lines += [f"provisional: {prov}", f"choice rule outcome (pending review): {winner}", "", "## Summaries"]
    for k, v in summ.items():
        lines.append(f"{k}: " + ", ".join(f"{kk} {vv:.4f}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in v.items()))
    lines += ["", "## REPORT-ONLY EXTRA: 0% cash interest (T, D1)"]
    for a, g in extras["cash0"]["gates"].items():
        lines.append(f"{a}: G1 {g['G1']} (maxDD {g['maxDD']:.3f} vs D1 {g['maxDD_D1']:.3f}; CVaR-D1 {ci(g['CVaR_vs_D1'])}) | G2 {g['G2']} "
                     f"(CAGR-D1 {ci(g['CAGR_vs_D1'])}) | G4 {g['G4']} (S Sharpe-D1 {ci(g['S_Sharpe_vs_D1'])}) => pass {g['pass']}")
    lines += ["", "## REPORT-ONLY EXTRA: decision weekday shift (0=Mon .. 4=Fri primary), lag 1"]
    for wd, gg in extras["weekday_shift"].items():
        for a, g in gg.items():
            lines.append(f"wd{wd} {a}: pass {g['pass']} (G1 {g['G1']} maxDD {g['maxDD']:.3f}, CVaR-D1 {ci(g['CVaR_vs_D1'])}; "
                         f"G2 {g['G2']} CAGR-D1 {ci(g['CAGR_vs_D1'])}; G4 {g['G4']})")
    lines += ["", "## Diagnostics (reported only)"] + [f"{k}: {v}" for k, v in diag.items()]
    lines += ["", "## A_cap contrast (#74, different cost model)"] + [f"{k}: {v}" for k, v in acap.items()]
    (HERE / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
