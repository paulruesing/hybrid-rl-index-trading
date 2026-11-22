"""
Report-only diagnostic (after R4b PASS; not gate-relevant): is T's CVaR gain more than lower exposure?
Compares T with a STATIC mix k*D1 + (1-k)*cash, monthly rebalanced, for
  k_exp = T's mean exposure (time in market at 1x), and
  k_vol = std(T monthly) / std(D1 monthly)   [in-sample scaling: favours the matched benchmark].
Paired circular 6-month block bootstrap, 20k, seed 0 (as the gates). Reads ../monthly/monthly_returns.csv
(A6 run, e263150).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
from src.pipeline import phase1_backtest as pb
HERE = Path(__file__).resolve().parents[1]
m = pd.read_csv(HERE / "monthly" / "monthly_returns.csv", index_col=0)
res = json.loads((HERE / "results.json").read_text())
out = {}
for seg in ("L", "S"):
    t, d1, c = (m[f"{seg}_primary_{a}"].dropna() for a in ("T", "D1", "CASH"))
    j = pd.concat([t, d1, c], axis=1, join="inner").values
    t, d1, c = j[:, 0], j[:, 1], j[:, 2]
    k_exp = res["summary"][f"{seg}|primary|T"]["time_in_market"]
    k_vol = t.std(ddof=1) / d1.std(ddof=1)
    for name, k in (("exposure_matched", k_exp), ("vol_matched", k_vol)):
        b = k * d1 + (1 - k) * c
        out[f"{seg}|{name}"] = {"k": round(float(k), 4),
                                "CVaR_T_minus_matched": pb.block_bootstrap_diff(t, b, pb.cvar),
                                "CAGR_T_minus_matched": pb.block_bootstrap_diff(t, b, pb.cagr),
                                "Sharpe_T_minus_matched": pb.block_bootstrap_diff(t, b, pb.sharpe_ann, cash=c),
                                "matched_CAGR": pb.cagr(b), "matched_CVaR": pb.cvar(b), "T_CAGR": pb.cagr(t), "T_CVaR": pb.cvar(t)}
(HERE / "diag_matched_d1.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    f = lambda x: f"{x['point']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
    print(f"{k} k={v['k']}: CVaR T-m {f(v['CVaR_T_minus_matched'])} | CAGR T-m {f(v['CAGR_T_minus_matched'])} | "
          f"Sharpe T-m {f(v['Sharpe_T_minus_matched'])} | T CAGR {v['T_CAGR']:.4f} vs {v['matched_CAGR']:.4f}")
