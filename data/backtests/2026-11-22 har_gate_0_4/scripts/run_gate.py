"""
Gate 0.4 evaluation, exactly as in ../PREREGISTRATION.md (committed e1972b5 before scoring).
Run from the repo root: python "data/backtests/2026-11-22 har_gate_0_4/scripts/run_gate.py"
Writes ../RESULTS.txt and ../results.json.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.pipeline import vol_forecast as vf  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
GATE_TEXT = ("> **HAR-RV-Modul** (`src/pipeline/vol_forecast.py`): RV aus Stundenrenditen, HAR d/w/m, expandierende\n"
             "> Schätzung, Forecast für 1/5/22 Tage; Vergleich gegen EWMA und GARCH(1,1) | Dukascopy (vorhanden) |\n"
             "> 1 Tag | **Erfolgskriterium: OOS-R² (log-RV, Woche) ≥ 0,4 und schlägt EWMA (QLIKE)**\n"
             "> (DATA_STRATEGY_PROPOSAL.md §6.1, row 0.4)")


def forward_mean(rv, h):
    """ mean rv[t..t+h-1], same min_frac rule as har_design; NaN where not fully in-sample. """
    m = rv[::-1].rolling(h, min_periods=int(np.ceil(0.8 * h))).mean()[::-1]
    if h > 1:
        m.iloc[-(h - 1):] = np.nan                 # target window runs past the data
    return m


def dm_stat(loss_a, loss_b, lag):
    d = (loss_a - loss_b).values
    dm = d - d.mean()
    n = len(d)
    v = dm @ dm / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (dm[k:] @ dm[:-k]) / n
    return float(d.mean() / np.sqrt(v / n))


def qlike(rv, f):
    r = rv / f
    return r - np.log(r) - 1


def evaluate(rv, h, windows):
    har = vf.har_forecast(rv, horizon=h, log=True, min_train=250)
    ew60 = rv.ewm(span=60, adjust=False).mean().shift(1)
    ew94 = rv.ewm(alpha=0.06, adjust=False).mean().shift(1)
    y_lvl = forward_mean(rv, h)
    y = np.log(y_lvl)
    ybar = y.expanding().mean().shift(h)           # realised targets known at t-1: s <= t-h
    df = pd.DataFrame({"y": y, "y_lvl": y_lvl, "ybar": ybar, "har_log": har["log_fcst"],
                       "har_var": har["var_fcst"], "ew60": ew60, "ew94": ew94}).dropna()
    df = df[(df[["y_lvl", "har_var", "ew60", "ew94"]] > 0).all(axis=1)]
    res = {}
    for wname, mask_fn in windows.items():
        w = df[mask_fn(df.index)]
        r = {"n": int(len(w)), "start": str(w.index.min().date()), "end": str(w.index.max().date())}
        for name, fl, fv in [("HAR", w["har_log"], w["har_var"]),
                             ("EWMA60", np.log(w["ew60"]), w["ew60"]),
                             ("EWMA94", np.log(w["ew94"]), w["ew94"])]:
            sse = ((w["y"] - fl) ** 2).sum()
            r[f"{name}_R2_CT"] = float(1 - sse / ((w["y"] - w["ybar"]) ** 2).sum())
            r[f"{name}_R2_conv"] = float(1 - sse / ((w["y"] - w["y"].mean()) ** 2).sum())
            r[f"{name}_R2_MZ"] = float(np.corrcoef(w["y"], fl)[0, 1] ** 2)
            r[f"{name}_QLIKE"] = float(qlike(w["y_lvl"], fv).mean())
        for b in ("EWMA60", "EWMA94"):
            fb = w["ew60"] if b == "EWMA60" else w["ew94"]
            r[f"DM_HAR_vs_{b}"] = dm_stat(qlike(w["y_lvl"], w["har_var"]), qlike(w["y_lvl"], fb), lag=h)
        r["PASS"] = bool(r["HAR_R2_CT"] >= 0.40 and r["HAR_QLIKE"] < r["EWMA60_QLIKE"]
                         and r["HAR_QLIKE"] < r["EWMA94_QLIKE"])
        res[wname] = r
    return res


def main():
    fd = sorted(glob.glob(str(ROOT / "data/daily_price_downloads_dax/*1987-12-30*.csv")))[-1]
    fh = sorted(glob.glob(str(ROOT / "data/intraday_price_downloads_dax/*2012-06-14 to 2026-10-23.csv")))[-1]
    d = pd.read_csv(fd, parse_dates=["date"]).set_index("date")
    rv_L = vf.parkinson_rv(d)
    hh = pd.read_csv(fh, parse_dates=["Datetime"]).set_index("Datetime")
    rv_S = vf.hourly_rv(hh["Close"])
    rv_S = rv_S[rv_S > 0]
    L_windows = {"primary_1996+": lambda ix: ix >= "1996-01-02",
                 "sens_excl_1999-01..2004-01": lambda ix: (ix >= "1996-01-02") &
                 ~((ix >= "1999-01-01") & (ix <= "2004-01-31"))}
    S_windows = {"primary_all": lambda ix: ix >= ix.min(),
                 "sub_2020-11+": lambda ix: ix >= "2020-11-02"}
    out = {"files": {"daily": fd, "hourly": fh}, "L": {}, "S": {}}
    for h in (1, 5, 22):
        out["L"][h] = evaluate(rv_L, h, L_windows)
        out["S"][h] = evaluate(rv_S, h, S_windows)
    (OUT / "results.json").write_text(json.dumps(out, indent=1))

    lines = ["# Gate 0.4 results (pre-registration: PREREGISTRATION.md, commit e1972b5)", "",
             "Gate text, quoted before any result:", "", GATE_TEXT, "",
             "Pass rule (pre-registered): Campbell–Thompson OOS-R² (log-RV, h=5) >= 0.40 AND mean QLIKE(HAR) < "
             "QLIKE(EWMA span60) AND < QLIKE(EWMA λ0.94). GARCH(1,1) not run (`arch` not installed).", "",
             f"Inputs: {Path(fd).name} (L, Parkinson), {Path(fh).name} (S, hourly RV)", ""]
    for ser in ("L", "S"):
        for h in (5, 1, 22):
            for wn, r in out[ser][h].items():
                tag = "GATE" if h == 5 else "report only"
                lines.append(f"[{ser} h={h} {wn}] ({tag}) n={r['n']} {r['start']}->{r['end']}"
                             + (f"  => {'PASS' if r['PASS'] else 'FAIL'}" if h == 5 else ""))
                for m in ("HAR", "EWMA60", "EWMA94"):
                    lines.append(f"    {m:7s} R2_CT {r[m+'_R2_CT']:.3f}  R2_conv {r[m+'_R2_conv']:.3f}  "
                                 f"R2_MZ {r[m+'_R2_MZ']:.3f}  QLIKE {r[m+'_QLIKE']:.4f}")
                lines.append(f"    DM t (QLIKE HAR-EWMA60) {r['DM_HAR_vs_EWMA60']:.2f}, "
                             f"(HAR-EWMA94) {r['DM_HAR_vs_EWMA94']:.2f}  [negative = HAR better]")
            lines.append("")
    (OUT / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
