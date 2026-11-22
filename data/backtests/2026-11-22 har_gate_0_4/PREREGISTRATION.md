# Gate 0.4 — HAR-RV forecast evaluation (pre-registration)

Written and committed 2026-11-22 by trading-agent-02 **before any HAR or EWMA forecast was scored**.
Requested by trading-chief (run gate 0.4 "exactly as pre-registered in DATA_STRATEGY_PROPOSAL").

## Gate text (verbatim, `DATA_STRATEGY_PROPOSAL.md` §6.1, row 0.4)

> **HAR-RV-Modul** (`src/pipeline/vol_forecast.py`): RV aus Stundenrenditen, HAR d/w/m, expandierende
> Schätzung, Forecast für 1/5/22 Tage; Vergleich gegen EWMA und GARCH(1,1) | Dukascopy (vorhanden) |
> 1 Tag | **Erfolgskriterium: OOS-R² (log-RV, Woche) ≥ 0,4 und schlägt EWMA (QLIKE)**

The gate text leaves some choices open. They are fixed here, before scoring, and the conservative
reading is taken where there was a choice.

## Series (run separately, per trading-chief)

- **L:** Parkinson daily RV from ^GDAXI H/L (`parkinson_rv`, from 1993-12-14). Primary scoring window:
  decision days **1996-01-02 → last day with a realised target**. Sensitivity (PHASE1_PLAN Amendment 2):
  the same, with decision days 1999-01-01 → 2004-01-31 excluded.
- **S:** hourly RV from the Dukascopy hourly archive (`hourly_rv`, 2012-06-14+). Primary scoring window:
  **every day with a forecast** (first refit after 250 training rows, ~2013-07). Sub-window reported:
  2020-11-02+.

## Forecasters (information through t−1, forecast for the mean RV over t..t+h−1)

- **HAR:** `har_forecast(rv, horizon=h, log=True, min_train=250)`, monthly expanding refit dropping the
  last h rows (as committed in 2775c0e plus the `log_fcst` column).
- **EWMA:** an exponentially weighted mean of the same RV series through t−1, held flat over the horizon.
  Two variants: **span 60** (the D5 baseline definition, DATA_STRATEGY §6) and **λ = 0.94** (RiskMetrics).
  "Schlägt EWMA" is read as **beating both**.
- **GARCH(1,1):** the `arch` package is not installed in `rl_env`. **Not run.** It is "Vergleich" in the
  gate text, not part of the criterion. Reported as an omission.

## Metrics

- **OOS-R² (log-RV)** at h = 5 (the gate) on y = log(mean RV over t..t+4), ŷ_HAR = `log_fcst`, and
  ŷ_EWMA = log(EWMA). **Primary: Campbell–Thompson form**, 1 − Σ(y−ŷ)² / Σ(y−ȳ_t)², where ȳ_t is the
  expanding mean of realised y known at t−1. That is strictly OOS and the stricter benchmark. Also
  reported: the conventional form against the OOS-sample mean, and the Mincer–Zarnowitz R².
- **QLIKE** at h = 5: mean of RV/F − log(RV/F) − 1, with F = `var_fcst` (bias-corrected level) for HAR
  and the EWMA level. Lower is better. Also a Diebold–Mariano t-stat of the loss difference, with a
  Newey–West HAC lag of 5 (overlapping targets).
- h = 1 and h = 22 are **reported, not gated**.

## Pass rule (per series, h = 5, primary window)

**PASS** iff OOS-R² (Campbell–Thompson) ≥ 0.40 **and** mean QLIKE(HAR) < mean QLIKE(EWMA) for **both**
EWMA variants (point estimates). The DM t-stat is reported, not gated, because the gate text says
"schlägt", not "signifikant". L and S each get their own verdict. The L sensitivity result is reported
alongside the primary one. If L passes on the primary window but fails the sensitivity, the result is
labelled "provisional" (Amendment 2 logic).

No tuning of span, horizon, `min_train` or the log choice after scoring. Any deviation goes in an
Amendment section here, with a reason.
