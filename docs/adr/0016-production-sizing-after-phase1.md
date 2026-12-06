# ADR-0016: Production sizing after Phase 1 (D4_cap is dominated by 1× buy-and-hold)

- **Status:** Accepted (Paul, 2026-11-29): **B**. The displayed production recommendation is 1× long. The LSTM agent keeps running as a
  research signal (logged and shown, not the recommendation), and it uses the best-known predictor config
  from earlier research (ADR-0006, ADR-0005, FINDINGS_LEDGER).
- **Keep-list (Paul, 2026-12-06):** the plan manages the WHOLE portfolio: positions other than the chosen 1× long are recommended for sale (current behaviour, no keep-list). Paul considers 1× long a placeholder without an edge and asked for a better strategy concept (Phase 3).
- **Date:** 2026-11-22
- **Implementation state (2026-11-29):** merged to main 2026-11-29 (R8/R9 PASS); live after the next production restart. `src/pipeline/production_sizing.py`
  (`one_x_long_plan`) computes the 1x long trades; `workflow.predict_and_trade` sends them as the recommendation
  (`trade_log.csv`, tagged `[DEVELOPMENT]`) and logs/shows the LSTM agent as "Forschungssignal"
  (`research_signal_log.csv`, Telegram, dashboard Heute). Verified by `grep -n one_x_long_plan src/workflow.py` and
  `tests/test_production_sizing.py`. The research signal uses the live checkpoints; see the agent-01 config check
  (gaps listed, none silently changed). Seed ensemble (research signal only, branch `feat/research-signal-best-config`): predictor
  names in `live_predictions.csv` get a `+Nseed` suffix from the first live ensemble day, recorded once in
  `data/prediction_tracking/ensemble_series_start.json`; the monthly drift check compares a different model series from that date
  (do not pool the windows before and after it).

## Context
Phase 1 (PHASE1_PLAN A1-A6, Ledger #78/#79) found no candidate that passes its pre-registered gates, so the
plan's rule falls back to D4_cap, the status quo (A1.2). But the same run shows D4_cap is **worse than plain
1× buy-and-hold (D1) on every long-history measure**: CAGR 5.4% vs 8.2%, Sharpe 0.29 vs 0.41, maxDD −95.9% vs
−72.7%, monthly CVaR −27.4% vs −13.9% (1996-2026). The fallback was never gated itself. In practice, the
"status quo" is a 2× long whose extra leverage pays financing and volatility drag without return. The
agent's timing on top of it is established negative (#74).

## Options
- **A. Keep D4_cap** (status quo, ADR-0014).
- **B. Production sizing = 1× long (D1)**, with recommendations still flagged DEVELOPMENT (ADR-0012). This is
  the simplest arm, not dominated by anything tested.
- **C. 1× long plus the trend filter T** as an explicitly *risk* tool. It is not a gate pass: its CVaR gain
  equals that of simply holding ~0.75× (#78).
- **D. Static ~0.75× long** (fraction in cash). That is #78's matched benchmark: same tail profile as T,
  no trading.

## Recommendation
**B**, with D as the variant if Paul wants lower drawdown and accepts lower return. Both follow directly from
the measured numbers, need no new model, and are trivially implementable with the existing 1× KO bucket.
Neither is an edge claim. Further direction or edge work is evaluated as an overlay on the chosen base
(A1.10). Decide before enabling ADR-0014's cap as the "production" configuration.

## Consequences
- B/D drop leverage, and with it the KO and ruin risk documented in #73/#74.
- Live recommendations become largely "hold". The research value of the live log shifts to tracking.

## Evidence
#73, #74, #78, #79; `data/backtests/2026-11-22 phase1_arms/RESULTS.txt`; PHASE1_PLAN.md A1.2, A1.10.
