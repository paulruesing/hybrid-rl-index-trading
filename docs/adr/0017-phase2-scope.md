# ADR-0017: Phase 2 scope (multi-index 1× base plus new-information overlays)

- **Status:** Accepted (Paul, 2026-11-29: direction A + B). **Executed as A2 (A + staged B)** under PHASE2_PLAN
  P2-A1..A3 (reviewer R7/R7b/R10/R12).
- **Date:** 2026-11-29
- **Implementation state (2026-11-29):** run done (`data/backtests/2026-11-29 phase2_layerA_B0/RESULTS.txt`, Ledger #81).
  - **Layer A not confirmed** (GA1 fails for A_EW and A_ER), so A\* = D1.
  - **B stopped at B0:** no signal's IC CI excludes 0. The B overlay P&L was never built.
  - **Production unchanged** (ADR-0016's 1× DAX long). `src/pipeline/phase2_basket.py`, `aux_series.py` and the
    `aux_daily` table are research-only. `grep phase2_basket src/workflow.py` → none. Checked 2026-11-29.

## Context
- Phase 1 closed trend, vol-targeting and leverage as edges (#78, #79). Production becomes 1× DAX long
  (ADR-0016).
- #80's diagnostic is the only positive lead: an equal-risk multi-index basket beats the DAX on Sharpe,
  +0.19 [+0.01, +0.37]. That was in local currency, without FX or costs, on a window that has now been seen.
- Paul chose to pursue (A) a broader long base and (B) overlays from new information (VIX/VDAX, rates, US
  overnight).

## Options
- **A. Approve PHASE2_PLAN as written:**
  - Layer A is 1/N or equal-risk over U4 = DAX/S&P 500/FTSE 100/Nikkei 225, in EUR, net of costs,
    1991–2026, with an unseen 1991–98 holdout.
  - Layer B is three gross-exposure-neutral monthly overlays (VRP, rates, US lead) plus a trend control.
  - N = 6, free data, ETF-first products, ~7–9 agent-days, < 30 CPU-min.
  - "US overnight" is a report-only diagnostic.
- **A2. A + staged B (P2-A1, R7):** Layer A as in option A. Layer B starts with stage B0, signal-level
  IC and OOS-R² diagnostics only. An overlay P&L is built only for a signal whose IC CI excludes 0, because
  at IC 0.10 the P&L gate has ~1/3 power. This saves ~1–2 days when B0 is null.
- **B. Layer A only.** B is power-limited: it needs a monthly IC ≳ 0.10 (PHASE2_PLAN §5). Skipping it saves
  ~2 days but leaves Paul's B question open.
- **C. A + B plus DAX-constituent breadth and correlation** (DATA_STRATEGY D7). That adds 3–5 data days plus
  survivorship risk, for a signal that is unverified on the DAX.
- **D. Go straight to a pooled multi-market position policy** (Phase 3a). It is not justified before Layer A
  confirms that the base is worth diversifying.

## Recommendation
**A2 (A + staged B)**, amended after reviewer R7; it was originally A. It tests exactly Paul's two directions with pre-fixed rules, keeps average exposure ≈ 1× so no tail
gain can come from holding less (#78), and costs little. Kill criteria are fixed in PHASE2_PLAN §6, as amended by P2-A1.
An A pass is worded "survives EUR and costs, not contradicted by H0", and A is likelier to fail than to pass (P2-A1.1/.3).

Points Paul should know in advance:
1. **ETFs, not KOs, are the natural 1× vehicle.** Wikifolio tradeability of ETFs and foreign-index KOs is
   unverified (step P2-D5).
2. **A pass does not change production.** Trading other indices needs a separate ADR plus product and
   scraper infrastructure (DATA_STRATEGY §6.4 3b). ADR-0002 (DAX target for predictors) is unaffected.
3. **One contingent ~20 USD data purchase** (EODHD, one month) may be flagged if total-return or FX data
   cannot be sourced free (K-data).
4. **Accept in advance** that "no overlay passes", and "the basket only matches the DAX in EUR terms", are
   legitimate end results that close those questions.

## Consequences
- DATA_STRATEGY §6.3's 8-feature direction classifier is superseded in scope. D7, the overnight-gap
  feature and TSFM are deferred.
- New research-only code (`phase2_basket.py`) and data series (FX, long rates, VIX). There is no live or
  production change.

## Evidence
#77–#80; ADR-0013, ADR-0016; PHASE1_PLAN A1.10, A5, A7; DATA_STRATEGY_PROPOSAL §4, §6.3, §6.4, §8.
