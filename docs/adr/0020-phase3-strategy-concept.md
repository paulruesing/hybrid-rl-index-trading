# ADR-0020: Phase 3 strategy concept (from placeholder 1× long to a right to play)

- **Status:** Proposed (trading-agent-02, 2026-12-06) for Paul via trading-chief. The reviewer challenges it first.
- **Date:** 2026-12-06
- **Implementation state:** nothing implemented. Checked 2026-12-06 on origin/main 5dcb22c:
  - There is no TOM, Halloween or VDAX-forward code or result: `grep -rni "turn_of_month|halloween|vdax_forward"` over src/,
    tests/ and data/backtests/ returns nothing.
  - Production 1× long is a KO certificate: `production_sizing.one_x_long_plan` picks a KOCertificateSet ISIN.

## Context
Paul calls the 1× long a placeholder with no right to play. Inside the wikifolio it trails an investor's direct ETF
by about 0.9 pp/yr (the 0.95% fee). Phases 1–2 failed for three reasons (PHASE3_CONCEPT §1):
- **No signal** in every predictive model: LSTM, c presets, trend, vol timing, rates, US lead.
- **Costs** for permanent leverage.
- **Power** for the multi-index basket and VRP.

The concept doc defines a *right to play* (§2):
- a pre-registered statistical pass;
- net CAGR ≥ D1_direct (≥ +1.0 pp/yr over D1 in the wikifolio);
- Sharpe ≥ D1_direct + 0.10;
- maxDD no worse than D1 by more than 3 pp;
- stability in both halves of the history;
- 12 months of paper forward.

It scores 10 candidates (§3).

## Options
- **A. Phase 3 = turn-of-month leverage timing (C1), pre-registered** (§4).
  - The rule is fixed from the literature: 2× on days −1..+3, otherwise 1× ETF.
  - Gates: G1 signal (N = 1, year-block bootstrap), G2 net economics, G3 halves, G4 17:00 execution.
  - Power: 0.61 at δ = 0.10%/day (MDE 0.126).
  - Kill: G1 fail closes TOM for good.
  - Cost: about 2–3 agent-days. The data is untouched for this hypothesis.
- **B. VDAX²/VRP forward log only** (ADR-0018 B, §6).
  - Pre-registration and logger spec are frozen here.
  - Power is 7–15% at 60 months, so it cannot clear the bar alone.
- **C. Base hygiene:** hold the 1× base as an ETF instead of a KO (§5). This is a cost fix, not an edge, and needs its own production ADR.
- **D. Basket base as a risk preference** (ADR-0018 D). Not an edge.
- **E. Stop:** accept that no candidate is worth testing and keep the placeholder.

## Recommendation
**A + B + C.**
- A is the only candidate with a strong prior, untested data, a cheap implementation and adequate power.
- B costs almost nothing once built.
- C removes a cost that every arm pays.
- D stays Paul's risk-preference call.
- E is premature while A is untested.

The concept doc spells out why the rest fail (§3):
- Kelly and drawdown control, permanent leverage, overnight effects (not implementable at 17:00), pre-holiday,
  options expiry and cross-asset TSMOM are **not** worth testing.

Honest odds: about 40–60% that A's G1 passes if the effect survives on the DAX at all. G2 needs a larger effect.
If A fails, the conclusion is that no tested edge exists for this wrapper. The rational options then are D1_direct
outside the wikifolio, or a basket base as a risk choice.

## Consequences
- If accepted: a PHASE3_PLAN for A is written and frozen before data is read. Agent-01 builds the VDAX logger after reviewer PASS.
- ADR-0018 is answered by this: B is folded in, and A/D are reframed. trading-chief updates its status.
- The right-to-play bar (§2) becomes the standing adoption bar for any future strategy.

## Evidence
`PHASE3_CONCEPT.md`; Ledger #63, #73, #74, #77–#82; ADR-0016–0019; P2-D5 (`data/data_quality/2026-11-29_phase2_sources_products.md`).
