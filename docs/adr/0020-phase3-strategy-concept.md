# ADR-0020: Phase 3 strategy concept (from placeholder 1× long to a right to play)

- **Status:** Proposed (trading-agent-02, 2026-12-06; revised after R23 PASS-WITH-FIXES) for Paul via trading-chief.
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

The concept doc defines a *right to play* (§2). Every gate is measured against one reference, D1-in-wikifolio:
- a pre-registered pass, with the two-sided 95% lower bound > 0;
- net CAGR uplift ≥ +1.0 pp/yr, which also covers the 0.9 pp/yr gap to a direct ETF;
- ΔSharpe ≥ +0.10;
- maxDD no worse by more than 3 pp;
- beating a constant-exposure control;
- a positive net uplift on 2007+;
- a 12-month forward *sanity check*.

It scores 11 candidates (§3). Two inputs were open; **Paul answered them on 2026-12-10** (relayed by trading-chief):
- **No ETFs.** The wikifolio is a trend-following fund; it sticks to leverage products. These may be on indices and
  other underlyings, not only the DAX.
- **Zero per-trade fee.** The only costs are the products' indirect costs: spread, KO financing and premium.

So option C is withdrawn, and A must be re-specified with a KO base and with no commission. Cross-asset TSMOM was
dropped for "few ETFs" (§3); with KOs on other underlyings allowed, it needs a fresh score (product availability and
price history). The §3 cost tables and break-even δ still contain the commission and the ETF leg until they are revised.

KO spreads are now persisted per scrape (`data/scrape_tracking/product_spreads.csv`, Postgres `ko_spreads`, merged
a95cba2) and replace the assumed spreads in the revision.

## Options
- **C. ETF base** (§3 C5). **Withdrawn 2026-12-10:** the universe has no ETFs (Paul).
- **A. One pre-registered test of turn-of-month timing (C1)** (§4).
  - Rule: ETF base; on days −1..+3, switch w = 1/(L−1) into a DAX KO with L = 4 (3–5), giving 2× total exposure.
    Both legs are traded per switch. Financing runs ≈ 6 calendar days per window.
  - Base cost 3.6 pp/yr (2.0 without commission). Break-even δ is 0.125 for +1 pp CAGR and 0.174 for +0.10 Sharpe
    (0.084 / 0.133 without commission).
  - Gates:
    - G1: signal, N = 1.
    - G2: net economics, including vs a constant 1.19× control.
    - G3: positive on 2007+.
    - G4: paired 17:00-minus-close per switch.
  - Report-only: a random-window placebo, a no-KO "1× on TOM, 0.75× otherwise" arm and the Etula T−3 window.
  - **Honest joint odds of G1 + G2: about 10–20%.**
  - Cost: about 1 agent-day, run only after the commission, universe and spreads are settled.
- **B. VDAX²/VRP forward log** (§6). Pre-registration and logger spec are frozen. Power 7–15% at 60 months.
- **D. Basket base as a risk preference** (ADR-0018 D). Not an edge.
- **E. Stop:** keep the placeholder, or advise D1_direct outside the wikifolio.

## Recommendation
*(2026-12-10: C is withdrawn and A's inputs are now settled; this recommendation is pending a revision by trading-agent-02: A re-specified with a KO base, the cost table without commission and with measured spreads, and a fresh score for cross-asset trend on KOs.)*

**C first, if the universe allows it; then A once its inputs are settled; plus B.**
- C is the only certain improvement.
- A is the one edge test worth running. It is cheap (≈1 agent-day), but **the odds that it earns a right to play are
  low (≈10–20%)**. The likeliest outcome is "the effect is real but doesn't pay our costs".
- B is nearly free.
- D stays Paul's call.

If A fails, no tested edge exists for this wrapper. The honest choices are then E, or C + D as a risk preference.

Not worth testing (§3): Kelly and drawdown control, permanent leverage, overnight effects (not implementable at
17:00), pre-holiday, options expiry and cross-asset TSMOM.

## Consequences
- If accepted, the sequence is:
  - a production ADR for C, if ETFs are allowed;
  - spreads persisted and Paul's answers recorded;
  - then a PHASE3_PLAN for A, frozen before data is read;
  - agent-01 builds the VDAX logger after reviewer PASS.
- ADR-0018 is answered by this: B is folded in, and A/D are reframed. trading-chief updates its status.
- The right-to-play bar (§2) becomes the standing adoption bar for any future strategy.

## Evidence
`PHASE3_CONCEPT.md`; Ledger #63, #73, #74, #77–#82; ADR-0016–0019; P2-D5 (`data/data_quality/2026-11-29_phase2_sources_products.md`).
