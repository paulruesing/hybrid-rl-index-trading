# ADR-0012: Pause or disclaim live trade recommendations

- **Status:** Accepted 2026-11-22 by Paul via trading-chief — **option B (disclaim)**: recommendations stay on, marked with a "DEVELOPMENT" flag
- **Date:** 2026-11-22 (open since 2026-10-25)
- **Implementation state:** not implemented. `predict_and_trade` would send unqualified recommendations
  on its next successful run. Checked 2026-11-22.

## Decision record (2026-11-22)
Paul chose **B**, not the recommended A: recommendations stay on, and every trade message carries a
"DEVELOPMENT" flag. agent-01 implements it, gated by trading-reviewer. Paired with ADR-0014 (cap 2.0), this
covers the risk that made A the recommendation. Implementation state is updated when the flag ships.

## Context
The production agent configuration as it runs today:
- has no timing value against buy-and-hold over 30 years (#63, #73);
- ruins in 4/4 long-horizon runs because of env sizing (#73);
- has timing that is established *negative* against a capped constant long in 2020–26 (#74).

Recommendations have not been sent since 08-26 only because production is broken (#75), not by
decision. Once ops are repaired (PROJECT_STATUS block 2), they resume automatically. Paul has executed
0 of 17 (#73).

## Options
- **A. Pause:** `predict_and_trade` keeps computing and logging predictions (the live track record and
  drift monitor still accrue) but sends no trade action. Status and health messages continue.
- **B. Disclaim:** keep sending, prefixed with a fixed line such as "Research signal — no demonstrated
  edge vs buy-and-hold (Ledger #73/#74). Not a trade instruction." The action also shows the D4/D5
  baseline action next to it.
- **C. Status quo:** send as before.

## Recommendation
**A (pause)**, until ADR-0013's Phase 1 reports or ADR-0014 is in place, whichever comes first.
Logging continues, so nothing is lost for evaluation. B is acceptable if Paul wants the daily touchpoint.
C is not recommended: it presents a known ruin-prone configuration as advice.

## Consequences
- A: no actionable message until Phase 1. Monitoring value stays intact. About 1 h to implement (a config
  flag), reviewed by trading-reviewer.
- Revisit when Phase 1 produces an accepted risk-controlled arm.

## Evidence
#63, #73, #74, #75; PROJECT_STATUS_2026-11.md §1 and the "Agent / sizing" scorecard row.
