# ADR-0014: Per-direction exposure cap 2.0 in production

- **Status:** Accepted 2026-11-22 by Paul via trading-chief — **option A, cap 2.0**
- **Date:** 2026-11-22
- **Implementation state:** in code, opt-in and **off**. `RLTradingEnv(max_direction_exposure=None)`
  default (`src/pipeline/rl_environments.py:251`), test `tests/test_env_exposure_cap.py`.
  `grep max_direction_exposure src/workflow.py` → no hit. Checked 2026-11-22.

## Decision record (2026-11-22)
Paul accepted **A**: `max_direction_exposure=2.0` in production. It is harm reduction, not a safety claim.
The code change to `src/workflow.py` goes through trading-reviewer. Implementation state is updated when it
ships. It is superseded by Phase 1 sizing if a Phase 1 arm passes its gates (ADR-0013, PHASE1_PLAN.md).

## Context
Uncapped production sizing ruins 4/4 long-history runs (#73). A pre-registered cap test (#74) gave
0 ruins across 28 cells and met the adoption rule (0 ruins, maxDD below legacy). But in the long segment
the drawdowns are still −93.6% / −95.6%, and the second condition is weak when legacy is −100%. With
sizing equalised, timing is established negative vs D4_cap in S.

## Options
- **A. Enable cap 2.0 in `src/workflow.py` now**, as a harm-reduction interim, explicitly *not* as
  "the agent is safe".
- **B. Do not enable.** Rely on ADR-0012 (pause) until Phase 1 delivers a properly risk-targeted arm.
- **C. Enable a stricter cap (1.0).** At cap 1 in L, A − D4 and A − D5 are established negative (#74),
  so this does not fix timing either.

## Recommendation
**A together with ADR-0012-A.** The cap removes the only measured ruin mechanism at almost no cost
(opt-in parameter, already tested), and it protects against the case where recommendations are resumed or
acted on before Phase 1 reports. It must not be read as a fix: the drawdowns stay near-total. If Paul
pauses recommendations (ADR-0012-A) and does not intend to resume before Phase 1, B is also defensible.
The change goes through trading-reviewer before it touches `workflow.py`.

## Consequences
- Production sizing differs from all pre-#74 benchmarks, which is fine because none of them is a live claim.
- Superseded by Phase 1's vol-targeted sizing if ADR-0013 is accepted and Phase 1 passes.

## Evidence
#73, #74; `data/backtests/2026-10-25 exposure_cap/` (PREREGISTRATION, WRITEUP.md, CAP_RESULTS.txt).
