# ADR-0013: Approve DATA_STRATEGY Phase 0 remainder and Phase 1 (risk, not direction)

- **Status:** Accepted 2026-11-22 by Paul via trading-chief — **option A, amended** (see Decision record). Bundles DATA_STRATEGY §10 E1, E2, E3 and E5.
- **Date:** 2026-11-22 (proposal dated 2026-10-24)
- **Implementation state:** Phase 0 partially done. 0.1 stride done (#64) but the crash loop recurred
  (#75); 0.2 Dukascopy primary in code (#66); 0.3 baselines done (#73/#74). Not done: **0.4 HAR-RV** (no
  `vol_forecast.py`), **0.5 backfill** beyond ^GDAXI, **0.6** d-volume. Phase 1 not started. Checked 2026-11-22.

## Decision record (2026-11-22)
Paul approved Phase 0/1 with two amendments:
1. The target is a **long-overweight base with vol-targeted leverage**, and **leverage 0 (flat/cash) must
   be an allowed state**. The original A-VS clip(·, 1, 5) floor of 1 is therefore lifted to allow 0.
2. The candidate set is **not limited to the current LSTM agent**. In Paul's words, in substance: "aim
   high, but be honest and diligent. If we need better data we get it, a more sophisticated approach we
   conceptualise it, more products we trade them. Simple deterministic momentum strategies work for
   others; don't cling to the current architecture." Time-series momentum/trend candidates are in scope.
   The pre-registered plan is `PHASE1_PLAN.md`.

The "≤ 30 $/month" data cap of DATA_STRATEGY §8.5 is relaxed by this statement for data shown to be
necessary. Each purchase still needs a stated need (PHASE1_PLAN §2).

## Context
Index direction is barely predictable (OOS R² ≈ 0–1%), while volatility is: a simple HAR model has OOS
R² ≈ 0.50 on our own DAX data (DATA_STRATEGY §2.2). Our direction predictors collapse in 15–67% of folds.
The agent's timing adds nothing or subtracts value (#73/#74). Its losses come from sizing (ruin, then
−94/−96% drawdowns even when capped).

## Options
- **A. Approve as proposed.** Phase 0.4/0.5 (2–3 days), then Phase 1: arms D5 (HAR vol-targeted long),
  A-VS (agent direction with HAR-sized leverage) and A-KO (knock-out distance rule). Evaluated on
  1995–2026 OOS with a daily env mode, under ADR-0010. "Trade D5" is accepted in advance as a legitimate
  end result (E5).
- **B. Approve Phase 0 only**, and decide on Phase 1 after HAR's 0.4 gate.
- **C. Reject; keep working on direction** (predictor anti-collapse first).

## Recommendation
**A.** It is the only direction consistent with #73/#74. It reuses existing infra (nested harness,
synthetic KO set from 1987, `max_direction_exposure`). Paired with the 0.4 gate, it costs little if HAR
fails. Add one condition to the Phase 1 pre-registration: **maxDD in the long segment better than −50%**.
#74 showed that "maxDD below legacy" is meaningless when legacy is −100%. Direction work (C) continues as
research in parallel (PROJECT_STATUS block 5) but gates nothing.

## Consequences
- The success criterion changes from "predict direction better" to "better risk-adjusted result than B&H
  at equal leverage/vol over ≥ 25 years OOS" (E1).
- In a 2020–26-like bull market, vol-sizing can lower raw returns. This is why the long window is mandatory.
- Total effort: ~2–3 weeks (DATA_STRATEGY §6.2; the daily env mode is the 3–5-day item).

## Evidence
#54, #63, #65, #71, #73, #74; DATA_STRATEGY_PROPOSAL.md §1, §2.2, §6.1, §6.2, §10.
