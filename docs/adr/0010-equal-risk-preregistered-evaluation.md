# ADR-0010: Pre-registered evaluation against equal-risk baselines

- **Status:** Accepted in practice (backfilled 2026-11-22). It has been applied in #73/#74. A formal
  owner sign-off on DATA_STRATEGY E1 ("change the success measure") is **not recorded** in any doc. If
  Paul disagrees, he should reject it by number.
- **Date:** 2026-08-10 (noise hurdle, #54); 2026-10-24 (baselines, DATA_STRATEGY §6)
- **Implementation state:** research harness only. `holdout_protocol.py` (`deflated_sharpe_hurdle`,
  chronological split). The D1–D5 baselines live in per-run scripts under `data/backtests/<run>/scripts/`,
  not in `src/` (PROJECT_STATUS scorecard). Checked 2026-11-22.

## Context
The two "landmark" gate passes (#25, #27) turned out to be consistent with pure noise: the winning Sharpe
0.244 is below the 0.2546 expected from 72 noise configs (#54). Comparing against 1× buy-and-hold also
confused timing skill with "more leverage in a bull market" (#63).

## Decision
Every agent-level claim:
1. is pre-registered (arms, metrics, adoption rule) before any result, with `n_configs_evaluated` reported;
2. uses nested walk-forward (ADR-0005), paired and block bootstrap, and 2 seeds;
3. is compared with **D1** 1× B&H, **D3** B&H at the arm's average leverage, **D4** always-long top tier,
   and **D5** vol-targeted B&H. Results report the noise hurdle SE·√(2 ln N) next to the measurement.
4. goes through `experiment-validity-auditor` before it enters the ledger.

## Consequences
- This produced the honest negatives in #73/#74. Under it, "trade D5" is an allowed and possibly final
  outcome (DATA_STRATEGY E5).
- Decision-layer grid searches are effectively barred until Phase 1 (DATA_STRATEGY §8.9).
- Baseline code should move into `src/` so it is not copied per run (PROJECT_STATUS plan block 3).

## Evidence
#50, #54, #63, #72, #73, #74; DATA_STRATEGY_PROPOSAL.md §6 and §10 E1/E5; AGENTS_PLAN.md §3.
