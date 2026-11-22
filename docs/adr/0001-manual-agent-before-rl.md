# ADR-0001: Manual threshold agent before RL; RL training gated

- **Status:** Accepted (backfilled 2026-11-22)
- **Date:** 2026-07 (RESEARCH_ROADMAP "Deferred Buckets"), re-affirmed 2026-10-24 (DATA_STRATEGY §8.10)
- **Implementation state:** in production as a non-RL agent. `src/workflow.py` uses `MultiProductAgent`,
  and there is no DQN/PPO call (`grep -n -i 'DQN\|PPO' src/workflow.py` → none). Checked 2026-11-22.

## Context
The original design (README) ends with trained DQN/PPO agents. An RL agent can only learn what its
observation carries. The observation is predictor potentials, and those are collapsed to the up-bias in
most folds (#63, #71, #73).

## Decision
Decisions are made by the threshold-based `MultiProductAgent`. RL training (DQN/PPO) is not started until
(a) the manual agent is shown to work and (b) the DATA_STRATEGY Phase 2 gate passes: Brier skill > 0 and
an agent-level gain, both with CI. `rl-training-auditor` stays a placeholder until then.

## Consequences
- RL compute and complexity are avoided while the signal has no information. "An RL agent on a signal
  without information learns the drift, only more expensively" (DATA_STRATEGY §8.10).
- The env stays Gymnasium-compatible, so RL remains a drop-in later.
- README's "RL agent under development" overstates the status (PROJECT_STATUS C10).
- Revisit when the Phase 2 gate passes.

## Evidence
RESEARCH_ROADMAP.md "Deferred Buckets → RL Agent & Reward Shaping"; DATA_STRATEGY_PROPOSAL.md §8 item 10;
AGENTS_PLAN.md (`rl-training-auditor` placeholder); #54, #63, #73.
