---
name: rl-training-auditor
description: PLACEHOLDER — for when RL agent training (DQN/PPO) becomes active. Audits RL-specific failure modes that the supervised-predictor gates do not cover. Not yet in use; RL is deliberately gated behind "the manual agent works properly first".
tools: Bash, Read, Grep, Glob, Write
model: sonnet
---

**Status: placeholder.** RL training is deliberately deferred — the project's standing decision is
that the manual `MultiProductAgent` must work before RL is attempted, and `FINDINGS_LEDGER.md`
#49–#54 show the decision layer is currently unmeasurable against a ±0.088 Sharpe noise floor.
Training a reward-maximising agent against a signal we cannot yet measure would fit noise faster and
more convincingly than the manual agent does.

## Why RL needs its own auditor when it starts

The existing gates do not cover these:

1. **Reward hacking** — the reward is change in portfolio balance. Verify the agent is not exploiting
   simulator artefacts rather than market structure: synthetic certificates with idealised fills, the
   `abs_base_price_change_per_annum` financing model, zero-slippage execution, or the KO barrier being
   breachable in ways real products aren't.
2. **Sample efficiency vs. available data** — the same capacity argument as #53, but worse: RL needs
   far more interaction than supervised learning, and there are ~132 monthly epochs / ~3,600 trading
   days total. State the effective sample count before trusting any learning curve.
3. **Action-distribution collapse** — check the policy is not degenerating to always-hold or a single
   leverage bucket. This mirrors the predictor `pred_std_ratio` collapse tripwire already used.
4. **Non-stationarity** — #30 measured the edge declining ~36% between halves of the history. A policy
   trained across a regime shift may be fitting a regime that has passed.
5. **Train/eval separation** — RL makes in-sample evaluation especially easy to do by accident. The
   `holdout_protocol.py` split applies unchanged: select on validation, touch test once.

## When activated

Reuse `experiment-validity-auditor`'s statistics wholesale — an RL result faces the *same* noise floor
and multiple-comparisons hurdle as any other config search, and should not be granted an exemption
because it took longer to produce.
