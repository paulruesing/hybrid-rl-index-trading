# ADR-0011: No backbone growth or new architecture family for the direction signal

- **Status:** Accepted (backfilled 2026-11-22)
- **Date:** 2026-07-26 (Transformer verdict #23); re-affirmed 2026-10-24 (DATA_STRATEGY §8.1)
- **Implementation state:** n/a (a "don't"). Production is LSTM-only (`get_predictors_by_type_sorted(architecture='LSTM', …)`
  in `src/workflow.py:175`).

## Context
A bigger LSTM (256×4) scored below chance (#8). The Transformer has no seed-robust directional skill, and
once dropout was controlled, collapse got worse (6/6 fully collapsed, AUC ~0.47, #23). The models are
already 30–1900× overparameterised relative to their training data (#53). The research literature finds
little OOS predictability of index direction (DATA_STRATEGY §3.1).

## Decision
Do not grow the backbone, add a third architecture family (CNN, Transformer revisit) or use zero-shot
foundation models for direction. New information goes into a separate, deliberately simple model
(DATA_STRATEGY Phase 2), not into the LSTM. Raw extra channels in the LSTM are also out (ARCH §7).

## Consequences
- RESEARCH_ROADMAP Phase 4 (4.1 Transformer presets, 4.3 CNN) is effectively closed. The roadmap does not
  say so yet (PROJECT_STATUS C4).
- Revisit only with evidence that capacity, not information, is the bottleneck.

## Evidence
#8, #9, #23, #53; ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §0.3 and §7; TRANSFORMER_SANITY_ASSESSMENT.md;
DATA_STRATEGY_PROPOSAL.md §8 items 1, 3, 4.
