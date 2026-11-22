# ADR-0005: Nested checkpoint selection in walk-forward evaluation

- **Status:** Accepted (backfilled 2026-11-22)
- **Date:** 2026-10-25
- **Implementation state:** research harness, which is the whole scope. `src/pipeline/evaluation.py:644`
  `selection: str = 'nested'`; regression test
  `tests/test_evaluation.py::test_walk_forward_nested_selection_never_sees_scored_window`. Production
  fine-tuning is unaffected. Checked 2026-11-22.

## Context
`walk_forward_validate` picked each fold's best checkpoint on the same window it then scored. For
near-collapsed models this is drift-fitting. The control showed fold-mean/own-target correlation of
0.83–0.94 under the old scheme vs −0.19..0.07 nested (#72). The pre-registered long-history benchmark had
scored implausibly well because of it.

## Decision
Walk-forward checkpoint selection uses an inner slice at the end of each fold's training window
(val-sized, forecast-horizon gap). `selection='same_window'` exists only to reproduce pre-fix results.
`FoldResult.selection` records the scheme (None = pre-fix pickle).

## Consequences
- **Every stitched "OOS" result before 2026-10-25 is optimistic**, and should be read as an upper bound
  unless re-run nested. This includes #63's "positive, inside noise".
- New benchmarks are slightly more expensive (inner selection) and honest by default.

## Evidence
#72, #73; `data/backtests/2026-10-24 long_history_agent_benchmark/LEAK.md`, `results/LEAK_DIAGNOSTIC*.txt`.
