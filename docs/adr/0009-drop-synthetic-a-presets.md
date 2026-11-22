# ADR-0009: Drop the synthetic 15-minute a-presets

- **Status:** Accepted (backfilled 2026-11-22; RESEARCH_ROADMAP decision D3)
- **Date:** 2026-07 ("Decisions Made (post Fable review)")
- **Implementation state:** in production. The live presets are b1/b2/c1/c2/d1/d2/d3 only; no a-preset
  checkpoint exists under `data/saved_models/lstm/`. Checked 2026-11-22.

## Context
The a-presets (15 min) trained on data synthetically interpolated from daily prices. No real 15-min
source existed.

## Decision
Remove a-presets from `preset_type_dict`, `PredictorManager` and `workflow.py`. Revisit only if a genuine
15-min source appears.

## Consequences
- No training on invented data at the shortest horizon.
- **Partial-implementation lesson:** the same roadmap sentence also covered the synthetic b/60-min series,
  which was not revisited until later (CLAUDE.md, 2026-07-21). It was resolved by real Dukascopy hourly
  data (ADR-0003, #57).
- Dukascopy could supply real 15-min data, but DATA_STRATEGY §8.6 rules out sub-hourly direction inputs,
  so this stays closed.

## Evidence
RESEARCH_ROADMAP.md "Decisions Made" (D3 bullet) and "Decision Issues" D3; CLAUDE.md documentation-discipline
section; #57; DATA_STRATEGY_PROPOSAL.md §8.6.
