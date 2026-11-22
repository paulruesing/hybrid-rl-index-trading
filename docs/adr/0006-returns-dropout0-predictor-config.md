# ADR-0006: Predictor configuration `input_representation='returns'`, `dropout=0.0`

- **Status:** Accepted (backfilled 2026-11-22)
- **Date:** validated 2026-07-09 (#1), adopted in production 2026-07-26 (#21)
- **Implementation state:** in production per #21/#24 (config plus the checkpoint-metadata restore fix in
  `predictors.py`'s `lstm_model` setter). **Caveat:** the production checkpoints are now 42+ days old
  (newest 2026-10-11) because `fine_tune_predictors` has been failing (#75). Checked 2026-11-22.

## Context
The production default `ratio`/`dropout=0.3` collapses LSTMs to the up-bias far more often than
`returns`/`dropout=0` at the same geometry (#1). The finding was lost for two weeks. That loss is why
`FINDINGS_LEDGER.md` exists. When it was deployed, a setter bug silently restored dropout on every
checkpoint load (#21).

## Decision
All LSTM presets train and fine-tune with `returns` and `dropout=0.0`. Checkpoints must round-trip these
settings (and `use_volume_feature`, #24).

## Consequences
- Reduces collapse but does not remove it: still 15–67% of folds (#63, #71). Not sufficient on its own for
  a timing signal.
- Any benchmark on `ratio`/`0.3` checkpoints (#11–#19) is stale for config questions.

## Evidence
#1, #2, #18, #20, #21, #24; INSIGHT_ACTION_LOG.md §0.1; STAGE_C_WALK_FORWARD_AGENDA.md.
