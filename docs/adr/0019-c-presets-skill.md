# ADR-0019: Do the c presets carry skill; what to do with them

- **Status:** Accepted (Paul, 2026-12-06): **B**, drop c1/c2 from the research signal at a dated cutover; c keeps training and logging as a shadow record.
- **Date:** 2026-11-29
- **Implementation state:** B is merged to main (0a65587, 2026-12-06, R24 PASS-WITH-FIXES); live after the next production restart. Checked 2026-12-06 by grep:
  - Preset split in code: `SHADOW_PRESETS = ("c1", "c2")` (`src/pipeline/research_cutover.py:12`); `_live_presets()` is the configured presets minus these (`src/workflow.py:167`), so no edit of `input/env_configuration.txt` is needed. That file still has `predictors_to_include --- c1, c2, d1, d2, d3` (line 1).
  - Shadow record: `log_shadow_predictions()` (`src/workflow.py:833`) is called from `predict_and_trade` (`:1419`) and appends to `live_predictions.csv`; `fine_tune_predictors` still trains c; the seed-lineage refresh skips it (`:923`).
  - Marker and column: `note_research_cutover(...)` (`src/workflow.py:861`) writes `research_signal_cutover.json` once; `research_signal_log.csv` gets a `presets` column.
  - Tests: `tests/test_adr0019_drop_c.py`; smoke check c6b.
  - **Consequence, accepted:** from the cutover a missing or stale c checkpoint is no longer reported: not by the staleness tag, the startup hold or the dashboard model check (they use the research presets). The shadow logger prints one `[shadow skipped]` line a day (`shadow_skip_note`, `src/pipeline/research_cutover.py`) when c1/c2 have no checkpoint, a stale one (> `MODEL_MAX_AGE_DAYS`) or an unfillable window.
  - Dashboard: the member list comes from `research_signal_cutover.json` (else the newest `presets` cell, else the config), so Heute and Modelle count d1-d3 and show c as "Schattenprotokoll"; the Performance hit-rate tile excludes c and reports it separately; c drift alerts are labelled "(Schatten)"; `describe_predictors_to_include` says c is shadow-only.
  - Unchanged on this branch: c/d use `cd_price_definition='interpolated_intraday'` (`src/workflow.py:157`); the base-member collapse check, per-member PSR and `c_effective` (agent-01's R16) are on main (`src/pipeline/seed_lineages.py:88`, `:183`, `:268`); production sizing does not use c (ADR-0016).

## Context
The c presets (c1: SR840 RW15 FH3; c2: SR840 RW40 FH5) are daily-cadence LSTMs on the interpolated 16:00 sample of the hourly archive (2012+). They run at the best-known config: `returns`, dropout 0 (ADR-0006, Ledger #1/#2), with no volume (#9: volume rejected for c).

The research signal equal-weights the potentials of c1, c2, d1, d2 and d3.

Evidence that c carries no usable directional skill:
- **#1 / #18, the best-known config:** collapse is reduced but still high. c1 collapsed 5/8 folds and c2 7/8 (#1); c1 collapsed 19/32 (#18). Over the same runs d3 improved to dir_auc 0.636.
- **#73, leak-free nested selection:** c collapse was 43–58% of folds. The fold-mean correlation with c's own target was only 0.01–0.11. The timing test was null.
- **#82 / R15, the paired old-vs-as-of test:**
  - c collapses in 62–88% of walk-forward folds in both definitions (O 67–71%, N 79–88%).
  - c dir_auc is ≈ 0.50 in every arm (c1 O 0.500, N 0.488); c2 gives the same result.
  - c is "untestable"; the price-definition question is closed until collapse is fixed.
- **D1, live checkpoints on the current validation split:**
  - Live c1 (11-23) has PSR 0.106, just above the 0.1 cut. Its runner-up (11-22) has PSR 0.073, which is collapsed.
  - Live c2 (11-22) has PSR 0.321.
  - For comparison, d1/d2/d3 have PSR 0.17 / 0.20 / 0.42.
  - By prediction-std amplitude, c is about 22% of the averaged potential: c1 about 5%, c2 about 18%.
  - Whether c passes on a given day is a training-draw outcome. The walk-forward rates above say most draws collapse.

**Reading.** Across three independent evaluations at the best-known config, c is either near-constant or, when it varies, at chance. The live signal is therefore about 78% d plus about 22% c, and on this evidence the c part is noise. That share dilutes d and cannot add to it.

The question this ADR does not answer is whether *some* daily-horizon model could have skill. That would need a different target or horizon, not a better c checkpoint.

## Options
- **A. Keep as is, flagged (R16).**
  - Collapsed c members are excluded day by day. Days with no c member left run d-only, and the row is marked.
  - Cost: 0 beyond R16.
  - Downside: on non-collapsed days c still enters with about 0.50 AUC. The research signal keeps a known noise component, and its definition changes from day to day with training draws.
- **B. Drop c from the research signal from a dated cutover, keeping the series intact.**
  - Mechanics:
    - Set `predictors_to_include` to `d1, d2, d3` effective on the first scheduled run after R16 merges.
    - Write a dated marker as a one-time JSON file (`research_signal_cutover.json`), modelled on `note_ensemble_series_start` (`seed_lineages.py:190`, which marks only the ensemble start for `live_predictions.csv`). Also add a `presets` column to `research_signal_log.csv`, so each row says whether it is c+d or d.
    - Keep the log in the same file; do not restart it.
  - c1/c2 keep being fine-tuned and their predictions keep being logged to `live_predictions.csv` as a shadow. This gives a free forward record of c, and it can be stopped later to save fine-tune time.
  - Cost: one config line plus the marker, about 0.5 agent-day including the test. It needs reviewer gating, because `input/env_configuration.txt` is runtime config.
- **C. A research block to fix or retarget c, with a pre-registered gate.**
  - Candidate retargets, fixed before any run:
    1. A c-on-as-of-daily-close variant at a longer horizon (FH 5 and 10 trading days).
    2. A sign or volatility-scaled target instead of a price ratio.
  - Harness: nested walk-forward (ADR-0005), 8 folds × 182 days, 3 seeds, at the current config.
  - **Gate** (all must hold, otherwise go to B):
    1. Collapse ≤ 25% of folds.
    2. Seed-ensembled pooled dir_auc 95% CI lower bound > 0.50.
    3. Agent-level gain over the d-only signal at equal risk (ADR-0010).
  - Cost: about 1–2 agent-weeks of compute and review.
  - Honest expectation: likely "not established". ADR-0018 shows the binding limit is statistical power, and ADR-0011 rules out architecture growth for direction.

## Recommendation
**B now. C only if Paul later wants a daily-horizon model, as a fresh pre-registration under ADR-0018's rules.**
- Three evaluations agree that c is at chance, and keeping c only adds noise and daily variation to a research series whose value is a clean forward record.
- B keeps the history intact through the dated marker, and the c shadow log keeps forward evidence accruing at no cost.
- A is acceptable only as a holding state until B's cutover lands. R16's flagging stays useful either way, as a guard for d.

## Consequences
- The research signal becomes d-only (d1–d3) from the cutover date. Comparisons across the cutover must use the marker.
- The c price-definition question (#82, ADR-0004 for c) stays closed. It reopens only through a C-type pre-registration.
- Production (ADR-0016) is unaffected.

## Evidence
Ledger #1, #2, #4, #9, #18, #73, #82; `data/backtests/2026-11-29 cd_asof_paired/RESULTS.txt` (R15); D1 diagnosis 2026-11-29 (trading-agent-02, scratchpad `d1diag/psr.py`, not committed); ADR-0004, -0005, -0006, -0010, -0011, -0016, -0018.
