# Deploy / restart runbook (workflow process)

Written 2026-11-22 (FINDINGS_LEDGER #75). Nothing here restarts anything by itself; every step that touches
the live process needs Paul's approval relayed by trading-chief.

## 0. Why order matters: checkpoint age

`workflow.py` loads only LSTM checkpoints younger than **30 days** (`not_older_than_n_days=30`); the weekly
`fine_tune_predictors` (Mon 18:30) looks at the last **60 days**, then reloads with 10. The checkpoint date is
the first 10 characters of the file name.

Verified 2026-11-22 against `data/saved_models`: newest checkpoint is 2026-10-11 (28 files).
- 30-day filter: **0/28** load. Any restart since 2026-11-10 loads zero predictors.
- 60-day filter: 7/28 (the 2026-10-11 set). Fine-tuning can still start from these **until 2026-12-10**;
  after that it finds nothing to fine-tune from and needs a from-scratch retrain.
- The running process (PID started 2026-10-24) is unaffected: it loaded predictors at start. It is also not
  running `fine_tune_predictors` (see #75: scheduler slots lost to sleep), which is why checkpoints went stale.

With the startup guard (`hold_until_predictors_available`), a restart in this state no longer crash-loops:
it sends one Telegram alert ("STARTUP BLOCKED ...", repeated every 24 h), stays alive and re-checks hourly.
It does NOT trade, schedule, or serve the chatbot while holding, since that all starts after env construction.

## 1. Before any restart

1. `ls -t data/saved_models/**/*.pt | head -3`: newest checkpoint must be < 30 days old. If not, fine-tune first
   (step 2), **do not restart**.
2. Fine-tune in a SEPARATE process, not through the workflow process: `fine_tune_predictors()` in
   `src/workflow.py` is only reachable by importing that module, which holds in the guard when checkpoints are
   stale. **Open gap: there is no standalone entry point yet** (needs the `data_manager` / `PredictorManager`
   setup from workflow.py lines ~100-155 factored into a small script). Until then fine-tune from a notebook that
   builds the same `StockPriceDataManager` and calls `PredictorManager.fine_tune_predictors(architectures_to_finetune=['LSTM'], types_to_finetune=<presets>, ...)`.
3. Re-run step 1's `ls`. Dataless check: `find . -flags +dataless | wc -l` must be 0.

## 2. Restart

1. `launchctl list | grep hybridrl`: exactly one workflow job; never also start `workflow.py` by hand.
2. Approved restart only. `launchctl kickstart -k gui/$(id -u)/com.paulrusing.hybridrl.workflow`.
3. Watch `~/Library/Logs/hybrid_rl_trading/workflow.err.log`: a "STARTUP BLOCKED" line means step 1 was skipped.
   Fix by fine-tuning; the hold clears itself within an hour.
4. After startup: Telegram shows the schedule message; `data/scheduler/slot_ledger.json` exists
   (first start is seeded, so no catch-up fires from the deploy itself).

## 3. Keep it from recurring

The Mac must be awake around 16:00-17:00 on weekdays and Monday 18:30 (otherwise checkpoints age out again).
Catch-up windows (`CATCH_UP_WINDOWS` in workflow.py) soften this but do not replace a wake schedule.
