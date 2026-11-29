# Plan: flipping c/d to the as-of daily close (`cd_price_definition='asof_daily_close'`, FINDINGS_LEDGER #65)

Status: **plan only, nothing flipped** (trading-chief, 2026-11-29). Written by agent-01. Production stays `'interpolated_intraday'`
(`src/workflow.py`, `data_manager = StockPriceDataManager(... cd_price_definition=...)`).

## What the code comment requires, and what is already done
The comment says: flip only when "the env switch (29f7b15) and the #63 benchmark re-run land together".
- **Env switch: done and live.** 29f7b15/f6d78a2 (#64) cut c/d windows from `data_manager.c_interp_prices` / `d_interp_prices`
  (`native_series`, refreshed in `predict_and_trade`). The env therefore follows whatever definition the flag selects. No env change is
  needed; `tests/test_env_windows.py` pins the equivalence.
- **Definition and data: done.** `build_asof_daily_series` etc. (#65, `tests/test_daily_asof.py`). Daily ^GDAXI files accrue
  (`data/daily_price_downloads_dax/`, newest 2026-11-26).
- **"#63 re-run": mostly done as #71/#73** (nested walk-forwards on the as-of series, 1988+/1999+). It answered the *agent*
  question (timing null/negative) and showed collapse: c1 ~56/58 of 64 folds, c2 ~42/64, d1-d3 20-24/64 (#73); d price-only 58-67% of
  folds, with volume 29% (#71). It did **not** compare old vs as-of definition on the same folds, so the benefit of the flip is
  unmeasured. #65 only established more samples (c 3.7k -> 9.8k, d 0.7k -> 2.0k price-only / 1.4k with volume).

## Remaining work, in order
1. **Paired predictor-level test (the missing evidence).** c1, c2, d1, d2, d3 x {old, as-of} x 3 seeds, nested walk-forward
   (ADR-0005), identical validation windows, returns/dropout 0, d with volume (only possible from 1999-11, so d-as-of is compared on
   that span). Pre-register before running: primary = fold-mean direction AUC difference with paired bootstrap CI, secondary = collapse
   rate (bar 25%, #71). Reuse `scripts`/harness of #71. **Cost: ~4-6 h CPU on this Mac (about 90 trainings at 1-3 min), run overnight, no
   production impact. Needs the chief's OK.**
2. **Decide on the result.** Flip only if as-of is not worse on AUC and collapse is not higher. If both are equal, the extra samples
   alone are not a reason to take on the risks below.
3. **Switch (only after 2), ~0.5-1 day engineering:**
   a. Set `cd_price_definition='asof_daily_close'` in `src/workflow.py` (the fine-tune script reads the kwargs from there by `ast`).
   b. **Move the old c/d checkpoints out of `data/saved_models`** into an archive folder (they were trained on the other definition; the
      loader picks best by validation hit rate and would keep using them). b presets are unaffected. Seed lineages
      (`data/saved_models_seeds/seed1,2`) need the same move.
   c. Train fresh c1, c2, d1-d3 per lineage (`train_fresh_predictors`, or the re-initialise path in `seed_lineages.py`): about 5 min
      per lineage, 15 min for 3 (c1/c2 3.7k samples took 18 s/68 s in the Aug-18 retrain, 2.6x more samples now; d takes seconds).
   d. Tests: staleness tags with the new c/d cadence, `tests/test_daily_asof.py`, smoke run; one live dry run of `predict_and_trade` windows
      vs the training series (as in #64).
   e. Restart (Paul's go, runbook `DEPLOY_RUNBOOK.md`); first live run checked like checks 4-5.
   f. Rollback: flag back to `'interpolated_intraday'`, restore the archived checkpoints, restart (~10 min).

## Risks and costs stated plainly
- The live c/d window ends at **yesterday's settled close** (one session staler than the 16:00 sample) by construction (#65).
- New dependency: yfinance daily ^GDAXI and settled volume at decision time; the daily-download accrual must keep working (check:
  `ls data/daily_price_downloads_dax | tail`). A gap there stales c/d (the data-staleness tag covers hourly data, not this feed).
- Collapse is the dominant problem (#71/#73): more samples did not fix it, so expect the research signal's c/d legs to be flat in
  many folds either way. The flip changes the *research signal only*; the recommendation (1x long, ADR-0016) is unaffected.
- Total: ~5 h compute for the test + ~1 day of work + 15 min training + one restart. Nothing runs without the chief's OK.
