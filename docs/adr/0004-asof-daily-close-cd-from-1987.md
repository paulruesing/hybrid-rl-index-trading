# ADR-0004: c/d presets on an as-of daily-close series from 1987

- **Status:** Accepted for research and benchmarks (backfilled 2026-11-22). The production flip is
  explicitly deferred (see Decision).
- **Date:** 2026-10-24
- **Implementation state:** in code, **not production**. `src/workflow.py:138`
  `cd_price_definition='interpolated_intraday'`; `'asof_daily_close'` is implemented in
  `preprocessing.py` (`build_asof_daily_series`, `build_asof_weekly_series`) with `tests/test_daily_asof.py`.
  The daily history is on disk (`data/daily_price_downloads_dax/… 1987-12-30 to 2026-10-23.csv`).
  Checked 2026-11-22.

## Context
c/d used an interpolated 16:00 sample of the hourly archive, which only exists from 2012. yfinance serves
^GDAXI daily back to 1987-12-30 (9,817 rows), which is 2.6× the samples and makes volume real again (#65).
Test power, not training data, is the bigger gain: a 69-month window cannot detect a realistic edge
(DATA_STRATEGY §2.3).

## Decision
c/d are defined as the as-of daily close (`index <= t`, no look-ahead). The 1987+ history is used for
research and benchmarks, including the long-history agent benchmark (#73). **Production flips only
together with retrained c/d checkpoints and a benchmark showing timing value.** #73 did not license the flip.

## Consequences
- Training and evaluation can use ~30 years (OOS from ~1995).
- Train/deploy definitions differ for c/d until the flip, so research checkpoints must not be dropped into
  `data/saved_models/`.
- d's volume keep/drop under this definition is unresolved (#71).

## Evidence
#65, #71, #73; DATA_STRATEGY_PROPOSAL.md §4 / §6.2 item 3; `data/data_quality/2026-10-24_asof_daily_close_gate.txt`.
