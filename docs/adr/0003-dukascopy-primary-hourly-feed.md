# ADR-0003: Dukascopy as the primary hourly feed, yfinance as fallback

- **Status:** Accepted (backfilled 2026-11-22)
- **Date:** 2026-08-12 (history backfill, #57); 2026-10-24 (live primary, #66)
- **Implementation state:** in code, and loaded by the 2026-10-24 production restart
  (`src/workflow.py:130` `intraday_primary_source='dukascopy'`). It has **not been exercised live
  successfully**: the archive ends 2026-10-23 (#75e). Checked 2026-11-22.

## Context
yfinance gives only ~2 years of hourly data, which starved the b-presets (54 samples for b1, #56). It also
froze silently as the sole live feed for 6 weeks (#62). Dukascopy `E_DAAX` provides 13+ years of hourly
DAX with free access, validated against the reference (#57: median |rel. diff| ≈ 0.009%).

## Decision
Dukascopy is the primary source for history and live hourly bars (bid, UTC → Europe/Berlin, XETRA hours
(9,18)). yfinance is the fallback. An empty fetch raises, and a staleness gate alerts (#62, #66).

## Consequences
- b-presets get 67× more data (#57).
- Dependence on an unofficial, undocumented endpoint. Mitigated by the fallback and the staleness gate.
- The daily (^GDAXI) history has no second source; its failure mode is a stale cache plus an alert, not a
  fallback (#66).
- Open: there is no out-of-process liveness alert (#62b), so a dead scheduler also means a silent feed.

## Evidence
#56, #57, #62, #66; DATA_SOURCE_MAP.md; PHASE3_1_INTRADAY_DATA_AGENDA.md.
