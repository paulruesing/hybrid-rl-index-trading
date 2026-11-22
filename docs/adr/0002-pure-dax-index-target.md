# ADR-0002: Train and trade on the pure DAX index, not the ETF proxy

- **Status:** Accepted (backfilled 2026-11-22; decided by Paul 2026-08-18, "User directed the pure-DAX switch", #61)
- **Date:** 2026-08-18
- **Implementation state:** in production. `src/workflow.py:107` `price_source='dukascopy_index'`. Checked 2026-11-22.

## Context
Until August the predictors trained on the Global X DAX ETF (Alpha Vantage). Its returns are only
0.805-correlated with the DAX, so ~35% of the training variance was not the index the KO certificates
reference (#59). The 11-year history ceiling was also an artefact of the proxy (#55).

## Decision
All price series are the DAX index itself: Dukascopy `E_DAAX` hourly (2012+) and ^GDAXI daily (1987+).
The ETF proxy is retired for training, backtests and live inference.

## Consequences
- Training target = traded underlying. ValHR on the new target is mixed (#61) and is not comparable to
  ETF-era numbers; a lower honest number is preferred.
- Interpolated (manufactured) share drops to b 1.9% / c 1.5% / d 0% (#61).
- Every agent result #25–#58 was measured on the proxy and does not carry over (#63).

## Evidence
#55, #59, #60, #61, #63; DATA_SOURCE_MAP.md.
