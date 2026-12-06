# ADR-0018: Research direction after Phase 2

- **Status:** Superseded by ADR-0020 (2026-12-06). Paul: "keep the research going" and asked for a better strategy than 1× long; option B (VDAX forward-only) is folded into ADR-0020.
- **Date:** 2026-11-29
- **Implementation state:** n/a (decision pending). Production is ADR-0016's 1× DAX long, and the LSTM agent is
  logged as a research signal. Checked 2026-11-29 (`docs/adr/0016`, Ledger #81).

## Context
Phase 1 and Phase 2 together tested everything below and none passed its pre-registered gates (#78–#81):
- trend, vol-targeting and leverage on the DAX;
- a 1× multi-index basket in EUR;
- three monthly overlays (VRP, rates, US lead).

The basket's Sharpe gain is positive and robust in sign (+0.07 / +0.11), with clearly lower risk (vol 15% vs 20%,
maxDD −56% vs −68%), but it is not establishable.

**The binding limit is statistical power, not data volume.** With ~35 years of monthly data, the SE of a Sharpe
difference is ≈ 0.085. More markets or paid data do not shrink that SE much; only more *years* or a higher-frequency
signal do. All usable history has now been looked at, so any new hypothesis tested on it is partly in-sample.

## Options
- **A. Maintenance mode.**
  - Stop edge research.
  - Run 1× DAX (ADR-0016) and keep production health and the LSTM research-signal log.
  - Review quarterly against the live record.
  - Cost: ≈ 0, plus routine ops.
- **B. Forward-only pre-registration of the implied-vol level signal** (VDAX-NEW² percentile; the only interval above
  0 in B0, report-only, 1 of 7, unadjusted).
  - Fix the rule now and log it monthly.
  - Evaluate it only on months after today, so it is a true holdout.
  - Cost: ~1 agent-day plus a monthly log line. Earliest informative read is after ~36 months, and even then it is
    low-power.
- **C. Buy breadth and power: more markets and data.**
  - Paid TR history for ~10–15 developed indices (EODHD ~20–30 USD/month, one month), and/or DAX-constituent
    breadth/correlation (DATA_STRATEGY D7: 3–5 data days, survivorship risk), and/or daily-cadence overlays on
    Dukascopy intraday (2012+).
  - Cost: ~2–4 agent-weeks plus the data fee.
  - Honest expectation: the same years mean a similar SE at monthly cadence. Daily cadence adds observations but
    only 14 years and higher costs. Breadth signals are unverified on the DAX. Likely another "not established".
- **D. Adopt the basket as a risk preference, not an edge claim.**
  - Switch the 1× base to the U4 ETF basket because it showed the same-or-better return at lower vol and drawdown
    (#81), accepting that this is unproven.
  - Cost: product and infra work (wikifolio universe check, since the universe is fixed at issuance; multi-ETF
    execution; dashboard), ~1–2 agent-weeks. It needs its own production ADR and reviewer gating.

## Recommendation
**A, with B as a near-free add-on.**
- A and B together stop spending research effort where the power limit makes another pass unlikely to settle
  anything, and B keeps one honest forward test alive.
- **D is a legitimate business choice** if Paul values lower drawdown over simplicity. It should be decided as such,
  not as a research result.
- **C is not recommended** now. Its cost is real, and the power analysis says it most likely ends where #81 did.

## Consequences
- Under A/B, agent time shifts to production reliability (#75, ADR-0015 follow-up) and the live record.
- Any later edge idea needs a new pre-registration and an untouched window, or a forward test.

## Evidence
#77–#81; PHASE1_PLAN; PHASE2_PLAN §5 (power), P2-A1..A3; `data/backtests/2026-11-29 phase2_layerA_B0/RESULTS.txt`;
`data/data_quality/2026-11-29_phase2_sources_products.md` (products, wikifolio).
