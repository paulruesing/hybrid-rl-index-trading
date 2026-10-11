# Multi-Index Pooling — Pitfalls Map (Stage 1)

**Created 2026-08-10.** Written *before* pulling any data, per the agreed order: map pitfalls → test →
pull → evaluate → finalise. Nothing here is implemented yet; this document exists so the failure modes
are named in advance rather than discovered as confusing results later.

## Why pool at all

`FINDINGS_LEDGER.md` #53 measured the binding constraint: the deployed presets carry **33–1,900
trainable parameters per training sample** (b1: 54 samples / 100,033 params; d3: 562 / 100,097; c1:
3,058 / 100,033). Standard practice wants samples ≫ parameters. DAX history is finite — 3,076 daily
observations, and 11 years is already all the regime-relevant history that exists.

Pooling across indices is the one structural lever that raises sample count **at fixed parameter
count**: one model trained on N correlated markets sees ~N× the windows. This is standard panel/
cross-sectional practice, and it is *not* the same as the roadmap's §4.4a "cross-market rotation"
(which is about *trading* other markets — see pitfall 1 below, which rules that out for now).

---

## Pitfalls, ranked by how badly each could corrupt a result

### 1. We can only TRADE DAX — other indices are training data only
`fetch_ko_certificates_from_onvista(underlying_name="DAX")` is parameterised, but the wikifolio
account, the certificate universe, and the whole `KOCertificateSet` pricing model are DAX knock-out
certificates. **Design decision: pool foreign indices for TRAINING signal only; keep execution
DAX-only.** Any evaluation must still be a DAX backtest, otherwise we would be measuring an edge we
cannot trade. Mixing these up would be the single most expensive mistake available here.

### 2. Look-ahead leakage across time zones — the most dangerous silent failure
Sessions do not overlap: DAX 09:00–17:30 CET, S&P 500 09:30–16:00 EST (= 15:30–22:00 CET), Nikkei
09:00–15:00 JST (= 02:00–08:00 CET). A naive "same calendar date" join means a DAX sample dated *D*
can be paired with an S&P close from *D* that occurs **4.5 hours after the DAX close** — i.e. the
label's future leaking into the features. Nikkei is the mirror image: its close *precedes* the DAX
open, so it is legitimately usable as a same-day feature.
**Rule: every cross-market feature must be explicitly timestamped in UTC and lagged so its
observation time is strictly before the prediction timestamp.** This must be asserted in code, not
assumed — and it is exactly the class of bug the leakage fix in commit `9146e12` already had to
correct once for the single-market case.

### 3. Pooling ≠ N× effective sample size (correlated markets)
Developed-market index returns correlate ~0.6–0.9. Adding a second index does **not** double
information. Effective sample size grows roughly as `N / (1 + (N-1)ρ)`: at ρ=0.8, five markets give
an effective ~1.9× not 5×. Expect a modest improvement and pick markets for *diversity* (add Nikkei/
Hang Seng before adding CAC/AEX, which are near-clones of DAX).
**Consequence: report effective sample size, not just row counts** — otherwise a 5× row increase will
be mistaken for a 5× statistical gain.

### 4. Per-market normalisation is mandatory
Index levels differ by orders of magnitude (Nikkei ~40,000 vs DAX ~25,000 vs FTSE ~8,000) and
volatilities differ materially. The project already uses `input_representation='returns'`
(`FINDINGS_LEDGER.md` #1/#21) which mostly handles level, but **volatility scaling still differs per
market**; pooling raw returns lets the highest-vol market dominate the loss. Normalise per market
(e.g. divide by trailing realised vol) before pooling.

### 5. Holiday calendars and session lengths differ
Each market has its own closures; a naive outer join creates NaN patterns that the interpolation
layer would silently fill, manufacturing synthetic prices on days a market was shut. This is the same
class of problem as the b-preset synthetic-interpolation issue (#47) — filled data that looks real.
**Rule: never interpolate across a foreign market's holiday; drop those samples.**

### 6. Alpha Vantage rate limits / coverage
The free tier is heavily rate-limited (25 requests/day historically), and AV's index coverage is via
ETF proxies rather than the indices themselves — the project already works around this with
`is_etf_price_data=True` + `non_etf_time_price_tuples` conversion for DAX. Each new market needs its
own proxy and its own conversion factor.
**yfinance is the better source for additional indices** (`^GSPC`, `^N225`, `^FTSE`, `^HSI`) and is
already a dependency; it is used for the intraday archive today. Prefer it, and confirm daily history
depth per symbol before committing.

### 7. Currency
Local-currency index *returns* are the right target and need no FX conversion. But do **not** mix a
currency-converted series with a local one, and do not use FX-affected levels as features without
saying so. Simplest safe rule: use local-currency log returns only.

### 8. Total-return vs price indices
DAX is a **total-return** index (dividends reinvested); S&P 500 (`^GSPC`), FTSE 100 and Nikkei 225 are
**price** indices. Pooling them mixes two different return definitions — DAX will show a structural
positive drift the others lack. Either use price-index versions throughout, or explicitly
dividend-adjust. Unhandled, this injects a spurious market-identity signal a model can exploit
in-sample and never generalise from.

### 9. The SQL store is already multi-ticker — but the data manager is not
`interpolated_prices` keys on `(ticker, series_type, value_column, resolution, timestamp)`, so storage
needs no change. `StockPriceDataManager`, however, is single-ticker throughout (one `ticker_symbol`,
one download dir, one `non_etf_price_factor`). Pooling needs either N manager instances or a
multi-ticker refactor — **prefer N instances first**, since it is additive and cannot regress the live
DAX path.

### 10. Do not let pooling touch the live trading path until proven
The deployed `workflow.py` env/agent must keep running on DAX-only data throughout. All pooling work
happens in research scripts against copies, exactly as the walk-forward/benchmark work has.

---

## Stage 2 — the feasibility test (next, before bulk-pulling anything)

Deliberately small, and designed to fail loudly:

1. Pull **daily** history for 3 candidate markets (`^GSPC`, `^N225`, `^FTSE`) via yfinance.
2. Report per symbol: rows, first/last date, gap count, and **overlap with the DAX daily grid**.
3. Compute the **correlation matrix of daily returns** with DAX → quantifies pitfall 3 and tells us
   which markets actually add information (this is the same redundancy logic as #50's r=0.992 b1/b2
   finding, applied to markets instead of predictors).
4. Compute **effective sample size** under the measured ρ, so the expected gain is stated up front
   rather than assumed.
5. Verify pitfall 8 empirically: compare each series' long-run drift against DAX's to confirm the
   total-return/price-index distinction shows up as expected.

Only if that looks sane do we pull full history and build pooled training.
