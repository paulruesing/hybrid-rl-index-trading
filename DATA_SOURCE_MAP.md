# Data Source Map — Retail / Free-First

**Created 2026-08-10**, prompted by `FINDINGS_LEDGER.md` #53/#54: the binding constraint on this
project is **sample count**, not architecture or infrastructure. This maps where more data can
actually come from.

---

## 0. The finding that reframes this: we are training on the wrong instrument

`workflow.py` constructs `StockPriceDataManager(ticker_symbol='DAX', is_etf_price_data=True, ...)`.
Ticker `DAX` is the **Global X DAX Germany ETF**, which launched **October 2014** — and the raw
download's first row is `2014-10-23 15:31:00, 19.8527`, an ETF share price (~€20), not the DAX index
(~9,500 at that date). The code even names the distinction itself:
`intraday_ticker: str = '^GDAXI'  # true DAX index (not the AlphaVantage ETF proxy)`.

**So the 11-year history ceiling is an artefact of the proxy, not of data availability.** The actual
index (`^GDAXI`) has daily history back to **1987/88 — ~38 years, ~3.3x more**:

| preset | samples now | projected on ^GDAXI | params/sample now | projected |
|---|---|---|---|---|
| c1 | 3,058 | ~10,007 | 33 | 10 |
| c2 | 3,031 | ~9,918 | 33 | 10 |
| d1 | 598 | ~1,956 | 167 | 51 |
| d2 | 589 | ~1,927 | 170 | 52 |
| d3 | 562 | ~1,839 | 178 | 54 |

Switching also **deletes** the ETF→index conversion hack (`is_etf_price_data`, `non_etf_price_factor`,
and the four hardcoded `non_etf_time_price_tuples` from June 2026) — a fragile calibration that has to
be manually re-pinned and is a silent-error risk in its own right.

This is strictly better than multi-index pooling as a first move: same instrument we actually trade,
no timezone/look-ahead pitfalls, no total-return-vs-price-index mismatch, no correlation discount.

---

## 1. Second likely free win: the intraday window may be set 12x too small

`StockPriceDataManager(intraday_duration_days=60)`, commented "yfinance's own rolling-window ceiling".
That ceiling is interval-dependent: Yahoo allows **~60 days for sub-hourly intervals (5m/15m/30m)**
but **~730 days for the 1h interval**. The archive requests 60min data, so it is plausibly capped at
60 days when 730 are available.

If so, b1/b2 jump from **54 samples to roughly 500 immediately**, by changing one integer — no new
source, no new dependency. **Must be verified** (currently blocked by Yahoo HTTP 429; see §4). This is
the single cheapest experiment on this page.

---

## 2. Sources, ranked for this project's actual needs

### Need A — deep DAILY history (unlocks c/d presets)

| source | cost | DAX depth | notes |
|---|---|---|---|
| **yfinance `^GDAXI`** | free, no key | **1987+** | Already a project dependency; used for the intraday archive. Unofficial API, aggressive 429 rate limiting, can break without notice. **Best free option; use with backoff + local caching.** |
| **Twelve Data** | free 800 req/day | ~30 yrs | Official API, key required, good international index coverage. Best *reliable* free fallback. |
| **EOD Historical Data** | ~$20/mo | 30+ yrs | Best cheap-paid: official, licensed, strong non-US coverage, stable. The obvious upgrade if free sources keep breaking. |
| **Alpha Vantage** (have key) | free 25 req/day | poor for indices | Already integrated, but the free tier collapsed to 25 req/day and index (vs equity/ETF) coverage is weak. Fine as a secondary. |
| **Stooq** | free | ~1991+ | Was a good no-key CSV endpoint; **verified blocked by captcha/robots from this machine 2026-08-10**. Not dependable. |
| Bundesbank / Deutsche Börse | free | full official | Authoritative DAX history, but clunky bulk download rather than a clean API. Good one-off backfill source. |

### Need B — deep INTRADAY history (the b-preset starvation problem)

This is where the real scarcity is: the live archive accrues ~1 day/day and will not be usable before
~2028 (#54). Options that fix it *retroactively*:

| source | cost | depth | notes |
|---|---|---|---|
| **Dukascopy** | **free** | **VERIFIED: hourly DAX from 2012-07** | **Tested live 2026-08-10, not assumed.** `pip install dukascopy-python`; instrument `INSTRUMENT_IDX_EUROPE_E_DAAX` (`E_DAAX`). Probed by year: 2009/2010/2011 empty, **first data 2012-07**, then continuous (2013/2019/2025 all return full weeks of hourly bars). No API key, no account, no rate-limit errors encountered. **~13.4 yrs -> ~3,377 daily windows for b-presets vs 54 today (63x), taking params/sample from 1,852 to ~30.** This is the single largest data win available and it is free. |
| **Deutsche Börse Xetra public data (AWS Open Data)** | free | 2017+ | Minute-level Xetra trade data, official venue source. Availability has changed over time — verify before relying on it. |
| yfinance 1h | free | ~730 days *(if §1 holds)* | Cheapest immediate improvement, but two years is still thin for b-presets. |
| Polygon / Databento / IB | paid or account-gated | deep | Professional-grade; overkill unless this becomes a funded strategy. IB requires a funded account + market-data subscriptions. |

### Need C — additional FEATURES (more information per sample, not more samples)

Distinct from more history, and cheap to add since these are low-frequency:
- **VIX / VDAX** (volatility regime) — yfinance `^VIX`, `^VDAX`; the vol-regime work in #15 was rejected but ran on a static signal.
- **Rates / yield curve** — ECB Data Portal (verified working from this machine today), FRED.
- **FX EURUSD** — ECB (verified working), free and official.
- **Breadth / sector indices** — yfinance.

---

## 3. Recommendation

1. **Switch the daily source to `^GDAXI`.** ~3.3x samples, removes the ETF-conversion hack, zero new
   pitfalls. Highest value per unit of work on this page.
2. **Verify the 1h/730-day window** (§1). One-integer change, potentially 10x for b-presets.
3. **Backfill intraday from Dukascopy** — **verified available: hourly DAX from 2012-07, ~13.4 yrs.**
   Takes b1/b2 from 54 samples to ~3,377 (63x) and params/sample from 1,852 to ~30. This is what makes
   b-presets viable now instead of ~2028, and it is free with no key.
4. Add Need-C features once (2) and (3) land.
5. **Multi-index pooling is demoted** — it was the right instinct about needing more data, but the
   cheaper, cleaner version of that is more *history* on the instrument we already trade.

Paid fallback if free sources keep breaking: **EODHD at ~$20/mo** for daily, Dukascopy stays free for
intraday.

---

## 4. Operational note — rate limiting is now a live blocker

Yahoo returned **HTTP 429** on every request during this session (verified with debug logging: `GET
/v1/test/getcrumb -> 429`), and the roadmap's standing "yfinance rate limiting needs retry/backoff"
item is therefore load-bearing, not cosmetic. Exponential backoff with jitter was added to the
research probe; the same treatment belongs in `preprocessing.py`'s production intraday refresh, whose
current retry is 4 fixed-delay attempts with no growth. Any bulk historical backfill must also
**cache to the Postgres store on first fetch** so a re-run never re-hits the API.

## 5. Status update 2026-10-24 — Need A implemented, Need B made primary live (FINDINGS_LEDGER #65, #66, and the d-volume ablation row)

**Need A (deep daily history) — implemented, not yet live.** yfinance `^GDAXI` 1d, 1987-12-30 onward,
cached in `data/daily_price_downloads_dax/` (settled rows only) and refreshed on every `update()`.
c/d use it under `cd_price_definition='asof_daily_close'`: row D 16:00 = previous session's close.
That definition was chosen because the old 16:00 hourly sample can't be extended before 2012, and a
splice was measured to disagree on 7-9% of target signs (#65). Before 1994 the feed is close-only,
so Close is the only column that is homogeneous back to 1987. Volume: real exchange volume from
1999-11. Zeros and three truncated prints are treated as missing. Production keeps the old
definition until the #63 benchmark has been re-run on the long history and c/d are retrained.

**Need B (intraday) — Dukascopy is now the primary live hourly feed**, with yfinance as the fallback
(#66). A staleness gate alerts when the hourly archive or the daily history is >1 trading day behind.
Its first run found the live archive 9 trading days stale.

**Still single-source:** the daily history (yfinance only). Candidate second source if needed:
Dukascopy daily bars are CFD bars closing at 22:00, not the XETRA 17:30 close. They would need a
definition check like #65's before use, so they are not wired in.
