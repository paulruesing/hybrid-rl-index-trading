# Phase 3.1 Intraday Data Agenda — wiring real yfinance intraday DAX data into the b1/b2 hourly presets

Elaborated 2026-07-21 for direct handoff to a coding agent. All code-level claims below were
independently re-verified against the actual files as of this writing (not copied from the
commissioning brief); line numbers are current-session snapshots — navigate by symbol once they
drift, same convention as `MULTI_FEATURE_VOLUME_AGENDA.md` and `SCRAPER_MIGRATION_AGENDA.md`, whose
rigor/structure this document mirrors. The data-source decision itself (yfinance primary, Twelve
Data fallback) is **not** re-litigated here — it is taken as already-decided per
`RESEARCH_ROADMAP.md` §3.1/§3.3 (R1, completed), exactly as the commissioning brief instructed.

**Verdict in one paragraph.** Wire a new, dedicated intraday-archive layer (`^GDAXI` via the
already-existing but unwired `get_data_from_yahoo` in `preprocessing.py` L886) into
`StockPriceDataManager` as an accumulating, append-and-dedupe CSV archive in its own directory
(never the shared `data/minutely_price_downloads/` directory — a genuine, re-verified file-title
substring collision would otherwise corrupt the daily AlphaVantage lookup, §2.3), and use it as the
**training-data** source for `b1`/`b2` via `PredictorManager._resolve_price_series` (`predictors.py`
L2880‑2894). The single most important, non-obvious finding of this research pass (§1.4) is that
**`RLTradingEnv` does not read `b_interp_prices`/any per-preset interpolated file at live-inference
time at all** — every predictor's live observation window is sliced from one shared
`env.price_series` by re-striding it (`rl_environments.py` L622‑672); today that shared series is
`data_manager.env_interp_prices`, a 15‑min synthetic interpolation. Consequently, **v1 of this
migration trains and Stage-B/C-validates real-data b1/b2 models but does not put them on the live
`predict_and_trade()` path** — `b1`/`b2` are, independently verified, already dormant today
(`input/env_configuration.txt` L1: `predictors_to_include --- c2, d2`), so this is a safe, honest
scope cut rather than a silent gap: wiring live inference to consume the real archive is designed
precisely (§4) as the named, gating follow-up before anyone runs `do toggle b1`/`do toggle b2`
against a real-data-trained checkpoint. Trading-hours restriction to XETRA 9:00–17:30 (D1) is
applied **only** to the new archive's own ingestion filter, not to the shared
`manual_operating_h_tuple` — that stays `(8, 22)` and untouched, because it is shared by the
in-scope-excluded c/d presets and the env's own 15‑min series (§5). The validation gate before any
future cutover reuses `evaluation.walk_forward_validate`/`run_stage_c_validation`, extended with one
new `'b'` entry in the currently `{'c','d'}`-only `_CATEGORY_FOLD_DEFAULTS` (`evaluation.py` L488),
but a back-of-envelope calculation from b1/b2's own verified `(RW, FH)` constants (§7.1) shows the
archive needs on the order of **months to years** to accumulate enough real history for that gate
to be statistically meaningful — this is stated plainly, not glossed over, and shapes a two-phase
cutover plan (§7). Every new external-data failure path is logged, counted, and alerted on,
mirroring `SCRAPER_MIGRATION_AGENDA.md` §6's now-established pattern for exactly this kind of "must
never fail silently again" lesson (§6).

---

## §0. Scope in one paragraph

This pass touches exactly: `preprocessing.py` (new `StockPriceDataManager` constructor params,
properties, and methods for the intraday archive; **zero changes** to `get_data_from_yahoo`,
`get_data_from_alphavantage`, `time_interpolation_new_sampling_rate`, or any existing property),
`predictors.py` (`PredictorManager._resolve_price_series` gains a data-source switch for category
`'b'` only; `STAGE_B_CATEGORY_FRAME`/`STAGE_B_INCUMBENTS` untouched, already correct for `'b'`),
`evaluation.py` (`_CATEGORY_FOLD_DEFAULTS` gains a `'b'` entry), `workflow.py` (one new path
constant, one new failure-tracking helper wired into the existing `data_manager.update()` call
sites, **zero** change to `function_schedule`/`predict_and_trade`'s trigger time in v1), and
`function_decorators.py` is read but **not modified** (its existing `retry_decorator` is reused
as-is, §6.1). It does **not** touch: `c`/`d` presets, Alpha Vantage's daily pipeline, the LSTM/
Transformer architectures, `RLTradingEnv`'s reward/action logic, `web_interaction.py`/
`financial_products.py`, or Twelve Data (deferred, unimplemented, per the roadmap's own leaning).
Live-inference wiring for b1/b2 (i.e. actually changing what `RLTradingEnv.get_predictor_input`
reads) is **designed precisely but not implemented** in this pass (§4) — it is the named follow-up
gated on §7's validation passing.

---

## §1. Ground truth, re-verified against current code (2026-07-21)

### 1.1 `StockPriceDataManager` today: daily-only download, four synthetic sampling rates

`StockPriceDataManager` (`preprocessing.py` L112) downloads only **daily** Alpha Vantage data via
`download_new_data()` (L437‑450), which calls `get_data_from_alphavantage(..., price_frame_to_concat
=self.downloaded_price_frame)` (L444). `get_data_from_alphavantage` (L956) calls
`ts.get_daily(ticker, outputsize="compact")` (L1072) — its own commented-out `ts.get_intraday(...)`
call (L1054) is dead code annotated `# -> now premium endpoint :(`. `update_interpolated_data()`
(L452‑488) then interpolates that single daily series into **four** synthetic sampling rates —
`a_sampling_rate_str` ("15min", vestigial: the a-presets consuming it were already dropped, D3,
`preset_type_dict` no longer has an `'a1'` key — verified in both `predictors.py` L957‑971 and
L2575‑2583), `b_sampling_rate_str` ("60min"), `c_sampling_rate_str` ("1d"), `d_sampling_rate_str`
("7d") — via `time_interpolation_new_sampling_rate` (L521). **b1/b2 currently train on the exact
same invented-data pattern that already got the a-presets dropped**: `b_interp_prices` (L317‑323) is
a straight `time`-method interpolation of the daily series onto an hourly grid — there was never a
real intraday source for it either, until now.

### 1.2 `get_data_from_yahoo`: already exists, standalone, unwired — confirmed reusable as-is

`get_data_from_yahoo(ticker: str = '^GDAXI', duration_days=None, sampling_rate_minutes=None,
sampling_rate_days=1, verbose=True, m_avg_days=[5,30,90], price_column='Close',
validation_split=None, start_date=None, end_date=None, save_path=None)` (`preprocessing.py`
L886‑953) is confirmed present, confirmed **not called anywhere** in `StockPriceDataManager` or
`workflow.py` (grepped both files for the symbol; the only reference is the function definition
itself and its own docstring), and confirmed to already support arbitrary tickers (docstring
examples `^IXIC`/`^DJI`/`^GSPC`, L894) — the reusability the commissioning brief flagged for a
possible future cross-index angle (`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §7, "Cross-index
Transformer pretraining (2026-07-21, deferred, not rejected)" — confirmed present at that file's
L425‑443, out of scope here per that document's own deferral and per this agenda's non-goals §9).

Three concrete, load-bearing implementation details in `get_data_from_yahoo` a coding agent must
account for, none flagged in the commissioning brief:

1. **`interval` selection is driven by `sampling_rate_days`, not `sampling_rate_minutes`, by
   default** (L917: `interval = f'{sampling_rate_minutes}m' if sampling_rate_days is None else
   f'{sampling_rate_days}d'`). Because `sampling_rate_days` defaults to `1`, calling this function
   with only `sampling_rate_minutes=60` set would silently request **daily** data, not hourly. The
   call site must explicitly pass `sampling_rate_days=None` alongside `sampling_rate_minutes=60`.
2. **`verbose=True` (the default) calls `data[price_column].plot()`** (L930) — a matplotlib call
   with no guaranteed backend/display in a cron-scheduled `WorkflowProcess`. The archive-refresh
   call site must pass `verbose=False` to avoid this in production; it is otherwise harmless
   (unused in Jupyter-only workflows) but must not run unattended.
3. **`m_avg_days` defaults to `[5, 30, 90]`** (L887), adding three `MA{n}` columns via
   `.rolling(window=f"{days}d").mean()` (L935) that are never used by this pipeline. Pass
   `m_avg_days=None` at the archive call site to skip this dead computation.

### 1.3 The persistence gap: no accumulation exists yet for intraday data

Confirmed by listing `data/minutely_price_downloads/`: every file there is a **full-history**
re-save (`"2014-10-23 to <today>"` in every filename), because `get_data_from_alphavantage`'s
`price_frame_to_concat` parameter (fed `self.downloaded_price_frame`, the previous run's full
frame, at `preprocessing.py` L444) is concatenated with the freshly-downloaded `get_daily(...,
outputsize="compact")` 100-day tail and **de-duplicated by index, `keep='first'`** (L1090:
`price_frame[~price_frame.index.duplicated(keep='first')]`), then the **whole concatenated frame**
is written under a brand-new timestamped filename (`filemgmt.file_title`, L1095‑1097) — never a true
append-in-place log. This is the "accumulation pattern" the roadmap references, and the design in
§2 mirrors it exactly, with one deliberate divergence (dedupe direction, §2.2) called out and
justified rather than copied blindly.

yfinance's own rolling-window ceiling is **not independently re-measured in this pass** — per the
commissioning brief's explicit instruction, this is taken as-is from `RESEARCH_ROADMAP.md` §3.1's
already-recorded R1 finding (60-day ceiling for hourly interval, observed live rate limiting) — no
new scraping/API calls were made to verify it further.

### 1.4 The critical finding: live inference never reads `b_interp_prices` at all

`RLTradingEnv.get_predictor_input(self, predictor, custom_timestamp=None)` (`rl_environments.py`
L622‑672) is the **only** call site that assembles a predictor's live input window
(`rl_environments.py` L969 calls `predictor.predict(predictor_input, ...)` inside
`current_potential_estimates`, itself invoked from `predict_and_trade()` via
`agent.predict(env.current_observation)`, `workflow.py` L562). It does not touch
`data_manager.b_interp_prices`/`c_interp_prices`/`d_interp_prices` in any way. Instead it re-strides
the environment's **own single shared** `self.price_series` (L648‑661):

```python
start_index = int(date_time_int_index - rolling_window_size * sampling_rate_minutes / self.price_sampling_rate_minutes)
sampled_prices = self.price_series.iloc[
    start_index + (not predict_before_daily_prediction_hour):date_time_int_index + (not predict_before_daily_prediction_hour):
    int(sampling_rate_minutes / self.price_sampling_rate_minutes)]
```

`self.price_series` is set at env construction to `data_manager.env_interp_prices`
(`workflow.py` L105) and reassigned identically inside `predict_and_trade()`
(`workflow.py` L544‑545: `data_manager.update(force_include_scraped=True); env.price_series =
data_manager.env_interp_prices`) — the **15-min synthetic interpolation**, `env_sampling_rate_minutes
=15` (`workflow.py` L79). For a b-preset (`sampling_rate_minutes=60`), the stride is
`60/15=4` — i.e. every 4th row of the 15-min synthetic series, not a separately-interpolated
60-min grid and *certainly* not real intraday data. `preprocessing.py`'s own `(b/c/d)_interp_prices`
properties (L317‑341) are consumed **only** by `PredictorManager._resolve_price_series`
(`predictors.py` L2880‑2894, used by `instantiate_predictor`/`train_fresh_predictors`/
`fine_tune_predictors`) and by the Stage B/C research harness (`run_stage_b_sweep`,
`walk_forward_validate`) — i.e. **training and offline validation only**.

**Consequence, stated precisely:** simply pointing `_resolve_price_series('b')` at a real-intraday
archive changes what b1/b2 are *trained* on, but changes **nothing** about what they see once
deployed live — the live window would still be assembled from the synthetic 15-min series. Shipping
only the training-side change and then flipping `do toggle b1` would create exactly the kind of
silent train/inference distribution mismatch this whole migration exists to remove. §4 designs the
(deferred) fix precisely; §7's cutover plan makes not-yet-toggling-b1/b2-live an explicit, deliberate
v1 boundary rather than an oversight.

### 1.5 b1/b2 are trained weekly today but not live-traded today (a real, but smaller, blast radius than assumed)

`fine_tune_predictors()` (`workflow.py` L363‑390, scheduled Saturdays 17:54, `function_schedule`
L705) fine-tunes `('b1','b2','c1','c2','d1','d2','d3')` by default (L365) — b1/b2 **are** part of the
production weekly fine-tuning cycle, confirming the commissioning brief's "trained/fine-tuned...
today" framing. However, `env`'s actual predictor roster is driven by
`env_config_manager.get_as_type('predictors_to_include', 'list')` (`workflow.py` L110, L668), read
from `input/env_configuration.txt`, whose **current, verified contents are**:

```
predictors_to_include --- c2, d2
```

I.e. **b1/b2 are not currently in the live trading roster** — `toggle_b1_predictor`/
`toggle_b2_predictor` (`workflow.py` L619‑628) exist and are one chat command away
(`request_map`, L753‑754: `"do toggle b1"`/`"do toggle b2"`), but nobody has to flip that switch
today. This refines, without contradicting, the commissioning brief's framing: the blast radius is
real (b1/b2 checkpoints are trained weekly and are one command away from driving real trades, and
the system is explicitly designed to support them being toggled on), but *today's* live trades are
not influenced by them. This agenda's v1 scope (§7) leans on this fact rather than fighting it.

### 1.6 `retry_decorator`: exists, reusable, but flat delay — not true exponential backoff

`retry_decorator` (`src/utils/function_decorators.py` L69‑108) defaults to
`exceptions=(ValueError, AttributeError, IndexError, WebDriverException, TypeError, KeyError)`,
`retries=2`, `delay=1`, and calls `time.sleep(delay)` between attempts (L106) — a **flat**, not
exponential, delay regardless of attempt number. It is reused throughout `workflow.py`
(`@retry_decorator(on_error_callback=chatter)` on every scheduled function, e.g. L364, L395, L401,
L467, L500, L540). No yfinance-specific exception type is hardcoded anywhere in this repo today
(there is nothing to reuse or contradict). §6.1 designs the reuse of this exact decorator (not a new
one) with an explicit, honest caveat about the flat-delay limitation.

---

## §2. Persistent intraday archive: design

### 2.1 New directory, deliberately not `data/minutely_price_downloads/`

**Decision: a new path constant, `data/intraday_price_downloads_dax/`, added in `workflow.py`
alongside the existing constants (near `DOWNLOADED_PRICES`, L39):**

```python
DOWNLOADED_PRICES = DATA / "minutely_price_downloads"
INTRADAY_PRICE_DOWNLOADS = DATA / "intraday_price_downloads_dax"   # NEW — yfinance ^GDAXI archive, kept
                                                                    # separate from DOWNLOADED_PRICES (§2.1)
```

**Why not the same directory as the daily AlphaVantage downloads (which would superficially "mirror
the accumulation pattern" more literally):** `StockPriceDataManager.downloaded_price_frame`
(`preprocessing.py` L369‑377) resolves the daily-download file via
`filemgmt.most_recent_file(self.download_dir, ".csv", [self.ticker_symbol])`, i.e. a **substring**
match on `self.ticker_symbol` (`'DAX'`, `workflow.py` L75). A yfinance archive file named with the
`get_data_from_yahoo` convention (`f"{ticker} {price_column} price data ..."`, L943, ticker=
`'^GDAXI'`) would produce a filename containing the literal substring `^GDAXI`, and — **verified
character-by-character** — `^GDAXI` contains `DAX` as a contiguous substring (`^`-`G`-`D`-`A`-`X`-
`I`, positions 2‑4 spell `DAX`). If the intraday archive were saved into `DOWNLOADED_PRICES`,
`most_recent_file`'s substring-only matching (`file_management.py` L46‑48: `if file_title_keyword
not in file: match = False`) would make the intraday archive file a false-positive match for
`downloaded_price_frame`'s own lookup whenever it happens to be the most recently modified/dated
file in that directory — silently corrupting the daily AlphaVantage series with intraday-archive
content. A dedicated directory removes this risk entirely regardless of any future filename choice,
rather than relying on a clever-but-fragile keyword scheme (the same class of bug the
`MULTI_FEATURE_VOLUME_AGENDA.md` §2.3 collision analysis had to reason through carefully for the
`'volume'` keyword — here the safer fix is architectural, not lexical).

### 2.2 `StockPriceDataManager` additions: archive read/write, kept fully additive

New constructor parameters (defaults preserve today's behaviour for every existing caller that
doesn't pass them):

```python
def __init__(self, ...,
             intraday_download_dir: Path = None,            # NEW; None => intraday archive disabled
             intraday_ticker: str = '^GDAXI',                # NEW; true DAX index (not the AlphaVantage ETF proxy)
             intraday_duration_days: int = 60,                # NEW; yfinance's own rolling-window ceiling (§1.3)
             ...):
    ...
    self.intraday_download_dir = intraday_download_dir
    self.intraday_ticker = intraday_ticker
    self.intraday_duration_days = intraday_duration_days
```

New property, mirroring `downloaded_price_frame`/`downloaded_prices` (L369‑403) but reading from the
new directory and applying the XETRA-hours filter (§5) once, at the read boundary:

```python
@property
def downloaded_intraday_prices(self) -> pd.Series:
    """
    Most recent yfinance intraday archive series (self.intraday_ticker, hourly, XETRA-hours-only).
    Raises FileNotFoundError (via most_recent_file) before the first successful archive write --
    callers (b_real_intraday_prices, §3) must handle that explicitly, not assume a file exists.
    """
    frame = pd.read_csv(
        filemgmt.most_recent_file(self.intraday_download_dir, suffix_to_consider=".csv",
                                  file_title_keywords=[self.intraday_ticker]))
    frame['Datetime'] = pd.to_datetime(frame['Datetime'])
    frame = frame.set_index('Datetime').sort_index()
    series = frame[self.price_column.capitalize()].dropna()   # yfinance columns are capitalised (Open/High/Low/Close)
    series.name = self.price_column; series.index.name = 'date'
    return series
```

New method, the accumulation step, mirroring `download_new_data()`'s shape (L437‑450) but with the
read-concat-dedupe-save cycle spelled out explicitly (unlike the daily path, there is no existing
"pass the previous frame in and let the downloader concat it" helper for `get_data_from_yahoo`,
since that function has no `*_to_concat` parameter — this method does the concatenation itself):

```python
def download_new_intraday_data(self):
    """
    Refreshes the intraday archive: fetches yfinance's current rolling window (self.intraday_
    duration_days, default 60d, per the yfinance ceiling, §1.3), concatenates against the existing
    archive file (if any), de-duplicates, filters to XETRA hours (§5), and saves a new timestamped
    snapshot -- mirroring download_new_data's "full-history re-save" convention (preprocessing.py
    L437-450), not a true in-place append.

    Raises whatever get_data_from_yahoo/yfinance raises on total failure (network, rate limit) --
    callers (StockPriceDataManager.update, workflow.py) are responsible for catching this and
    degrading gracefully (§6.2); this method does not swallow errors itself, mirroring
    download_new_data's own lack of internal error handling.
    """
    new_frame = get_data_from_yahoo(ticker=self.intraday_ticker, duration_days=self.intraday_duration_days,
                                    sampling_rate_minutes=60, sampling_rate_days=None,   # §1.2 point 1
                                    verbose=False, m_avg_days=None,                       # §1.2 points 2-3
                                    price_column='Close')
    new_frame['Datetime'] = pd.to_datetime(new_frame['Datetime'])
    # yfinance intraday timestamps are tz-aware (exchange-local or UTC depending on version); the
    # rest of this codebase is uniformly tz-naive (downloaded_price_frame, interpolated files) --
    # normalise here, once, at the archive boundary, rather than leaking tz-awareness downstream:
    if new_frame['Datetime'].dt.tz is not None:
        new_frame['Datetime'] = new_frame['Datetime'].dt.tz_convert('Europe/Berlin').dt.tz_localize(None)
    new_frame = new_frame.set_index('Datetime')

    try:
        existing = pd.read_csv(
            filemgmt.most_recent_file(self.intraday_download_dir, ".csv", [self.intraday_ticker]))
        existing['Datetime'] = pd.to_datetime(existing['Datetime'])
        existing = existing.set_index('Datetime')
        combined = pd.concat([existing, new_frame]).sort_index()
    except ValueError:   # most_recent_file raises ValueError if no matching file exists yet (§2.4)
        combined = new_frame

    # dedupe keep='last' (opposite of downloaded_prices' keep='first', L401) -- deliberate: yfinance
    # may revise the most recent, possibly-still-forming hourly bar between two runs, so the NEWER
    # fetch's value for an overlapping timestamp is more likely to be the settled one. The daily
    # AlphaVantage path uses keep='first' because get_daily's "compact" tail is a stable, closed
    # historical record with no such revision concern.
    combined = combined[~combined.index.duplicated(keep='last')]
    combined = _filter_to_xetra_hours(combined)   # §5.2

    save_title = filemgmt.file_title(title=f"{self.intraday_ticker} intraday price data "
                                            f"{combined.index.min().strftime('%Y-%m-%d')} to "
                                            f"{combined.index.max().strftime('%Y-%m-%d')}",
                                     dtype_suffix=".csv")
    combined.reset_index().to_csv(self.intraday_download_dir / save_title, index=False)
```

### 2.3 Missed-day / gap handling: leave the gap, never cross-source-backfill

Answering the commissioning brief's item 1 precisely:

- **Short outages (≤ `intraday_duration_days`, i.e. ≤ 60 days by default): self-healing.** Every
  call to `download_new_intraday_data()` re-fetches the *entire* current 60-day rolling window and
  merges it against the archive (§2.2) — a cron job that misses several days and then resumes will
  simply re-supersede the gap on its next successful run, because yfinance's own window still
  covers it. No special "catch up" logic is needed for this case.
- **Genuine gaps (source down > 60 days, or a real exchange closure yfinance doesn't backfill):
  leave the gap, do not backfill from Alpha Vantage's daily data.** Splicing a single daily
  OHLC-derived point into an otherwise-real, hourly-observed series would reintroduce exactly the
  "invented data" problem D3 already removed the a-presets for — and would do so silently, since
  nothing downstream would mark that one row as synthetic. `create_rolling_window_view`
  (`preprocessing.py` L660‑729) windows by **row position**, not by elapsed time, so a time-gap in an
  otherwise-real series does not crash anything — it already tolerates this shape of gap today for
  c/d (weekends). The gap is simply present in the archive and, per §6, logged/counted as a data
  quality signal, not silently absorbed.
- Explicit non-goal: no gap-filling interpolation of any kind is applied to the intraday archive
  itself (contrast with the *synthetic* series, which is interpolation by definition). §3.2's minor
  cleaning step is bounded and documented separately, not a backfill mechanism.

### 2.4 First-ever run / backfill

There is no historical intraday backfill possible beyond whatever the first successful
`download_new_intraday_data()` call's 60-day window contains — unlike the volume agenda's §2.4
(where full history already existed in the raw AlphaVantage download and just needed a first
extraction pass), yfinance genuinely has never been queried by this codebase for `^GDAXI` intraday
data, so **day one of the archive starts at day one of real history**, full stop. `most_recent_file`
raises `ValueError` (not `FileNotFoundError`, despite the docstring wording above — verified against
`file_management.py` L58‑59: `raise ValueError("Provided directory doesn't contain files matching
the provided criteria!")`) when `INTRADAY_PRICE_DOWNLOADS` is empty; `download_new_intraday_data`'s
`try/except ValueError` (§2.2) handles this as "start a fresh archive from `new_frame` alone" —
correct, since an empty archive and a fresh 60-day fetch are the same thing on day one.

---

## §3. Where this plugs into `StockPriceDataManager` / `PredictorManager` (training path)

### 3.1 New read-out property: `b_real_intraday_prices`

Mirroring the `(a/b/c/d)_interp_prices` naming convention (`preprocessing.py` L307‑341) without
touching any of them:

```python
@property
def b_real_intraday_prices(self) -> pd.Series:
    """
    Real (non-interpolated) hourly DAX price series for the b-category presets, sourced from the
    yfinance intraday archive (§2) rather than time_interpolation_new_sampling_rate. Raises
    ValueError (via most_recent_file, unchanged from downloaded_intraday_prices) if the archive is
    empty -- callers must not silently fall back to b_interp_prices on this path; see §6.3 for the
    one place a controlled fallback IS intended (data_manager.update()'s own resilience, not this
    property's).
    """
    series = self.downloaded_intraday_prices
    # bounded, documented cleaning -- NOT synthetic invention (§2.3): forward-fill isolated single-bar
    # gaps only (e.g. one missed hourly print inside an otherwise-observed trading day), capped so a
    # multi-day gap is never silently smoothed over:
    return series.asfreq('60min').ffill(limit=1).dropna()
```

This is a genuinely real (if imperfect) series, not an interpolation of a lower-frequency source —
the `ffill(limit=1)` step patches single missed prints (a real, small data-quality artefact any live
feed has), not the fundamental "invent an hourly grid from daily closes" problem this migration
removes.

### 3.2 `PredictorManager._resolve_price_series`: the one, minimal switch

`_resolve_price_series` (`predictors.py` L2880‑2894) currently has an unconditional per-category
`if/elif` returning `self.data_manager.{b,c,d}_interp_prices`. The **only** change (category `'b'`
only; `'c'`/`'d'` branches byte-identical):

```python
def _resolve_price_series(self, preset_category: str) -> pd.Series:
    if self.data_manager is None: raise ValueError(
        "self.data_manager required to resolve a price series.")
    if preset_category == 'b':
        # Phase 3.1: prefer the real intraday archive once it exists; fall back to the synthetic
        # interpolation only while the archive is still empty/too young (§7's commissioning period).
        # This fallback is deliberately loud, not silent (agenda §6's "never fail silently" rule):
        try:
            return self.data_manager.b_real_intraday_prices
        except ValueError:
            print("WARNING: intraday archive empty/unavailable -- b1/b2 falling back to synthetic "
                  "60min-interpolated data (PHASE3_1_INTRADAY_DATA_AGENDA.md §3.2, §7).")
            return self.data_manager.b_interp_prices
    elif preset_category == 'c':
        return self.data_manager.c_interp_prices
    elif preset_category == 'd':
        return self.data_manager.d_interp_prices
    else:
        raise ValueError(f"Invalid preset category: {preset_category}, has to be one of 'b', 'c' or 'd'.")
```

This one function is the **single choke point** every b1/b2 training/fine-tuning call site already
goes through — `instantiate_predictor` (L2809), `train_fresh_predictors` (L2931),
`fine_tune_predictors` (via `get_predictors_by_type_sorted` → `instantiate_predictor`) — so no other
call site needs touching for the training-side wiring to take effect. `run_stage_b_sweep`
(`predictors.py` L3272‑3292) does **not** go through this function (it resolves its price series
directly from `STAGE_B_CATEGORY_FRAME[category]` via `getattr(data_manager, series_attr)`, L3281 +
L3291) — deliberately left alone, since the Stage B/C validation gate (§7) needs to run **both**
series side-by-side in the same process, which `run_stage_b_sweep`'s single-series-per-category
design cannot express without a signature change; §7.2 calls `predictor_parametrisation_loop`
directly instead, bypassing the wrapper for that one purpose only.

---

## §4. Live-inference wiring (designed precisely, deferred — the follow-up this pass sets up)

Per §1.4's finding, `RLTradingEnv.get_predictor_input` must gain a way to source a b-preset's window
from the real archive instead of re-striding `env.price_series`, or the training-side change in §3
has no live effect. This section specifies that design precisely, as the commissioning brief
requires ("function signatures, exact file/line targets") — **but it is not implemented in this
pass** (§9 non-goals), gated on §7's validation passing and on a deliberate decision to actually
toggle b1/b2 back into `predictors_to_include`.

### 4.1 Additive constructor parameter, `None` by default (byte-identical when unset)

```python
def __init__(self, ...,
             predictor_price_series_overrides: dict = None,   # NEW; {preset_type: pd.Series}, e.g.
                                                                # {'b1': data_manager.b_real_intraday_prices,
                                                                #  'b2': data_manager.b_real_intraday_prices}
             ...):
    ...
    self.predictor_price_series_overrides = predictor_price_series_overrides or {}
```

### 4.2 `get_predictor_input`: override branch, existing stride-from-`self.price_series` branch untouched

```python
def get_predictor_input(self, predictor: LSTMPredictor, custom_timestamp: pd.Timestamp = None) -> pd.Series:
    override_series = self.predictor_price_series_overrides.get(predictor.preset_type)
    if override_series is not None:
        # real-archive path: no re-striding arithmetic (the archive is already at the predictor's
        # native sampling_rate_minutes) -- just a rolling_window_size-length slice ending at (or
        # just before, per predict_before_daily_prediction_hour) the current step's timestamp.
        timestamp = self.current_step_timestamp if custom_timestamp is None else custom_timestamp
        idx = np.argwhere(override_series.index <= timestamp)[-1].item()
        end = idx + (not predictor.predict_before_daily_prediction_hour)
        start = end - predictor.rolling_window_size
        if start < 0: raise ValueError("Rolling window size too large for current step (archive).")
        sampled_prices = override_series.iloc[start:end]
        assert len(sampled_prices) == predictor.rolling_window_size, (
            f"Expected {predictor.rolling_window_size} samples from the real archive, got {len(sampled_prices)} "
            f"(likely an archive gap, §2.3 -- this predictor's window currently spans one).")
        return sampled_prices
    # ---- existing behaviour, byte-identical, unchanged (rl_environments.py L642-672) ----
    rolling_window_size = predictor.rolling_window_size
    ...
```

This is additive and off by default (empty dict), so `c`/`d` and any pre-cutover `b1`/`b2` instance
keep today's exact behaviour. It is not reward/action logic — it only changes which series backs an
*observation*, so it stays within the "trading-hours timestamp alignment" boundary the commissioning
brief drew around `RLTradingEnv` changes, but it is flagged here as a real code change a future pass
must actually make (not merely a config flip) before b1/b2's real-data training has any live effect.

### 4.3 Why this is not done now: it changes the meaning of "toggle b1 on" from a config flip to a data-pipeline commitment

Once §4.1‑4.2 land, turning `predictors_to_include` back on for b1/b2 (`workflow.py`
`toggle_b1_predictor`/`toggle_b2_predictor`, L619‑628) would require `env` to be re-constructed (or
have `predictor_price_series_overrides` populated) with the archive series wired in — a
`workflow.py` L104‑116 change that is itself out of scope for this pass, and load-bearing enough
(it is what actually exposes real trading decisions to the new data source) that it deserves its own
commit, reviewed against §7's validation results, not bundled silently into this agenda's landing.

---

## §5. Trading-hours alignment (D1) — scoped narrowly to the new archive, not the shared config

### 5.1 Why `manual_operating_h_tuple` itself must NOT change

`manual_operating_h_tuple` (`preprocessing.py` L197, default `(8, 22)`) is a **single, shared**
attribute of the one live `StockPriceDataManager` instance (`workflow.py` L75‑87, not overridden,
so it stays `(8, 22)`) — passed into **every** `time_interpolation_new_sampling_rate` call inside
`update_interpolated_data()` (L452‑488), i.e. it governs the a(vestigial)/b/c/d *synthetic*
interpolation grids and the env's own 15-min `env_interp_prices` **jointly**. Restricting it to
XETRA hours would silently narrow c/d's synthetic interpolation and the env's own trading-hours
coverage too — a direct violation of this agenda's explicit non-goal ("do not touch c/d presets").
**Decision: `manual_operating_h_tuple` is not touched by this pass.** D1's "restrict to XETRA hours"
is instead applied **only** at the new archive's own ingestion boundary (§5.2), which is a
completely separate code path from `time_interpolation_new_sampling_rate`.

### 5.2 `_filter_to_xetra_hours`: a bounded sanity filter, not an interpolation parameter

```python
def _filter_to_xetra_hours(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Drops any archive row outside XETRA's 9:00-17:30 CET/CEST trading hours (D1,
    RESEARCH_ROADMAP.md §3.3). yfinance's ^GDAXI intraday bars are already close to this window in
    practice, so this is a defensive filter against stray pre/post-market prints, not a grid
    construction -- unlike manual_operating_h_tuple's hour-only filter (preprocessing.py L609-614),
    this can and does apply a minute-level bound since it is filtering, not building, a grid.
    """
    idx = frame.index
    keep = (idx.hour > 9) | ((idx.hour == 9) & (idx.minute >= 0))
    keep &= (idx.hour < 17) | ((idx.hour == 17) & (idx.minute <= 30))
    return frame[keep]
```

This is a strictly bounded filter (drop rows, never invent them), applied once inside
`download_new_intraday_data` (§2.2) before the archive is saved — it never touches
`manual_operating_h_tuple`, `time_interpolation_new_sampling_rate`, or any c/d code path.

### 5.3 `RLTradingEnv.step_timestamp_list` / `predict_and_trade()`'s 16:59 schedule: no change in v1

Both are explicitly **not touched** in this pass, and this is a deliberate simplification, not an
oversight: `step_timestamp_list` (`rl_environments.py` L791‑803) is derived entirely from
`self.price_series` (still `env_interp_prices`, still `(8, 22)`-hour coverage, per §5.1) and from
`daily_prediction_hours` (still `{16}` across all currently-live presets, `c2`/`d2` per §1.5) —
since §4's live-inference wiring is deferred, there is no live b-preset observation for this pass to
affect. Likewise `predict_and_trade`'s 16:59 trigger (`function_schedule`, `workflow.py` L700) is a
cross-preset constant unrelated to which data source backs `b` specifically; revisiting it for the
whole system (all presets, XETRA-only) is the cross-cutting D1 resolution the roadmap describes, and
is explicitly out of scope for a b-only pass (§9).

---

## §6. Reliability: retry/backoff and never-silent failure logging

### 6.1 Retry: reuse `retry_decorator` as-is, with an explicit, honest caveat

**Decision: no new decorator.** `download_new_intraday_data` (§2.2) is wrapped with the existing
`retry_decorator` (`function_decorators.py` L69), exactly like every other `workflow.py` scheduled
function:

```python
@retry_decorator(exceptions=(Exception,), on_error_callback=chatter, retries=4, delay=60)
def _download_new_intraday_data_with_retry(data_manager):
    data_manager.download_new_intraday_data()
```

`exceptions=(Exception,)` is a deliberate broadening from `retry_decorator`'s narrower default list
(`ValueError, AttributeError, IndexError, WebDriverException, TypeError, KeyError`, none of which is
guaranteed to be yfinance's actual rate-limit/network exception class): **the exact exception type
yfinance raises on rate-limiting is version-dependent and not verified in this pass** (verifying it
would mean triggering a live rate-limit against a real external service, which the commissioning
brief explicitly asked not to do) — catching broadly and bounding via `retries=4` is the honest,
stated choice over guessing a class name. **Caveat, stated plainly:** `retry_decorator`'s `delay`
parameter is flat, not exponential (`time.sleep(delay)`, L106, same value every attempt) — `delay=60`
here is a fixed one-minute pause between the 4 attempts, not true backoff. This is judged adequate
for a once-daily cron-scheduled download (not a tight request loop), matching this codebase's
existing convention of reusing `retry_decorator` uniformly rather than building bespoke backoff per
call site. A real exponential-backoff extension to `retry_decorator` itself (e.g. an `exponential:
bool` flag) is named here as a legitimate future enhancement, not implemented in this pass (§9) —
it would change a shared utility used by every other scheduled function.

### 6.2 `StockPriceDataManager.update()`: intraday refresh is a separate, independently-degrading step

`update()` (`preprocessing.py` L490‑517) is extended with one new, independently-caught call — the
existing daily-download + four-sampling-rate-interpolation flow is **completely unchanged**,
including its own error behaviour (it still raises on failure, exactly as today):

```python
def update(self, force_include_scraped: bool = None):
    print(f"Downloaded data ranged from\t{self.downloaded_data_time_range[0]} to {self.downloaded_data_time_range[1]}")
    self.download_new_data()
    print(f"now ranges from\t\t\t\t{self.downloaded_data_time_range[0]} to {self.downloaded_data_time_range[1]}")

    # NEW -- intraday archive refresh, independently caught (§6.3): a yfinance outage must never
    # abort the rest of update()'s existing, working AlphaVantage + interpolation flow.
    intraday_result = None
    if self.intraday_download_dir is not None:
        try:
            _download_new_intraday_data_with_retry(self)
            intraday_result = 'success'
        except Exception as e:
            print(f"WARNING: intraday archive refresh failed: {e!r}")
            intraday_result = repr(e)
    self._last_intraday_update_result = intraday_result   # read by workflow.py's logging step (§6.3)

    if force_include_scraped is not None:
        old_include_scraped = self.include_scraped_downloads; self.include_scraped_downloads = force_include_scraped
    print(f"\nInterpolated data ranged from\t{self.interp_data_time_range[0]} to {self.interp_data_time_range[1]}")
    self.update_interpolated_data()
    print(f"now ranges from\t\t\t\t\t{self.interp_data_time_range[0]} to {self.interp_data_time_range[1]}")
    if force_include_scraped is not None: self.include_scraped_downloads = old_include_scraped
```

This directly answers the commissioning brief's item 6: **`update()` always succeeds for its
existing AlphaVantage/interpolation responsibilities regardless of intraday outcome** — the only
degradation is that `b_real_intraday_prices` (§3.1) returns yesterday's (or older) archive snapshot,
and `_resolve_price_series('b')`'s own `try/except ValueError` (§3.2) only engages if the archive is
*empty*, not merely stale — a stale-but-present archive is used as-is (not silently discarded), per
§2.3's "leave the gap, log it" policy.

### 6.3 Never-silent: logging + alerting, mirroring `SCRAPER_MIGRATION_AGENDA.md` §6's established pattern

The scraper migration's own explicit lesson (`SCRAPER_MIGRATION_AGENDA.md` §1.1: a 4-month silent
production outage from an unmonitored external-data call) applies verbatim here — a brand-new
external dependency (yfinance) must not repeat it. New path constant and pure trigger function in
`workflow.py`, same idiom as `SCRAPER_MIGRATION_AGENDA.md` §6.1‑6.2 (`evaluate_scrape_streak`) and
`PHASE2_IMPLEMENTATION_AGENDA.md` §4b's `monitor_drift` ("the file *is* the state"):

```python
INTRADAY_TRACKING = DATA / "intraday_tracking"   # NEW path constant

def evaluate_intraday_download_streak(succeeded: bool, prev_consecutive_failures: int) -> tuple[bool, int]:
    """Pure function, no I/O -- unit-testable without a real download or log file."""
    consecutive = 0 if succeeded else prev_consecutive_failures + 1
    return consecutive, consecutive >= 3

def log_intraday_download_result(data_manager) -> None:
    """Called at the end of every data_manager.update() (both fine_tune_predictors and
    predict_and_trade already call update() -- this hooks in once, at the call site, not inside
    update() itself, to keep preprocessing.py free of workflow-level chatter/logging concerns."""
    log_path = INTRADAY_TRACKING / "intraday_download_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    succeeded = (data_manager._last_intraday_update_result == 'success')
    prev = 0
    if log_path.exists():
        prev_df = pd.read_csv(log_path)
        if len(prev_df) > 0: prev = int(prev_df.iloc[-1]['consecutive_failures'])
    consecutive, should_alert = evaluate_intraday_download_streak(succeeded, prev)
    row = pd.DataFrame([{'run_timestamp': pd.Timestamp.now(), 'succeeded': succeeded,
                         'result': data_manager._last_intraday_update_result,
                         'consecutive_failures': consecutive, 'alerted': should_alert}])
    row.to_csv(log_path, mode='a', header=not log_path.exists(), index=False)
    if should_alert:
        chatter(f"*INTRADAY ARCHIVE ALERT*: yfinance intraday refresh has failed for {consecutive} "
               f"consecutive runs. b1/b2 training is degrading to synthetic data (§3.2) until this "
               f"is fixed -- see PHASE3_1_INTRADAY_DATA_AGENDA.md §6.")
```

Call sites: append `log_intraday_download_result(data_manager)` immediately after each of the two
existing `data_manager.update(...)` calls (`fine_tune_predictors`, `workflow.py` L367;
`predict_and_trade`, `workflow.py` L544). No new `function_schedule` entry (same reasoning as both
precedent agendas: this logging is inline with an already-scheduled call, not a standalone job). Add
`"describe intraday status"` to `request_map` (`workflow.py` L735‑760), returning a formatted tail
of `intraday_download_log.csv` — read-only, mirrors `"describe drift status"`/`"describe scrape
status"`'s role.

---

## §7. Validation gate and cutover plan for the live models

### 7.1 The unavoidable arithmetic: the archive starts at zero, b1/b2 need real history to even form one sample

b1 = `(sampling_rate_minutes=60, daily_prediction_hour=16, predict_before=True, rolling_window_size=
42, forecast_horizon=14)`; b2 = `(60, 16, True, 70, 14)` — both independently re-verified identical
in `predictors.py` L960‑961 (`NNPredictor.__init__`'s local dict) and L2576‑2577
(`PredictorManager.preset_type_dict`). Because `daily_prediction_hour=16` with
`sampling_rate_minutes >= 60` selects exactly one row per trading day (`create_rolling_window_view`,
`preprocessing.py` L700‑703), b1/b2 behave like the daily-cadence c-presets in sample count per
calendar time, **not** like 14-rows-per-day. This yields the following back-of-envelope milestones
(derived from the verified `RW`/`FH` constants above, deliberately labelled as an estimate, not a
measurement):

| Milestone | Trading days needed | Approx. wall-clock (weekdays only) | What becomes possible |
|---|---|---|---|
| First b1 sample formable | RW+FH = 42+14 = 56 | ~11 weeks | `prepare_data()` succeeds; nothing trainable yet |
| First b2 sample formable | RW+FH = 70+14 = 84 | ~17 weeks | same, b2 |
| Bare single-split gate (b2; ~30 val / ~100+ train samples) | ~220 | ~10-11 months | §7.2's single-split paired comparison becomes minimally credible |
| Stage-C-style walk-forward (matching c's 8-fold/182-day scheme) | ~1,700+ | several years | full fold-based gate, comparable rigor to today's c/d Stage C |

This table is the central, unavoidable consequence of "the archive starts at zero" (§2.4) — it is
why the cutover plan below is two-phase rather than a single validation step.

### 7.2 Phase A (available within roughly a year): single-split paired comparison via `predictor_parametrisation_loop` directly

`run_stage_b_sweep` (`predictors.py` L3272‑3292) cannot be reused as-is for this comparison, because
it derives `price_series` internally from `STAGE_B_CATEGORY_FRAME[category]` (L3281, L3291) and
would collide (`TypeError: multiple values for keyword argument 'price_series'`) if the same keyword
were also supplied via `**grid_and_constants`. **Decision: call `predictor_parametrisation_loop`
directly** (it already accepts `price_series` as an ordinary constant kwarg, `predictors.py`
L3038/L3164‑3166) for this one-off, bypassing the wrapper — the category-frame constants
(`sampling_rate_minutes=60, daily_prediction_hour=16, predict_before_daily_prediction_hour=True`)
are supplied explicitly instead of via the wrapper:

```python
from src.pipeline.predictors import predictor_parametrisation_loop, LSTMPredictor

for preset, rw, fh in [('b1', 42, 14), ('b2', 70, 14)]:
    predictor_parametrisation_loop(
        LSTMPredictor, evaluate_hit_rate=True, sort_metric='Val HR',
        n_train_epochs=60, early_stopping_patience=10, n_repeats=3, base_seed=0,
        results_csv_path=OUT / f'intraday_gate_{preset}.csv',
        record_naive_baseline=True, catch_errors=True,
        sampling_rate_minutes=60, daily_prediction_hour=16, predict_before_daily_prediction_hour=True,
        rolling_window_size=rw, forecast_horizon=fh,
        price_series=[data_manager.b_interp_prices, data_manager.b_real_intraday_prices],  # the ONE swept axis
        hidden_lstm_layer_size=64, n_lstm_layers=3, dropout=0.0, input_representation='returns',
        lambda_dir=0.0, weight_decay=0.0, lambda_cls=0.0, class_balanced=True, lambda_vol=0.0,
        use_volume_feature=False)
```

**2026-07-26 correction:** the snippet above originally specified `dropout=0.3, input_representation=
'ratio'` — the collapse-prone "incumbent" config. That was wrong even when written (2026-07-21): the
`returns`/`dropout=0.0` fix had already been validated twelve days earlier (2026-07-09, Stage C
attribution arm) and is this project's current best-known predictor config
(`FINDINGS_LEDGER.md` #1). Caught during the 2026-07-26 full-history documentation audit
(`INSIGHT_ACTION_LOG.md` §0.7) before this sweep was ever executed — fixed in place rather than run
as originally written. Note this doesn't change the point of the sweep (real vs. synthetic b-data,
non-regression gate on Val HR) — both arms now use the corrected config.

Sweeping `price_series` as a two-element **list** (`isinstance(v, list)`, L3084) is legitimate here
— `price_series` is not a `STAGE_B_CONFIG_KEYS` entry (it is not meant to be a recorded/grouped
config key across categories), but nothing in `predictor_parametrisation_loop` forbids sweeping it,
and this is exactly the "paired, single-variable" comparison discipline
`MULTI_FEATURE_VOLUME_AGENDA.md` §7.5 established for an analogous gate. **Decision gate:** read the
resulting CSV via `rank_stage_b_results` (`predictors.py` L3313); the real-data arm must not show
`collapsed-output`/`direction-collapsed` flags and must not underperform the synthetic arm by more
than 1 effective SE on Val HR (same significance-gate machinery already built, §L3414‑3434) — this
is a **non-regression** bar, not a "must be strictly better" bar, matching the commissioning brief's
explicit instruction not to assume real data is automatically superior.

### 7.3 Phase B (gated on real history accumulating for years): extend Stage C to category `'b'`

`_CATEGORY_FOLD_DEFAULTS` (`evaluation.py` L488‑491) currently only has `'c'`/`'d'` keys;
`walk_forward_validate` (L494) raises `ValueError` for any other category (L569‑570). The **only**
change needed once enough real history exists:

```python
_CATEGORY_FOLD_DEFAULTS = {
    'b': {'n_folds': 4, 'val_window_days': 182, 'n_train_epochs': 60},   # NEW; mirrors c's per-fold
                                                                          # window (1 sample/day cadence,
                                                                          # §7.1), fewer folds until the
                                                                          # archive has c/d-scale history
    'c': {'n_folds': 8, 'val_window_days': 182, 'n_train_epochs': 60},
    'd': {'n_folds': 4, 'val_window_days': 365, 'n_train_epochs': 80},
}
```

`STAGE_B_CATEGORY_FRAME['b']` (`predictors.py` L3266) and `STAGE_B_INCUMBENTS['b']` (L3298) already
exist and are already correct — no other Stage C code change is required; `run_stage_c_validation`
(`evaluation.py` L810) already resolves `price_series = getattr(data_manager,
STAGE_B_CATEGORY_FRAME[category][1])` (L899), so passing a `data_manager` whose `b_interp_prices`
has been temporarily monkey-patched to `b_real_intraday_prices` (or, cleaner, a small
`STAGE_C_CANDIDATES`-style bespoke driver reusing `walk_forward_validate` directly with
`price_series=data_manager.b_real_intraday_prices`) reuses the exact same fold machinery c/d already
trust. **Do not attempt Phase B before the archive has enough history for at least 4 non-overlapping
182-day folds** (§7.1's bottom row) — running it prematurely would produce folds with too few
training samples to be trainable at all (`LSTMPredictor`'s own default 64-hidden/3-layer geometry),
not merely noisy.

### 7.4 Cutover mechanics once both gates pass

- **Retrain from scratch, not incremental fine-tune.** The existing synthetic-data checkpoints were
  fit on a fundamentally different input distribution (invented hourly values vs. real intraday
  moves); warm-starting into a different data distribution is the same anti-pattern
  `train_fresh_predictors`'s own docstring already rejects for the Phase 1 normalisation change
  (`predictors.py` L2900‑2910: "warm-starting into a different input-scaling scheme is worse than
  random init"). Use `PredictorManager.train_fresh_predictors(architectures=['LSTM'],
  presets=['b1','b2'], ...)` (L2896) once `_resolve_price_series` (§3.2) is pointed at the real
  archive.
- **Old synthetic-data checkpoints: kept, not discarded**, as the documented fallback path §3.2's
  `try/except ValueError` already encodes structurally (if the archive ever becomes unavailable,
  `_resolve_price_series` degrades to `b_interp_prices` and any *newly retrained* model on that day
  would again be synthetic-data-trained — this is a feature of the fallback design, not a reason to
  delete old checkpoints).
- **No shadow/parallel-run period beyond what §7.1‑7.3 already are** — b1/b2 are not live today
  (§1.5), so there is no existing production traffic to run "in parallel" against; the walk-forward
  gate (§7.3) *is* the out-of-sample evidence a shadow period would otherwise provide.
- **Flipping `predictors_to_include` live is a separate, explicit decision** gated on §4's
  live-inference wiring landing — not automatic once §7.2/§7.3 pass.

---

## §8. Verification / smoke-test plan

Mirrors this repo's established discipline (throwaway scripts, not committed unless stated).

1. **Archive round-trip.** Call `download_new_intraday_data()` twice in a row against a scratch
   `intraday_download_dir` (not `INTRADAY_PRICE_DOWNLOADS`); assert the second run's saved frame is a
   superset of the first's rows for all shared timestamps (no data loss on re-fetch), and that
   `keep='last'` dedup means any timestamp present in both runs takes the *second* run's value.
2. **tz-normalisation.** Assert `download_new_intraday_data`'s saved archive has a tz-naive index
   (`.tz is None`) regardless of what `yf.download` returns for the installed yfinance version.
3. **XETRA filter.** Feed `_filter_to_xetra_hours` a synthetic frame with rows at 8:45, 9:00, 12:00,
   17:30, 17:45, 18:15; assert exactly {9:00, 12:00, 17:30} survive.
4. **Gap tolerance in `b_real_intraday_prices`.** Construct an archive series with one isolated
   missing hourly print and one 3-day gap (e.g. a weekend plus one extra missed day); assert the
   isolated print is forward-filled (`ffill(limit=1)`) and the 3-day gap is **not** filled (remains
   absent, not interpolated) — directly exercises §2.3/§3.1's "leave the real gap" contract.
5. **`_resolve_price_series` fallback.** Point `intraday_download_dir` at an empty scratch
   directory; assert `_resolve_price_series('b')` prints the documented warning and returns
   `b_interp_prices` (not a crash) — exercises §3.2's `try/except ValueError` path end-to-end.
6. **`update()` resilience.** Monkey-patch `download_new_intraday_data` to raise; assert
   `data_manager.update()` still completes and still produces fresh `b_interp_prices`/
   `c_interp_prices`/`d_interp_prices`/`d_interp_volume` files (i.e. the existing flow is unaffected)
   — exercises §6.2 end-to-end.
7. **Alert streak logic** (pure function, no files, mirrors both precedent agendas' item 6-style
   test): call `evaluate_intraday_download_streak(False, 0)`, `(False, 1)`, `(False, 2)` in sequence;
   assert `should_alert` is `False, False, True` on the three calls, and that a single
   `succeeded=True` call anywhere resets `consecutive_failures` to 0.
8. **Phase A gate dry run** (only once the archive has *some* history — even a synthetic scratch
   series standing in for a longer real archive is fine for a mechanics check): run §7.2's
   `predictor_parametrisation_loop` call with a tiny fabricated `price_series` pair and
   `n_train_epochs=2`; assert both rows complete without error and `rank_stage_b_results` produces a
   ranked frame with both `price_series` variants represented (mechanics check only — no claim about
   the actual numbers this early).
9. **`walk_forward_validate('b', ...)` mechanics** (post §7.3's `_CATEGORY_FOLD_DEFAULTS['b']`
   addition): with a long-enough fabricated series (even a stand-in, not real archive data), assert
   the same cross-fold tripwires c/d already rely on (`evaluation.py` L671‑683: contiguity,
   non-overlap, strictly-increasing `n_train`) hold for category `'b'` too — this is purely a
   mechanics check that the new `_CATEGORY_FOLD_DEFAULTS` entry didn't break anything structural, not
   an early attempt at the real Phase B gate itself.

---

## §9. Explicit non-goals

1. **No changes to `c`/`d` presets or Alpha Vantage's daily pipeline** — `get_data_from_alphavantage`,
   `update_interpolated_data`'s existing four-sampling-rate loop, `_resolve_price_series`'s `c`/`d`
   branches, `STAGE_B_CATEGORY_FRAME['c'/'d']`, `_CATEGORY_FOLD_DEFAULTS['c'/'d']` all stay
   byte-identical.
2. **No Twelve Data implementation** — v1 is yfinance-only per the already-recorded roadmap leaning;
   a future fallback source is a named follow-up, not designed further here.
3. **No LSTM/Transformer architecture changes** — b1/b2 keep their existing geometry
   (`hidden_lstm_layer_size`/`n_lstm_layers`/etc.); only the price series backing them changes.
4. **No `RLTradingEnv` reward/action logic changes, and no live-inference wiring landed in this
   pass** — §4 is a precise design for a deliberately deferred follow-up, not part of this agenda's
   deliverable; `predictors_to_include` stays `c2, d2` (`input/env_configuration.txt`) until that
   follow-up lands and its own review happens.
5. **No change to `manual_operating_h_tuple`, `time_interpolation_new_sampling_rate`,
   `step_timestamp_list`, or `predict_and_trade`'s 16:59 schedule** — all explicitly scoped out per
   §5's reasoning (shared, cross-preset state; changing it would leak into c/d).
6. **No certificate-scraping/`web_interaction.py`/`financial_products.py` changes** — unrelated,
   already-in-progress separate migration (`SCRAPER_MIGRATION_AGENDA.md`).
7. **No exponential-backoff extension to `retry_decorator` itself** — flagged as a legitimate future
   enhancement (§6.1), not implemented; the shared decorator is reused exactly as it exists today.
8. **No attempt to independently re-verify yfinance's rate limits, rolling-window ceiling, or exact
   rate-limit exception type** — per the commissioning brief's explicit instruction, R1's findings
   are taken as already-decided, and no new live scraping/API probing was performed in writing this
   document.
9. **No Phase B (Stage C walk-forward for `'b'`) attempted before the archive has enough history**
   (§7.1/§7.3's explicit threshold) — attempting it early would produce a false "b1/b2 real-data
   regression" or false "improvement" signal from starved folds, not real evidence either way.

---

## §10. Order of operations (commit-sized)

1. `workflow.py`: add `INTRADAY_PRICE_DOWNLOADS`, `INTRADAY_TRACKING` path constants (§2.1, §6.3) —
   pure config, no dependencies.
2. `preprocessing.py`: `StockPriceDataManager` constructor additions
   (`intraday_download_dir`/`intraday_ticker`/`intraday_duration_days`), `downloaded_intraday_prices`,
   `download_new_intraday_data`, `_filter_to_xetra_hours`, `b_real_intraday_prices` (§2.2, §2.3,
   §3.1, §5.2) — pure additions, `get_data_from_yahoo`/`get_data_from_alphavantage`/
   `time_interpolation_new_sampling_rate` untouched. Run §8 items 1‑4 before proceeding.
3. `predictors.py`: the `_resolve_price_series('b')` try/except switch (§3.2) — the one, minimal,
   training-path change. Run §8 item 5.
4. `preprocessing.py`: `StockPriceDataManager.update()`'s new independently-caught intraday-refresh
   step (§6.2). `workflow.py`: `evaluate_intraday_download_streak`, `log_intraday_download_result`,
   call sites after both existing `data_manager.update(...)` calls, `"describe intraday status"` in
   `request_map` (§6.3). Run §8 items 6‑7.
5. Let the archive accumulate in production (no further code changes needed — this is a waiting
   period, not idle: monitor `intraday_download_log.csv`/chatter for silent-failure regressions per
   §6, exactly the discipline `SCRAPER_MIGRATION_AGENDA.md` established).
6. Once §7.1's single-split threshold is plausibly met: run §7.2's Phase A gate. Record the outcome
   (either way) — do not proceed past a failed gate.
7. Only if Phase A passes, and only once §7.1's Stage-C threshold is plausibly met (this may be
   commit 6 and commit 7 separated by a long calendar gap, not a short one): `evaluation.py`'s
   `_CATEGORY_FOLD_DEFAULTS['b']` addition (§7.3); run §8 item 9, then the real Phase B gate (§7.3).
8. Only if Phase B passes: retrain b1/b2 from scratch via `train_fresh_predictors` (§7.4) as its own
   commit/run, reviewed independently before proceeding to step 9.
9. Only as a separate, later, explicitly-reviewed change: implement §4's live-inference wiring
   (`RLTradingEnv.predictor_price_series_overrides`, `get_predictor_input`'s override branch) and,
   separately again, flip `predictors_to_include` to include `b1`/`b2` in `input/
   env_configuration.txt` (or via `do toggle b1`/`do toggle b2`). This step is out of scope for this
   agenda's own deliverable (§9) and is named here only so the coding agent implementing steps 1‑8
   knows precisely what comes next and why it isn't bundled in.
