# Multi-Feature Volume Agenda — adding trading volume as a second input channel

**Context.** The direction-signal investigation (`DIRECTION_SIGNAL_INVESTIGATION.md`,
`B1PRIME_VALIDATION_AND_B2_DESIGN.md`, `STAGE_C_WALK_FORWARD_AGENDA.md`,
`TRANSFORMER_DIRECTION_HEAD_AGENDA.md`, `TRANSFORMER_SANITY_ASSESSMENT.md`) concluded that the
price-alone predictors sit near the literature-calibrated ceiling for close-price-only signal
(fold-validated Dir AUC ≈ 0.56–0.61 for the best LSTM configs: **c** at RW90/FH8 and **d** at
RW56/FH6, both `input_representation='returns'`; see
`output/stage_c_walk_forward/2026-07-09 19_49_55 Stage C d geometry followup_summary.csv` and the
`2026-07-10 00_07_30 * architecture sweep v2` summaries). The agreed next lever is **one additional
input feature**, not more architecture/hyperparameter search on price alone. Volume is the chosen
feature because it is *already downloaded and silently discarded* (§1.1) — zero new API surface.

**Verdict in one paragraph.** Add trading volume as a second input channel, normalised **per-window
as the z-score of log-volume** (§4 — NOT the price path's ratio scheme, which is statistically
nonsensical for volume), plumbed as (a) a parallel interpolated-volume file convention in
`StockPriceDataManager` (§2), (b) a thin composition sibling of `create_rolling_window_view` that
calls the existing, untouched function twice and stacks channels (§3), (c) an
`use_volume_feature`/`volume_series` pair on `NNPredictor` with `input_size` threaded into both
model classes (§5) — with the LSTM's pre-LSTM FC layer becoming *mandatory* for >1 feature, and two
non-obvious forward-pass fixes (the LSTM's flattened `torch.roll` and the Transformer's dual-use
`linear_1`) that the briefing's "dormant multi-feature path" claim did not cover (§1.2). The
existing sweep harness needs **zero changes** for the first experiment (§6); the deliverable of
this pass is a single cheap paired comparison at the two known-best price-alone configs (§7.5),
gated before any larger sweep.

---

## §0. Scope in one paragraph (single-variable discipline — user-stated caution)

This pass adds **volume only**. No other data sources (other indices, VIX, rates, calendar
features), no feature-selection framework, no per-feature encoders or attention over features —
only the shared linear projection (`linear_1`) that already exists in both model classes. The
reasoning is sample-size arithmetic, not taste: the d-category has ~460 training samples at RW56
(measured, B2 sweep CSV), and the entire investigation just fought an output-collapse pathology
(F1/F5) that small-sample, high-input-dimension regimes aggravate. Every additional raw feature
multiplies `linear_1`'s input dimension and the LSTM's first-layer fan-in while the sample count
stays fixed. The question this pass answers is exactly: **"does even one well-motivated extra
feature move Dir AUC at all?"** — as cheaply and single-variable-cleanly as possible. If yes, a
generalised multi-feature framework is *future* work with its own agenda. If no, that is a
recorded negative result and the feature lever is de-prioritised.

---

## §1. Ground truth, verified against current code (line numbers re-checked 2026-07-13)

### 1.1 Claims from the briefing — confirmed

| # | Claim | Verified at |
|---|-------|-------------|
| 1 | Volume is downloaded and discarded. Raw CSVs have a real `5. volume` column back to 2014-10-23; `downloaded_prices` renames/extracts only open/high/low/close. | `preprocessing.py` L331 (`alpha_vantage_column_renaming` has no volume entry), L916 (`ts.get_daily`); checked `data/minutely_price_downloads/2026-06-21 * .csv` header + values (n=62,464 rows, min volume 1.0, no zeros/NaNs) |
| 2 | `time_interpolation_new_sampling_rate` (module-level, L429) takes a generic `price_series: pd.Series` and is reusable for volume unchanged. `update_interpolated_data` (L380) is its only single-series call site. | `preprocessing.py` L380–396, L429–565 |
| 3 | LSTM: `nn.LSTM(hidden_layer_size if use_pre_lstm_fc_layer else 1, ...)` **hardcodes input dim 1** when the pre-FC layer is off, regardless of `input_size` — so `use_pre_lstm_fc_layer=True` is *mandatory*, not optional, for >1 feature (else-branch feeds a `(B, RW, 2)` tensor into an LSTM declared with `input_size=1` → runtime shape error). Transformer's `linear_1 = nn.Linear(input_size, hidden_layer_size)` handles arbitrary `input_size` unconditionally. Both predictor subclasses currently pin `input_size=1`. | `predictors.py` L522–527 (LSTM), L122 (Transformer), L2002 (`LSTMPredictor.lstm_model`), L2231 (`TransformerPredictor.transformer_model`) |
| 4 | `create_rolling_window_view` (L568) is single-series: 1-D `sliding_window_view` for X and Y; the `daily_prediction_hour` mask (L602–629) is computed from the input series' own dates. | `preprocessing.py` L568–637 |
| 5 | `normalise_windows` (L54) and the `'ratio'`/`'returns'` transform in `prepare_data` (L1481–1493) assume single-feature 2-D X. The `Normaliser` docstring (L17–28) even anticipates "Phase 3.2's volume scaling" but is a *globally-fit* z-scorer — exactly the leakage shape Phase 1 removed; do not resurrect it (§4.3). | `preprocessing.py` L17–80; `predictors.py` L1458–1495 |

### 1.2 Deltas the briefing did NOT cover (found in this verification — all load-bearing)

1. **`TimeSeriesDataset` unconditionally `np.expand_dims(x, 2)`** (`predictors.py` L43). A 3-D
   multi-feature X would become 4-D and crash the LSTM. Needs a 2-line ndim guard (§5.4).
2. **`LSTMModel.forward`'s recursive feedback uses a *flattened* `torch.roll`** (L604:
   `torch.roll(x, shifts=-1)` — no `dims`; PyTorch flattens, rolls, restores shape). For
   `(B, RW, 1)` this "works" only because the one polluted slot (`x[:, -1]`) is immediately
   overwritten at L605. For `(B, RW, 2)` a flat roll shifts by one **feature slot**, not one
   timestep — silently garbage. Multi-feature needs `dims=1` plus channel-aware overwrite (§5.2).
3. **`TransformerModel` uses `linear_1` for two different things**: embedding the `input_size`-dim
   encoder input (L239) *and* embedding scalar (1-dim) decoder-feedback values during
   teacher-forced/autoregressive decoding (L311, L315). With `input_size=2` the decoder-feedback
   calls crash (Linear expects 2 features, gets 1). Needs a separate 1→d_model projection for the
   decoder path when `input_size > 1` (§5.3).
4. **`evaluation.transition_masks` (L103) consumes `X_val` directly** (via
   `subgroup_direction_report`, called by `predictor_parametrisation_loop` at `predictors.py`
   L2942) and computes `X.mean(axis=1)` on an assumed-2-D ratio-space X. A 3-D X produces shaped
   garbage in the MA-flip subgroup columns. One-line guard (§6.4).
5. **`NNPredictor.predict()` (L1727) is single-window, single-feature** (`unsqueeze(dim=2)` at
   L1759): the RL env's live-inference path (`rl_environments.py` L969). Guarded with a clear
   error for volume models this pass; full extension deferred (§8).
6. *(observed, out of scope, pre-existing)* Under `'returns'`, the LSTM/Transformer recursive
   feedback inserts a **ratio-space** prediction into a **returns-space** input window
   (`predictors.py` L604–606 semantics vs L1493's `np.diff * 100`). All B2/Stage C returns models
   were trained under this inconsistency, so it is a constant of the comparison, not a confound
   introduced here. Flagged for a future audit; do not fix in this pass (it would invalidate the
   byte-identical baseline).

### 1.3 Data-quality ground truth for volume itself (measured, not assumed)

From `data/minutely_price_downloads/2026-06-21 14_21_06 DAX price data 2014-10-23 to 2026-06-18.csv`:

- **Heavy-tailed:** raw skew 33.8; range 1 → 486,290 (5+ orders of magnitude). `log1p` skew −0.38
  (near-symmetric). This alone decides §4 empirically.
- **No zeros/NaNs** in the raw column (min 1.0), and time-interpolation is a convex combination of
  positive values, so interpolated volume stays > 0. The log transform still gets a floor guard.
- **Heterogeneous row semantics:** the file mixes legacy intraday rows (median 9 rows/day, each
  carrying *interval* volume, median 300) with `get_daily` rows carrying *full-day* volume. Daily
  **sums** have a level break (median ≈ 4.6k pre-2024 vs ≈ 31.5k after — partial-day sampling in
  the legacy era). Consequences: (a) `downloaded_volume` must aggregate to daily sums (§2.1) so a
  day is the homogeneous unit; (b) the per-window normalisation must be level-shift-robust — a
  second argument for the window-local z-score (§4); (c) §7.4 requires a break-date diagnostic
  before the experiment is interpreted.
- **Expectation-setting:** the AlphaVantage `'DAX'` ticker is an ETF proxy (2014 price ≈ 19.85);
  its share volume is a thin, noisy proxy for DAX-wide activity (median 300 shares/day-row early
  on). Volume may well carry ≈ nil incremental signal *in this particular series* — a clean null
  at §7.5's gate is a valid, publishable outcome of this pass, exactly like the Transformer
  agenda's AUC ≈ 0.5 stance.

---

## §2. Data layer: interpolated volume alongside interpolated price

### 2.1 `StockPriceDataManager.downloaded_volume` (new property, mirrors `downloaded_prices` L325)

```python
@property
def downloaded_volume(self) -> pd.Series:
    """
    Daily-aggregated trading volume from the most recent raw download, indexed at date + 16h
    (matching get_data_from_alphavantage's 'open' timestamp convention, L923–925, so the
    interpolation grids for price and volume share the same date_start after the
    custom_start_h_min_tuple replace at L512). Aggregation to calendar-day sums is REQUIRED,
    not cosmetic: raw rows mix per-interval (legacy intraday) and per-day (get_daily) volumes
    (§1.3) -- summing per day makes 'one day of observed volume' the homogeneous unit.
    No scraped concat: there is no scraped volume source (see §3.2 for why this is safe).
    """
    frame = self.downloaded_price_frame.rename(columns={'5. volume': 'volume'})
    daily = frame['volume'].groupby(frame.index.normalize()).sum()
    daily.index = daily.index + pd.Timedelta('16h')
    daily.name = 'volume'; daily.index.name = 'date'
    return daily
```

Body illustrative, contract normative: daily sums, `16h` timestamps, series name `'volume'`,
index name `'date'`, no scrape branch.

### 2.2 Interpolated-volume files: reuse `time_interpolation_new_sampling_rate` verbatim

Extend `update_interpolated_data` (L380) with a second loop body (or a second inner call) —
**no change to the interpolation function itself**:

```python
raw_volume_series = self.downloaded_volume
for sampling_rate_str in [... same four rates ...]:
    time_interpolation_new_sampling_rate(price_series=raw_volume_series,
                                         datetime_column='date',
                                         new_sampling_rate=sampling_rate_str,
                                         moving_average_window_size=None,
                                         custom_start_hour=self.custom_start_h_min_tuple[0],
                                         custom_start_minute=self.custom_start_h_min_tuple[1],
                                         verbose=False,
                                         manual_operating_hours=self.manual_operating_h_tuple,
                                         save_path=self.interpolated_files_dir,
                                         save_title_identifier=f'{self.ticker_symbol} volume')
```

Semantics note (accepted simplification): interpolation *point-samples* the daily-volume level at
each grid timestamp — it does not sum volume over c/d buckets. A weekly-sum aggregate is a
different (plausible) feature; deliberately out of scope (§8) to keep the price/volume plumbing
symmetric and the experiment single-variable.

### 2.3 File-title collision analysis (`filemgmt.file_title` L7 / `most_recent_file` L29 — checked)

`most_recent_file` matches by *substring* on **all** keywords. Existing price lookups key on
`[ticker_symbol, sampling_rate_str, price_column]` (e.g. `['DAX', '7d', 'open']`,
`preprocessing.py` L263–312). New volume file titles will be
`"YYYY-MM-DD HH_MM_SS  DAX volume Interpolated Prices at 7d from ... .csv"` (the
`save_title_identifier` lands between timestamp and the fixed "Interpolated Prices at" stem,
L560–562). Both directions verified against the actual on-disk convention
(`data/interpolated_prices_dax/`):

- Price lookup matching a volume file: requires `'open'` (or `'close'`) ⊂ volume title — **no**.
- Volume lookup (`['DAX', '7d', 'volume']`) matching a price file: requires `'volume'` ⊂ price
  title — **no**.
- The sampling-rate keyword (`'15min'`/`'60min'`/`'1d'`/`'7d'`) is unambiguous within the existing
  convention (no substring aliasing among the four, and no `1d`-like substring occurs in the
  `YYYY-MM-DD` date-range segment).

New read-out properties, one per category, mirroring L279–312 exactly:

```python
@property
def c_interp_volume(self) -> pd.Series:
    """ Interpolated daily-sum volume at c-predictor sampling rate. """
    return read_price_csv(
        filemgmt.most_recent_file(self.interpolated_files_dir, suffix_to_consider=".csv",
                                  file_title_keywords=[self.ticker_symbol, self.c_sampling_rate_str, 'volume']),
        date_column='date', price_column='volume')
```

plus `b_interp_volume` / `d_interp_volume` (and `a_`/`env_` only if ever needed — not this pass;
b/c/d suffice and b is excluded from the experiment anyway). `read_price_csv` (L718) works
unchanged with `price_column='volume'`.

### 2.4 Backfill

Historical raw downloads already contain the full volume history (§1.1), so **no re-download**:
one throwaway snippet (not committed) instantiates the production `StockPriceDataManager` and
calls the §2.2 volume loop once to create the initial four volume files. Thereafter
`update()`/`update_interpolated_data()` maintains them on the normal schedule.

---

## §3. Windowing: aligned two-channel X, price-only Y

### 3.1 Design choice: composition sibling, NOT modification of `create_rolling_window_view`

`create_rolling_window_view` (L568) stays **byte-untouched**. A new module-level sibling composes
it:

```python
def create_rolling_window_views_aligned(primary_series: pd.Series,
                                        secondary_series: pd.Series,
                                        rolling_window_size: int, forecast_horizon: int = 1,
                                        daily_prediction_hour: int = None,
                                        sampling_rate_minutes: int = 15,
                                        predict_before_daily_prediction_hour: bool = False,
                                        verbose: bool = False,
                                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Windows a primary (price) and a secondary (volume) series over an identical index and
    sample mask. Returns (X_primary, X_secondary, Y, X_dates, Y_dates):
      X_primary, X_secondary : (n_samples, rolling_window_size) -- RAW windows, unnormalised
      Y                      : (n_samples, forecast_horizon)    -- from the PRIMARY series ONLY
    The secondary series is an input-only feature: it never contributes targets.
    """
    # 1) alignment (normative): reindex secondary onto primary's index and fail loudly on gaps --
    #    silent intersection/truncation is rejected because it would move the val-block boundary
    #    depending on which feature set is in use (a cross-config comparability leak):
    secondary = secondary_series.reindex(primary_series.index)
    if secondary.isna().any():
        raise ValueError(
            f"{int(secondary.isna().sum())} primary timestamps missing from the secondary series "
            "(likely cause: scraped intraday price rows extend the price series past the last "
            "volume interpolation -- see agenda §3.2; re-run update_interpolated_data or pass a "
            "non-scraped price series).")
    # 2) two calls to the existing, untouched function:
    X_p, Y, X_dates, Y_dates = create_rolling_window_view(primary_series, rolling_window_size,
                                                          forecast_horizon, daily_prediction_hour,
                                                          sampling_rate_minutes,
                                                          predict_before_daily_prediction_hour, verbose)
    X_s, _Y_s, X_dates_s, _ = create_rolling_window_view(secondary, rolling_window_size,
                                                         forecast_horizon, daily_prediction_hour,
                                                         sampling_rate_minutes,
                                                         predict_before_daily_prediction_hour, False)
    # 3) the alignment tripwire (hard assert, always on): identical index => identical
    #    daily_prediction_hour mask => identical X_dates, bit for bit. _Y_s is discarded.
    assert np.array_equal(X_dates, X_dates_s), "primary/secondary window dates diverged"
    assert X_p.shape == X_s.shape
    return X_p, X_s, Y, X_dates, Y_dates
```

Justification of the composition choice over extending the existing function: (a) the byte-identical
regression guarantee for every single-feature caller (§7.2) holds *trivially* — the legacy function
is not edited; (b) the `daily_prediction_hour` mask question ("is the mask valid for the second
series?") is answered *by construction and asserted*, not argued: the mask at L602–629 is a pure
function of the input series' index, and step 1 forces the indices equal, so the two internal masks
are the same array of booleans — the `np.array_equal(X_dates, ...)` assert makes any future drift
loud; (c) the cost of the discarded volume-Y windowing is microseconds (stride-tricks views).

### 3.2 Is index equality actually guaranteed upstream? (checked, with the one exception flagged)

Both interpolated series are produced by the same function with the same
`custom_start_h_min_tuple`, `manual_operating_hours`, weekend exclusion, and frequency, from raw
series whose `date_start.replace(hour=16, minute=0)` (L512) lands on the same timestamp (§2.1's
16h convention). Start, frequency and filtering being equal, the grids are equal **iff the raw end
timestamps land in the same grid bucket** — true whenever both were interpolated from the same
download generation. The one real divergence source is `include_scraped_downloads=True`
(`downloaded_prices` L335–347): scraping appends an intraday price point with **no volume
counterpart**. That is a production-path concern only (research runs read the interpolated files,
which are regenerated jointly by §2.2), and it is why §3.1 *reindexes and fails loudly* instead of
assuming: the error message names the cause. No `.align()`-and-truncate fallback — see the
normative comment in the snippet.

---

## §4. The normalisation design decision (the one real judgment call)

### 4.1 Options weighed

**(a) Per-window ratio, mirroring price (`V / V[:, -1:]`) — REJECTED.** The price scheme works
because price is (locally) a random walk: the window's last value is an unbiased, low-variance
reference for the window's scale, ratios hover near 1.0, and the *target* is denominated in the
same reference. None of this holds for volume: (i) volume has no "current level ≈ future level"
martingale property — `V[-1]` is a noisy single draw from a heavy-tailed distribution, so dividing
a window by it injects the reference draw's noise into all RW inputs multiplicatively; (ii)
measured tails (§1.3: raw skew 33.8, range 1→486k) mean `V/V[-1]` can span ~10⁵ within one
training set — precisely the "huge dynamic range into a linear layer" failure mode that Phase 1's
ratio normalisation existed to prevent for price; (iii) there is no Y in volume-space, so the
scheme's one structural advantage (shared denominator with the target) buys nothing.

**(b) Per-window z-score of log-volume — CHOSEN.** Formula, normative:

```
L = log(max(V, 1.0))                                # elementwise; V > 0 measured, floor is belt-and-braces
Z = (L - mean(L, axis=1, keepdims=True)) / (std(L, axis=1, keepdims=True) + 1e-8)
```

- `log` first: turns the multiplicative, heavy-tailed volume scale into an additive, near-symmetric
  one (measured: skew 33.8 → −0.38). Spikes become O(1) deviations instead of 100× outliers.
- per-window z-score second: encodes exactly the hypothesis being tested — *"is trading activity
  elevated or depressed relative to its own recent norm, and with what within-window shape?"* —
  which is the form in which volume plausibly carries regime/turning-point information. It makes
  no last-value-as-reference assumption, and it is invariant to any *multiplicative* level shift
  contained wholly within a window, which directly absorbs the decade-scale drift and softens the
  §1.3 era break (windows straddling the break see a bounded within-window trend, not a 7× input
  blowup).
- Output is zero-mean, unit-scale per window — the same O(1), roughly-centred regime the price
  channel occupies under `'returns'` (`diff × 100` ≈ unit scale), so `linear_1` sees two channels
  of comparable magnitude and neither drowns the other at init. A constant-volume window yields
  `Z = 0` via the `1e-8` guard — a neutral "no information" input, the correct degenerate value.

**(c) Log-volume *differences* ("volume returns", `diff(log V)`) — REJECTED as the primary scheme.**
Symmetric with the price channel's `'returns'` transform, but it destroys the level-vs-norm
information that motivates the feature: day-over-day log-volume changes are strongly mean-reverting
noise, while "volume has been building for three weeks" — visible to (b), invisible to (c) — is the
kind of slow activity signal the hypothesis is about. Defensible as a *future* ablation arm, not as
the first test.

**(d) Globally-fit z-score via the existing `Normaliser` (its docstring even volunteers for the
job, L27) — REJECTED on leakage grounds.** See §4.3.

### 4.2 Where it plugs in: a **parallel** function, not an extension of `normalise_windows`

New in `preprocessing.py`:

```python
def normalise_volume_windows(V: np.ndarray, floor: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """
    Per-window z-score of log-volume (MULTI_FEATURE_VOLUME_AGENDA.md §4.1b). Stateless, like
    normalise_windows: every statistic is computed within the sample's own input window, so there
    is nothing to fit and nothing to leak across a train/val split. Returns Z, same shape as V.
    """
    L = np.log(np.maximum(np.asarray(V, dtype=float), floor))
    mu = L.mean(axis=1, keepdims=True)
    sd = L.std(axis=1, keepdims=True)
    return (L - mu) / (sd + eps)
```

Parallel-function (not `normalise_windows` extension) because the two contracts do not overlap:
`normalise_windows` (L54) returns `(X_ratio, Y_ratio, reference_prices)` — its Y-coupling and
de-normalisation references are price-specific and consumed downstream (`X_reference_prices*`,
plotting, `denormalise_windows`); volume has no Y, no de-normalisation need, and a different
formula. Extending it would force every existing call site through a feature-count branch for zero
shared code. `normalise_windows` stays byte-identical.

### 4.3 Leakage discipline (explicit): per-window, no global statistics — mirroring Phase 1 exactly

Both `mu` and `sd` are computed **inside each sample's own input window** — values the model
already sees, at prediction time, before the target exists. Nothing is fitted on the pooled series
before splitting. This is the same argument that justified `normalise_windows` replacing the
global `Normaliser` in Phase 1.1 (see `Normaliser`'s own docstring, L22–27: a globally-fit
normaliser fitted before the split *was* the Phase 1 leakage bug). A global log-volume z-score
would leak the validation years' volume level into training inputs — and volume's decade-scale
drift plus the §1.3 era break make that leak *material*, not cosmetic (the mean shifts by ~2 nats
across the series). Rule, normative: **any volume statistic that crosses window boundaries is
forbidden in this pass.**

### 4.4 Channel alignment under `input_representation='returns'`

The price channel under `'returns'` is `np.diff(X_ratio, axis=1) * 100` — length RW−1, where
column *j* represents the step *ending* at window position *j+1*. The volume channel must drop its
**first** column to match: `Z[:, 1:]`, so volume column *j* is the z-scored log-volume observed at
the same timestamp at which price-return column *j* resolves. (Under `'ratio'`, both channels keep
length RW and are already position-aligned.) The z-score itself is still computed over the full RW
window *before* the column drop — the extra first observation is legitimately part of the sample's
own input window, so this is not leakage, just a better-conditioned window statistic.

---

## §5. Model wiring

### 5.1 `NNPredictor` (constructor + `prepare_data`; `predictors.py` L789)

New constructor parameters (threaded identically through `LSTMPredictor.__init__` L1828 and
`TransformerPredictor.__init__` L2056 into `super().__init__`, like `input_representation`):

```python
volume_series: pd.Series = None,      # aligned interpolated volume (e.g. data_manager.d_interp_volume)
use_volume_feature: bool = False,     # the swept/recorded axis; requires volume_series when True
```

Two parameters, deliberately: `use_volume_feature` is a scalar and therefore a recordable config
key and a sweepable axis (`[False, True]`), while `volume_series` rides through the harness as an
unrecorded constant exactly like `price_series` does (§6.1). `volume_series` given with
`use_volume_feature=False` is **ignored** — that combination is what makes the §7.5 paired sweep a
one-call experiment. `use_volume_feature=True` with `volume_series is None` raises `ValueError` in
`prepare_data`. Read-only property:

```python
@property
def n_input_features(self) -> int:
    return 2 if self._use_volume_feature else 1
```

`prepare_data` (L1458) grows one branch; the `else` is the **verbatim current body**:

```python
if self.use_volume_feature:
    if self._volume_series is None: raise ValueError("use_volume_feature=True requires volume_series.")
    X_p, X_v, self._Y, self._X_dates, self._Y_dates = preprocessing.create_rolling_window_views_aligned(
        primary_series=self.price_series, secondary_series=self._volume_series,
        rolling_window_size=self.rolling_window_size, forecast_horizon=self.forecast_horizon,
        sampling_rate_minutes=self.sampling_rate_minutes, daily_prediction_hour=self.daily_prediction_hour,
        predict_before_daily_prediction_hour=self.predict_before_daily_prediction_hour, verbose=self.verbose)
    X_p, self._Y, self._X_reference_prices = preprocessing.normalise_windows(X_p, self._Y)
    self._X_last_ratio = np.ones((len(X_p), 1), dtype=X_p.dtype)
    Z_v = preprocessing.normalise_volume_windows(X_v)
    if self.input_representation == 'returns':
        X_p = np.diff(X_p, axis=1) * 100.0
        Z_v = Z_v[:, 1:]                                     # §4.4 column alignment
    self._X = np.stack([X_p, Z_v], axis=-1)                  # (n, RW or RW-1, 2); channel 0 = price
else:
    <current body, unchanged>
self._predictions_train = self._predictions_val = None
```

Channel order is a contract: **channel 0 = price, channel 1 = volume** — §6.4's guards and §7.1's
asserts depend on it. `split_data`, all `X_*`/`Y_*` properties, and
`create_train_validation_split` (first-axis slicing only, L697–709) are feature-count-agnostic —
verified, no changes. `Y`, `X_reference_prices`, `X_last_ratio` are price-derived exactly as
today, so `hit_rate_*`, `naive_*`, `dir_auc_val`, `prediction_std_ratio_val`,
`direction_scores_val` (all functions of predictions/Y/ones — L1365–1435) need zero changes.

`predict()` (L1727) gets a guard only:

```python
if self.use_volume_feature:
    raise NotImplementedError("Live single-window inference with a volume channel is not wired "
                              "yet (MULTI_FEATURE_VOLUME_AGENDA.md §8) -- volume models are "
                              "research-only until the §7.5 gate passes.")
```

`plot_prediction_overview` (L1558–1565): `features * ref` breaks on 3-D X; add
`features = features[..., 0] if features.ndim == 2 else features` — wait, per-sample `features` is
`(RW, 2)`; guard is `if features.ndim == 2: features = features[:, 0]`. Cosmetic, but the method is
used by `run_training`'s visualisation hook, so it must not crash.

### 5.2 `LSTMModel` + `LSTMPredictor`

`LSTMPredictor.lstm_model` (L2000) threads the feature count and enforces the mandatory pre-FC:

```python
if self.n_input_features > 1 and not self.use_pre_lstm_fc_layer:
    raise ValueError("use_pre_lstm_fc_layer=True is mandatory for n_input_features > 1: "
                     "LSTMModel hardcodes the LSTM input dim to 1 when the pre-FC layer is off "
                     "(predictors.py L527) -- there is no 2-feature path without the projection.")
self._lstm_model = LSTMModel(input_size=self.n_input_features, ...)   # rest unchanged
```

(`LSTMPredictor`'s class default is already `use_pre_lstm_fc_layer=True`, L1855, and neither
`STAGE_C_COMMON` nor the sweeps override it — so in practice the guard is a tripwire, not a
behaviour change.)

`LSTMModel.forward` recursive-feedback fix (§1.2.2), normative — the `x.size(-1) == 1` branch is
the **verbatim current two lines**, preserving byte-identical single-feature behaviour:

```python
if output_sequence_ind > 0:
    if x.size(-1) == 1:                       # legacy path, byte-identical (flat roll's polluted
        x = torch.roll(x, shifts=-1)          #   slot is x[:, -1], overwritten next line)
        x[:, -1] = torch.unsqueeze(outputs[:, output_sequence_ind - 1], 1)
    else:
        x = torch.roll(x, shifts=-1, dims=1)              # roll TIME, never the flattened tensor
        x[:, -1, 0] = outputs[:, output_sequence_ind - 1] # price channel <- previous prediction
        x[:, -1, 1:] = x[:, -2, 1:]                       # volume channel <- hold last observed value
```

"Hold last observed" is the standard, assumption-minimal choice for an exogenous input the model
cannot predict: after the roll, `x[:, -2, 1:]` is the most recent real (or previously held)
volume feature. Do **not** broadcast the prediction into both channels (the naive port of the
legacy line would do exactly that — `x[:, -1] = (B,1)` broadcasts across features).

### 5.3 `TransformerModel` + `TransformerPredictor`

`TransformerPredictor.transformer_model` (L2229): `input_size=self.n_input_features` — `linear_1`
(L122) handles it, positional encodings and `max_seq_len` are feature-count-independent. No
pre-FC-style guard needed.

Decoder-feedback fix (§1.2.3), in `TransformerModel.__init__` (after `linear_1`):

```python
# decoder-feedback values (ground truth / previous prediction) are always 1-dim price scalars,
# while linear_1 embeds input_size-dim encoder steps; they only coincide when input_size == 1.
# None (the input_size == 1 case) keeps legacy checkpoints and RNG consumption byte-identical:
self.decoder_value_projection = nn.Linear(1, hidden_layer_size) if input_size > 1 else None
```

and at both feedback call sites in `forward` (L311, L315):

```python
proj = getattr(self, 'decoder_value_projection', None) or self.linear_1
next_input = proj(ground_truth)      # resp. proj(next_step)
```

The `getattr` default covers legacy pickled checkpoints (same guard idiom as `direction_head`,
L323). Encoder path, direction head, `run_epoch`, `predict` need no changes (they are
input-shape-generic once `x` arrives as `(B, seq, input_size)`).

### 5.4 `TimeSeriesDataset` (L30)

```python
if x.ndim == 2:                # legacy single-feature input -> add the feature axis (unchanged path)
    x = np.expand_dims(x, 2)   # multi-feature x arrives as (n, RW, F) and is passed through as-is
```

Sanity check `x.shape[0] != y.shape[0]` (L46) already covers both cases.

---

## §6. Harness / config-recording audit (verified claim-by-claim, per task point 4d)

1. **`predictor_parametrisation_loop` (L2756): zero changes.** Grid detection is
   `isinstance(v, list)` (L2816) — a `pd.Series` `volume_series` is a constant, exactly like
   `price_series` today, and lands in the sidecar as a truncated `repr` (L2839–2843).
   `use_volume_feature=[False, True]` is a normal boolean grid axis. Every metric column is
   computed from `predictions_val`/`Y_val`/scalars — feature-count-agnostic — **except** the
   `subgroup_direction_report` call at L2942, which passes `temp_model.X_val` (see item 4).
2. **`STAGE_B_CONFIG_KEYS` (L3035): append `'use_volume_feature'`.** This is the *only* edit
   needed for config recording: the constant-recording loop (L2890–2892) and
   `rank_stage_b_results`' groupby (L3103, "whichever of these are actually present") then handle
   it automatically; old CSVs without the column keep working by the documented mechanism.
3. **`run_stage_b_sweep` (L3000): zero mandatory changes.** `volume_series=...` and
   `use_volume_feature=[False, True]` ride through `**grid_and_constants`. Optional
   quality-of-life (may skip): a `volume_series_attr` convenience mirroring `series_attr`; not
   required for §7.5.
4. **`evaluation.transition_masks` (L103): one guard.** First line becomes
   `X = np.asarray(X, dtype=float); X = X[..., 0] if X.ndim == 3 else X` — the MA-flip masks are
   defined on the price channel (channel-0 contract, §5.1). Same caveat as the existing
   returns-representation note in its docstring (L110–113). All other `evaluation.py` consumers of
   X (`FoldResult` arrays, drivers) pass predictions/targets, not X — checked.
5. **`pt_metrics.py`: zero changes — verified per class.** `HitRateMetric` (L8) receives
   `X_last_ratio` (the ones companion), never X itself (`predictors.py` L1367/1372/1393);
   `WeightedMSELoss` (L27), `DirectionalWeightedMSELoss` (L71), `DirectionBCEWeightedMSELoss`
   (L116) operate on `(B, FH)` predictions/targets and the `(B,)` logit only. No feature axis
   ever reaches a loss.
6. **`walk_forward_validate` (evaluation.py L378): one small, gated edit.** It constructs
   predictors from `price_series` slices (`fold_series = price_series[price_series.index <=
   val_end_k]`, L545). Volume configs need: a `volume_series: pd.Series = None` parameter, a
   parallel slice `fold_volume = volume_series[volume_series.index <= val_end_k]` passed to both
   the probe (L478) and the pass-2 constructor (L494), and `use_volume_feature` accepted in
   `config` (it flows via `**config` automatically once the constructor exists). **Do not
   implement until the §7.5 gate passes** — Stage C money is only spent on a survivor. Everything
   else in the fold body reads architecture-/feature-agnostic predictor properties (its own §6
   verification in `TRANSFORMER_DIRECTION_HEAD_AGENDA.md` already established the seam).
7. **RL environment / production: zero changes — verified.** `RLTradingEnv` consumes predictors
   via `predictor.predict(predictor_input, ...)` on a price window (`rl_environments.py` L969,
   window assembly L642–665) and observation = potentials + cash + holdings; it never touches X,
   the dataset, or the losses. Production models remain `use_volume_feature=False` (default), for
   which every path is byte-identical (§7.2); a volume model cannot leak into deployment because
   sweep models are never saved (`run_stage_b_sweep`'s existing guard, L3010) and `predict()` hard-
   raises for volume models until §8's future wiring (§5.1 guard).

---

## §7. Verification & smoke-test plan (throwaway scripts, not committed; pinned asserts where exactness is claimable)

Cheap frame throughout unless stated: **c1 frame** (`sampling_rate_minutes=60*14`,
`daily_prediction_hour=16`, `predict_before_daily_prediction_hour=True`, RW15/FH3), small nets
(LSTM h32/l2; Transformer h32/l2/heads4), 8 epochs. Volume from `data_manager.c_interp_volume`
after the §2.4 backfill.

1. **Windowing/alignment bit-for-bit (the price path is provably unperturbed).** Build two
   predictors on the same `price_series`, identical params, one with
   `use_volume_feature=True, volume_series=vol`, one `False`. Assert, `'ratio'` **and**
   `'returns'`:
   - `np.array_equal(pred_vol.X[:, :, 0], pred_novol.X)` — price channel bit-identical;
   - `np.array_equal(pred_vol.Y, pred_novol.Y)`, same for `X_dates`, `Y_dates`,
     `X_reference_prices` — targets/mask/refs untouched by the second channel;
   - `pred_vol.X.shape == (n, RW-1 if returns else RW, 2)`;
   - volume channel stats: per-row `|mean| < 1e-6` and `std ∈ (0.9, 1.0]` for non-constant windows
     (z-score construction, §4.2), no NaN/Inf; under `'returns'` recompute one row's expected
     `Z[i, 1:]` by hand from the raw volume window and assert `allclose`.
2. **`use_volume_feature=False` byte-identical regression (mirrors
   `TRANSFORMER_DIRECTION_HEAD_AGENDA.md` §5.1 and Stage C's determinism checks).** Seeded
   (`torch.manual_seed(0)`; `np.random.seed(0)`) 3-epoch runs on pre-change vs post-change code,
   `lambda_cls=0`, default features, both architectures: final `loss_train`/`loss_val` floats and
   `predictions_val` arrays `np.array_equal`. This holds by construction: the default path adds
   only untaken branches (`prepare_data` else-branch verbatim, `TimeSeriesDataset` ndim guard,
   `x.size(-1)==1` roll branch verbatim, `decoder_value_projection=None` ⇒ no new parameters ⇒
   identical RNG consumption at init). If it fails, the likeliest culprits are (a) accidental
   module construction in the `input_size==1` case changing init RNG order, or (b) a non-verbatim
   legacy branch — fix, don't rationalise.
3. **Multi-feature end-to-end smoke, both architectures.** `use_volume_feature=True`, 8 epochs,
   `input_representation ∈ {'ratio', 'returns'}` × `{LSTMPredictor, TransformerPredictor}` (4
   runs): assert training completes, losses finite, `predictions_val.shape == (n_val, FH)`,
   dataset tensors `(B, RW(−1), 2)`; record (not assert) `dir_auc_val`, `hit_rate_val`,
   `prediction_std_ratio_val`. For the LSTM, FH3 > 1 exercises the §5.2 multi-feature roll branch;
   for the Transformer, run once with `lambda_cls=4` too, so the direction head + volume channel
   compose. Also one `predict()` call on a volume model → must raise the §5.1
   `NotImplementedError`, and one on a no-volume model → unchanged tuple.
4. **Volume-series diagnostics (before interpreting any result).** One-off notebook cell: plot
   daily-sum log-volume 2014→now; record the visible level-break date(s) (§1.3 measured ≈ 7×
   in daily sums); report the fraction of c-RW90 and d-RW56 training windows straddling a break.
   If > ~15% of d windows straddle, add a sensitivity arm to §7.5 (same comparison on the
   post-break-only series) before believing a positive result. Also assert the reindexed volume
   series has zero NaNs against both `c_interp_prices` and `d_interp_prices` indices (§3.2).
5. **The first real experiment (single-split, paired, gated — this pass's deliverable).** One
   `run_stage_b_sweep` call per category, at the fold-validated best price-alone configs, with
   `use_volume_feature` as the only axis (paired seeds via the shared `base_seed` make the
   comparison within-seed):

   ```python
   # c-category (measured ~100 s/run at this geometry -> ~10 min total):
   run_stage_b_sweep('c', data_manager, results_csv_path=OUT / 'volume_c_rw90.csv',
                     n_train_epochs=60, early_stopping_patience=10, n_repeats=3, base_seed=0,
                     rolling_window_size=90, forecast_horizon=8,
                     hidden_lstm_layer_size=64, n_lstm_layers=3,
                     input_representation='returns', dropout=0.0,
                     lambda_cls=0.0, class_balanced=True, lambda_dir=0.0, weight_decay=0.0,
                     volume_series=data_manager.c_interp_volume,
                     use_volume_feature=[False, True])
   # d-category (measured ~10 s/run -> ~2 min total; 5 repeats per B2's d seed-noise arithmetic):
   run_stage_b_sweep('d', data_manager, results_csv_path=OUT / 'volume_d_rw56.csv',
                     n_train_epochs=80, early_stopping_patience=10, n_repeats=5, base_seed=0,
                     rolling_window_size=56, forecast_horizon=6,
                     hidden_lstm_layer_size=64, n_lstm_layers=3,
                     input_representation='returns', dropout=0.0,
                     lambda_cls=0.0, class_balanced=True, lambda_dir=0.0, weight_decay=0.0,
                     volume_series=data_manager.d_interp_volume,
                     use_volume_feature=[False, True])
   ```

   **Decision gate** (read via `rank_stage_b_results`, which groups on the extended
   `STAGE_B_CONFIG_KEYS` automatically): the volume arm must beat its own paired price-alone arm
   by **≥ 1 effective SE on Dir AUC** (repeat-adjusted SE from the ranking machinery; ≈ 0.014 for
   c at n=3, ≈ 0.025 for d at n=5, per B2's measured seed spreads) **without** tripping
   `collapsed-output`/`direction-collapsed` flags, in **at least one** category → proceed to the
   §6.6 `walk_forward_validate` edit and a Stage C fold check of the volume config (c: 8 folds ×
   3 seeds; d: 4 folds × 5 seeds — the established schemes). Below the gate in both categories →
   record the negative result in the investigation doc and stop; do **not** rescue it with
   geometry/λ/dropout sweeps (that would un-pair the comparison and reopen exactly the search this
   investigation closed). Expectation per §1.3: a null is likely and respectable; the price-alone
   arms double as a drift check against the B2/Stage-C anchors (c ≈ 0.59, d ≈ 0.58–0.64 on their
   blocks — the single split here is B2's, so compare against the B2 numbers, not fold means).
6. **Collapse tripwire discrimination.** In the §7.5 CSVs, assert the volume arms' `Pred Std
   Ratio` is populated and compare against 0.1 — a volume-induced *return* of the collapse would
   itself be a red-flag finding to surface (volume channel drowning the price signal at init would
   be the first suspect; §4.1b's unit-scale argument is the design defence).

Total §7 cost: items 1–4, 6 are minutes each; item 5 is < 15 minutes of compute.

---

## §8. Explicit non-goals (do not design or implement in this pass)

1. **No RL environment or agent changes** — verified unaffected (§6.7): the env consumes
   `predict()` outputs (price potentials), never raw features. The §5.1 `predict()` guard keeps
   volume models out of that path entirely.
2. **No `workflow.py` / production wiring changes** — no volume in `predict_and_trade`,
   `fine_tune_predictors`, or `PredictorManager` (whose filename metadata schema doesn't encode
   feature count; a promoted volume model would need that — future work, only after Stage C).
3. **No live-inference (`predict()`) volume wiring** — deferred until the §7.5 gate *and* a Stage
   C fold check pass; it needs a volume-window argument through the RL env's L642–665 sampling
   path and is pure deployment plumbing, irrelevant to the research question.
4. **No other feature sources** (other indices, VIX, calendar/day-of-week, OHLC spread features)
   and **no generalised n-feature framework** (feature lists, per-feature normaliser registry) —
   §0's discipline. The 2-channel implementation should not pre-abstract for n > 2.
5. **No geometry/architecture/λ/dropout sweep with volume** — the §7.5 comparison is fixed-config
   by design; sweeps only reopen if volume survives its gate.
6. **No volume-aggregation alternatives** (weekly sums for d, dollar-volume, relative-to-MA
   ratios) and **no volume-returns ablation** (§4.1c) — future arms, listed so they aren't
   re-litigated ad hoc.
7. **No fix to the pre-existing returns-space feedback inconsistency** (§1.2.6) — flagged for a
   future audit; touching it would invalidate the byte-identical baseline this pass depends on.
8. **No Stage C harness changes beyond §6.6's gated three-line edit** — and that edit only lands
   if the gate passes.

---

## §9. Order of operations (commit-sized)

1. `preprocessing.py`: `normalise_volume_windows` + `create_rolling_window_views_aligned`
   (§3.1, §4.2) — pure additions, no existing symbol touched.
2. `preprocessing.py`: `StockPriceDataManager.downloaded_volume`, `b/c/d_interp_volume`,
   `update_interpolated_data` volume loop (§2) + run the §2.4 backfill snippet (data, not code).
3. `predictors.py`: `TimeSeriesDataset` ndim guard (§5.4); `NNPredictor`
   `volume_series`/`use_volume_feature`/`n_input_features` + `prepare_data` branch + `predict()`
   guard + plot guard (§5.1).
4. `predictors.py`: `LSTMModel` roll fix + `LSTMPredictor` input_size threading + mandatory
   pre-FC tripwire (§5.2); `TransformerModel` `decoder_value_projection` + `TransformerPredictor`
   input_size threading (§5.3).
5. `predictors.py`: append `'use_volume_feature'` to `STAGE_B_CONFIG_KEYS`; `evaluation.py`:
   `transition_masks` 3-D guard (§6.2, §6.4).
6. Run §7.1–7.4 (verification) — fix anything before proceeding.
7. Run §7.5 (the experiment) + §7.6; record the outcome (either way) in
   `DIRECTION_SIGNAL_INVESTIGATION.md`'s running log.
8. Only if the gate passes: §6.6's `walk_forward_validate` edit + the Stage C fold check.
