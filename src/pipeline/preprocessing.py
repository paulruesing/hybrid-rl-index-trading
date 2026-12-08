import os
from datetime import datetime

import yfinance as yf
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Literal, Union, Tuple
from tqdm import tqdm
import time
import threading
from alpha_vantage.timeseries import TimeSeries

import src.utils.file_management as filemgmt
import src.pipeline.web_interaction as webinteraction
from src.utils.function_decorators import retry_decorator, raise_if_cancelled


class Normaliser():
    """
    Fits a global mean/std on a series and (de-)normalises via z-scoring.

    Notes
    -----
    No longer used by NNPredictor since per-window ratio normalisation (Phase 1.1) replaced it —
    a globally-fit normaliser is exactly the shape of implicit global state that caused the
    train/val leakage bug fixed in Phase 1 (fitting on the full series, including future validation
    data, before splitting). Left in place, untouched, in case it is useful for other purposes
    (e.g. Phase 3.2's volume scaling).
    """
    def __init__(self):
        self.mu = None
        self.sd = None

    def fit_transform(self, x):
        """ Normalise an array of values. """
        self.mu = np.mean(x, axis=0)
        self.sd = np.std(x, axis=0)
        normalized_x = (x - self.mu) / self.sd
        return normalized_x

    def transform(self, x):
        """ Normalise additional data of same sequence as before. """
        if self.sd is None: raise AttributeError(
            "Please use fit_transform first so this instance remembers the respective std. and mean values!")
        normalized_x = (x - self.mu) / self.sd
        return normalized_x

    def inverse_transform(self, x):
        """ Reverse-transform an array of normalised values. """
        if self.sd is None: raise AttributeError(
            "Please use fit_transform first so this instance remembers the respective std. and mean values!")
        return (x * self.sd) + self.mu


def normalise_windows(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Divide each (X, Y) row-pair by the last value of its X window (per-window ratio normalisation).

    This is stateless: unlike a fitted global normaliser, the reference value is known per-sample
    at the call site (the last window value), so there is nothing to leak across a train/val split.

    Parameters
    ----------
    X : np.ndarray
        Rolling window training data, shape (n_samples, rolling_window_size).
    Y : np.ndarray
        Rolling window target data, shape (n_samples, forecast_horizon).

    Returns
    -------
    tuple of np.ndarray
        (X_ratio, Y_ratio, reference_prices) where reference_prices has shape (n_samples, 1).
    """
    ref = X[:, -1:].copy()  # copy is essential: X is a stride-tricks *view* into the price array;
    # ref must not alias it, and X / ref (below) creates a new array rather than mutating X in place.
    return X / ref, Y / ref, ref


def denormalise_windows(X_ratio: np.ndarray, Y_ratio: np.ndarray, reference_prices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ Inverse of normalise_windows: multiply ratio-space (X, Y) row-pairs by their reference prices. """
    return X_ratio * reference_prices, Y_ratio * reference_prices


def normalise_volume_windows(V: np.ndarray, floor: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """
    Per-window z-score of log-volume (MULTI_FEATURE_VOLUME_AGENDA.md §4.1b).

    Stateless, like normalise_windows: every statistic (mean, std) is computed within the sample's
    own input window, so there is nothing to fit and nothing to leak across a train/val split. The
    log turns volume's multiplicative, heavy-tailed scale into an additive, near-symmetric one; the
    per-window z-score encodes "is activity elevated/depressed relative to its own recent norm".

    Parameters
    ----------
    V : np.ndarray
        Raw (unnormalised) rolling volume windows, shape (n_samples, rolling_window_size).
    floor : float, default 1.0
        Lower clip before the log (belt-and-braces: interpolated volume is measured > 0).
    eps : float, default 1e-8
        Added to the per-window std to avoid divide-by-zero; a constant-volume window yields Z = 0.

    Returns
    -------
    np.ndarray
        Z, same shape as V, zero-mean/unit-scale per window.
    """
    L = np.log(np.maximum(np.asarray(V, dtype=float), floor))
    mu = L.mean(axis=1, keepdims=True)
    sd = L.std(axis=1, keepdims=True)
    return (L - mu) / (sd + eps)


class StockPriceDataManager:
    """
    Class for managing stock price data, including downloading, interpolating, and adjusting ETF data.

    Attributes
    ----------
    ticker_symbol : str
        The ticker symbol for the stock or ETF.
    download_dir : Path
        Directory where downloaded data files are stored.
    interpolated_files_dir : Path
        Directory where interpolated data files are stored.
    env_sampling_rate_minutes : Literal[15, 60, 1440]
        Sampling rate in minutes for interpolated data.
    price_column : Literal['low', 'high', 'open', 'close']
        Price column to use for calculations and interpolations.
    is_etf_price_data : bool
        Indicates if the data pertains to ETF prices.
    non_etf_time_price_tuples : [(pd.Timestamp, float)]
        Time and price tuples for non-ETF counterpart data.
    download_time_increment : str
        Time increment for scheduling downloads, e.g., "6h".
    manual_operating_h_tuple : (int, int)
        Tuple representing manual operating hours (start, end).
    custom_start_h_min_tuple : (int, int)
        Tuple representing custom operating start time (hour, minute).
    intraday_download_dir : Path or None
        Directory for the yfinance intraday archive (Phase 3.1). None disables the archive entirely
        (downloaded_intraday_prices/b_real_intraday_prices/download_new_intraday_data all become
        unusable; existing behaviour for every caller that omits this parameter is unaffected).
    intraday_ticker : str
        yfinance ticker used for the intraday archive, default '^GDAXI' (the true DAX index, not the
        AlphaVantage ETF proxy used for the daily download).
    intraday_duration_days : int
        Rolling-window length (days) requested from yfinance on each intraday archive refresh.

    Properties
    ----------
    non_etf_time_price_tuples : tuple
        Time and price tuples for non-ETF counterpart data.
    non_etf_price_factor : float
        Factor for converting ETF price data to non-ETF price data.
    env_sampling_rate_str : str
        String representation of the environment sampling rate.
    a_sampling_rate_str : str
        String representation of a-predictor sampling rate.
    b_sampling_rate_str : str
        String representation of b-predictor sampling rate.
    c_sampling_rate_str : str
        String representation of c-predictor sampling rate.
    d_sampling_rate_str : str
        String representation of d-predictor sampling rate.
    env_interp_prices : pd.Series
        Interpolated prices for the environment sampling rate.
    non_etf_env_interp_prices : pd.Series
        Interpolated prices for the environment sampling rate, multiplied by the non-ETF price factor.
    a_interp_prices : pd.Series
        Interpolated prices for the a-predictor sampling rate.
    b_interp_prices : pd.Series
        Interpolated prices for the b-predictor sampling rate.
    c_interp_prices : pd.Series
        Interpolated prices for the c-predictor sampling rate.
    d_interp_prices : pd.Series
        Interpolated prices for the d-predictor sampling rate.
    downloaded_intraday_prices : pd.Series
        Most recent yfinance intraday archive series (Phase 3.1), XETRA-hours-filtered.
    b_real_intraday_prices : pd.Series
        Real (non-interpolated) hourly price series for b-category presets, sourced from the
        yfinance intraday archive rather than time_interpolation_new_sampling_rate (Phase 3.1).
    downloaded_price_frame : pd.DataFrame
        Dataframe of the most recently downloaded price data.
    downloaded_prices : pd.Series
        Series of the most recently downloaded prices according to the specified price column.
    interp_data_time_range : (pd.Timestamp, pd.Timestamp)
        Time range of the interpolated data.
    downloaded_data_time_range : (pd.Timestamp, pd.Timestamp)
        Time range of the downloaded data.

    Methods
    -------
    download_new_data()
        Downloads the most recent price data from AlphaVantage.
    """

    def __init__(self,
                 download_dir: Path,
                 interpolated_files_dir: Path,
                 alpha_vantage_api_key: str,

                 ticker_symbol: str = 'DAX',
                 scrape_url_comdirect: str = "https://www.comdirect.de/inf/fonds/detail/chart.html?ID_NOTATION=115802659&",
                 include_scraped_downloads: bool = False,  # if True -> adds today's scraped data to downloaded_prices
                 scrape_raw_download_dir: Path = None,

                 env_sampling_rate_minutes: Literal[15, 60, 1440] = 15,
                 price_column: Literal['low', 'high', 'open', 'close'] = 'open',
                 is_etf_price_data: bool = False,
                 non_etf_time_price_tuples: [(pd.Timestamp, float)] = None,
                 download_time_increment: str = "6h",  # for US downloads
                 manual_operating_h_tuple: (int, int) = (8, 22),
                 custom_start_h_min_tuple: (int, int) = (16, 0),

                 intraday_download_dir: Path = None,        # NEW; None => intraday archive disabled (Phase 3.1)
                 intraday_ticker: str = '^GDAXI',            # NEW; true DAX index (not the AlphaVantage ETF proxy)
                 intraday_duration_days: int = 60,           # NEW; yfinance's own rolling-window ceiling
                 price_source: str = 'alphavantage_etf',     # NEW (2026-08-18); 'alphavantage_etf' or
                                                             # 'dukascopy_index'. See _dukascopy_archive_frame.
                 use_sql_price_store: bool = False,          # NEW (2026-08-04); read interpolated prices from
                                                             # Postgres rather than the CSV snapshots. The
                                                             # dual-WRITE happens regardless; this switches only
                                                             # the READ path, and always falls back to CSV on any
                                                             # problem (see _read_interp_series).
                 intraday_primary_source: Literal['dukascopy', 'yfinance'] = 'dukascopy',
                                                             # NEW (2026-10-24); live hourly feed tried
                                                             # first, the other is the fallback. See
                                                             # download_new_intraday_data.
                 daily_download_dir: Path = None,            # NEW (2026-10-24); yfinance daily history
                                                             # cache (1987+). None disables it.
                 daily_ticker: str = '^GDAXI',
                 cd_price_definition: Literal['interpolated_intraday', 'asof_daily_close'] = 'interpolated_intraday',
                                                             # NEW (2026-10-24); what c/d series mean.
                                                             # 'asof_daily_close' needs daily_download_dir
                                                             # and switches price AND volume together.
                                                             # See build_asof_daily_series.
                 ):
        self.use_sql_price_store = use_sql_price_store
        self.price_source = price_source
        self.ticker_symbol = ticker_symbol
        self.scrape_url_comdirect = scrape_url_comdirect
        self.include_scraped_downloads = include_scraped_downloads
        if include_scraped_downloads:
            if scrape_raw_download_dir is None:
                raise ValueError("If include_scraped_downloads is True, scrape_raw_download_dir must be provided.")
        self.scrape_raw_download_dir = scrape_raw_download_dir

        self.download_dir = download_dir
        self.interpolated_files_dir = interpolated_files_dir
        self._alpha_vantage_api_key = alpha_vantage_api_key
        self.env_sampling_rate_minutes = env_sampling_rate_minutes
        self.price_column = price_column
        self.is_etf_price_data = is_etf_price_data
        self._non_etf_time_price_tuples = non_etf_time_price_tuples
        self.download_time_increment = download_time_increment
        self.manual_operating_h_tuple = manual_operating_h_tuple
        self.custom_start_h_min_tuple = custom_start_h_min_tuple

        # Phase 3.1 -- real yfinance intraday archive for b1/b2 training (PHASE3_1_INTRADAY_DATA_AGENDA.md §2.2):
        self.intraday_download_dir = intraday_download_dir
        self.intraday_ticker = intraday_ticker
        self.intraday_duration_days = intraday_duration_days
        if intraday_primary_source not in ('dukascopy', 'yfinance'):
            raise ValueError(f"intraday_primary_source must be 'dukascopy' or 'yfinance', got {intraday_primary_source!r}")
        self.intraday_primary_source = intraday_primary_source

        self.daily_download_dir = daily_download_dir
        self.daily_ticker = daily_ticker
        if cd_price_definition not in ('interpolated_intraday', 'asof_daily_close'):
            raise ValueError(f"Invalid cd_price_definition {cd_price_definition!r}")
        if cd_price_definition == 'asof_daily_close' and daily_download_dir is None:
            raise ValueError("cd_price_definition='asof_daily_close' requires daily_download_dir.")
        self.cd_price_definition = cd_price_definition

        # placeholders for properties:
        self._non_etf_price_factor = None

        # not necesssary, reading out is enough:
        self._present_data_timerange = None

        # read by workflow.py's log_intraday_download_result() after each update() call (agenda §6.2/§6.3):
        self._last_intraday_update_result = None
        self._last_intraday_source = None      # 'dukascopy' / 'yfinance' -- which feed actually delivered
        self._last_daily_update_result = None

    #### Amenable Properties ####
    @property
    def non_etf_time_price_tuples(self) -> tuple:
        return self._non_etf_time_price_tuples

    @non_etf_time_price_tuples.setter
    def non_etf_time_price_tuples(self, value: tuple) -> None:
        self._non_etf_time_price_tuples = value
        self._non_etf_price_factor = None

    #### Saved Properties ####
    @property
    def non_etf_price_factor(self) -> float:
        """
        Fetches or calculates the non-ETF price factor for converting ETF price data into its underlying equivalent.

        Returns
        -------
        float
            A factor to adjust ETF price data, defaulting to 1.0 for non-ETF data. Raises an exception if the required data for computation is missing.

        Raises
        ------
        AttributeError
            If the non-ETF time-price tuples are not provided while ETF price data conversion is needed.
        """
        if not self.is_etf_price_data: return 1.0

        if self._non_etf_price_factor is None:
            if self._non_etf_time_price_tuples is None:
                raise AttributeError(
                    "Non-etf time-price tuples need to be provided for conversion of ETF data into underlying.")
            # compute multipliers and take mean:
            multipliers = [price / self.env_interp_prices.loc[date] for date, price in self.non_etf_time_price_tuples]
            self._non_etf_price_factor = np.mean(multipliers)
        return self._non_etf_price_factor

    ### Read-out at Runtime Properties ####
    ## sampling rates:
    @property
    def env_sampling_rate_str(self) -> str:
        """ Timedelta string related to environment sampling rate based on self.env_sampling_rate_minutes """
        minutes_to_str_dict = {15: self.a_sampling_rate_str, 60: self.b_sampling_rate_str,
                               1440: self.c_sampling_rate_str}
        return minutes_to_str_dict[self.env_sampling_rate_minutes]

    @property  # todo: read out global variable?
    def a_sampling_rate_str(self) -> str:
        return "15min"

    @property  # todo: read out global variable?
    def b_sampling_rate_str(self) -> str:
        return "60min"

    @property  # todo: read out global variable?
    def c_sampling_rate_str(self) -> str:
        return "1d"

    @property  # todo: read out global variable?
    def d_sampling_rate_str(self) -> str:
        return "7d"

    ## price frames:
    @property
    def env_interp_prices(self) -> pd.Series:
        """ Interpolated prices sampled at env_sampling_rate_minutes. """
        return self._read_interp_series(self.env_sampling_rate_str, self.price_column)

    @property
    def env_interp_volume(self) -> pd.Series:
        """
        Interpolated daily-sum volume sampled at env_sampling_rate_minutes (2026-07-26). Mirrors
        env_interp_prices; used by RLTradingEnv's volume_series to build live single-window volume
        inputs for any predictor with use_volume_feature=True, regardless of that predictor's own
        (coarser) preset sampling rate -- the same shared-base-series pattern env_interp_prices
        already uses for price (MULTI_FEATURE_VOLUME_AGENDA.md §8 live-inference wiring).
        """
        return self._read_interp_series(self.env_sampling_rate_str, 'volume', series_type='volume')

    @property
    def non_etf_env_interp_prices(self) -> pd.Series:
        """ Interpolated prices sampled at env_sampling_rate_minutes and multiplied by non_etf_price_factor. """
        return self._read_interp_series(self.env_sampling_rate_str,
                                       self.price_column) * self.non_etf_price_factor  # non-etf factor

    @property
    def a_interp_prices(self) -> pd.Series:
        """ Interpolated prices sampled at a-predictor-type sampling rate. """
        return self._read_interp_series(self.a_sampling_rate_str, self.price_column)

    @property
    def b_interp_prices(self) -> pd.Series:
        """ Interpolated prices sampled at b-predictor-type sampling rate. """
        return self._read_interp_series(self.b_sampling_rate_str, self.price_column)

    @property
    def c_interp_prices(self) -> pd.Series:
        """
        Prices at c-predictor-type sampling rate. Under cd_price_definition='asof_daily_close': one row
        per session at 16:00 holding the previous settled close (see build_asof_daily_series).
        """
        if self.cd_price_definition == 'asof_daily_close':
            return self._asof_cd_series('c', 'price')
        return self._read_interp_series(self.c_sampling_rate_str, self.price_column)

    @property
    def d_interp_prices(self) -> pd.Series:
        """
        Prices at d-predictor-type sampling rate. Under cd_price_definition='asof_daily_close': a weekly
        as-of grid ending at the latest daily row (see build_asof_weekly_series).
        """
        if self.cd_price_definition == 'asof_daily_close':
            return self._asof_cd_series('d', 'price')
        return self._read_interp_series(self.d_sampling_rate_str, self.price_column)

    ## volume frames (interpolated daily-sum volume; see downloaded_volume + agenda §2.3):
    @property
    def b_interp_volume(self) -> pd.Series:
        """ Interpolated daily-sum volume at b-predictor-type sampling rate. """
        return self._read_interp_series(self.b_sampling_rate_str, 'volume', series_type='volume')

    @property
    def c_interp_volume(self) -> pd.Series:
        """ Daily-sum volume at c-predictor-type sampling rate (as-of daily volume under 'asof_daily_close'). """
        if self.cd_price_definition == 'asof_daily_close':
            return self._asof_cd_series('c', 'volume')
        return self._read_interp_series(self.c_sampling_rate_str, 'volume', series_type='volume')

    @property
    def d_interp_volume(self) -> pd.Series:
        """
        Daily-sum volume at d-predictor-type sampling rate. Under 'asof_daily_close' this is yfinance
        daily exchange volume (from 2000), NOT the hourly archive's: yfinance hourly ^GDAXI reports 0
        volume, so the archive-derived series has been all-zero since ~2026-08-06.
        """
        if self.cd_price_definition == 'asof_daily_close':
            return self._asof_cd_series('d', 'volume')
        return self._read_interp_series(self.d_sampling_rate_str, 'volume', series_type='volume')

    ## Phase 3.1: real yfinance intraday archive (b-category training data source, see
    ## PHASE3_1_INTRADAY_DATA_AGENDA.md §2-§3). Entirely additive; a/c/d and the existing
    ## (a/b/c/d)_interp_prices properties above are untouched.
    @property
    def downloaded_intraday_prices(self) -> pd.Series:
        """
        Most recent yfinance intraday archive series (self.intraday_ticker, hourly, XETRA-hours-only).

        Raises
        ------
        ValueError
            Via most_recent_file, if intraday_download_dir is empty/has no archive file yet -- callers
            (b_real_intraday_prices, PredictorManager._resolve_price_series) must handle this
            explicitly, not assume a file exists.
        """
        # ensure the directory exists so an as-yet-empty archive raises ValueError (handled by callers),
        # not FileNotFoundError (which most_recent_file would otherwise raise for a missing directory):
        self.intraday_download_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(
            filemgmt.most_recent_file(self.intraday_download_dir, suffix_to_consider=".csv",
                                      file_title_keywords=[self.intraday_ticker]))
        frame['Datetime'] = pd.to_datetime(frame['Datetime'])
        frame = frame.set_index('Datetime').sort_index()
        series = frame[self.price_column.capitalize()].dropna()   # yfinance columns are capitalised (Open/High/Low/Close)
        series.name = self.price_column; series.index.name = 'date'
        return series

    def download_new_intraday_data(self):
        """
        Refreshes the intraday archive: fetches yfinance's current rolling window
        (self.intraday_duration_days, default 60d, per yfinance's own rolling-window ceiling),
        concatenates against the existing archive file (if any), de-duplicates (keep='last' --
        deliberately the opposite of downloaded_prices' keep='first', since yfinance may revise the
        most recent, possibly-still-forming hourly bar between two runs), filters to XETRA hours, and
        saves a new timestamped snapshot -- mirroring download_new_data's "full-history re-save"
        convention, not a true in-place append.

        Raises whatever get_data_from_yahoo/yfinance raises on total failure (network, rate limit) --
        callers (StockPriceDataManager.update) are responsible for catching this and degrading
        gracefully; this method does not swallow errors itself, mirroring download_new_data's own
        lack of internal error handling.
        """
        # ensure the directory exists on a fresh/first-ever run (§2.4: "day one of the archive starts
        # at day one of real history" -- unlike download_dir, nobody pre-seeds this directory):
        self.intraday_download_dir.mkdir(parents=True, exist_ok=True)

        try:
            existing = pd.read_csv(
                filemgmt.most_recent_file(self.intraday_download_dir, ".csv", [self.intraday_ticker]))
            existing['Datetime'] = pd.to_datetime(existing['Datetime'])
            existing = existing.set_index('Datetime')
        except ValueError:   # most_recent_file raises ValueError if no matching file exists yet
            existing = None

        # Source order (2026-10-24): Dukascopy first, yfinance as fallback. Dukascopy is the feed the
        # archive's 2012+ history came from (#57); yfinance was the sole live source and froze
        # silently for 6 weeks (#62). Each fetcher raises on an empty result, so a dead primary falls
        # through to the fallback instead of re-saving an unchanged archive as 'success'.
        fetchers = {'dukascopy': self._fetch_intraday_dukascopy, 'yfinance': self._fetch_intraday_yfinance}
        order = [self.intraday_primary_source] + [s for s in fetchers if s != self.intraday_primary_source]
        errors, new_frame = [], None
        for source in order:
            try:
                new_frame = fetchers[source](existing)
                self._last_intraday_source = source
                break
            except Exception as e:
                print(f"WARNING: intraday fetch from {source} failed: {e!r}")
                errors.append(f"{source}: {e!r}")
        if new_frame is None:
            self._last_intraday_source = None
            raise RuntimeError("all intraday sources failed -- archive NOT refreshed. " + " | ".join(errors))

        # kind="stable" is required: keep="last" below must mean "the NEWER fetch", and the default
        # quicksort scrambles duplicate order (found 2026-10-24: 47% of re-fetched bars kept the stale copy).
        combined = new_frame if existing is None else pd.concat([existing, new_frame]).sort_index(kind="stable")

        # dedupe keep='last' (opposite of downloaded_prices' keep='first') -- deliberate: yfinance may
        # revise the most recent, possibly-still-forming hourly bar between two runs, so the NEWER
        # fetch's value for an overlapping timestamp is more likely to be the settled one. The daily
        # AlphaVantage path uses keep='first' because get_daily's "compact" tail is a stable, closed
        # historical record with no such revision concern.
        combined = combined[~combined.index.duplicated(keep='last')]
        combined = _filter_to_xetra_hours(combined)

        save_title = filemgmt.file_title(title=f"{self.intraday_ticker} intraday price data "
                                                f"{combined.index.min().strftime('%Y-%m-%d')} to "
                                                f"{combined.index.max().strftime('%Y-%m-%d')}",
                                         dtype_suffix=".csv")
        combined.reset_index().to_csv(self.intraday_download_dir / save_title, index=False)

    def _fetch_intraday_dukascopy(self, existing: pd.DataFrame = None) -> pd.DataFrame:
        """
        Dukascopy window for the archive refresh, indexed by Datetime. It starts 3 days before the
        archive's last bar, so a multi-week outage is back-filled in one call; the cap is 2 years.
        """
        now = datetime.now()
        start = now - pd.Timedelta(days=self.intraday_duration_days)
        if existing is not None and len(existing):
            start = min(start, existing.index.max().to_pydatetime() - pd.Timedelta(days=3))
        start = max(start, now - pd.Timedelta(days=730))
        frame = get_data_from_dukascopy(start, now)
        if len(frame) == 0:
            raise RuntimeError("Dukascopy returned no hourly rows for E_DAAX.")
        return frame.set_index('Datetime')

    def _fetch_intraday_yfinance(self, existing: pd.DataFrame = None) -> pd.DataFrame:
        """ yfinance rolling window (intraday_duration_days) for the archive refresh, indexed by Datetime. """
        new_frame = get_data_from_yahoo(ticker=self.intraday_ticker, duration_days=self.intraday_duration_days,
                                        sampling_rate_minutes=60, sampling_rate_days=None,   # NOT the default (1)!
                                        verbose=False, m_avg_days=None,                       # avoid unattended plot() / dead MA cols
                                        price_column='Close')

        # yfinance swallows rate-limit errors and returns an EMPTY frame instead of raising (found
        # 2026-10-11: yfinance 0.2.54 was rate-limited from 2026-08-24 on, every refresh still logged
        # 'success', and the archive silently froze at 2026-08-21 while live trading continued on it).
        # Raise so the caller's failure counter/alerting actually sees it:
        if len(new_frame) == 0:
            raise RuntimeError(f"yfinance returned no intraday rows for {self.intraday_ticker} "
                               f"(likely rate-limited) -- archive NOT refreshed.")

        # the installed yfinance version returns MultiIndex columns (('Datetime', ''), ('Close',
        # '<ticker>'), ...) even for a single-ticker request; flatten defensively here before relying
        # on plain column labels below:
        if isinstance(new_frame.columns, pd.MultiIndex):
            new_frame.columns = new_frame.columns.get_level_values(0)

        new_frame['Datetime'] = pd.to_datetime(new_frame['Datetime'])
        # yfinance intraday timestamps are tz-aware (exchange-local or UTC depending on version); the
        # rest of this codebase is uniformly tz-naive -- normalise here, at the archive boundary:
        if new_frame['Datetime'].dt.tz is not None:
            new_frame['Datetime'] = new_frame['Datetime'].dt.tz_convert('Europe/Berlin').dt.tz_localize(None)
        return new_frame.set_index('Datetime')

    @property
    def intraday_archive_missing_trading_days(self) -> int:
        """ Weekdays without a bar since the archive's last bar (see count_missing_trading_days). """
        return count_missing_trading_days(self._dukascopy_archive_frame().index.max())

    ## Daily history (2026-10-24): yfinance ^GDAXI daily closes back to 1987-12-30, the c/d source
    ## under cd_price_definition='asof_daily_close'.
    def download_new_daily_data(self):
        """
        Refresh the daily-history cache: fetch the full ^GDAXI daily history (settled rows only),
        merge it over the existing cache (keep='last') and save a new snapshot.

        Raises whatever get_daily_data_from_yahoo raises. On failure the previous cache stays
        untouched, and `daily_missing_trading_days` exposes its staleness.
        """
        self.daily_download_dir.mkdir(parents=True, exist_ok=True)
        new_frame = get_daily_data_from_yahoo(self.daily_ticker)
        try:
            combined = pd.concat([self.daily_price_frame, new_frame]).sort_index(kind="stable")  # stable: keep="last" = newer
            combined = combined[~combined.index.duplicated(keep='last')]
        except ValueError:   # no cache yet
            combined = new_frame
        save_title = filemgmt.file_title(title=f"{self.daily_ticker} daily price data "
                                                f"{combined.index.min().strftime('%Y-%m-%d')} to "
                                                f"{combined.index.max().strftime('%Y-%m-%d')}",
                                         dtype_suffix=".csv")
        combined.reset_index().to_csv(self.daily_download_dir / save_title, index=False)

    @property
    def daily_price_frame(self) -> pd.DataFrame:
        """ Most recent daily-history snapshot (settled rows), indexed by normalised session date. """
        self.daily_download_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(filemgmt.most_recent_file(self.daily_download_dir, suffix_to_consider=".csv",
                                                      file_title_keywords=[self.daily_ticker, 'daily']))
        frame['date'] = pd.to_datetime(frame['date'])
        return frame.set_index('date').sort_index()

    @property
    def daily_missing_trading_days(self) -> int:
        """ Weekdays without a settled close since the cache's last row. Today counts from 18:00. """
        return count_missing_trading_days(self.daily_price_frame.index.max(), session_open_hour=18)

    @property
    def daily_settled_volume(self) -> pd.Series:
        """
        Settled daily ^GDAXI volume, cleaned. 0 is a missing print, not a real zero: every row before
        2000 is 0 (no volume history), plus sporadic zeros in 2018 (3.6%) and 2024 (1.6%). Leading
        missing rows are dropped, so volume coverage starts at the first real print (2000).
        Interior gaps are forward-filled with the previous session's volume (as-of logic, no
        look-ahead). Feeding a 0 into log-volume would be a ~18-sigma outlier.

        Truncated prints count as missing too: below 5% of the trailing 20-session median (measured
        2026-10-24: exactly 3 rows, 2021-03-16/17 at ~0.7M and 2024-03-04 at 1.2M vs ~80M normal; the
        next-lowest real sessions are holiday-adjacent at 11-30%). High spikes are real
        (expiry Fridays, 2016-06-24, 2020-02-28) and are kept.
        """
        v = self.daily_price_frame['Volume'].astype(float).where(lambda s: s > 0)
        trailing_median = v.shift(1).rolling(20, min_periods=5).median()
        v = v.where(~(v < 0.05 * trailing_median))
        v = v.loc[v.first_valid_index():].ffill()
        v.name = 'volume'
        return v

    def _current_extra_session(self, settled_index: pd.DatetimeIndex):
        """
        Today, if it is evidently a trading session that hasn't settled yet. The evidence is the
        intraday archive holding a bar dated today. That is independent of the daily feed and avoids
        needing a holiday calendar. With no such evidence, there is no row for today.
        """
        try:
            last_bar = self._dukascopy_archive_frame().index.max()
        except ValueError:
            return None
        today = last_bar.normalize()
        return today if today > settled_index.max() else None

    def _asof_cd_series(self, category: str, kind: str) -> pd.Series:
        """ c ('1d') / d ('7d') as-of series for kind 'price' (daily Close) or 'volume'. """
        if kind == 'price':
            settled = self.daily_price_frame['Close'].astype(float).rename(self.price_column)
        else:
            settled = self.daily_settled_volume
        # anchor/extra session are taken from the PRICE calendar so price and volume share one grid
        price_index = self.daily_price_frame.index
        extra = self._current_extra_session(price_index)
        daily = build_asof_daily_series(settled, extra_session=extra)
        if category == 'c':
            return daily
        # weekly grid ends at the latest daily as-of PRICE row, so the live d window ends at the
        # decision day and price/volume grids coincide:
        anchor = build_asof_daily_series(self.daily_price_frame['Close'], extra_session=extra).index.max()
        return build_asof_weekly_series(settled, anchor=anchor)

    @property
    def b_real_intraday_prices(self) -> pd.Series:
        """
        Real (non-interpolated) hourly DAX price series for the b-category presets, sourced from the
        yfinance intraday archive rather than time_interpolation_new_sampling_rate.

        Raises
        ------
        ValueError
            Via most_recent_file/downloaded_intraday_prices, if the archive is empty -- callers must
            not silently fall back to b_interp_prices on this path; see PredictorManager.
            _resolve_price_series for the one place a controlled fallback IS intended.
        """
        series = self.downloaded_intraday_prices
        # bounded, documented cleaning -- NOT synthetic invention: forward-fill isolated single-bar
        # gaps only (e.g. one missed hourly print inside an otherwise-observed trading day), capped so
        # a multi-day gap is never silently smoothed over:
        return series.asfreq('60min').ffill(limit=1).dropna()

    @property
    def downloaded_price_frame(self) -> pd.DataFrame:
        """ Most recent price download dataframe. """
        frame = pd.read_csv(
            filemgmt.most_recent_file(self.download_dir,
                                      suffix_to_consider=".csv",
                                      file_title_keywords=[self.ticker_symbol])
        )
        frame['date'] = pd.to_datetime(frame['date'])
        return frame.set_index('date').dropna(axis=0)

    @property
    def downloaded_prices(self) -> pd.Series:
        """
        Most recent price download series according to self.price_column.
        Includes scraped prices if self.include_scraped_prices is True.
        """
        if self.price_source == 'dukascopy_index':
            # Pure DAX index (Dukascopy E_DAAX) instead of the AlphaVantage Global X DAX ETF proxy.
            # The proxy correlates only 0.805 with the index and its European-morning bars are 2-7%
            # observed (FINDINGS_LEDGER #59/#60) -- the interpolation grid built from it was 84%
            # manufactured. Scraped-download concat is skipped here: that path exists to top up the
            # ETF feed intraday and has no meaning for the index archive.
            return self._dukascopy_archive_frame()[self.price_column]

        alpha_vantage_column_renaming = {'1. open': 'open', '2. high': 'high', '3. low': 'low', '4. close': 'close'}
        price_frame = self.downloaded_price_frame.rename(columns=alpha_vantage_column_renaming)
        price_series = price_frame[self.price_column]

        if self.include_scraped_downloads:
            if datetime.now().hour < 15 or (datetime.now().hour == 15 and datetime.now().minute < 30) or datetime.now().hour > 20:
                print(f"Scrape does only work between 15.30 and 20.00 BER-time. Skipping scraped download.")
                return price_series
            scrape_series = webinteraction.fetch_price_from_comdirect(raw_download_dir=self.scrape_raw_download_dir,
                                                                      url=self.scrape_url_comdirect,
                                                                      )
            # format scraped series:
            scrape_series.name = self.price_column; scrape_series.index.name = 'date'

            # concatenate:
            price_series = pd.concat([price_series, scrape_series])
            price_series = price_series[~price_series.index.duplicated(keep='first')]  # drop duplicate indices

        return price_series

    def _dukascopy_archive_frame(self) -> pd.DataFrame:
        """
        OHLCV frame from the Dukascopy pure-DAX intraday archive (`intraday_download_dir`).

        This is the source of truth for price data (decided 2026-08-16). Chosen over the AlphaVantage
        ETF proxy because the proxy is a US-listed, USD-denominated fund whose returns correlate only
        **0.805** with the DAX, contributing ~35% non-index variance, and whose European-morning bars
        are 2-7% observed so the interpolation grid built from it ran 84% manufactured
        (`FINDINGS_LEDGER.md` #59/#60). Validated against the yfinance index archive at corr 0.9997
        on their overlap before adoption.

        Columns are normalised to lowercase open/high/low/close/volume so both AlphaVantage and
        Dukascopy paths expose the same interface downstream.
        """
        self.intraday_download_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(
            filemgmt.most_recent_file(self.intraday_download_dir, suffix_to_consider=".csv",
                                      file_title_keywords=[self.intraday_ticker]))
        frame['Datetime'] = pd.to_datetime(frame['Datetime'])
        frame = frame.set_index('Datetime').sort_index()
        frame.index.name = 'date'
        frame = frame.rename(columns={c: c.lower() for c in frame.columns})
        if 'volume' not in frame.columns:
            frame['volume'] = 0.0
        return frame[['open', 'high', 'low', 'close', 'volume']].dropna(subset=['open', 'close'])

    @property
    def downloaded_volume(self) -> pd.Series:
        """
        Daily-aggregated trading volume from the most recent raw download.

        Indexed at date + 16h (matching the 'open' timestamp convention so the interpolation grids
        for price and volume share the same date_start after time_interpolation's custom-start
        replace). Aggregation to calendar-day sums is REQUIRED, not cosmetic: raw rows mix
        per-interval (legacy intraday) and per-day (get_daily) volumes (agenda §1.3) — summing per
        day makes "one day of observed volume" the homogeneous unit. No scraped concat: there is no
        scraped volume source.
        """
        if self.price_source == 'dukascopy_index':
            # Dukascopy reports CFD TICK volume, not share volume -- a different quantity from the
            # ETF's. Both must switch together, or training and deployment would mix two definitions
            # (the inconsistency data_quality.check_consistency exists to catch). Legitimate as a
            # feature: it is a real activity measure, and prepare_data z-scores log volume anyway.
            frame = self._dukascopy_archive_frame()
            daily = frame['volume'].groupby(frame.index.normalize()).sum()
            daily.index = daily.index + pd.Timedelta('16h')
            daily.name = 'volume'; daily.index.name = 'date'
            return daily

        frame = self.downloaded_price_frame.rename(columns={'5. volume': 'volume'})
        daily = frame['volume'].groupby(frame.index.normalize()).sum()
        daily.index = daily.index + pd.Timedelta('16h')
        daily.name = 'volume'; daily.index.name = 'date'
        return daily

    ## other:
    @property
    def interp_data_time_range(self) -> (pd.Timestamp, pd.Timestamp):
        """ Time range of interpolated data. """
        date_times = self.env_interp_prices.index  # we assume all time ranges are equal because all are updated jointly
        return date_times.min(), date_times.max()

    @property
    def downloaded_data_time_range(self) -> (pd.Timestamp, pd.Timestamp):
        """ Time range of downloaded data (not including scraped data). """
        date_times = self.downloaded_price_frame.index  # we assume all time ranges are equal because all are updated jointly
        return date_times.min(), date_times.max()

    #### Methods ####
    def download_new_data(self):
        """ Download most recent data from AlphaVantage """
        # the below is necessary if deciding to use get_intraday (currently premium feature) again:
        #latest_data = self.downloaded_data_time_range[1]
        #start_tuple = (latest_data.year, latest_data.month)
        #end_tuple = (datetime.today().year, datetime.today().month)

        get_data_from_alphavantage(self._alpha_vantage_api_key,
                                   ticker=self.ticker_symbol,
                                   save_path=self.download_dir,
                                   #start_year_month=start_tuple,
                                   #end_year_month=end_tuple,
                                   price_frame_to_concat=self.downloaded_price_frame,)
                                   #time_increment=self.download_time_increment)

    def _read_interp_series(self, resolution: str, price_column: str, series_type: str = 'price') -> pd.Series:
        """
        Read one interpolated series, preferring the Postgres price store over the CSV snapshots when
        `use_sql_price_store` is enabled (2026-08-04; the store itself landed 2026-07-28 as a
        write-only dual-write, see `price_db.py`).

        Falls back to the CSV path on ANY problem -- store disabled, DB unreachable, empty result --
        so enabling SQL reads can never take the live trading pipeline down; the CSV snapshots remain
        a complete, independent copy. A fallback is printed rather than silently swallowed.

        Note on schema: the store keys on `(ticker, series_type, resolution, timestamp)` and does NOT
        record which `price_column` ('open'/'close'/...) a 'price' row came from -- production has
        always run a single fixed `price_column`, so rows are unambiguous in practice, but changing
        `price_column` would require clearing/rewriting the store rather than mixing conventions into
        one series_type. Volume is not dual-written yet, so `series_type='volume'` always uses CSV.
        """
        if getattr(self, 'use_sql_price_store', False):
            try:
                from src.pipeline import price_db
                series = price_db.read_series(ticker=self.ticker_symbol, resolution=resolution,
                                              series_type=series_type, value_column=price_column)
                if len(series):
                    return series.rename(price_column)
                print(f"SQL price store empty for {self.ticker_symbol}/{resolution}/{series_type} "
                      f"-- falling back to CSV.")
            except Exception as e:
                print(f"SQL price-store read failed for {self.ticker_symbol}/{resolution}/{series_type} "
                      f"({e!r}) -- falling back to CSV.")

        return read_price_csv(
            filemgmt.most_recent_file(self.interpolated_files_dir, suffix_to_consider=".csv",
                                      file_title_keywords=[self.ticker_symbol, resolution, price_column]),
            date_column='date', price_column=price_column)

    def compare_sql_csv_parity(self, resolution: str, price_column: str = None) -> dict:
        """
        Compare the SQL store's series against the CSV snapshot for one resolution, so "can we trust
        SQL reads?" is answered with measured agreement rather than assumed (2026-08-04).

        Returns
        -------
        dict
            `n_sql`, `n_csv`, `n_shared` (overlapping timestamps), `max_abs_diff` over the overlap,
            and `sql_last`/`csv_last` for a staleness comparison.
        """
        from src.pipeline import price_db
        price_column = price_column or self.price_column
        sql = price_db.read_series(ticker=self.ticker_symbol, resolution=resolution, series_type='price')
        csv = read_price_csv(
            filemgmt.most_recent_file(self.interpolated_files_dir, suffix_to_consider=".csv",
                                      file_title_keywords=[self.ticker_symbol, resolution, price_column]),
            date_column='date', price_column=price_column)
        shared = sql.index.intersection(csv.index)
        return {'n_sql': len(sql), 'n_csv': len(csv), 'n_shared': len(shared),
                'max_abs_diff': float((sql.loc[shared] - csv.loc[shared]).abs().max()) if len(shared) else float('nan'),
                'sql_last': sql.index.max() if len(sql) else None,
                'csv_last': csv.index.max() if len(csv) else None}

    def _upsert_to_price_db(self, interpolated: pd.DataFrame, resolution: str, series_type: str) -> None:
        """
        Dual-write the freshly interpolated series into the local Postgres price store (2026-07-28),
        alongside the existing CSV snapshot -- SQL is the intended eventual primary source once
        validated in production; CSV stays as a fallback for now (user's explicit choice). A DB error
        here must never break the core price-update pipeline, matching this project's established
        "monitoring/secondary writes must never break the primary path" convention (see the
        predict_and_trade logging hooks in workflow.py) -- caught and printed, not raised.
        """
        try:
            from src.pipeline import price_db
            # value_column records WHICH source column this is ('open'/'close'/... vs 'volume'), so the
            # store can hold several conventions side by side instead of silently overwriting one with
            # another under a shared key (2026-08-06 schema change).
            value_column = 'volume' if series_type == 'volume' else self.price_column
            price_db.upsert_series(interpolated.iloc[:, 0], ticker=self.ticker_symbol,
                                   resolution=resolution, series_type=series_type,
                                   value_column=value_column)
        except Exception as e:
            print(f"Warning: failed to upsert interpolated {series_type} ({resolution}) into SQL price store: {e!r}")

    def update_interpolated_data(self):
        """ Interpolate and sample all price files based on most recent data download. """
        raw_price_series = self.downloaded_prices
        for sampling_rate_str in [self.a_sampling_rate_str, self.b_sampling_rate_str, self.c_sampling_rate_str,
                                  self.d_sampling_rate_str]:
            interpolated = time_interpolation_new_sampling_rate(price_series=raw_price_series,
                                                 datetime_column='date',
                                                 new_sampling_rate=sampling_rate_str,
                                                 moving_average_window_size=None,
                                                 custom_start_hour=
                                                 self.custom_start_h_min_tuple[0],
                                                 custom_start_minute=
                                                 self.custom_start_h_min_tuple[1],
                                                 verbose=False,
                                                 manual_operating_hours=self.manual_operating_h_tuple,
                                                 save_path=self.interpolated_files_dir,
                                                 save_title_identifier=f'{self.ticker_symbol} {self.price_column}')
            self._upsert_to_price_db(interpolated, resolution=sampling_rate_str, series_type='price')

        # interpolate volume alongside price, reusing the same function unchanged (agenda §2.2).
        # Semantics: interpolation point-samples the daily-volume level at each grid timestamp; it
        # does not sum volume over c/d buckets (a weekly-sum aggregate is a deliberately out-of-scope
        # alternative feature).
        raw_volume_series = self.downloaded_volume
        for sampling_rate_str in [self.a_sampling_rate_str, self.b_sampling_rate_str, self.c_sampling_rate_str,
                                  self.d_sampling_rate_str]:
            interpolated_volume = time_interpolation_new_sampling_rate(price_series=raw_volume_series,
                                                 datetime_column='date',
                                                 new_sampling_rate=sampling_rate_str,
                                                 moving_average_window_size=None,
                                                 custom_start_hour=
                                                 self.custom_start_h_min_tuple[0],
                                                 custom_start_minute=
                                                 self.custom_start_h_min_tuple[1],
                                                 verbose=False,
                                                 manual_operating_hours=self.manual_operating_h_tuple,
                                                 save_path=self.interpolated_files_dir,
                                                 save_title_identifier=f'{self.ticker_symbol} volume')
            # dual-write volume too (2026-08-06) -- previously only price reached the store, so the
            # volume feature d1/d2/d3 actually trade on stayed CSV-only
            self._upsert_to_price_db(interpolated_volume, resolution=sampling_rate_str, series_type='volume')

    def update(self, force_include_scraped: bool = None):
        """
        Serialised (R30): a second update while a previous one is still running -- e.g. an orphan whose wall-clock cap
        expired -- raises :class:`UpdateBusy` instead of racing it on the interpolated store. The orphan itself stops
        at its next ``raise_if_cancelled`` (before each download phase and before ``update_interpolated_data``).
        """
        if not _UPDATE_LOCK.acquire(blocking=False):
            raise UpdateBusy("a previous data_manager.update is still running (orphan after a wall-clock cap)")
        try:
            self._update_locked(force_include_scraped)
        finally:
            _UPDATE_LOCK.release()

    def _update_locked(self, force_include_scraped: bool = None):
        """
        Updates the downloaded and interpolated data time ranges.

        If `force_include_scraped` is provided, it temporarily overwrites the global
        `include_scraped_downloads` setting for the duration of the update process.

        Parameters
        ----------
        force_include_scraped : bool, optional
            If specified, temporarily overwrites the current value of
            `include_scraped_downloads` to control whether scraped data
            should be included during processing.
        """
        raise_if_cancelled("data_manager.update")
        print(
            f"Downloaded data ranged from\t{self.downloaded_data_time_range[0]} to {self.downloaded_data_time_range[1]}")
        self.download_new_data()
        print(f"now ranges from\t\t\t\t{self.downloaded_data_time_range[0]} to {self.downloaded_data_time_range[1]}")

        # Phase 3.1 -- intraday archive refresh, independently caught: a yfinance outage must never
        # abort the rest of update()'s existing, working AlphaVantage + interpolation flow below, which
        # stays behaviourally identical on failure (PHASE3_1_INTRADAY_DATA_AGENDA.md §6.2):
        intraday_result = None
        if self.intraday_download_dir is not None:
            try:
                _download_new_intraday_data_with_retry(self)
                intraday_result = 'success'
            except Exception as e:
                print(f"WARNING: intraday archive refresh failed: {e!r}")
                intraday_result = repr(e)
        raise_if_cancelled("data_manager.update")
        self._last_intraday_update_result = intraday_result   # read by workflow.py's logging step (§6.3)

        # 2026-10-24 -- daily-history refresh, independently caught like the intraday one:
        daily_result = None
        if self.daily_download_dir is not None:
            try:
                self.download_new_daily_data()
                daily_result = 'success'
            except Exception as e:
                print(f"WARNING: daily history refresh failed: {e!r}")
                daily_result = repr(e)
        self._last_daily_update_result = daily_result
        raise_if_cancelled("data_manager.update")      # an orphan must never touch the interpolated store

        # if provided, overwrite include_scraped_downloads temporarily
        if force_include_scraped is not None:
            old_include_scraped = self.include_scraped_downloads; self.include_scraped_downloads = force_include_scraped
        print(f"\nInterpolated data ranged from\t{self.interp_data_time_range[0]} to {self.interp_data_time_range[1]}")
        raise_if_cancelled("data_manager.update")
        self.update_interpolated_data()
        print(f"now ranges from\t\t\t\t\t{self.interp_data_time_range[0]} to {self.interp_data_time_range[1]}")

        # reset custom_include_scraped
        if force_include_scraped is not None: self.include_scraped_downloads = old_include_scraped


class UpdateBusy(RuntimeError):
    """ ``StockPriceDataManager.update`` is already running (see its docstring). """


_UPDATE_LOCK = threading.Lock()


@retry_decorator(exceptions=(Exception,), retries=4, delay=60)
def _download_new_intraday_data_with_retry(data_manager: "StockPriceDataManager"):
    """
    Retry-wrapped call to StockPriceDataManager.download_new_intraday_data (Phase 3.1,
    PHASE3_1_INTRADAY_DATA_AGENDA.md §6.1). Reuses the existing retry_decorator as-is (no new
    decorator); exceptions=(Exception,) is a deliberate broadening from retry_decorator's narrower
    default list, since yfinance's actual rate-limit/network exception type is version-dependent and
    not independently verified in this pass -- catching broadly and bounding via retries=4 is the
    honest choice over guessing a class name.

    Caveat, stated plainly (per the agenda): retry_decorator's delay is flat, not exponential
    (time.sleep(delay), same value every attempt) -- delay=60 here is a fixed one-minute pause between
    the 4 attempts, not true backoff. Judged adequate for a once-daily cron-scheduled download.

    Deviation from the agenda's literal §6.1 snippet: on_error_callback is left at retry_decorator's
    own default (print), not `chatter` -- `chatter` is a workflow.py chatbot instance, and
    preprocessing.py cannot import it without a circular import (workflow.py already imports
    StockPriceDataManager from this module). preprocessing.py has no chatbot dependency anywhere
    else today; per-attempt retry noise goes to the console log instead, and user-facing alerting is
    still guaranteed via workflow.py's log_intraday_download_result (§6.3), which chatters after 3
    consecutive failed update() cycles regardless of how many retries happened within each cycle.
    """
    data_manager.download_new_intraday_data()


### Data manipulation functions
def time_interpolation_new_sampling_rate(price_series: pd.Series,
                                         datetime_column: str = 'date',
                                         new_sampling_rate: str = '1min',
                                         moving_average_window_size: str = None,
                                         custom_start_hour: int = None, custom_start_minute: int = None,
                                         df_lowest_time_unit: Literal['15min', '1min', '1sec'] = '1min',
                                         verbose=False,
                                         save_path=None, save_title_identifier: str = None,
                                         new_price_column_label: str = None,
                                         exclude_non_operating_hours=True, manual_operating_hours: (int, int) = None,
                                         exclude_weekends=True):
    """
    Interpolate a time series to a new (higher) sampling rate, with optional smoothing and filtering.

    This function resamples a time-indexed DataFrame or Series to a finer-grained time resolution
    using time-based interpolation. Users can customize the resampling behavior through parameters
    like custom start time, moving average smoothing, weekend exclusion, operating hours filtering,
    and export of the resulting DataFrame.

    Parameters
    ----------
    df : DataFrame or Series
        Time series data containing a datetime column and the column to interpolate.
    interpolation_column : str
        Name of the column containing the values to interpolate.
    datetime_column : str
        Name of the datetime column used to index and resample the data.
    new_sampling_rate : str, default '1min'
        Target sampling frequency (e.g., '1min', '30s', '5min') in pandas frequency string format.
    moving_average_window_size : str, optional
        Window size for optional moving average smoothing after interpolation (e.g., '3min').
    custom_start_hour : int, optional
        Custom hour at which the interpolated time series should begin (overrides original start hour).
    custom_start_minute : int, optional
        Custom minute at which the interpolated time series should begin (overrides original start minute).
    df_lowest_time_unit : {'15min', '1min', '1sec'}, default '1min'
        Granularity of the original data; used to determine if outer join is needed during interpolation.
    verbose : bool, default False
        If True, prints detailed information about the interpolation and filtering steps.
    save_path : path-like, optional
        Directory path where the interpolated result will be saved as a CSV, if specified.
    save_title_identifier : str, optional
        Additional identifier for the exported file name.
    new_price_column_label : str, default 'close'
        Name to assign to the interpolated value column in the output.
    exclude_non_operating_hours : bool, default True
        Whether to exclude values outside the operating hours.
    manual_operating_hours : tuple of (int, int), optional
        Tuple specifying manual operating hours (start_hour, end_hour). Used if `exclude_non_operating_hours=True`.
    exclude_weekends : bool, default True
        Whether to exclude data points falling on Saturday or Sunday.

    Returns
    -------
    DataFrame
        Interpolated time series with optional smoothing and filtering applied. The index is datetime.

    Notes
    -----
    - Time-based interpolation (`method='time'`) is used to account for uneven original timestamps.
    - Weekend and operating hour exclusion is applied after index generation and before interpolation.
    - If the new sampling rate is finer than the original data's granularity, an outer join is performed
      to preserve original data before interpolation.
    - Use `moving_average_window_size` to apply rolling mean smoothing after interpolation.

    Examples
    --------
    >>> df = pd.DataFrame({'timestamp': [...], 'price': [...]})
    >>> result = time_interpolation_new_sampling_rate(df, interpolation_column='price',
    ...                                               datetime_column='timestamp',
    ...                                               new_sampling_rate='1min',
    ...                                               exclude_weekends=True,
    ...                                               manual_operating_hours=(9, 17))
    """
    # prepare data
    df = pd.DataFrame(price_series.copy()).reset_index()  # create dataframe
    interpolation_column = price_series.name
    df[datetime_column] = pd.to_datetime(df[datetime_column])
    df.set_index(datetime_column, inplace=True)

    # create optimal datetime index:
    date_start = df.index.min()
    # eventually change starting hour and minute, if such arguments are None, replace yields the unchanged timestamp
    date_start = date_start.replace(hour=custom_start_hour, minute=custom_start_minute)
    optimal_date_range = pd.date_range(date_start, df.index.max(), freq=new_sampling_rate)
    if exclude_weekends:  # exclude weekends
        optimal_date_range = optimal_date_range[~optimal_date_range.weekday.isin([5, 6])]
        if verbose:  print("Excluded every entry on Saturday or Sunday.")
    if exclude_non_operating_hours:  # exclude non-operating hours
        operating_hours = (
            df.index.hour.min(), df.index.hour.max()) if manual_operating_hours is None else manual_operating_hours
        optimal_date_range = optimal_date_range[
            ~ ((optimal_date_range.hour >= operating_hours[1]) | (optimal_date_range.hour < operating_hours[0]))]
        if verbose: print(f"Excluded every entry before hour {operating_hours[0]} and after hour {operating_hours[1]}.")

    # below we will join the new datetime indices with the existing ones:
    #   how='left' (default) leads to keeping only new indices, if sampling_rate_to_be_interpolated is too low, information is lost
    #   how='outer' can mitigate this, however then different sample rates remain: might be reasonable for interpolation but should then be removed again
    # we check for this necessity with the outer_join_necessary bool:
    outer_join_necessary = (new_sampling_rate != df_lowest_time_unit)
    if verbose and outer_join_necessary:
        print(
            f"New sampling rate ({new_sampling_rate}) is higher than current lowest time unit ({df_lowest_time_unit}).\nTherefore some existing indices will be removed to match the new sampling rate, while all information will be kept through the interpolation procedure.")
    how_to_join = 'outer' if outer_join_necessary else 'left'
    interpolated_prices = pd.DataFrame(data=None,
                                       index=optimal_date_range)  # new dataframe as scaffold for future interpolated prices
    interpolated_prices = interpolated_prices.join(df[interpolation_column], how=how_to_join)  # join prices

    # interpolation:
    #   we use 'time' interpolation because we have unevenly spaced time indices in the original time-series
    #   if time-indices are equally spaced, 'time' becomes equivalent to 'linear' interpolation
    interpolated_prices = interpolated_prices.interpolate(method='time')

    # if we used 'outer' join, we now need to remove the unequally spaced indices:
    if outer_join_necessary:
        interpolated_prices = interpolated_prices.loc[interpolated_prices.index.isin(optimal_date_range)]

    # eventually smooth with moving average:
    if moving_average_window_size is not None:
        interpolated_prices = interpolated_prices.rolling(window=moving_average_window_size).mean()
        if verbose:
            print(f"Smoothed interpolated data using moving average with {moving_average_window_size} window.")

    # renaming:
    if new_price_column_label is not None:
        interpolated_prices.rename(columns={interpolation_column: new_price_column_label}, inplace=True)
    interpolated_prices.index.name = datetime_column

    # save data:
    if save_path is not None:
        date_range_string = f"{interpolated_prices.index.min().strftime('%Y-%m-%d')} to {interpolated_prices.index.max().strftime('%Y-%m-%d')}"
        save_title = filemgmt.file_title(
            title=f"{f' {save_title_identifier} ' if save_title_identifier is not None else ''}Interpolated Prices at {new_sampling_rate} {f'smoothed over {moving_average_window_size} ' if moving_average_window_size is not None else ''}from {date_range_string}",
            dtype_suffix=".csv")
        interpolated_prices.to_csv(save_path / save_title)

    return interpolated_prices


def create_rolling_window_view(input_series: pd.Series,
                               rolling_window_size: int, forecast_horizon: int = 1,
                               daily_prediction_hour: int = None, sampling_rate_minutes: int = 15,
                               predict_before_daily_prediction_hour: bool = False,
                               verbose=False):
    """
    Creates a rolling window matrix of training data and target values based on a time-series with datetime index.
    Uses subsequent prices as target values, i.e. autoregressive prediction.

    Columns of training data are defined by rolling_window_size, columns of target data by forecast_horizon.

    For intra-day predictions, the method allows for defining the ending point of each rolling window (and
    hence starting point of target values) with daily_prediction_hour. E.g. daily_prediction_hour=15 will lead
    to the targets always starting at the first sample after 3 pm.
    This further requires specifying sampling_rate_minutes to find the first entry in that prediction hour.
    """
    ### create rolling window views:
    # sliding window view as matrix: last column are current prices, 1st to (rolling-window-size - 1)th column are retrospective prices:
    X = np.lib.stride_tricks.sliding_window_view(input_series.to_numpy(),
                                                       window_shape=rolling_window_size)[
              :-forecast_horizon]  # last rows (latest values) are removed (because contained only in target values)
    X_dates = np.lib.stride_tricks.sliding_window_view(input_series.index.to_numpy(),
                                                             window_shape=rolling_window_size)[:-forecast_horizon]

    # target values are subsequent prices, window size here is referred to as the forecast_horizon:
    Y = np.lib.stride_tricks.sliding_window_view(input_series.to_numpy(),
                                                       window_shape=forecast_horizon)[
              rolling_window_size:]  # first rows (earliest values) are removed (because contained only in training values)
    Y_dates = np.lib.stride_tricks.sliding_window_view(input_series.index.to_numpy(),
                                                             window_shape=forecast_horizon)[
                    rolling_window_size:]  # first rows (earliest values) are removed (because contained only in training values)
    if verbose: print(
        f"Created rolling window view based on rolling_window_size of {rolling_window_size} and forecast_horizon of {forecast_horizon} with a time unit of {sampling_rate_minutes} minutes.")

    if daily_prediction_hour is not None:
        # specify prediction start mask:
        clipped_input_series = input_series.iloc[rolling_window_size:]  # first rows are removed because necessary for rolling window
        if forecast_horizon > 1:  # last rows are removed because necessary for targets that exceed provided data
            clipped_input_series = clipped_input_series.iloc[:-forecast_horizon + 1]
        target_date_index = clipped_input_series.index  # relevant dates
        if sampling_rate_minutes >= 60:  # if sampling rate larger than 1 hour, no need for minute check:
            prediction_start_mask = (target_date_index.hour == daily_prediction_hour)
            if verbose: print(
                f"Target values start at only observation between {daily_prediction_hour}:00 and {daily_prediction_hour+1}:00 daily.")
        else:  # check also for minute of observation:
            if predict_before_daily_prediction_hour:  # predict at last observation before prediction hour
                prediction_start_mask = (target_date_index.hour == daily_prediction_hour - 1) & (
                        target_date_index.minute >= (
                            60 - sampling_rate_minutes))  # last observation before prediction_hour
                if verbose: print(
                    f"Target values start at last observation before {daily_prediction_hour}:00 daily.")
            else:  # predict at first observation in prediction_hour
                prediction_start_mask = (target_date_index.hour == daily_prediction_hour) & (
                        target_date_index.minute < sampling_rate_minutes)  # first observation in prediction_hour
                if verbose: print(
                    f"Target values start at first observation after {daily_prediction_hour}:00 daily.")

        # select only training values related to target values starting at the specified prediction time:
        X = X[prediction_start_mask]
        Y = Y[prediction_start_mask]
        X_dates = X_dates[prediction_start_mask]
        Y_dates = Y_dates[prediction_start_mask]

        # status message and sanity check:
        if len(X) > 0:
            if verbose: print(f"Resulting dataset consists of {len(X)} observations.")
        else:
            raise ValueError(f"No observations remain after choosing observations according to prediction hour of {daily_prediction_hour}.\nThis can be due to wrong specification of the sampling rate (currently {sampling_rate_minutes} min)!")

    return X, Y, X_dates, Y_dates


def create_rolling_window_views_aligned(primary_series: pd.Series,
                                        secondary_series: pd.Series,
                                        rolling_window_size: int, forecast_horizon: int = 1,
                                        daily_prediction_hour: int = None,
                                        sampling_rate_minutes: int = 15,
                                        predict_before_daily_prediction_hour: bool = False,
                                        verbose: bool = False,
                                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Window a primary (price) and a secondary (volume) series over an identical index and sample mask.

    This is a thin composition sibling of create_rolling_window_view (MULTI_FEATURE_VOLUME_AGENDA.md
    §3.1): it calls that untouched function twice and stacks nothing itself, so every single-feature
    caller remains byte-identical. The secondary series is an input-only feature: it never
    contributes targets — Y is taken from the primary series only.

    Parameters
    ----------
    primary_series : pd.Series
        Price series; source of X_primary and Y.
    secondary_series : pd.Series
        Volume series; reindexed onto primary_series' index and windowed to X_secondary.
    rolling_window_size, forecast_horizon, daily_prediction_hour, sampling_rate_minutes, \
predict_before_daily_prediction_hour, verbose
        Passed straight through to create_rolling_window_view (identical semantics).

    Returns
    -------
    tuple of np.ndarray
        (X_primary, X_secondary, Y, X_dates, Y_dates), with X_primary/X_secondary shape
        (n_samples, rolling_window_size) as RAW (unnormalised) windows and Y shape
        (n_samples, forecast_horizon).

    Raises
    ------
    ValueError
        If any primary timestamp is missing from the secondary series (silent
        intersection/truncation is rejected — it would move the val-block boundary depending on
        which feature set is in use, a cross-config comparability leak).
    """
    # 1) alignment (normative): reindex secondary onto primary's index and fail loudly on gaps.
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
    # 3) alignment tripwire (always on): identical index => identical daily_prediction_hour mask =>
    #    identical X_dates, bit for bit. The secondary series' Y-windows (_Y_s) are discarded.
    assert np.array_equal(X_dates, X_dates_s), "primary/secondary window dates diverged"
    assert X_p.shape == X_s.shape
    return X_p, X_s, Y, X_dates, Y_dates


def create_train_validation_split(X: np.ndarray, Y: np.ndarray,
                                  X_dates: np.ndarray, Y_dates: np.ndarray,
                                  validation_split: float = 0.2,
                                  gap_size: int = 0,
                                  extra_arrays: tuple = (),
                                  verbose: bool = False):
    """
    Splits training and target values into a chronological training and validation split, discarding
    a gap of rows between them to prevent overlapping-window leakage between train and validation samples.

    Validation is always the chronologically *last* block (no randomisation/shuffling of rows — rows
    are already ordered in time, and shuffling would destroy the very locality the gap is meant to
    protect). The gap immediately preceding the validation block is discarded from both splits.

    Parameters
    ----------
    X, Y : np.ndarray
        Rolling window training/target data, first axis is the (chronologically ordered) sample axis.
    X_dates, Y_dates : np.ndarray
        Corresponding date arrays, split with identical boundaries.
    validation_split : float, default 0.2
        Fraction of samples (before the gap is removed) to reserve for validation.
    gap_size : int, default 0
        Number of rows immediately before the validation block to discard from both splits, to ensure
        no train window/target overlaps in underlying price data with a validation window/target.
    extra_arrays : tuple of np.ndarray, default ()
        Additional arrays sharing the same first-axis sample ordering as X (e.g. per-window reference
        prices) to be split with identical boundaries. Each is returned as a (train, val) pair, in the
        same order, appended after the fixed positional returns.
    verbose : bool, default False
        Whether to print information about the resulting split sizes.

    Returns
    -------
    tuple
        (X_train, X_val, Y_train, Y_val, X_dates_train, X_dates_val, Y_dates_train, Y_dates_val,
         *extra_train_val_pairs) — for each array in extra_arrays, its (train, val) pair is appended,
        in order.

    Raises
    ------
    ValueError
        If the gap consumes the entire training set, or no validation samples remain.
    """
    n = X.shape[0]
    n_val = int(n * validation_split)
    val_start = n - n_val
    train_end = max(val_start - gap_size, 0)

    if train_end <= 0:
        raise ValueError(
            f"gap_size ({gap_size}) consumed the entire training set (n={n}, n_val={n_val}, val_start={val_start}). "
            f"Provide a longer price history or reduce gap_size/validation_split.")
    if n_val == 0:
        raise ValueError(f"validation_split ({validation_split}) yields zero validation samples for n={n} samples.")

    # split train ([:train_end]) / gap ([train_end:val_start], discarded) / val ([val_start:]):
    X_train = X[:train_end]; X_val = X[val_start:]
    Y_train = Y[:train_end]; Y_val = Y[val_start:]
    X_dates_train = X_dates[:train_end]; X_dates_val = X_dates[val_start:]
    Y_dates_train = Y_dates[:train_end]; Y_dates_val = Y_dates[val_start:]

    if verbose:
        print(f"Using last {100 * validation_split}% of data for validation (chronological, no shuffling).")
        print(f"Discarding a gap of {gap_size} rows ({val_start - train_end} rows actually dropped) between train and validation to prevent window-overlap leakage.")
        print(f"This yields {len(X_train)} training and {len(X_val)} validation observations.")

    result = [X_train, X_val, Y_train, Y_val, X_dates_train, X_dates_val, Y_dates_train, Y_dates_val]
    for extra in extra_arrays:
        result.append(extra[:train_end]); result.append(extra[val_start:])

    return tuple(result)





### Data download functions
def read_price_csv(csv_path: str, date_column: str = "date", price_column: str = "open") -> pd.Series:
    """ Read price csv file. Type conversion, NA-cleaning and formatting. """
    # import csv w correct dtypes:
    price_file = pd.read_csv(csv_path).dropna(axis=0)
    try:
        price_file[date_column] = pd.to_datetime(price_file[date_column])
    except KeyError:  # if the csv has no name for its index:
        price_file[date_column] = pd.to_datetime(price_file['Unnamed: 0'])
    price_file[price_column] = price_file[price_column].astype(float)
    return price_file.set_index(date_column)[price_column]


def _filter_to_xetra_hours(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Drops any archive row outside XETRA's 9:00-17:30 CET/CEST trading hours (Phase 3.1 D1,
    PHASE3_1_INTRADAY_DATA_AGENDA.md §5.2). yfinance's ^GDAXI intraday bars are already close to this
    window in practice, so this is a defensive filter against stray pre/post-market prints, not a grid
    construction -- unlike manual_operating_h_tuple's hour-only filter used by
    time_interpolation_new_sampling_rate, this can and does apply a minute-level bound since it is
    filtering, not building, a grid. Only used by the new intraday archive; manual_operating_h_tuple
    and time_interpolation_new_sampling_rate are untouched.

    Parameters
    ----------
    frame : pd.DataFrame
        DataFrame indexed by a (tz-naive) DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        The input frame with rows outside 9:00-17:30 dropped.
    """
    idx = frame.index
    keep = (idx.hour > 9) | ((idx.hour == 9) & (idx.minute >= 0))
    keep &= (idx.hour < 17) | ((idx.hour == 17) & (idx.minute <= 30))
    return frame[keep]


def get_data_from_dukascopy(start: datetime, end: datetime = None) -> pd.DataFrame:
    """
    Hourly DAX bars from Dukascopy (`E_DAAX`, bid side) in the intraday archive's own format (2026-10-24).

    Primary live source for the intraday archive since 2026-10-24; yfinance is the fallback. The
    archive was backfilled from this exact feed on 2026-08-12 (#57: corr 0.9998 vs ^GDAXI on their
    overlap), so live and history now come from one source again. yfinance was the sole live feed
    and froze silently for 6 weeks (#62).

    Dukascopy timestamps are UTC bar-starts. They are converted to tz-naive Europe/Berlin here,
    verified against the backfill: 2025-07-01 07:00 UTC == archive 09:00 (identical OHLC).

    Returns
    -------
    pd.DataFrame
        Columns Datetime, Open, High, Low, Close, Volume (capitalised, matching the yfinance archive
        columns). Volume is Dukascopy CFD tick volume, not exchange share volume. May be empty.
    """
    import dukascopy_python
    from dukascopy_python.instruments import INSTRUMENT_IDX_EUROPE_E_DAAX
    frame = dukascopy_python.fetch(INSTRUMENT_IDX_EUROPE_E_DAAX, dukascopy_python.INTERVAL_HOUR_1,
                                   dukascopy_python.OFFER_SIDE_BID, start, end or datetime.now())
    if frame is None or len(frame) == 0:
        return pd.DataFrame(columns=['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume'])
    idx = pd.DatetimeIndex(frame.index)
    idx = (idx.tz_localize('UTC') if idx.tz is None else idx).tz_convert('Europe/Berlin').tz_localize(None)
    frame = frame.rename(columns={c: c.capitalize() for c in frame.columns})
    frame.index = idx
    return frame[['Open', 'High', 'Low', 'Close', 'Volume']].reset_index(names='Datetime')


def get_daily_data_from_yahoo(ticker: str = '^GDAXI', now: pd.Timestamp = None,
                              settle_hour: int = 18) -> pd.DataFrame:
    """
    Full daily history (1987-12-30 onward for ^GDAXI) with unsettled rows removed (2026-10-24).

    During the XETRA session yfinance returns a row for today whose Close is the *current* price.
    Persisting that would put an unsettled print into a series defined as settled closes, so a row
    dated today is kept only after `settle_hour` (Berlin). XETRA closes 17:30 plus the closing
    auction, so 18:00 leaves a margin.

    Note: before 1994 ^GDAXI rows are close-only (Open == High == Low == Close in 100% of 1987-1992
    rows), and Volume is 0 for every row before 2000. Only Close is homogeneous over the full history.

    Raises
    ------
    RuntimeError
        On an empty fetch. yfinance swallows rate limits and returns an empty frame (#62), so this
        raises instead of letting a caller save nothing and report success.
    """
    frame = yf.download(ticker, period='max', interval='1d', auto_adjust=False, progress=False,
                        multi_level_index=False)
    if frame is None or len(frame) == 0:
        raise RuntimeError(f"yfinance returned no daily rows for {ticker} (likely rate-limited).")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame.index.name = 'date'
    now = pd.Timestamp.now(tz='Europe/Berlin').tz_localize(None) if now is None else now
    settled = (frame.index < now.normalize()) | (now.hour >= settle_hour)
    frame = frame[settled & (frame.index <= now.normalize())]
    frame = frame[~frame.index.duplicated(keep='last')].sort_index()
    return frame[['Open', 'High', 'Low', 'Close', 'Volume']].dropna(subset=['Close'])


def build_asof_daily_series(settled: pd.Series, extra_session: pd.Timestamp = None,
                            hour: int = 16) -> pd.Series:
    """
    As-of daily series: one row per trading session D, stamped D `hour`:00, holding the value of the
    previous session (the latest settled value at that moment) (2026-10-24).

    This is the c/d price definition under `cd_price_definition='asof_daily_close'`. The previous
    definition (interpolated 16:00 sample of the hourly archive) cannot be extended before 2012
    (where hourly history ends), and splicing it onto daily closes was rejected on measurement: the
    two disagree on the sign of 7-9% of 3-5-day returns. Stamping at 16:00 keeps every downstream
    `daily_prediction_hour=16` mask valid. Shifting by one session keeps the series free of
    look-ahead at the 16:59 decision time. Holidays are not rows, and no value is interpolated.

    Parameters
    ----------
    settled : pd.Series
        Settled per-session values (e.g. daily Close), indexed by normalised session date.
    extra_session : pd.Timestamp, optional
        A session date known to be trading but not yet settled (today, evidenced by intraday bars).
        It gets a row whose value is the last settled one, so the live window ends at today 16:00.
    hour : int
        Hour of the row stamp.
    """
    settled = settled.dropna().sort_index()
    sessions = settled.index
    if extra_session is not None:
        extra_session = pd.Timestamp(extra_session).normalize()
        if extra_session > sessions.max():
            sessions = sessions.append(pd.DatetimeIndex([extra_session]))
    asof = settled.reindex(sessions).shift(1).dropna()
    asof.index = asof.index + pd.Timedelta(hours=hour)
    asof.index.name = 'date'
    return asof


def build_asof_weekly_series(settled: pd.Series, anchor: pd.Timestamp, hour: int = 16) -> pd.Series:
    """
    Weekly as-of grid ending exactly at `anchor` (normally the latest daily as-of row): rows at
    anchor - 7k days, each holding the last value settled strictly before that row's date
    (2026-10-24).

    Anchoring at the end, not at the series start, makes the live d window end at the decision day.
    (The old 7d interpolation grid was phased by the history's first date: every Thursday for a
    2012-06-14 start.) A grid point falling on a holiday takes the latest settled value, so no
    future value is ever used.
    """
    settled = settled.dropna().sort_index()
    anchor = pd.Timestamp(anchor).normalize()
    first = settled.index.min() + pd.Timedelta(days=1)
    n = int((anchor - first).days // 7)
    grid = pd.DatetimeIndex([anchor - pd.Timedelta(days=7 * k) for k in range(n, -1, -1)])
    pos = settled.index.searchsorted(grid, side='left') - 1      # last session strictly before
    valid = pos >= 0
    weekly = pd.Series(settled.to_numpy()[pos[valid]], index=grid[valid] + pd.Timedelta(hours=hour),
                       name=settled.name)
    weekly.index.name = 'date'
    return weekly


def count_missing_trading_days(last_observation: pd.Timestamp, now: pd.Timestamp = None,
                               session_open_hour: int = 10) -> int:
    """
    Weekdays with no observation since `last_observation` (2026-10-24), as a staleness measure for
    the live feeds. Today counts once its session should have produced a bar (after
    `session_open_hour`). A weekday calendar (no holidays), so callers should alert on > 1, which
    tolerates a single exchange holiday. This is the gate that would have caught #62's archive
    freezing on 2026-08-21 the next day, not 7 weeks later.
    """
    now = pd.Timestamp.now(tz='Europe/Berlin').tz_localize(None) if now is None else pd.Timestamp(now)
    start = pd.Timestamp(last_observation).normalize() + pd.Timedelta(days=1)
    end = now.normalize() if now.hour >= session_open_hour else now.normalize() - pd.Timedelta(days=1)
    if end < start:
        return 0
    return int(len(pd.bdate_range(start, end)))


def get_data_from_yahoo(ticker: str = '^GDAXI', duration_days: int = None, sampling_rate_minutes: int = None,
                        sampling_rate_days: int = 1, verbose=True, m_avg_days=[5, 30, 90],
                        price_column='Close', validation_split: float = None,
                        start_date=None, end_date=None, save_path=None) -> pd.DataFrame:
    """
    Data downloader utilising yfinance library.

    :param ticker: string, required, default = "^GDAXI" (DAX index)
        Specifies which stock's price data to download. Examples: "^IXIC" (Nasdaq), "^DJI" (Dow-Jones), "^GSPC" (S&P 500)
    :param duration_days: int, optional
        Amount of days to download data for. If not specified, downloads as much as possible.
    :param sampling_rate_minutes: int, optional
        Sampling rate of data in minutes. If not provided, utilises sampling_rate_days.
    :param sampling_rate_days: int, optional, default = 1
        Sampling rate of data in days.
    :param verbose: Bool, optional, default = True
        Specifies whether to print status messages e.g. regarding data coverage.
    :param m_avg_days: list of ints, optional, default = [5, 30, 90]
        Days to calculate moving averages for. If set to None, will calculate no moving averages.
    :param price_column: str, optional, default = "Close"
        Which of the downloaded columns to utilise as price data. Options: "Close", "High", "Low", "Open"
    :param validation_split: float, optional
        If provided, will return tuple with (training-split, validation-split) and the latter containing the respective ratio of latest data.
    :param start_date:
    :param end_date:
    :param save_path: str, optional, default = None
        File-title string defining repository where to save the downloaded data. If not provided, will not save the results.
    :return:
    """
    # download data:
    period = f'{duration_days}d' if duration_days is not None else 'max'
    interval = f'{sampling_rate_minutes}m' if sampling_rate_days is None else f'{sampling_rate_days}d'
    data = yf.download(tickers=ticker, period=period, interval=interval,
                       start=start_date, end=end_date, progress=verbose)

    # calculate data coverage subtracting weekends:
    if verbose:
        pandas_freq = f'{sampling_rate_days}D' if sampling_rate_days is not None else f'{sampling_rate_minutes}min'
        compare_dt_index = pd.date_range(start=data.index[0], end=data.index[-1], freq=pandas_freq)
        compare_dt_index = compare_dt_index[~compare_dt_index.weekday.isin([5, 6])]  # exclude weekends
        compare_dt_index = compare_dt_index[~ ((compare_dt_index.hour < data.index.hour.min()) | (
                compare_dt_index.hour > data.index.hour.max()))]  # exclude non-operating hours
        print(
            f"Coverage of downloaded data: {round(len(data) / len(compare_dt_index) * 100, 1)}%! Weekends and non-operating hours excluded. Can be due to holidays or missing data.")
        data[price_column].plot()

    # eventually calculate moving averages:
    if m_avg_days is not None:
        for days in m_avg_days:
            data[f"MA{days}"] = data[price_column].rolling(window=f"{days}d").mean()

    # remove index:
    data.reset_index(inplace=True, names="Datetime")

    # save data:
    if save_path is not None:
        date_range_string = f"{data.Datetime.min().strftime('%Y-%m-%d')} to {data.Datetime.max().strftime('%Y-%m-%d')}"
        save_title = filemgmt.file_title(title=f"{ticker} {price_column} price data {date_range_string}",
                                         dtype_suffix=".csv")
        data.to_csv(save_path / save_title)

    # return with or without validation split:
    if validation_split is not None:
        if verbose: print(f"Returning last {100 * validation_split}% of data for validation. Other data for training.")
        validation_split_index = int(len(data) * (1 - validation_split))
        return (data.iloc[:validation_split_index], data.iloc[validation_split_index:])
    else:
        return data


def get_data_from_alphavantage(api_key: str,
                               ticker: str = 'DAX',

                               # the below would become necessary again if deciding to use get_intraday again
                               #start_year_month: (int, int) = None, end_year_month: (int, int) = None,
                               #sampling_rate: Literal['1min', '5min', '15min', '30min', '60min'] = '15min',
                               #time_increment: str = None, time_decrement: str = None,

                               price_column: Literal['low', 'high', 'open', 'close'] = 'open',
                               price_csv_dir_to_concat: Union[Path, str] = None,
                               price_frame_to_concat: pd.DataFrame = None,
                               save_path=None) -> pd.DataFrame:
    """
    Data downloader utilising alpha-vantage's API.

    :param ticker: string, default = "DAX" (DAX index)
        Specifies which stock's price data to download. Examples: "VCNIX" (Nasdaq)
    :param start_year_month: tuple (int, int), optional
        Amount of days to download data for. If not specified, downloads as much as possible.
    :param end_year_month: tuple (int, int), optional
        Amount of days to download data for. If not specified, downloads as much as possible.
    :param sampling_rate: str, default = "1min"
        Sampling rate of data. Options: '1min', '5min', '15min', '30min', '60min'
    :param price_column: str, default = "4. close"
        Which of the downloaded columns to utilise as price data. Options: "1. open", "2. high", "3. low", "4. close"
    :param time_increment: str, optional
        Time-zone adjustment. Will be added to date column. E.g. '6h' for adjusting from UCT-4 (New York) to UCT+2 (Frankfurt)
    :param time_decrement: str, optional
        Time-zone adjustment. Will be subtracted from date column.
    :param price_csv_dir_to_concat: str, optional
        Dir of csv files from previous download, the most recent file will be extended.
    :param price_frame_to_concat: pd.DataFrame, optional
        Dataframe from previous download to be extended. Overrules price_csv_dir_to_concat.
    :param save_path: str, optional
        File-title string defining repository where to save the downloaded data. If not provided, will not save the results.

    :return:
    """
    """
    # THIS ISN'T NECESSARY ANYMORE, BECAUSE GET_INTRADAY WAS REASSIGNED TO PREMIUM MEMBERSHIP PLAN.
    # if no end date specified download until start date:
    if start_year_month is not None and end_year_month is None:
        end_year_month = start_year_month

    # prepare month arguments for API queries:
    list_of_year_month_strings = []
    if start_year_month is not None:
        for year in range(start_year_month[0], end_year_month[0] + 1):
            if year == start_year_month[0] and year == end_year_month[0]:  # if only one year
                for month in range(start_year_month[1], end_year_month[1] + 1):
                    list_of_year_month_strings.append(f"{year}-{f'{month}' if month >= 10 else f'0{month}'}")
            elif year == start_year_month[0]:  # first year
                for month in range(start_year_month[1], 13):
                    list_of_year_month_strings.append(f"{year}-{f'{month}' if month >= 10 else f'0{month}'}")
            elif year == end_year_month[0]:  # last year
                for month in range(1, end_year_month[1] + 1):
                    list_of_year_month_strings.append(f"{year}-{f'{month}' if month >= 10 else f'0{month}'}")
            else:  # other years
                for month in range(1, 13):
                    list_of_year_month_strings.append(f"{year}-{f'{month}' if month >= 10 else f'0{month}'}")
        if len(list_of_year_month_strings) > 25:
            raise ValueError(
                f"Specified time range would result in more than 25 API queries. This exceeds the daily limit and leads to errors.")
        else:
            print(
                f"Will query the AlphaVantage API {len(list_of_year_month_strings)} times based on the specified time range. Queries:\n",
                list_of_year_month_strings)
    else:
        print("No time range specified. Will download price data of last 30 days.")
        list_of_year_month_strings.append(None)
    """

    # prepare dataframe or load existing one:
    if price_frame_to_concat is not None or price_csv_dir_to_concat is not None:
        if price_frame_to_concat is None:  # load from csv dir
            try:  # if price_csv_dir_to_concat is a directory:
                price_csv_dir_to_concat = filemgmt.most_recent_file(price_csv_dir_to_concat, ".csv", ticker)
                print(f'Since provided price_csv_dir_to_concat is a directory will now load: {price_csv_dir_to_concat}')
            except NotADirectoryError:
                pass  # in that case no change necessary

            # load existing dataframe:
            price_frame = pd.read_csv(price_csv_dir_to_concat)
            # set datetime as index:
            price_frame['date'] = pd.to_datetime(price_frame['date'])
            price_frame.set_index('date', inplace=True)

        else:  # utilize provided dataframe
            price_frame = price_frame_to_concat

    else:  # don't concat anything
        price_frame = pd.DataFrame()

    # query and concat:
    """ # THIS DOESNT WORK ANYMORE, BECAUSE TS.GET_INTRADAY() WAS CHANGED TO A PREMIUM FEATURE.
    for year_month in tqdm(list_of_year_month_strings):
        ts = TimeSeries(key=api_key, output_format='pandas')  # initialise time-series API
        try:  # query:
            temp_price_frame = ts.get_intraday(ticker, extended_hours=False, interval=sampling_rate, month=year_month, outputsize="compact")[0]  # -> now premium endpoint :(

            temp_price_frame.reset_index(inplace=True)
            # eventually adjust for foreign time-zone:
            temp_price_frame['date'] = pd.to_datetime(temp_price_frame['date'])
            if time_increment is not None: temp_price_frame['date'] + pd.Timedelta(time_increment)
            if time_decrement is not None: temp_price_frame['date'] - pd.Timedelta(time_decrement)
            temp_price_frame.set_index('date', inplace=True)
            price_frame = pd.concat([price_frame, temp_price_frame])
        except ValueError as err:  # occurs if capacity for free queries is exhausted
            print(err)

        # wait to not exceed free API request time limit (1/second):
        time.sleep(1)
    """
    ### DAILY DATA DRAFT
    # API call:
    ts = TimeSeries(key=api_key, output_format='pandas')  # initialise time-series API
    temp_price_frame = ts.get_daily(ticker, outputsize="compact")[0]  # "compact" -> last 100 days

    # timestamp assignment:
    temp_price_frame.reset_index(inplace=True)
    temp_price_frame['date'] = pd.to_datetime(temp_price_frame['date'])
    # now, since daily downloads, we amend the timestamp of the column of interest, and replace the rest:
    if price_column == 'open': hour_increment = "16h"
    elif price_column == 'close': hour_increment = "22h"
    else: raise ValueError(f"To assign daily price downloads with correct timestamps only 'close' or 'open' are allowed as price_column. You provided: {price_column}")
    temp_price_frame['date'] = temp_price_frame['date']+ pd.Timedelta(hour_increment)
    temp_price_frame.set_index('date', inplace=True)

    # concat with original frame:
    price_frame = pd.concat([price_frame, temp_price_frame])

    # sort the data according to datetimes and remove duplicates:
    price_frame.sort_index(inplace=True)
    #price_frame.drop_duplicates(inplace=True)
    price_frame = price_frame[~price_frame.index.duplicated(keep='first')]  # drop duplicate indices

    # save data:
    if save_path is not None:
        date_range_string = f"{price_frame.index.min().strftime('%Y-%m-%d')} to {price_frame.index.max().strftime('%Y-%m-%d')}"
        save_title = filemgmt.file_title(title=f"{ticker} price data {date_range_string}",
                                         dtype_suffix=".csv")
        price_frame.to_csv(save_path / save_title)
        return price_frame

    return price_frame