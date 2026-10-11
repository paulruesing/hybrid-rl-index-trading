"""
Read-only loader functions backing the dashboard (DASHBOARD_AGENDA.md §3.1, §7.1, §7.2).

This is the **only** module under ``src/dashboard/`` allowed to import project code
(``src.pipeline.financial_products.KOCertificateSet``, ``src.pipeline.predictors.PredictorManager``,
``src.pipeline.preprocessing.StockPriceDataManager``, ``src.utils.file_management``) -- pages call
into this module, never the reverse. This keeps "which files does the dashboard actually import"
a mechanical, one-file grep (agenda §8 item 5).

Every function here is strictly read-only:

- It never calls ``StockPriceDataManager.update()``/``.download_new_data()`` or touches
  ``.downloaded_prices`` -- the only paths in that class that do network I/O. Construction and
  ``.env_interp_prices``/``.non_etf_env_interp_prices`` only read the newest CSV already on disk
  (verified directly against ``src/pipeline/preprocessing.py`` for this pass, not merely asserted).
- It never imports ``web_interaction``, ``rl_agents``, or any RLTradingEnv/MultiProductAgent
  write-capable method.
- It never writes a file to disk anywhere in this module.

Every loader returns a ``utils.LoadResult`` instead of raising, so a missing/malformed/not-yet-created
data source degrades to a clear message rather than crashing a page (agenda §7.4).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# Make `from src...` imports work regardless of the cwd `streamlit run` was launched from.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.pipeline.financial_products import KOCertificateSet          # noqa: E402
from src.pipeline.predictors import PredictorManager                  # noqa: E402
from src.pipeline.preprocessing import StockPriceDataManager          # noqa: E402
import src.utils.file_management as filemgmt                          # noqa: E402

from src.dashboard.utils import LoadResult                            # noqa: E402


###################### PATHS (mirrors workflow.py's path constants) ######################
DATA = _REPO_ROOT / "data"
OUTPUT = _REPO_ROOT / "output"

STAGE_B_SWEEPS_DIR = OUTPUT / "stage_b_sweeps"
STAGE_C_WALK_FORWARD_DIR = OUTPUT / "stage_c_walk_forward"

SAVED_BACKTESTS_DIR = DATA / "backtests"
SAVED_PORTFOLIOS_DIR = DATA / "portfolios"

SAVED_MODELS_DIR = DATA / "saved_models"
WORKING_DIR_PREDICTORS = SAVED_MODELS_DIR / "working_dir_pred_manager"

PREDICTION_PLOTS_DIR = OUTPUT / "prediction_plots"

DOWNLOADED_PRICES_DIR = DATA / "minutely_price_downloads"
INTERPOLATED_PRICES_DIR = DATA / "interpolated_prices_dax"

# Tier-2 sources (DASHBOARD_AGENDA.md §1.5/§1.6, §3.2). As of 2026-07-27 the producers for all of
# these now exist in code (PHASE2_IMPLEMENTATION_AGENDA.md §4's monitor_drift/log_live_predictions,
# and the new predict_and_trade portfolio-snapshot/trade-log hooks) -- the files themselves still
# won't exist until those hooks actually run in production, which these loaders already handle
# (LoadResult(ok=False) with a clear message, not a crash).
PREDICTION_TRACKING_DIR = DATA / "prediction_tracking"
DRIFT_CHECKS_CSV = PREDICTION_TRACKING_DIR / "drift_checks.csv"
LIVE_PREDICTIONS_CSV = PREDICTION_TRACKING_DIR / "live_predictions.csv"
PORTFOLIO_SNAPSHOTS_CSV = PREDICTION_TRACKING_DIR / "portfolio_snapshots.csv"
TRADE_LOG_CSV = PREDICTION_TRACKING_DIR / "trade_log.csv"
SCRAPE_TRACKING_DIR = DATA / "scrape_tracking"
SCRAPE_RUN_LOG_CSV = SCRAPE_TRACKING_DIR / "scrape_run_log.csv"


def _newest_mtime(paths) -> Optional[pd.Timestamp]:
    paths = list(paths)
    if not paths:
        return None
    return pd.Timestamp.fromtimestamp(max(p.stat().st_mtime for p in paths))


###################### 1. Stage B sweeps + Stage C walk-forward summaries ######################
@st.cache_data(ttl=60)
def load_stage_b_sweeps() -> LoadResult:
    """
    Load and concatenate all Stage B hyperparameter-sweep CSVs (DASHBOARD_AGENDA.md §1.1, §3.1.1).

    One row per (run, seed/repeat) combination, tagged with which sweep-run CSV it came from.
    Columns differ slightly across runs (e.g. older sweeps predate a subgroup column) --
    ``pd.concat(..., sort=False)`` unions the columns and fills the gaps with NaN rather than
    dropping data or crashing.
    """
    try:
        if not STAGE_B_SWEEPS_DIR.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {STAGE_B_SWEEPS_DIR} does not exist.")
        csv_files = sorted(STAGE_B_SWEEPS_DIR.glob("*.csv"))
        if not csv_files:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no sweep .csv files found in {STAGE_B_SWEEPS_DIR}.")

        frames, failed = [], []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
            except Exception as e:
                failed.append(f"{f.name} ({e})")
                continue
            df.insert(0, "Sweep Run", f.stem)
            df.insert(1, "Source File", f.name)
            frames.append(df)

        if not frames:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No data yet: all Stage B sweep CSVs failed to parse.",
                              error="; ".join(failed) if failed else None)

        combined = pd.concat(frames, ignore_index=True, sort=False)
        message = f"Loaded {len(csv_files)} Stage B sweep run(s), {len(combined)} rows."
        if failed:
            message += f" ({len(failed)} file(s) skipped: {'; '.join(failed)})"
        return LoadResult(ok=True, data=combined, message=message,
                          source_path=STAGE_B_SWEEPS_DIR, mtime=_newest_mtime(csv_files))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading Stage B sweeps.", error=str(e))


@st.cache_data(ttl=60)
def load_stage_b_sidecars() -> LoadResult:
    """
    Load the `.constants.json` sidecar for every Stage B sweep run (DASHBOARD_AGENDA.md §1.1).

    Returns one row per run with its `_grid_axes` (which columns were actually swept) so pages can
    offer them as filterable facets, per the harness-settings/constants split each sidecar records.
    """
    try:
        if not STAGE_B_SWEEPS_DIR.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {STAGE_B_SWEEPS_DIR} does not exist.")
        json_files = sorted(STAGE_B_SWEEPS_DIR.glob("*.constants.json"))
        if not json_files:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no .constants.json sidecars found in {STAGE_B_SWEEPS_DIR}.")

        rows, failed = [], []
        for f in json_files:
            run_stem = f.name[:-len(".constants.json")]
            try:
                with open(f) as fh:
                    payload = json.load(fh)
            except Exception as e:
                failed.append(f"{f.name} ({e})")
                continue
            rows.append({
                "Sweep Run": run_stem,
                "Source File": f.name,
                "grid_axes": payload.get("_grid_axes", {}),
                "harness_settings": payload.get("_harness_settings", {}),
            })

        if not rows:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No data yet: all sidecar JSON files failed to parse.",
                              error="; ".join(failed) if failed else None)

        df = pd.DataFrame(rows)
        message = f"Loaded {len(rows)} sidecar(s)."
        if failed:
            message += f" ({len(failed)} file(s) skipped: {'; '.join(failed)})"
        return LoadResult(ok=True, data=df, message=message,
                          source_path=STAGE_B_SWEEPS_DIR, mtime=_newest_mtime(json_files))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading Stage B sidecars.", error=str(e))


@st.cache_data(ttl=60)
def load_stage_c_summaries() -> LoadResult:
    """
    Load and concatenate all Stage C walk-forward `*_summary.csv` files (DASHBOARD_AGENDA.md §1.2, §3.1.1).

    One row per candidate/role per validation run. `n Collapsed Folds` is the output-collapse
    tripwire this project's research has repeatedly gated decisions on -- surfaced as its own column
    so a page can flag it red when > 0, per the agenda's explicit call-out.
    """
    try:
        if not STAGE_C_WALK_FORWARD_DIR.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {STAGE_C_WALK_FORWARD_DIR} does not exist.")
        csv_files = sorted(STAGE_C_WALK_FORWARD_DIR.glob("*summary.csv"))
        if not csv_files:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no *_summary.csv files found in {STAGE_C_WALK_FORWARD_DIR}.")

        frames, failed = [], []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
            except Exception as e:
                failed.append(f"{f.name} ({e})")
                continue
            df.insert(0, "Validation Run", f.name[:-len("_summary.csv")])
            df.insert(1, "Source File", f.name)
            frames.append(df)

        if not frames:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No data yet: all Stage C summary CSVs failed to parse.",
                              error="; ".join(failed) if failed else None)

        combined = pd.concat(frames, ignore_index=True, sort=False)
        message = f"Loaded {len(csv_files)} Stage C validation run(s), {len(combined)} rows."
        if failed:
            message += f" ({len(failed)} file(s) skipped: {'; '.join(failed)})"
        return LoadResult(ok=True, data=combined, message=message,
                          source_path=STAGE_C_WALK_FORWARD_DIR, mtime=_newest_mtime(csv_files))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading Stage C summaries.", error=str(e))


###################### 2. Backtest Database leaderboard ######################
@st.cache_data(ttl=300)
def load_backtest_leaderboard(criterion: str = "Mean", k_best: Optional[int] = None,
                              not_older_than: Optional[pd.Timestamp] = None) -> LoadResult:
    """
    Load the most recent Backtest Database CSV and sort/select exactly like
    ``workflow.py``'s ``describe_best_backtests`` (DASHBOARD_AGENDA.md §1.3, §3.1.2) -- reused, not
    reinvented: ``read_csv`` the most recent file, ``drop_duplicates(keep='first')``, sort by
    ``criterion`` descending, take ``k_best`` (``None`` here means "return everything sorted", so
    the page itself can offer a sortable/filterable table rather than only a fixed top-k).

    Parameters
    ----------
    criterion : {'Mean', 'Median', 'SharpeRatio'}
    k_best : int, optional
        Number of top rows to keep. None returns every (deduplicated, filtered) row.
    not_older_than : pandas.Timestamp, optional
    """
    try:
        if not SAVED_BACKTESTS_DIR.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {SAVED_BACKTESTS_DIR} does not exist.")
        try:
            most_recent = filemgmt.most_recent_file(SAVED_BACKTESTS_DIR)
        except (ValueError, FileNotFoundError):
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no Backtest Database CSV found in {SAVED_BACKTESTS_DIR}.")

        most_recent = Path(most_recent)
        backtest_frame = pd.read_csv(most_recent)
        backtest_frame.drop_duplicates(inplace=True, keep="first")

        backtest_frame["date"] = pd.to_datetime(backtest_frame["date"])
        if not_older_than is not None:
            backtest_frame = backtest_frame.loc[backtest_frame["date"] >= not_older_than]

        best = backtest_frame.sort_values(by=criterion, ascending=False)
        if k_best is not None:
            best = best.iloc[:k_best]
        best = best.reset_index(drop=True)

        return LoadResult(
            ok=True, data=best,
            message=f"Loaded {len(backtest_frame)} backtest row(s) (after dedup/filter) from {most_recent.name}.",
            source_path=most_recent, mtime=pd.Timestamp.fromtimestamp(most_recent.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading Backtest Database.", error=str(e))


###################### 3. Portfolio / certificate snapshot ######################
@st.cache_resource
def get_read_only_data_manager() -> StockPriceDataManager:
    """
    A throwaway, read-only ``StockPriceDataManager`` -- constructed exactly like ``workflow.py``'s
    module-level ``data_manager`` (workflow.py ~L75-87), minus ever calling ``.update()``.

    ``non_etf_time_price_tuples`` mirrors workflow.py's hardcoded calibration anchors (~L81-84)
    verbatim. It is duplicated here rather than imported from workflow.py because importing
    workflow.py executes its module-level side effects (private/input credential loading, live
    chatbot/agent/env construction) -- exactly what this read-only dashboard must never trigger
    (DASHBOARD_AGENDA.md §5). Keep these tuples in sync by hand if workflow.py's anchors change.

    Cached with ``st.cache_resource`` (object identity, not data) per agenda §7.2.
    """
    return StockPriceDataManager(
        ticker_symbol="DAX",
        download_dir=DOWNLOADED_PRICES_DIR,
        interpolated_files_dir=INTERPOLATED_PRICES_DIR,
        alpha_vantage_api_key="dashboard-read-only-unused",  # never used: .update()/.downloaded_prices never called
        env_sampling_rate_minutes=15,
        is_etf_price_data=True,
        non_etf_time_price_tuples=[
            ("2026-06-18 16:00:00", 24996.54),
            ("2026-06-17 16:00:00", 24816.96),
            ("2026-06-16 16:00:00", 24942.73),
            ("2026-06-15 16:00:00", 25068.37),
        ],
        include_scraped_downloads=False,
    )


def _build_portfolio_dataframe(portfolio: KOCertificateSet) -> pd.DataFrame:
    """Render the exact fields ``workflow.py``'s ``describe_portfolio()`` shows, as a DataFrame."""
    rows = []
    for product in portfolio.ko_certificates:
        rows.append({
            "ISIN": product.isin,
            "Type": product.direction,
            "Last Leverage": product.leverage_series.iloc[-1].item(),
            "Base Price Change p.a. (%)": product.base_price_change_per_annum * 100,
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def load_portfolio_snapshot() -> LoadResult:
    """
    Load the most recent "Scraped Certificate Set" portfolio CSV via the exact production reuse
    path DASHBOARD_AGENDA.md §1.8 documents: ``KOCertificateSet.load_from_csv`` +
    ``StockPriceDataManager.non_etf_env_interp_prices`` -- no re-parsing of the certificate schema.

    Explicitly labeled "certificate metadata as of last successful scrape", not "current holdings"
    (agenda §1.7's distinction) -- the caller (the page) is responsible for surfacing that label;
    this loader just supplies the data and its freshness timestamp.
    """
    try:
        if not SAVED_PORTFOLIOS_DIR.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {SAVED_PORTFOLIOS_DIR} does not exist.")
        try:
            portfolio_path = filemgmt.most_recent_file(SAVED_PORTFOLIOS_DIR, ".csv", ["Scraped"])
        except (ValueError, FileNotFoundError):
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no 'Scraped Certificate Set' CSV found in {SAVED_PORTFOLIOS_DIR}.")
        portfolio_path = Path(portfolio_path)

        dm = get_read_only_data_manager()
        try:
            underlying_prices = dm.non_etf_env_interp_prices
        except Exception as e:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=("Cannot compute underlying price series -- no interpolated DAX price CSV "
                                       f"found in {INTERPOLATED_PRICES_DIR} (this is a separate data source from "
                                       "the portfolio CSV itself)."),
                              error=str(e))

        portfolio = KOCertificateSet.load_from_csv(file_path=str(portfolio_path),
                                                   underlying_price_series=underlying_prices)
        df = _build_portfolio_dataframe(portfolio)

        return LoadResult(
            ok=True, data=df,
            message=f"Loaded {len(df)} certificate(s) from {portfolio_path.name}.",
            source_path=portfolio_path, mtime=pd.Timestamp.fromtimestamp(portfolio_path.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading portfolio snapshot.", error=str(e))


@st.cache_data(ttl=300)
def load_leverage_coverage(leverage_categories: tuple = (1.0, 2.0, 3.0, 4.0, 5.0),
                           include_open_leverage_category: bool = False) -> LoadResult:
    """
    Per (direction, leverage bucket) coverage matrix (2026-08-03, user request): does at least one
    currently tradeable certificate exist for every bucket the agent's action space could produce?
    Reuses `KOCertificateSet.check_current_leverage_coverage` -- the exact same
    `get_product_from_leverage_span` matching logic the live trading step itself uses -- against the
    same "certificate universe as of last scrape" data source as `load_portfolio_snapshot` (read-only,
    no scraping triggered here; see `workflow.py`'s `ensure_leverage_coverage` for the scheduled job
    that actually fills a gap).

    Parameters
    ----------
    leverage_categories : tuple of float, optional
        Bucket lower bounds. Defaults to the production config (1,2,3,4,5) -- pass the dashboard's own
        copy if it ever needs to differ from `RLTradingEnv`'s default.
    include_open_leverage_category : bool, optional
        Whether the last bucket is open-ended. Defaults to False (production config).
    """
    try:
        if not SAVED_PORTFOLIOS_DIR.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {SAVED_PORTFOLIOS_DIR} does not exist.")
        try:
            portfolio_path = filemgmt.most_recent_file(SAVED_PORTFOLIOS_DIR, ".csv", ["Scraped"])
        except (ValueError, FileNotFoundError):
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no 'Scraped Certificate Set' CSV found in {SAVED_PORTFOLIOS_DIR}.")
        portfolio_path = Path(portfolio_path)

        dm = get_read_only_data_manager()
        try:
            underlying_prices = dm.non_etf_env_interp_prices
        except Exception as e:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=("Cannot compute underlying price series -- no interpolated DAX price CSV "
                                       f"found in {INTERPOLATED_PRICES_DIR}."),
                              error=str(e))

        portfolio = KOCertificateSet.load_from_csv(file_path=str(portfolio_path),
                                                   underlying_price_series=underlying_prices)
        coverage = portfolio.check_current_leverage_coverage(
            date=underlying_prices.index.max(), leverage_categories=list(leverage_categories),
            include_open_leverage_category=include_open_leverage_category)

        n_missing = int((~coverage['covered']).sum())
        message = (f"All {len(coverage)} leverage buckets covered." if n_missing == 0
                  else f"{n_missing} of {len(coverage)} leverage bucket(s) uncovered.")
        return LoadResult(
            ok=True, data=coverage, message=message,
            source_path=portfolio_path, mtime=pd.Timestamp.fromtimestamp(portfolio_path.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading leverage coverage.", error=str(e))


###################### Production panels (2026-07-27) ######################
# These three read the new predict_and_trade logging hooks (workflow.py, PHASE2_IMPLEMENTATION_AGENDA.md
# §4 + the portfolio-snapshot/trade-log additions) -- distinct from load_portfolio_snapshot above, which
# reads the scraped CERTIFICATE UNIVERSE csv (available products, not current holdings).

@st.cache_data(ttl=60)
def load_last_prediction() -> LoadResult:
    """ Most recent row(s) per predictor from live_predictions.csv (the drift-monitoring log). """
    try:
        if not LIVE_PREDICTIONS_CSV.exists():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No prediction has been logged yet -- predict_and_trade hasn't run "
                                      "since this logging hook landed (2026-07-27).")
        df = pd.read_csv(LIVE_PREDICTIONS_CSV, parse_dates=['prediction_timestamp', 'target_timestamp'])
        if df.empty:
            return LoadResult(ok=False, data=df, message="live_predictions.csv exists but is empty.")
        latest_ts = df['prediction_timestamp'].max()
        latest = df[df['prediction_timestamp'] == latest_ts].sort_values('preset_type')
        return LoadResult(ok=True, data=latest,
                          message=f"Latest prediction round: {latest_ts} ({len(latest)} predictor(s)).",
                          source_path=LIVE_PREDICTIONS_CSV,
                          mtime=pd.Timestamp.fromtimestamp(LIVE_PREDICTIONS_CSV.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading last prediction.", error=str(e))


@st.cache_data(ttl=60)
def load_prediction_history(predictor_name: Optional[str] = None) -> LoadResult:
    """
    Full prediction history (not just the latest round) from live_predictions.csv, for the
    recent-vs-previous-predictions chart (2026-07-28 addition). Unlike `load_last_prediction`, this
    keeps every historical row so the dashboard can plot predicted-vs-actual over time, not just the
    most recent round.

    Parameters
    ----------
    predictor_name : str, optional
        If given, filter to this predictor only. If None, return all predictors' rows (e.g. to
        populate a predictor-picker widget with the set of names actually logged).
    """
    try:
        if not LIVE_PREDICTIONS_CSV.exists():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No prediction has been logged yet -- predict_and_trade hasn't run "
                                      "since this logging hook landed (2026-07-27).")
        df = pd.read_csv(LIVE_PREDICTIONS_CSV, parse_dates=['prediction_timestamp', 'target_timestamp'])
        if df.empty:
            return LoadResult(ok=False, data=df, message="live_predictions.csv exists but is empty.")
        if predictor_name is not None:
            df = df[df['predictor_name'] == predictor_name]
            if df.empty:
                return LoadResult(ok=False, data=df,
                                  message=f"No logged predictions for predictor {predictor_name!r}.")
        df = df.sort_values('prediction_timestamp')
        return LoadResult(ok=True, data=df, message=f"Loaded {len(df)} historical prediction row(s).",
                          source_path=LIVE_PREDICTIONS_CSV,
                          mtime=pd.Timestamp.fromtimestamp(LIVE_PREDICTIONS_CSV.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading prediction history.", error=str(e))


@st.cache_data(ttl=60)
def load_open_positions() -> LoadResult:
    """ Most recent real (scraped, not simulated) portfolio snapshot from portfolio_snapshots.csv. """
    try:
        if not PORTFOLIO_SNAPSHOTS_CSV.exists():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No portfolio snapshot logged yet -- predict_and_trade hasn't run "
                                      "since this logging hook landed (2026-07-27).")
        df = pd.read_csv(PORTFOLIO_SNAPSHOTS_CSV, parse_dates=['snapshot_timestamp'])
        if df.empty:
            return LoadResult(ok=False, data=df, message="portfolio_snapshots.csv exists but is empty.")
        latest = df.iloc[-1]
        holdings = json.loads(latest['holdings_json']) if latest['holdings_json'] else {}
        holdings_df = pd.DataFrame(
            [{'isin': isin, 'shares': shares} for isin, shares in holdings.items()]
        ) if holdings else pd.DataFrame(columns=['isin', 'shares'])
        return LoadResult(
            ok=True, data={'timestamp': latest['snapshot_timestamp'], 'cash': latest['cash'],
                          'value': latest['value'], 'holdings': holdings_df},
            message=f"As of {latest['snapshot_timestamp']}: cash={latest['cash']:.2f}, value={latest['value']:.2f}, "
                   f"{len(holdings_df)} open position(s).",
            source_path=PORTFOLIO_SNAPSHOTS_CSV,
            mtime=pd.Timestamp.fromtimestamp(PORTFOLIO_SNAPSHOTS_CSV.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading open positions.", error=str(e))


@st.cache_data(ttl=60)
def load_last_trades(n_last: int = 20) -> LoadResult:
    """ Most recent trade recommendations from trade_log.csv. """
    try:
        if not TRADE_LOG_CSV.exists():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message="No trade has been logged yet -- predict_and_trade hasn't recommended "
                                      "a trade since this logging hook landed (2026-07-27).")
        df = pd.read_csv(TRADE_LOG_CSV, parse_dates=['recommendation_timestamp'])
        if df.empty:
            return LoadResult(ok=False, data=df, message="trade_log.csv exists but is empty.")
        recent = df.sort_values('recommendation_timestamp', ascending=False).head(n_last)
        return LoadResult(ok=True, data=recent, message=f"Loaded {len(recent)} of {len(df)} logged trade(s).",
                          source_path=TRADE_LOG_CSV,
                          mtime=pd.Timestamp.fromtimestamp(TRADE_LOG_CSV.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading last trades.", error=str(e))


###################### 4. Prediction plot gallery ######################
@st.cache_data(ttl=60)
def list_prediction_plots(n: int = 24) -> LoadResult:
    """List the N most recent prediction plot PNGs, newest first (DASHBOARD_AGENDA.md §1.7, §3.1.4)."""
    try:
        if not PREDICTION_PLOTS_DIR.is_dir():
            return LoadResult(ok=False, data=[],
                              message=f"No data yet: {PREDICTION_PLOTS_DIR} does not exist.")
        pngs = sorted(PREDICTION_PLOTS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not pngs:
            return LoadResult(ok=False, data=[],
                              message=f"No data yet: no .png files found in {PREDICTION_PLOTS_DIR}.")

        items = [
            {"path": str(p), "name": p.name, "mtime": pd.Timestamp.fromtimestamp(p.stat().st_mtime)}
            for p in pngs[:n]
        ]
        return LoadResult(
            ok=True, data=items,
            message=f"Found {len(pngs)} prediction plot(s); showing {len(items)} most recent.",
            source_path=pngs[0], mtime=items[0]["mtime"])
    except Exception as e:
        return LoadResult(ok=False, data=[], message="Error listing prediction plots.", error=str(e))


###################### 5. Model checkpoint inventory ######################
@st.cache_resource
def _build_predictor_manager() -> PredictorManager:
    """
    Read-only checkpoint inventory via ``PredictorManager`` (DASHBOARD_AGENDA.md §1.8, §3.1.5).

    ``data_manager=None`` is safe here: ``add_predictor``/``add_predictors_from_dir`` only touch
    filenames, ``Path.glob``, and string parsing -- ``data_manager`` is only consulted by
    ``instantiate_predictor`` (via ``get_predictors_by_type_sorted(return_instances=True)``), which
    this dashboard never calls (verified against ``src/pipeline/predictors.py`` directly).
    """
    return PredictorManager(data_manager=None, initialisation_dir=WORKING_DIR_PREDICTORS, recursive=True)


@st.cache_data(ttl=300)
def load_checkpoint_inventory(retention_days: int = 30) -> LoadResult:
    """
    Build a checkpoint inventory DataFrame: one row per *distinct named* predictor as inferred by
    ``PredictorManager`` (architecture, preset, val/train hit rate, RW/FH, whether it falls within
    the ``retention_days``-day fine-tune retention window per CLAUDE.md).

    Note: ``PredictorManager.predictors`` is keyed by an inferred name, so two raw `.pt` files that
    infer to the same name collapse to one entry -- the loader message reports both the raw file
    count and the distinct-name count so this isn't silently hidden.
    """
    try:
        if not WORKING_DIR_PREDICTORS.is_dir():
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: {WORKING_DIR_PREDICTORS} does not exist.")
        raw_files = list(WORKING_DIR_PREDICTORS.glob("**/*.pt"))
        if not raw_files:
            return LoadResult(ok=False, data=pd.DataFrame(),
                              message=f"No data yet: no .pt checkpoints found in {WORKING_DIR_PREDICTORS}.")

        pm = _build_predictor_manager()
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=retention_days)

        rows = []
        for name, info in pm.predictors.items():
            file_path = Path(info["file_path"])
            try:
                file_date = pd.Timestamp(datetime.strptime(file_path.name[:10], "%Y-%m-%d"))
            except ValueError:
                file_date = pd.NaT
            rows.append({
                "Name": name,
                "Architecture": info["architecture"],
                "Preset": info["preset_type"],
                "Val Hit Rate": info["validation_hit_rate"],
                "Train Hit Rate": info["training_hit_rate"],
                "Rolling Window": info["rolling_window_size"],
                "Forecast Horizon": info["forecast_horizon_size"],
                "File Date": file_date,
                "Within Retention Window": bool(file_date >= cutoff) if pd.notna(file_date) else None,
                "File Path": str(file_path),
            })
        df = pd.DataFrame(rows)

        message = (f"Found {len(raw_files)} raw .pt checkpoint file(s) on disk; {len(df)} distinct named "
                   f"predictor(s) after filename-based inference (duplicates by inferred name collapse).")
        return LoadResult(ok=True, data=df, message=message,
                          source_path=WORKING_DIR_PREDICTORS, mtime=_newest_mtime(raw_files))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading checkpoint inventory.", error=str(e))


###################### 6/7. Tier-2 placeholders (drift status, scrape health) ######################
@st.cache_data(ttl=60)
def load_drift_status() -> LoadResult:
    """
    Drift-monitoring data source (DASHBOARD_AGENDA.md §1.5, §3.2.6).

    `PHASE2_IMPLEMENTATION_AGENDA.md` §4's `monitor_drift`/`log_live_predictions`/`evaluate_drift`
    landed in code 2026-07-27 (`FINDINGS_LEDGER.md` #31) -- this is no longer blocked on
    implementation. It's still blocked on two live-data prerequisites no amount of code can skip:
    (1) a walk-forward baseline must actually be generated and saved via `save_walk_forward_baseline`
    (as of 2026-07-28, `data/walk_forward_baselines/` does not exist -- never called against real data
    yet); (2) `predict_and_trade` needs to run in production for a while to accumulate resolved live
    predictions (`evaluate_drift`'s own `min_n_resolved=15` gate). Once both exist, this function
    starts returning real data with no page-side changes needed.
    """
    try:
        if not DRIFT_CHECKS_CSV.exists():
            return LoadResult(
                ok=False, data=pd.DataFrame(),
                message=("Implemented in code (see FINDINGS_LEDGER.md #31), but no live data yet -- "
                         "needs a saved walk-forward baseline (`save_walk_forward_baseline`, not yet "
                         "run) and several weeks of live `predict_and_trade` runs to accumulate "
                         f"resolved predictions before `monitor_drift` produces {DRIFT_CHECKS_CSV}."))
        df = pd.read_csv(DRIFT_CHECKS_CSV)
        return LoadResult(ok=True, data=df, message=f"Loaded {len(df)} drift-check row(s) from {DRIFT_CHECKS_CSV.name}.",
                          source_path=DRIFT_CHECKS_CSV, mtime=pd.Timestamp.fromtimestamp(DRIFT_CHECKS_CSV.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading drift status.", error=str(e))


@st.cache_data(ttl=60)
def load_scrape_health() -> LoadResult:
    """
    Scrape-health data source (DASHBOARD_AGENDA.md §1.6, §3.2.7).

    Genuinely does not exist yet: ``SCRAPER_MIGRATION_AGENDA.md`` §6 designs
    ``data/scrape_tracking/scrape_run_log.csv`` but it hasn't landed in code (verified this session
    via grep, see agenda §1.6). Once it exists, this function starts returning real data with no
    page-side changes needed.
    """
    try:
        if not SCRAPE_RUN_LOG_CSV.exists():
            return LoadResult(
                ok=False, data=pd.DataFrame(),
                message=("Not implemented yet -- see DASHBOARD_AGENDA.md §3.2.7 / "
                         "SCRAPER_MIGRATION_AGENDA.md §6. Blocked on that agenda's redesigned "
                         f"`update_portfolio`/scrape-tracking landing and producing {SCRAPE_RUN_LOG_CSV}."))
        df = pd.read_csv(SCRAPE_RUN_LOG_CSV)
        return LoadResult(ok=True, data=df, message=f"Loaded {len(df)} scrape-run row(s) from {SCRAPE_RUN_LOG_CSV.name}.",
                          source_path=SCRAPE_RUN_LOG_CSV, mtime=pd.Timestamp.fromtimestamp(SCRAPE_RUN_LOG_CSV.stat().st_mtime))
    except Exception as e:
        return LoadResult(ok=False, data=pd.DataFrame(), message="Error loading scrape health.", error=str(e))
