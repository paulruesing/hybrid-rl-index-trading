import selenium.common
import urllib3.exceptions

from src.pipeline.preprocessing import StockPriceDataManager
from src.pipeline.predictors import PredictorManager, predictor_parametrisation_loop
from src.pipeline.evaluation import (log_live_predictions, resolve_live_predictions,
                                     compute_live_drift_metrics, load_latest_baseline, evaluate_drift)
from src.pipeline.rl_environments import RLTradingEnv, env_parametrisation_loop, TradeImplementor
from src.pipeline.seed_lineages import (research_health_columns, append_with_schema, build_live_predictors, refresh_seed_lineages, describe_ensemble, SEED_ENSEMBLE_N,
                                        describe_members, note_ensemble_series_start, finish_fine_tune)
from src.pipeline.production_sizing import one_x_long_plan, no_data_plan, recommendation_message, PRODUCTION_STRATEGY
from src.pipeline.rl_agents import MultiProductAgent
from src.pipeline.research_cutover import (SHADOW_PRESETS, shadow_skip_note, research_presets, shadow_presets, presets_label, note_research_cutover,
                                           describe_active_presets)
from src.pipeline.spread_log import log_product_spreads
from src.pipeline.financial_products import KOCertificate, KOCertificateSet
from src.pipeline.chatbot import WhatsAppChatbot, MailChatbot, TelegramChatbot
from src.pipeline import wikifolio_record
from src.pipeline.preprocessing import UpdateBusy
from src.utils.function_decorators import (retry_decorator, timed_callback_decorator, wall_clock_cap_decorator,
                                           run_with_wall_clock_cap, raise_if_cancelled, WallClockExceeded)
import src.pipeline.web_interaction as webinteraction
import src.utils.file_management as filemgmt
from src.utils.chatbot_app import create_app
from src.pipeline.processing_tools import RobustEventManager, FortifiedSharedMemory, check_schedule, verify_schedule, check_request_mapping, check_schedule_diary, SlotRunLedger, check_schedule_with_catchup, missing_predictor_presets, hold_until_predictors_available, load_live_predictor_manager, preset_checkpoint_ages, staleness_tag, data_staleness_tag, pretrade_deadline, is_late_run

from datetime import datetime
import time
from typing import Union, Literal
from itertools import combinations
import numpy as np
import pandas as pd
import json
import os
import requests
from dotenv import load_dotenv
import logging
from typing import Union
from pathlib import Path
from ctypes import c_char
import multiprocessing
import sys
import threading
from selenium.common.exceptions import WebDriverException
from src.utils.redaction import install_stream_redaction
# Before anything can print: launchd sends stdout/stderr straight into ~/Library/Logs, and requests
# exceptions carry the Telegram bot token in their URL (12 plaintext copies in workflow.log, 2026-11-22).
# Runs in every spawned child too, since spawn re-imports this module.
install_stream_redaction()


###################### VARIABLES ######################
ROOT = Path().resolve().parent

DATA = ROOT / "data"
DOWNLOADED_PRICES = DATA / "minutely_price_downloads"
INTRADAY_PRICE_DOWNLOADS = DATA / "intraday_price_downloads_dax"   # NEW -- yfinance ^GDAXI intraday archive,
                                                                    # kept separate from DOWNLOADED_PRICES to
                                                                    # avoid a file-title substring collision
                                                                    # (PHASE3_1_INTRADAY_DATA_AGENDA.md §2.1)
INTRADAY_TRACKING = DATA / "intraday_tracking"   # NEW -- intraday download success/failure log (agenda §6.3)
DAILY_PRICE_DOWNLOADS = DATA / "daily_price_downloads_dax"   # 2026-10-24 -- yfinance ^GDAXI daily history (1987+),
                                                              # the c/d source under cd_price_definition='asof_daily_close'
INTERPOLATED_PRICES = DATA / "interpolated_prices_dax"
SCRAPED_RAW_DOWNLOADS = DATA / "scraped_raw_downloads_archive"

SAVED_MODELS = DATA / "saved_models"
SAVED_LSTM_MODELS = SAVED_MODELS / "lstm"
SAVED_TF_MODELS = SAVED_MODELS / "transformer"
WORKING_DIR_PREDICTORS = SAVED_MODELS / "working_dir_pred_manager"

SAVED_PORTFOLIOS = DATA / "portfolios"
SCRAPE_TRACKING = DATA / "scrape_tracking"  # SCRAPER_MIGRATION_AGENDA.md §6.1
WIKIFOLIO_SNAPSHOTS_FILE = DATA / "portfolios" / "wikifolio_snapshots.csv"  # W1: what is really held, daily
WIKIFOLIO_SNAPSHOT_STATE_FILE = DATA / "scheduler" / "wikifolio_snapshot_failures.json"  # 3 failures in a row -> stop
WIKIFOLIO_REJECTED_ISINS_FILE = SCRAPE_TRACKING / "wikifolio_rejected_isins.json"  # FINDINGS_LEDGER.md #75

PREDICTION_TRACKING = DATA / "prediction_tracking"  # NEW -- live prediction log + drift checks
                                                     # (PHASE2_IMPLEMENTATION_AGENDA.md §4)
WALK_FORWARD_BASELINES = DATA / "walk_forward_baselines"  # NEW -- walk-forward fold-aggregate
                                                           # baselines monitor_drift compares against

SAVED_BACKTESTS = DATA / "backtests"

TRAINING_LOGS = ROOT / "output" / "rl_training_logs"
PREDICTION_PLOTS = ROOT / "output" / "prediction_plots"

PRIVATE_FILES = ROOT / "private"
INPUT_FILES = ROOT / "input"  # config/credential files live here now (moved out of private/)
# define config files:
SCHEDULE_DIARY_FILE = INPUT_FILES / "schedule_diary.txt"
# Live recommendations are not validated (#73/#74), so every recommendation message carries this tag
# (Paul, 2026-11-22: minimal, no pause). Remove it only via an ADR.
RECOMMENDATION_STAGE = "DEVELOPMENT"
SLOT_LEDGER_FILE = DATA / "scheduler" / "slot_ledger.json"  # FINDINGS_LEDGER.md #75: per-slot dispatch record
ENV_CONFIGURATION_FILE = INPUT_FILES / "env_configuration.txt"
CHATBOT_ENV_FILE = INPUT_FILES / "chatbot.env"
# read in config files:
schedule_diary_manager = filemgmt.TxtConfig(SCHEDULE_DIARY_FILE)
env_config_manager = filemgmt.TxtConfig(ENV_CONFIGURATION_FILE)
if not load_dotenv(CHATBOT_ENV_FILE):
    raise ValueError("Failed to load .env file")
# define and read key files:
AV_API_KEY_FILE = INPUT_FILES / "Alpha Vantage API Key.txt"
with open(AV_API_KEY_FILE) as file: AV_API_KEY = file.read()
WIKIFOLIO_KEY_FILE = PRIVATE_FILES / "Wikifolio key.txt"
with open(WIKIFOLIO_KEY_FILE) as file: WIKIFOLIO_USER_KEY = file.read().split('\n')


###################### INITIALISATION ######################
# initialise manager instances:
data_manager = StockPriceDataManager(ticker_symbol='DAX',
                                    download_dir=DOWNLOADED_PRICES,
                                    interpolated_files_dir=INTERPOLATED_PRICES,
                                    alpha_vantage_api_key=AV_API_KEY,
                                    # Match the source's own resolution (2026-08-18). The Dukascopy
                                    # archive is hourly, so a 15min env grid could only be produced by
                                    # inventing 3 of every 4 bars -- the gate measured that grid as 75.5%
                                    # manufactured. A grid finer than its source is fake precision, and the
                                    # agent steps once daily at 16:00 regardless.
                                    env_sampling_rate_minutes=60,
                                    # Pure DAX index via Dukascopy, replacing the Global X DAX ETF proxy
                                    # (2026-08-18). The proxy correlated only 0.805 with the index and
                                    # produced an 84%-manufactured interpolation grid (#59/#60); every
                                    # backtest in #25-#54 ran on it. is_etf_price_data=False also retires
                                    # the non_etf_price_factor calibration (was 547.65) and its four
                                    # hand-pinned June-2026 reference tuples -- a manual, silently
                                    # driftable conversion that no longer has anything to convert.
                                    price_source='dukascopy_index',
                                    is_etf_price_data=False,
                                    # Real XETRA cash session. The default (8,22) was inherited from the
                                    # US-listed ETF proxy and spans two different sessions: it forced the
                                    # interpolation grid to manufacture hours 08:00 and 18:00-21:00, which
                                    # the DAX does not trade (#60 measured 2-7% observed there). (9,18)
                                    # yields hours 09:00-17:00 inclusive, matching the Dukascopy archive.
                                    manual_operating_h_tuple=(9, 18),
                                    include_scraped_downloads=False, #(scenario == "deployment"),
                                     scrape_raw_download_dir=SCRAPED_RAW_DOWNLOADS,
                                    intraday_download_dir=INTRADAY_PRICE_DOWNLOADS,  # Phase 3.1: start accumulating
                                                                                     # the real intraday archive now
                                                                                     # (intraday_ticker/duration_days
                                                                                     # left at their defaults)
                                    # Read interpolated prices from Postgres rather than the CSV snapshots
                                    # (2026-08-04). Enabled only after measuring parity on real data: all four
                                    # resolutions matched the CSVs exactly -- identical row counts (172091/43023/
                                    # 3074/615), identical last timestamps, max abs diff 7.1e-15 (float64
                                    # round-trip noise). CSV writing continues unchanged and _read_interp_series
                                    # falls back to it automatically if the DB is ever unreachable or empty, so
                                    # this cannot take the trading pipeline down.
                                    use_sql_price_store=True,
                                    # Live hourly feed (2026-10-24): Dukascopy first, yfinance fallback. The
                                    # archive's 2012+ history is Dukascopy (#57); yfinance as the sole feed
                                    # froze silently for 6 weeks (#62).
                                    intraday_primary_source='dukascopy',
                                    # Daily ^GDAXI history back to 1987 (2.7x the c/d samples). It accrues
                                    # from now on. c/d keep the OLD definition until the env switch
                                    # (29f7b15) and the #63 benchmark re-run land together; only then
                                    # flip to cd_price_definition='asof_daily_close' (FINDINGS_LEDGER #65).
                                    daily_download_dir=DAILY_PRICE_DOWNLOADS,
                                    cd_price_definition='interpolated_intraday',
                                    )

MODEL_MAX_AGE_DAYS = 30   # checkpoints older than this are "stale": still used, but every message says so


def _configured_presets() -> list:
    return env_config_manager.get_as_type('predictors_to_include', 'list')


def _live_presets() -> list:
    """ Presets of the env / research signal: the configured ones minus the ADR-0019 B shadow presets (c1, c2). """
    return research_presets(_configured_presets())


def _shadow_presets() -> list:
    """ Configured presets that are trained and logged but not part of the research signal (ADR-0019 B). """
    return shadow_presets(_configured_presets())


PRED_MANAGER_WINDOW_DAYS = MODEL_MAX_AGE_DAYS


def _load_pred_manager(newest_age_limit_days: int = MODEL_MAX_AGE_DAYS) -> PredictorManager:
    """
    Predictors for live inference: per preset the checkpoints younger than `newest_age_limit_days`, or - if a
    preset has none - its newest generation regardless of age (ADR-0012 / Paul: "no pause"; reviewer R2/R2b,
    2026-11-22), so a missed or partial fine-tune degrades to stale-but-flagged predictions instead of a dead
    process. Before this, zero loaded predictors raised IndexError in the env construction below (a launchd
    crash loop; agent-02 C1: 0/28 checkpoints younger than 30 days on 2026-11-22).
    """
    global PRED_MANAGER_WINDOW_DAYS
    PRED_MANAGER_WINDOW_DAYS = newest_age_limit_days   # seed members are loaded with the SAME window (R11)
    return load_live_predictor_manager(data_manager, SAVED_MODELS, newest_age_limit_days)


pred_manager = _load_pred_manager()


# The ONLY remaining hold: a live preset with no checkpoint file at all (nothing to predict with). One alert,
# then hourly re-checks until fine-tuning/restoring produces one (DEPLOY_RUNBOOK.md).
def _recheck_predictors() -> list:
    global pred_manager
    pred_manager = _load_pred_manager()
    return missing_predictor_presets(pred_manager, _live_presets())


def _alert_missing_predictors(missing: list) -> None:
    text = (f"STARTUP BLOCKED: no LSTM checkpoint of ANY age for preset(s) {', '.join(missing)} "
            f"in {SAVED_MODELS}. Not trading. Fix: DEPLOY_RUNBOOK.md; the process re-checks hourly and "
            f"continues by itself.")
    print(text, file=sys.stderr, flush=True)
    try:
        TelegramChatbot(CHATBOT_ENV_FILE).send_message(message=text)
    except Exception as e:
        print(f"Telegram alert failed: {e!r}", file=sys.stderr, flush=True)


hold_until_predictors_available(missing_predictor_presets(pred_manager, _live_presets()),
                                recheck=_recheck_predictors, alert=_alert_missing_predictors)


# inialise portfolios (certificate sets):
portfolio = KOCertificateSet.load_from_csv(
    file_path=filemgmt.most_recent_file(SAVED_PORTFOLIOS, ".csv", ["Scraped"]),
    underlying_price_series=data_manager.non_etf_env_interp_prices, )

backtest_portfolio = KOCertificateSet.load_from_csv(
        file_path=filemgmt.most_recent_file(SAVED_PORTFOLIOS, ".csv", ["Artificial"]),
        underlying_price_series=data_manager.non_etf_env_interp_prices, )


def native_env_series() -> dict:
    """
    The c/d predictors' own training-grid series, so the env cuts their live windows exactly like training
    does (FINDINGS_LEDGER #64). Re-read after every data_manager.update() -- the env holds a snapshot.
    """
    return {('c', 'price'): data_manager.c_interp_prices,
            ('d', 'price'): data_manager.d_interp_prices,
            ('d', 'volume'): data_manager.d_interp_volume}


SEED_ENSEMBLE_SIZES: dict = {}
SEED_ENSEMBLE_MEMBERS: dict = {}
SEED_ENSEMBLE_HEALTH: dict = {}      # {preset: {psr, n_ok, effective}} of the live ensemble, for research_signal_log.csv


def _build_env_predictors() -> list:
    """
    The env's predictors: per live preset a 3-seed ensemble (FINDINGS_LEDGER #28/#51; research signal only, ADR-0016)
    when the extra lineages exist, else the base best checkpoint. Any failure degrades to the base list.
    """
    global SEED_ENSEMBLE_SIZES
    try:
        SEED_ENSEMBLE_MEMBERS.clear(); SEED_ENSEMBLE_HEALTH.clear()
        predictors, SEED_ENSEMBLE_SIZES = build_live_predictors(pred_manager, data_manager, DATA, _live_presets(),
                                                                load_live_predictor_manager,
                                                                max_age_days=PRED_MANAGER_WINDOW_DAYS,
                                                                members_out=SEED_ENSEMBLE_MEMBERS, health_out=SEED_ENSEMBLE_HEALTH,
                                                                log=lambda m: print(m, file=sys.stderr, flush=True))
        try:   # drift series note: predictor names get a '+Nseed' suffix from the first live ensemble day
            note_ensemble_series_start(PREDICTION_TRACKING / "ensemble_series_start.json", SEED_ENSEMBLE_SIZES)
        except Exception as e:
            print(f"ensemble series marker failed: {e!r}", file=sys.stderr, flush=True)
        return predictors
    except Exception as e:
        print(f"Seed ensemble unavailable ({e!r}); using the base checkpoints.", file=sys.stderr, flush=True)
        SEED_ENSEMBLE_HEALTH.clear(); SEED_ENSEMBLE_MEMBERS.clear()     # the log columns must not describe a set the env isn't using
        SEED_ENSEMBLE_SIZES = {p: 1 for p in _live_presets()}
        return [pred_manager.get_predictors_by_type_sorted(architecture='LSTM', preset_type=p_type,
                                                           return_instances=True, k_best=1)[0] for p_type in _live_presets()]


# initialise environment:
env = RLTradingEnv(price_series=data_manager.env_interp_prices,
                   native_series=native_env_series(),
                   volume_series=data_manager.env_interp_volume,  # 2026-07-26: live-inference wiring
                                                                    # for any use_volume_feature=True
                                                                    # predictor (MULTI_FEATURE_VOLUME_
                                                                    # AGENDA.md §8); harmless if none
                                                                    # of predictors_to_include use it.
                   price_sampling_rate_minutes=data_manager.env_sampling_rate_minutes,
                   predictor_instances=_build_env_predictors(),
                   product_set=portfolio,
                   trading_quantity_per_leverage_factor=2.5,
                   sell_opposite_direction_if_no_cash=True, sell_all_opposite_products_if_no_cash=True,
                   include_open_leverage_category=False,
                   precalculate_predictor_observations=False, # (scenario == 'backtest'),  # FALSE MAKES SENSE ONLY FOR REDUCED N_STEPS IN BACKTEST
                   leverage_categories=(1.0, 2.0, 3.0, 4.0, 5.0),  #, 5.5, 6.0, 6.5, 7.0))
                   # 2026-11-22, Paul approved (FINDINGS_LEDGER.md #74): uncapped sizing ruined 4/4
                   # long-history runs (#73); cap 2 gave 0 ruins. Drawdowns stay deep (L -94/-96%).
                   max_direction_exposure=2.0)

agent = MultiProductAgent(observation_types=env.observation_types,
                          observation_horizons_minute=env.observation_horizons_minutes,
                          n_leverage_categories=len(env.leverage_categories),
                          abs_potential_threshold_steps=env_config_manager.get_as_type('potential_steps', 'float_list'),  # (.04, .15, .7)
                          include_open_leverage_category=env.include_open_leverage_category,
                          potential_treshold_horizon_days=env.potential_horizon_days,
                          )

# Telegram-only (2026-07-29, user request) -- was MailChatbot(CHATBOT_ENV_FILE, verbose=True); requires
# TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in input/chatbot.env (already configured, confirmed via a live
# run). If this ever needs to fall back, call chatter.set_webhook(<ngrok-url> + '/telegram-webhook') once
# to (re-)register the webhook.
chatter = TelegramChatbot(CHATBOT_ENV_FILE, verbose=True)  # MailChatbot(...) / WhatsAppChatbot(...)


def refresh_staleness_tag() -> str:
    """ Recompute the "STALE MODELS (age Nd)" tag from the live pred_manager and set/clear it on `chatter`. """
    tag = staleness_tag(preset_checkpoint_ages(pred_manager, _live_presets()), MODEL_MAX_AGE_DAYS)
    chatter.message_tags['stale'] = tag
    return tag


refresh_staleness_tag()


@timed_callback_decorator(callback=chatter)
def check_model_staleness() -> None:
    """
    Daily 08:00: refresh the "STALE MODELS (age Nd)" tag and, if stale, send the once-a-day alert
    (Paul / ADR-0012: stale predictions are flagged, never paused).
    """
    tag = refresh_staleness_tag()
    if tag:
        chatter(f"Live predictions use checkpoints older than {MODEL_MAX_AGE_DAYS} days. Fine-tuning "
                f"(scheduled Mondays 18:30, or scripts/fine_tune_predictors.py) refreshes them.")


###################### DESCRIPTIVE FUNCTIONS ######################
# Many functions in the following could be moved to separate files. However, they need to remain here, since they
# are called without providing arguments in the latter scheduler workflow.
def describe_portfolio() -> str:
    """
    Provides a textual summary of the portfolio by describing the Knock-Out certificates within it.

    Returns
    -------
    str
        A formatted string summarizing the portfolio's Knock-Out certificates with the following details
    """
    output = "*Current the portfolio includes the following certificates:*\n\n"

    isin_list = [f"ISIN: {product.isin}" for product in portfolio.ko_certificates]
    direction_list = [f"Type: {product.direction}" for product in portfolio.ko_certificates]
    last_leverage_list = [f"Last Leverage: {product.leverage_series.iloc[-1].item():.2f}x" for product in
                          portfolio.ko_certificates]
    base_price_change_list = [f"Base Price Change p.a.: {product.base_price_change_per_annum * 100:.2f} %" for product
                              in portfolio.ko_certificates]

    for isin, direction, last_leverage, base_price_change in zip(isin_list, direction_list, last_leverage_list,
                                                                 base_price_change_list):
        product_str = f"*{isin}*\n{direction}\n{last_leverage}\n{base_price_change}\n\n"
        output += product_str
    return output


def describe_agent():
    """
    Provides a description of the agent's current policy configuration based on its type.

    Returns
    -------
    str
        A detailed textual description of the agent's policy configuration if the agent is of type 'MultiProductAgent'.
        If the agent is not a 'MultiProductAgent', a message indicating that the agent is not manually defined and no details about the policy can be provided is returned.

    Notes
    -----
    - The description includes the agent's potential thresholds and corresponding actions (e.g., hold, sell, buy) based on the `env.potential_horizon_days`.
    - For 'MultiProductAgent', the behavior is described in terms of thresholds for"""
    output = "*Currently the agent is configured as follows:*\n\n"

    if not isinstance(agent, MultiProductAgent):
        return "Agent is not manually defined. I cannot elaborate on the RL policy."
    else:
        output += f"*Hold* if {env.potential_horizon_days}-day-potential is below threshold: ±{agent.abs_potential_threshold_steps[0] * 100} %\n"
        output += f"*Sell* linearly decreasing leverage if potential is between ±{agent.abs_potential_threshold_steps[0] * 100} % and ±{agent.abs_potential_threshold_steps[1] * 100} %\n"
        output += f"*Buy* linearly increasing leverage if potential is between ±{agent.abs_potential_threshold_steps[1] * 100} % and ±{agent.abs_potential_threshold_steps[2] * 100} %\n"
    return output


def describe_open_positions():
    """
    Provides a description of currently open positions within the environment.

    Iterates through the environment's open positions, if any exist, and formats them into a human-readable string. Includes details such as the financial instrument's ISIN, number of shares, leverage, price, direction, and percentage share of the portfolio. If no positions are open, the function returns a string indicating no open positions.

    Returns
    -------
    str
        A string describing the current open positions or indicating that none exist.
    """
    output = "*Currently there are the following open positions:*\n\n"

    if len(env.open_positions) == 0:
        return "Currently there are no open positions."
    else:  # iterate through entries and attach to output str
        for isin, (shares, leverage, price, direction, share_of_portfolio) in env.open_positions.iterrows():
            output += f"*{isin}*\nShares: {shares}\nLeverage: {leverage:.2f}x\nPrice: {price:.2f} €\nDirection: {direction}\nShare of Portfolio: {share_of_portfolio:.2f} %\n\n"
    return output


def describe_env_predictors() -> str:
    """
    Provides a description of the current predictors in the environment.

    Returns
    -------
    str
        A string representation of the current predictors in the environment.
    """
    return "*Currently the environment includes the following predictors:*\n\n" + str(env.predictor_instances)


def describe_workflows() -> str:
    """
    Describe the currently scheduled workflows and their execution times.

    This function iterates through a dictionary (`function_schedule`) that maps function names to their respective schedules. Each schedule contains execution time details in the order of Day, Weekday, Hour, and Minute. The function constructs a descriptive string providing the execution details for each workflow. It also converts numeric weekday values to their corresponding weekday names for better readability.

    Returns
    -------
    str
        A descriptive string listing all scheduled workflows along with their execution times, grouped by Day, Weekday, Hour, and Minute.
    """
    output = "*Currently the following workflows are scheduled:*\n"
    for func, execution_time in function_schedule.items():
        output += f"\n*{func}* to be executed on\n"
        for entry, label in zip(execution_time, ["Day", "Weekday", "Hour", "Minute"]):
            if entry is None: continue
            day_weekday_dict = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}

            # allow for multiple entries:
            if not isinstance(entry, list): entry = [entry]
            output += f"{label}{'s' if len(entry) > 1 else ''}: "
            for int_entry in entry:
                if label == "Weekday": int_entry = day_weekday_dict[int_entry]
                output += f"{int_entry}, "
            # remove last comma and whitespace
            output = output[:-2]
            output += "\n"

    return output


def describe_predictor_presets() -> str:
    """
    Describes the predictor presets available.

    This function retrieves a description of the different preset types
    available in the predictor manager. Presets typically define
    pre-configured settings or strategies for the predictor,
    allowing for streamlined initialization and usage.

    Returns
    -------
    str
        A string description of the available predictor presets.
    """
    return pred_manager.describe_preset_types()


def describe_best_predictors(presets_to_include: [str] = ("c1", "c2", "d1", "d2", "d3")) -> str:
    """
    Describes the best predictors based on the given preset types.

    This function iterates over a list of preset predictor types and retrieves the best predictor for each type
    based on its validation hit rate. It generates a formatted string summarizing the best available predictors
    along with their validation hit rates.

    Parameters
    ----------
    presets_to_include : list of str, optional
        A list of preset predictor types to include in the description. The default values are
        ["c1", "c2", "d1", "d2", "d3"].

    Returns
    -------
    str
        A formatted string listing the best predictors for the specified preset types along with their validation
        hit rates.

    Raises
    ------
    IndexError
        If there are no predictors available for a specific preset type (handled internally and skipped
        for that type).
    """
    output = "*Currently the best available predictors are:*\n\n"
    for predictor_type in presets_to_include:
        try:
            best_val_hr = pred_manager.get_predictors_by_type_sorted(architecture='LSTM', return_instances=False,
                                                       preset_type=predictor_type)[0]['validation_hit_rate']
            output += f"*'{predictor_type}':* with validation hit rate *{best_val_hr*100:.2f} %*\n"
        except IndexError:  # no predictor of that type included
            continue

    return output


def describe_best_backtests(criterion: Literal['Mean', 'Median', 'SharpeRatio'] = 'Mean', k_best: int = 5,
                            not_older_than: pd.Timestamp = None) -> str:
    """
    Parameters
    ----------
    criterion : {'Mean', 'Median', 'SharpeRatio'}, default 'Mean'
        The metric to sort the backtests and determine the best configurations.

    k_best : int, default 5
        The number of top backtests to select based on the specified criterion.

    not_older_than : pandas.Timestamp, optional
        A date filter to include only backtests performed on or after the provided timestamp.

    Returns
    -------
    str
        A formatted string describing the top `k_best` backtests based on the specified criterion.
    """
    backtest_frame = pd.read_csv(filemgmt.most_recent_file(SAVED_BACKTESTS))
    backtest_frame.drop_duplicates(inplace=True, keep='first')

    # select only recent
    backtest_frame['date'] = pd.to_datetime(backtest_frame['date'])
    if not_older_than is not None:
        backtest_frame = backtest_frame.loc[backtest_frame['date'] >= not_older_than]

    # select best:
    best_tests = backtest_frame.sort_values(by=criterion, ascending=False).iloc[:k_best].reset_index()

    output_str = f"Currently the {k_best} *best backtests* {f'since {not_older_than} ' if not_older_than is not None else ''}are:\n\n"
    for ind, row in best_tests.iterrows():
        output_str += f"*{ind + 1}. best configuration:*\n"

        def if_present_describe(key: str) -> str:
            if key in row.keys():
                return f"- {key}: {row[key]}\n"
            else:
                return ""

        for key in ['date', 'Mean', 'StdDev', 'SharpeRatio', 'predictor_instances', 'abs_potential_threshold_steps',
                    'trading_quantity_per_leverage_factor', 'leverage_categories',
                    'sell_opposite_direction_if_no_cash', 'sell_all_opposite_products_if_no_cash']:
            output_str += if_present_describe(key)
        output_str += "\n"
    return output_str

def describe_predictors_to_include():
    configured = _configured_presets()
    intro = ("Currently the best instances of the following predictor-types\n\n" + str(configured) +
             "\n\nwill be included, if calling 'do update environment predictors'!")
    if _shadow_presets():     # ADR-0019 B
        intro += (f"\n\nOf these, {', '.join(_shadow_presets())} are SHADOW-ONLY: still trained and logged to live_predictions.csv, "
                  f"but NOT part of the research signal (which uses {', '.join(_live_presets())}). Toggling them does not change the signal.")
    recommendation = "Use the 'do toggle PREDICTOR_TYPE' commands to change this."
    return intro + '\n\n' + recommendation


# Phase 3.1 -- intraday archive download reliability tracking (PHASE3_1_INTRADAY_DATA_AGENDA.md §6.3),
# mirroring SCRAPER_MIGRATION_AGENDA.md §6's "never fail silently again" pattern:
def evaluate_intraday_download_streak(succeeded: bool, prev_consecutive_failures: int) -> (int, bool):
    """
    Pure function, no I/O -- unit-testable without a real download or log file.

    Parameters
    ----------
    succeeded : bool
        Whether the most recent intraday archive refresh succeeded.
    prev_consecutive_failures : int
        Consecutive failure count going into this evaluation.

    Returns
    -------
    (int, bool)
        (updated consecutive-failure count, whether to alert -- True once that count reaches 3).
    """
    consecutive = 0 if succeeded else prev_consecutive_failures + 1
    return consecutive, consecutive >= 3


def log_intraday_download_result(data_manager) -> None:
    """
    Appends one row to INTRADAY_TRACKING/intraday_download_log.csv describing the outcome of the most
    recent data_manager.update() call's intraday archive refresh, and chatters an alert once 3
    consecutive refreshes have failed.

    Called at the end of every data_manager.update() call site (fine_tune_predictors and
    predict_and_trade already call update() -- this hooks in once, at each call site, not inside
    update() itself, to keep preprocessing.py free of workflow-level chatter/logging concerns).
    """
    log_path = INTRADAY_TRACKING / "intraday_download_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    succeeded = (data_manager._last_intraday_update_result == 'success')
    prev = 0
    if log_path.exists():
        prev_df = pd.read_csv(log_path)
        if len(prev_df) > 0: prev = int(prev_df.iloc[-1]['consecutive_failures'])
    consecutive, should_alert = evaluate_intraday_download_streak(succeeded, prev)
    # Staleness gate (2026-10-24): a 'success' does not prove the archive moved forward -- #62's
    # archive froze at 2026-08-21 while every refresh logged success. Measure the data, not the call.
    try:
        missing_intraday = data_manager.intraday_archive_missing_trading_days
    except Exception as e:
        missing_intraday = -1; print(f"WARNING: intraday staleness check failed: {e!r}")
    missing_daily = None
    if getattr(data_manager, 'daily_download_dir', None) is not None:
        try:
            missing_daily = data_manager.daily_missing_trading_days
        except Exception as e:
            missing_daily = -1; print(f"WARNING: daily staleness check failed: {e!r}")
    row = pd.DataFrame([{'run_timestamp': pd.Timestamp.now(), 'succeeded': succeeded,
                         'result': data_manager._last_intraday_update_result,
                         'consecutive_failures': consecutive, 'alerted': should_alert,
                         'source': getattr(data_manager, '_last_intraday_source', None),
                         'missing_trading_days': missing_intraday,
                         'daily_result': getattr(data_manager, '_last_daily_update_result', None),
                         'daily_missing_trading_days': missing_daily}])
    # append with a consistent schema even if older rows predate the new columns:
    if log_path.exists():
        old = pd.read_csv(log_path)
        if list(old.columns) != list(row.columns):
            pd.concat([old, row], ignore_index=True).to_csv(log_path, index=False)
        else:
            row.to_csv(log_path, mode='a', header=False, index=False)
    else:
        row.to_csv(log_path, index=False)
    if should_alert:
        chatter(f"*INTRADAY ARCHIVE ALERT*: intraday refresh (Dukascopy + yfinance fallback) has failed for "
               f"{consecutive} consecutive runs. b1/b2 training is degrading to synthetic data (§3.2) until "
               f"this is fixed -- see PHASE3_1_INTRADAY_DATA_AGENDA.md §6.")
    if missing_intraday != 0 and (missing_intraday > 1 or missing_intraday < 0):
        chatter(f"*STALE PRICE ALERT*: the hourly archive's last bar is {missing_intraday} trading day(s) old "
               f"(-1 = check failed). Live trading is stepping on stale prices.")
    if missing_daily is not None and (missing_daily > 1 or missing_daily < 0):
        chatter(f"*STALE PRICE ALERT*: the daily ^GDAXI history is {missing_daily} trading day(s) behind "
               f"(-1 = check failed; last refresh: {data_manager._last_daily_update_result}).")


def describe_intraday_status(n_tail: int = 10) -> str:
    """
    Formatted tail of INTRADAY_TRACKING/intraday_download_log.csv -- read-only, mirrors
    describe_best_backtests/describe_predictors_to_include's role for the new intraday archive.
    """
    log_path = INTRADAY_TRACKING / "intraday_download_log.csv"
    if not log_path.exists():
        return "No intraday download log yet -- the archive hasn't been refreshed (via data_manager.update()) since this feature landed."
    log_df = pd.read_csv(log_path).tail(n_tail)
    output_str = f"Last {len(log_df)} intraday archive download result(s):\n\n"
    for _, row in log_df.iterrows():
        output_str += (f"- {row['run_timestamp']}: {'OK' if row['succeeded'] else 'FAILED'} "
                       f"(consecutive failures: {row['consecutive_failures']})"
                       f"{' ' + str(row['result']) if not row['succeeded'] else ''}\n")
    return output_str


def describe_scrape_status(n_last_runs: int = 5) -> str:
    """
    Returns a formatted tail of `scrape_run_log.csv` (SCRAPER_MIGRATION_AGENDA.md §6.4) -- read-only,
    mirrors the role of a "describe drift status"-style command.

    Parameters
    ----------
    n_last_runs : int, optional
        Number of most recent logged `update_portfolio` runs to describe. Defaults to 5.

    Returns
    -------
    str
        A formatted summary of the most recent portfolio-scrape runs, or a notice if no run has been
        logged yet.
    """
    log_file_path = SCRAPE_TRACKING / "scrape_run_log.csv"
    if not log_file_path.exists():
        return "No portfolio scrape run has been logged yet."

    log_frame = pd.read_csv(log_file_path)
    if len(log_frame) == 0:
        return "No portfolio scrape run has been logged yet."

    recent = log_frame.tail(n_last_runs)
    output_str = f"Last {len(recent)} portfolio scrape run(s):\n\n"
    for _, row in recent.iterrows():
        output_str += (f"- {row['run_timestamp']}: {row['n_success']}/{row['n_total_candidates']} clean, "
                       f"{row['n_partial']} partial, {row['n_carried_forward_missing']} carried-forward-missing, "
                       f"{row['n_failed']} failed (consecutive zero-success runs: "
                       f"{row['consecutive_zero_success_runs']}, alerted: {row['alerted']})\n")
    return output_str


# Monthly drift monitoring (PHASE2_IMPLEMENTATION_AGENDA.md item 2.3, §4) -- designed since that agenda
# was written, never implemented until 2026-07-27. Logic lives in evaluation.py (import-light, testable
# without a live data_manager); this is the thin workflow-level wrapper supplying live objects, per the
# same split fine_tune_predictors/update_portfolio already use for their own tracking logs.
_STALENESS_GUARD_DAYS = {'b': 2, 'c': 3, 'd': 10}  # generous vs. each category's own cadence (weekly for d)


def _resolve_actual_price(preset_category: str, target_timestamp) -> float:
    """
    `price_resolver` callable for `evaluation.resolve_live_predictions` -- looks up the actual
    interpolated price nearest to (at or before) `target_timestamp` for `preset_category`'s own series,
    guarding against resolving against a stale/missing match (PHASE2_IMPLEMENTATION_AGENDA.md §4b step 1).
    """
    series = {'b': data_manager.b_interp_prices, 'c': data_manager.c_interp_prices,
             'd': data_manager.d_interp_prices}[preset_category]
    matched_price = series.asof(target_timestamp)
    if matched_price is None or pd.isna(matched_price):
        return None
    matched_ts = series.index[series.index <= target_timestamp][-1]
    if (target_timestamp - matched_ts) > pd.Timedelta(days=_STALENESS_GUARD_DAYS[preset_category]):
        return None  # too stale -- leave unresolved, retry next check
    return float(matched_price)


@timed_callback_decorator(callback=chatter)
@retry_decorator(on_error_callback=chatter)
def monitor_drift():
    """
    Resolve matured live predictions, compute rolling 30-day live hit-rate/MSE per preset, compare
    against the latest walk-forward baseline, and alert once a preset's live hit-rate has sat below
    its walk-forward lower bound for 2 consecutive monthly checks (PHASE2_IMPLEMENTATION_AGENDA.md §4b).

    All logic (resolution, metric computation, the below-bound/alert decision) lives in
    `evaluation.py` and is independently unit-tested there; this function only supplies live objects
    (the tracking file, `data_manager`, `chatter`) and persists the per-check row.
    """
    tracking_file = PREDICTION_TRACKING / "live_predictions.csv"
    n_resolved = resolve_live_predictions(tracking_file, _resolve_actual_price)
    live_metrics = compute_live_drift_metrics(tracking_file)

    baseline = load_latest_baseline(WALK_FORWARD_BASELINES)
    if baseline is None:
        chatter(f"Drift check: no walk-forward baseline found yet -- logging live metrics only "
               f"({n_resolved} newly resolved predictions). Run the walk-forward baseline "
               f"(evaluation.py) to enable drift comparison.")
    # a stale-procedure baseline is worse than none (§1d/§4d) -- production currently runs 'fresh'
    # (no two-stage pretrain/fine-tune procedure is wired up yet, RESEARCH_ROADMAP.md's 2.1 correction):
    elif baseline.get('procedure') != 'fresh':
        chatter(f"Drift check: latest baseline was built under procedure {baseline.get('procedure')!r}, "
               f"which doesn't match current production ('fresh') -- treating as no-baseline rather "
               f"than risk a stale-procedure comparison.")
        baseline = None

    check_date = pd.Timestamp.now().normalize()
    drift_log_path = PREDICTION_TRACKING / "drift_checks.csv"
    prev_by_preset = {}
    if drift_log_path.exists():
        prev_df = pd.read_csv(drift_log_path)
        for preset_type, group in prev_df.groupby('preset_type'):
            prev_by_preset[preset_type] = int(group.iloc[-1]['consecutive_below'])

    all_presets = set(live_metrics) | (set(baseline['presets']) if baseline else set())
    new_rows = []
    for preset_type in sorted(all_presets):
        metrics = live_metrics.get(preset_type, {'live_hit_rate': np.nan, 'live_mse': np.nan, 'n_resolved': 0})
        baseline_entry = baseline['presets'].get(preset_type) if baseline else None  # preset absent from
                                                                                     # baseline => None,
                                                                                     # same as no-baseline
        prev_consecutive = prev_by_preset.get(preset_type, 0)
        verdict = evaluate_drift(metrics['live_hit_rate'], metrics['n_resolved'], baseline_entry, prev_consecutive)
        new_rows.append({'check_date': check_date, 'preset_type': preset_type,
                         'n_resolved_30d': metrics['n_resolved'], 'live_hit_rate': metrics['live_hit_rate'],
                         'live_mse': metrics['live_mse'], 'baseline_mean': verdict['baseline_mean'],
                         'baseline_std': verdict['baseline_std'], 'below_bound': verdict['below_bound'],
                         'consecutive_below': verdict['consecutive_below']})
        if verdict['alert']:
            chatter(f"*DRIFT ALERT* {preset_type}{' (Schatten)' if preset_type in SHADOW_PRESETS else ''}: live 30d hit-rate {metrics['live_hit_rate']:.1%} has "
                   f"been below the walk-forward lower bound {verdict['baseline_mean'] - verdict['baseline_std']:.1%} "
                   f"for {verdict['consecutive_below']} consecutive monthly checks (n={metrics['n_resolved']}). "
                   f"Per the operational schedule this triggers an architecture reassessment / walk-forward re-run.")
        elif verdict['baseline_mean'] is not None and metrics['n_resolved'] > 0:
            chatter(f"Drift check {preset_type}{' (Schatten)' if preset_type in SHADOW_PRESETS else ''}: live 30d hit-rate {metrics['live_hit_rate']:.1%} vs. "
                   f"walk-forward bound {verdict['baseline_mean'] - verdict['baseline_std']:.1%} "
                   f"(n={metrics['n_resolved']}, below_bound={verdict['below_bound']}).")

    if new_rows:
        PREDICTION_TRACKING.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(new_rows).to_csv(drift_log_path, mode='a', header=not drift_log_path.exists(), index=False)


# Real portfolio-snapshot / trade-recommendation logging (2026-07-27) -- the "no structured row anywhere"
# gap DASHBOARD_AGENDA.md's own Tier-3 discussion flagged (predict_and_trade only ever sent chat text;
# TradeImplementor.action_log and the scraped wf_cash/wf_shares_p_isin were discarded every call). Logs
# the REAL scraped wikifolio state (not env.cash/shares_per_product, which is the RL env's own internal
# simulated bookkeeping used for decisions, not the authoritative live position).
def log_portfolio_snapshot(cash: float, value: float, shares_p_isin: dict) -> None:
    """ Append one row (snapshot_timestamp, cash, value, non-zero holdings as JSON) to portfolio_snapshots.csv. """
    log_path = PREDICTION_TRACKING / "portfolio_snapshots.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    non_zero_holdings = {isin: shares for isin, shares in shares_p_isin.items() if shares}
    row = pd.DataFrame([{'snapshot_timestamp': pd.Timestamp.now(), 'cash': cash, 'value': value,
                         'holdings_json': json.dumps(non_zero_holdings)}])
    row.to_csv(log_path, mode='a', header=not log_path.exists(), index=False)


@timed_callback_decorator(callback=chatter)
def snapshot_wikifolio() -> None:
    """
    Daily read-only snapshot of the wikifolio's cash, value and holdings into `wikifolio_snapshots.csv` (W1),
    independent of `predict_and_trade`. Reuses `login_to_wikifolio` + `scrape_portfolio_holdings_from_wikifolio`
    (45 s page-load timeout); it never trades. Scheduled weekdays at 17:35, right after the 16:05-16:59 chain
    (predict_and_trade is done by about 17:15), with a catch-up window that ends at 23:59 the same day, so it never
    crosses midnight. `wikifolio_record.snapshot_allowed` additionally skips 16:00-17:30, so it cannot delay the
    16:59 slot. After 3 consecutive failures it stops (one alert) instead of retrying a failing login every day;
    delete `WIKIFOLIO_SNAPSHOT_STATE_FILE` to re-enable.
    """
    guard = wikifolio_record.FailureGuard(WIKIFOLIO_SNAPSHOT_STATE_FILE)
    if guard.disabled:
        print(f"snapshot_wikifolio disabled after {guard.failures} consecutive failures; delete "
              f"{WIKIFOLIO_SNAPSHOT_STATE_FILE.name} to re-enable.")
        return
    try:
        row = run_with_wall_clock_cap(lambda: wikifolio_record.take_snapshot(
            WIKIFOLIO_SNAPSHOTS_FILE,
            login=lambda: webinteraction.login_to_wikifolio(WIKIFOLIO_USER_KEY[0], WIKIFOLIO_USER_KEY[1],
                                                            page_load_timeout_s=45, command_timeout_s=60),
            scrape=webinteraction.scrape_portfolio_holdings_from_wikifolio), WIKIFOLIO_CAP_S, "snapshot_wikifolio",
            on_timeout=webinteraction.quit_open_drivers)
    except Exception as e:
        if guard.record_failure():
            chatter(f"Wikifolio snapshots DISABLED after {guard.max_failures} consecutive failures (last: {e!r}). "
                    f"No further logins until {WIKIFOLIO_SNAPSHOT_STATE_FILE.name} is deleted.")
        raise
    if row is None:
        chatter("Wikifolio snapshot skipped: inside the 16:00-17:30 trading window.")
        return
    guard.record_success()
    chatter(f"Wikifolio snapshot saved: cash {float(row['cash']):.2f}, value {float(row['value']):.2f}, "
            f"{len(json.loads(row['holdings_json']))} position(s).")


def log_trade_recommendations(action_log: dict) -> None:
    """ Append each TradeImplementor.action_log entry (one per recommended trade) to trade_log.csv. """
    if not action_log:
        return
    log_path = PREDICTION_TRACKING / "trade_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{'recommendation_timestamp': ts, **details} for ts, details in action_log.items()]
    pd.DataFrame(rows).to_csv(log_path, mode='a', header=not log_path.exists(), index=False)


_SHADOW_NOTE_STATE: dict = {}


def log_shadow_predictions() -> int:
    """
    ADR-0019 B: log the base best checkpoint of each shadow preset (c1, c2) to live_predictions.csv with the same schema
    and de-duplication as the env's predictors. Never raises into the trading run (the caller wraps it); a missing
    checkpoint or an unfillable rolling window just skips that preset.
    """
    shadows, problems = [], {}
    ages = preset_checkpoint_ages(pred_manager, _shadow_presets())
    for preset in _shadow_presets():
        got = pred_manager.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=True, k_best=1)
        if got: shadows.append(got[0])
        else: problems[preset] = "no checkpoint"
        if ages.get(preset) is not None and ages[preset] > MODEL_MAX_AGE_DAYS:
            problems[preset] = f"stale checkpoint ({ages[preset]}d)"
    n = 0
    if shadows:
        prices = env.compute_predicted_prices(predictors=shadows)
        for sh in shadows:
            if sh.name not in prices: problems.setdefault(sh.preset_type, "no prediction (rolling window not fillable)")
        n = log_live_predictions(prices, shadows, PREDICTION_TRACKING / "live_predictions.csv")
    note = shadow_skip_note(problems, datetime.now().date(), _SHADOW_NOTE_STATE)    # at most one line a day; nothing else reports c any more
    if note: print(note, file=sys.stderr, flush=True)
    return n


def log_research_signal(action_label: str, avg_potential: float, simulated_trades: dict) -> None:
    """ Append the LSTM agent's decision (ADR-0016: research signal, NOT the recommendation) to research_signal_log.csv. """
    log_path = PREDICTION_TRACKING / "research_signal_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {'signal_timestamp': datetime.now().strftime('%Y-%m-%d %H_%M_%S'), 'agent_action': action_label,
           'avg_potential_pct': round(float(avg_potential) * 100, 4),
           'simulated_trades': json.dumps([{'isin': d['isin'], 'action': d['action'], 'amount': float(d['amount'])}
                                           for d in simulated_trades.values()])}
    row.update(research_health_columns(SEED_ENSEMBLE_HEALTH))
    active = _live_presets()
    row['presets'] = presets_label(active)       # ADR-0019 B: rows before the cutover have a blank cell (they were c+d)
    try:
        note_research_cutover(PREDICTION_TRACKING / "research_signal_cutover.json", active, _shadow_presets())
    except Exception as e:
        chatter(f"Cutover marker failed: {e!r}")
    append_with_schema(log_path, row)


def log_production_plan(plan: dict) -> None:
    """ Append today's 1x-long plan (hold included) to production_plan_log.csv, with a strategy column. """
    log_path = PREDICTION_TRACKING / "production_plan_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {'plan_timestamp': datetime.now().strftime('%Y-%m-%d %H_%M_%S'), 'strategy': PRODUCTION_STRATEGY,
           'status': plan['status'], 'target_isin': plan['target_isin'], 'leverage': plan['leverage'],
           'exposure': plan['exposure'], 'balance': plan.get('balance'), 'target_shares': plan['target_shares'],
           'trades_json': json.dumps(plan['trades']), 'note': plan['note']}
    pd.DataFrame([row]).to_csv(log_path, mode='a', header=not log_path.exists(), index=False)


def describe_drift_status(n_last_checks: int = 10) -> str:
    """ Formatted tail of `data/prediction_tracking/drift_checks.csv` -- read-only, mirrors describe_scrape_status. """
    log_file_path = PREDICTION_TRACKING / "drift_checks.csv"
    if not log_file_path.exists():
        return "No drift check has been logged yet."
    log_frame = pd.read_csv(log_file_path)
    if len(log_frame) == 0:
        return "No drift check has been logged yet."
    recent = log_frame.tail(n_last_checks)
    output_str = f"Last {len(recent)} drift check row(s):\n\n"
    for _, row in recent.iterrows():
        output_str += (f"- {row['check_date']} {row['preset_type']}: live hit-rate "
                       f"{row['live_hit_rate']:.1%} (n={row['n_resolved_30d']}), "
                       f"below_bound={row['below_bound']}, consecutive_below={row['consecutive_below']}\n")
    return output_str


###################### WORKFLOW FUNCTIONS ######################
# SATURDAYS

def fine_tune_gate_after_failed_update(last_bar, now: datetime, error) -> tuple:
    """
    Decision when the price update before the weekly fine-tune timed out or was busy (R32): ``(skip, message)``.
    The message always carries the last bar date and the staleness tag; if the feed is stale beyond the normal one
    weekday (tag non-empty) the fine-tune is SKIPPED (alert) instead of training on a frozen feed.
    """
    tag = data_staleness_tag(last_bar, now)
    last = last_bar.date().isoformat() if hasattr(last_bar, "date") else str(last_bar)
    base = f"Price update before fine-tuning timed out or is still busy ({error}); last bar {last}"
    if tag:
        return True, f"{base}, {tag}. Fine-tuning SKIPPED: not training on a frozen price feed. Check the data download."
    return False, f"{base}, data not stale; fine-tuning on the stored price series."


@timed_callback_decorator(callback=chatter)
@retry_decorator(on_error_callback=chatter)
def fine_tune_predictors(patience_tuple: [int] = (10,), presets_to_include: [str] = ("b1", "b2", "c1", "c2", "d1", "d2", "d3")):
    # reinitialise predictor manager with larger not_older_than_n_days. Capped (R31) with the same lock as the 16:59
    # update: a hung download must not stall the weekly fine-tune; on expiry it trains on the stored series.
    try:
        run_with_wall_clock_cap(lambda: data_manager.update(), FINE_TUNE_UPDATE_CAP_S, "data_manager.update (fine-tune)")
    except (WallClockExceeded, UpdateBusy) as e:
        skip, note = fine_tune_gate_after_failed_update(data_manager.env_interp_prices.index[-1], datetime.now(), e)
        chatter(note)
        if skip:   # R32: never train on a frozen feed
            return
    log_intraday_download_result(data_manager)  # Phase 3.1 (agenda §6.3)
    # models of the last two months; per preset the newest generation if none is that young. Fine-tuning must
    # still work after a missed cycle (FINDINGS_LEDGER.md #75): without the fallback the 60-day window empties
    # on 2026-12-10 and the stale models could never be refreshed.
    temp_pred_manager = load_live_predictor_manager(data_manager, SAVED_MODELS, 60)

    chatter(f"I am going to *fine-tune the predictors* with presets {presets_to_include}. This may take a while.")
    # fine tune best pred of defined types:
    # todo: define custom_step_loss_weight_range based on best parametrisations
    for ind, patience in enumerate(patience_tuple):  # two runs with lower and higher patience
        chatter(f"Fine-tuning run {ind+1}/{len(patience_tuple)} with patience {patience}.")
        temp_pred_manager.fine_tune_predictors(architectures_to_finetune=['LSTM'],
                                               types_to_finetune=presets_to_include,
                                               finetune_working_directory=WORKING_DIR_PREDICTORS,
                                               train_epochs=200, early_stopping_patience=patience, )

    # extra seed lineages (seed 1, 2) for the research-signal ensemble; one failed member never stops the rest
    global pred_manager  # modify beyond function scope
    t_seed = datetime.now()
    try:
        seed_report = refresh_seed_lineages(_load_pred_manager(newest_age_limit_days=60), data_manager, DATA,
                                            [p for p in _live_presets() if p in presets_to_include], load_live_predictor_manager,   # live research presets only: not the b/c fine-tune list
                                            patience=patience_tuple[-1], log=chatter)
        n_bad = sum(v.startswith(('failed', 'skipped', 'excluded')) for v in seed_report.values())
        chatter(f"Seed lineages refreshed in {(datetime.now() - t_seed).total_seconds() / 60:.1f} min: "
                f"{len(seed_report) - n_bad} ok, {n_bad} failed/skipped" + (f" ({[k for k, v in seed_report.items() if v.startswith(('failed', 'skipped', 'excluded'))]})" if n_bad else "") + ".")
    except Exception as e:
        chatter(f"Seed lineage refresh failed: {e!r}")

    # reinitialise predictor manager with small not_older_than_n_days; the env kept the PREVIOUS predictors until the
    # next restart (live_predictions.csv: identical names for a week after the Monday fine-tune) -- hand it the new
    # generation, ensemble included, and list the member checkpoints
    def _reload_base():
        global pred_manager
        pred_manager = _load_pred_manager(newest_age_limit_days=10)
    finish_fine_tune(_reload_base, _build_env_predictors, env, chatter,
                     members_provider=lambda: describe_active_presets(_live_presets(), _shadow_presets()) + "\n"
                                              + describe_ensemble(SEED_ENSEMBLE_SIZES, SEED_ENSEMBLE_N) + "\n"
                                              + describe_members(SEED_ENSEMBLE_MEMBERS))
    # models of last week (and some more days if fine-tuning was delayed); stale-tolerant like startup
    refresh_staleness_tag()

    chatter("Fine-tuning runs finished!")
    chatter(describe_best_predictors(presets_to_include=presets_to_include))


# todo: 1ST -> predictor_parametrisation_loop() -> print_results -> then reinitialise_pred_manager
@timed_callback_decorator(callback=chatter)
@retry_decorator(on_error_callback=chatter)
def parametrize_predictors():
    pass


@timed_callback_decorator(callback=chatter)
@retry_decorator(on_error_callback=chatter)
def back_test_predictors(presets_to_consider: [str] = ("b1", "b2", "c1", "c2", "d1", "d2", "d3"),
                         n_predictors_range: [int] = (1, 3),
                         architectures_to_consider: [str] = ("LSTM",),):
    """
    Back-tests a range of predictor combinations based on the given preset types and architectures.

    Parameters
    ----------
    presets_to_consider : tuple of str, default=("b1", "b2", "c1", "c2", "d1", "d2", "d3")
        List of preset identifiers to consider for back-testing.

    n_predictors_range : tuple of int, default=(1, 4)
        Range specifying the minimum and maximum number of predictors to combine for testing.

    architectures_to_consider : tuple of str, default=("LSTM",)
        Neural network architectures to consider for building predictor combinations.
    """
    # resulting combinations:
    combs_to_backtest = []
    for number_of_presets in range(n_predictors_range[0], n_predictors_range[1] + 1):
        for comb in combinations(presets_to_consider, r=number_of_presets):
            combs_to_backtest.append(comb)

    # derive corresponding predictor instances:
    predictor_list = []
    for arch in architectures_to_consider:
        for comb in combs_to_backtest:
            list_entry = []
            for preset in comb:
                try:
                    list_entry.append(pred_manager.get_predictors_by_type_sorted(architecture=arch, preset_type=preset,
                                                                                 return_instances=True, k_best=1)[0])
                except (IndexError, ValueError):
                    print(f"No {arch} predictor found for {preset} in {comb}. Skipping.")
            if len(list_entry) > 0: predictor_list.append(list_entry)

    # status message:
    estimated_time_per_backtest = 45  # seconds
    chatter(f"Will now backtest {len(predictor_list)} combinations of predictors, each taking ~{estimated_time_per_backtest} seconds to complete, hence estimating a total of {len(predictor_list)*estimated_time_per_backtest*2/60:.2f} minutes.")
    # factor 2 to reflect the other varying params

    print(predictor_list)
    env_parametrisation_loop(
            env_price_series=data_manager.env_interp_prices,
            env_price_sampling_rate_minutes=data_manager.env_sampling_rate_minutes,
            env_product_set=backtest_portfolio,
            backtest_database_dir=SAVED_BACKTESTS,
            # varying params:
            predictor_instances=predictor_list,
            trading_quantity_per_leverage_factor=[1.25, 2.5],  # if changing something here, change the factors in the print statement (after estimated_time_per_backtest)

            # constant params:
            # 90 day expected return, sell -> buy -> highest leverage
            abs_potential_threshold_steps=tuple(env_config_manager.get_as_type('potential_steps', 'float_list')),  #(.0025, .04, .1),
            sell_opposite_direction_if_no_cash=True,
            sell_all_opposite_products_if_no_cash=True,
            include_open_leverage_category=False,
            precalculate_predictor_observations=True,
            leverage_categories=(1.0, 2.0, 3.0, 4.0, 5.0))

    chatter("Back-testing finished!")
    chatter(describe_best_backtests(not_older_than=pd.Timestamp.now() - pd.Timedelta(days=2)))


###################### SCRAPE FAILURE MONITORING (SCRAPER_MIGRATION_AGENDA.md §6) ######################
def evaluate_scrape_streak(n_success: int, prev_consecutive_zero_success: int) -> tuple[bool, int, bool]:
    """
    Pure function, no I/O -- factored out exactly so it is unit-testable without a real scrape or a
    real log file (SCRAPER_MIGRATION_AGENDA.md §6.2).

    Parameters
    ----------
    n_success : int
        Number of certificates successfully updated this run (via algebraic derivation or a
        successful Stammdaten fallback).
    prev_consecutive_zero_success : int
        The previous run's consecutive all-failure streak count (0 if there is no prior logged run).

    Returns
    -------
    tuple[bool, int, bool]
        ``(all_failed_this_run, new_consecutive_count, should_alert)``. Alerting fires only on the
        3rd consecutive all-failure run, not every failed run.
    """
    all_failed = (n_success == 0)
    consecutive = prev_consecutive_zero_success + 1 if all_failed else 0
    return all_failed, consecutive, consecutive >= 3


def log_scrape_run(report, log_file_path: Path = None) -> None:
    """
    Appends one row to `scrape_run_log.csv` summarising a `KOCertificateSet.from_onvista_scrape` run,
    evaluates the failure streak (`evaluate_scrape_streak`, §6.2), and sends chatter alerts/summaries
    per §6.3. The file *is* the state -- no separate state object persisted anywhere else.

    Parameters
    ----------
    report : financial_products.ScrapeReport
        Result of a `KOCertificateSet.from_onvista_scrape` call.
    log_file_path : Path, optional
        Defaults to `SCRAPE_TRACKING / "scrape_run_log.csv"`.
    """
    if log_file_path is None:
        log_file_path = SCRAPE_TRACKING / "scrape_run_log.csv"
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    # first-ever run with no prior log row: treat prev_consecutive_zero_success = 0 (§6.2):
    prev_consecutive = 0
    file_already_exists = log_file_path.exists()
    if file_already_exists:
        try:
            prior_log = pd.read_csv(log_file_path)
            if len(prior_log) > 0:
                prev_consecutive = int(prior_log.iloc[-1]['consecutive_zero_success_runs'])
        except (pd.errors.EmptyDataError, KeyError):
            prev_consecutive = 0

    all_failed, consecutive, should_alert = evaluate_scrape_streak(report.n_success, prev_consecutive)

    # semicolon-joined, truncated (mirrors the sidecar-repr truncation convention elsewhere in this repo):
    failed_isins_str = ";".join(report.failed_isins[:20]) + ("; ..." if len(report.failed_isins) > 20 else "")

    new_row = pd.DataFrame([{
        'run_timestamp': datetime.now(),
        'n_total_candidates': report.n_total_candidates,
        'n_success': report.n_success,
        'n_partial': report.n_partial,
        'n_carried_forward_missing': report.n_carried_forward_missing,
        'n_failed': report.n_failed,
        'failed_isins': failed_isins_str,
        'consecutive_zero_success_runs': consecutive,
        'alerted': should_alert,
    }])
    new_row.to_csv(log_file_path, mode='a', header=not file_already_exists, index=False)

    # §6.3 alert/summary messages -- always logged above regardless, only sometimes chattered:
    if should_alert:
        chatter(f"*SCRAPE ALERT*: zero successful certificate updates for {consecutive} consecutive "
               f"scheduled runs (this run: {report.n_total_candidates} onvista candidates, {report.n_failed} failed/unmatched). "
               f"Check onvista/deutsche-boerse page structure and the Playwright/Chromium install "
               f"(playwright install chromium) -- see SCRAPER_MIGRATION_AGENDA.md.")
    elif report.n_failed + report.n_partial > 0:
        chatter(f"Portfolio scrape: {report.n_success}/{report.n_total_candidates} certificates updated cleanly, "
               f"{report.n_partial} via carried-forward ratios, {report.n_failed} failed: "
               f"{report.failed_isins[:10]}{'...' if len(report.failed_isins) > 10 else ''}")


@timed_callback_decorator(callback=chatter)
def update_portfolio(issue_date_offset_days: int = 50, max_runtime_minutes: float = 35.0) -> None:
    """
    Full-portfolio rebuild from a bulk onvista scrape, merged against the previous saved
    'Scraped Certificate Set' CSV (SCRAPER_MIGRATION_AGENDA.md §7). Replaces the old
    per-certificate Selenium loop; a single onvista failure no longer silently drops the whole run
    (the old bare except-continue is gone -- failures are now counted, logged, and alerted on).

    Parameters
    ----------
    issue_date_offset_days : int, optional
        Number of days subtracted from the current date to set as the synthetic issue date for every
        certificate (production has never used the real scraped issue date, SCRAPER_MIGRATION_AGENDA.md
        §5.4 -- this preserves that existing behaviour).
    max_runtime_minutes : float, optional
        Wall-clock budget, measured from the call, capped at 16:50 on trading afternoons
        (`pretrade_deadline`). It bounds the onvista bulk fetch (past it: `ScrapeDeadlineExceeded`, handled as
        a total scrape failure -> everything carried forward) and the per-ISIN Stammdaten fallback fetches
        (past it none are started; the rest are carried forward). A navigation already in flight is not
        interrupted, so the overrun is bounded by one page timeout (30 s x 3 attempts), not zero. Unbounded, this function ran 15.7h on
        2026-11-12 and blocked the scheduler (FINDINGS_LEDGER.md #75).

    Notes
    -----
    `@retry_decorator` is deliberately dropped here (unlike other scheduled functions in this file):
    retrying a whole-portfolio bulk rebuild on a transient error would risk double-counting a run in
    `scrape_run_log.csv`; the try/except around the onvista call already degrades gracefully to an
    all-carried-forward run, which is the correct behaviour for a bulk scrape (§7.2).
    """
    global portfolio  # to use and later overwrite global var

    chatter("Fetching updated certificate data from onvista (primary) / deutsche-boerse (fallback).")
    # ONE absolute deadline for the whole function: min(now + budget, 16:50), covering the onvista bulk
    # fetch AND the per-ISIN Stammdaten fallbacks (reviewer R2: the first version bounded only the latter).
    deadline = pretrade_deadline(minutes=max_runtime_minutes)

    try:
        onvista_frame = webinteraction.fetch_ko_certificates_from_onvista(deadline=deadline)
    except Exception as e:   # total scrape failure (incl. ScrapeDeadlineExceeded) -- log a full-failure run, don't crash the schedule
        chatter(f"onvista scrape failed entirely: {e}")
        onvista_frame = pd.DataFrame(columns=[
            'isin', 'wkn', 'direction', 'base_price', 'ko_threshold', 'valuation_date', 'bid_price',
            'ask_price', 'leverage', 'spread_pct', 'issuer', 'features_raw', 'scrape_timestamp',
        ])   # empty -> every previously-known cert becomes carried-forward

    run_id = datetime.now().strftime("%Y-%m-%d %H:%M:%S")      # one id per update_portfolio call: groups the rows of a run
    try:   # R25: keep the quoted KO spreads (PHASE3_CONCEPT: spreads were parsed but never stored); never breaks the scrape
        _series = data_manager.non_etf_env_interp_prices
        _u = np.asarray(_series).ravel()
        log_product_spreads(onvista_frame, SCRAPE_TRACKING / "product_spreads.csv",
                            underlying_price=float(_u[-1]) if len(_u) else None,       # fallback only; the quote-implied level is preferred
                            underlying_ts=_series.index[-1] if len(_u) else None, run_id=run_id, log=chatter)
    except Exception as e:
        chatter(f"Spread logging failed: {e!r}")

    new_portfolio, report = KOCertificateSet.from_onvista_scrape(
        onvista_frame=onvista_frame,
        underlying_price_series=data_manager.non_etf_env_interp_prices,
        previous_set=portfolio,
        issue_date_offset_days=issue_date_offset_days,
        stammdaten_deadline=deadline,
    )
    if report.stammdaten_skipped_deadline_isins:
        chatter(f"update_portfolio hit its {max_runtime_minutes:g}-min budget: skipped the Stammdaten "
               f"fallback for {len(report.stammdaten_skipped_deadline_isins)} ISIN(s), carried forward.")

    log_scrape_run(report, SCRAPE_TRACKING / "scrape_run_log.csv")   # §6.1-6.3, inline, no separate schedule entry

    new_portfolio.save_to_csv(SAVED_PORTFOLIOS / filemgmt.file_title("Scraped Certificate Set", ".csv"))
    portfolio = KOCertificateSet.load_from_csv(
        file_path=filemgmt.most_recent_file(SAVED_PORTFOLIOS, ".csv", ["Scraped"]),
        underlying_price_series=data_manager.non_etf_env_interp_prices, )
    # `env.product_set` was assigned `portfolio` once at construction time (module-level `env = ...`)
    # and nothing anywhere in this codebase ever reassigned it since -- found 2026-08-03 while adding
    # leverage-coverage checking. `portfolio` above is REBOUND to a brand new object every single call,
    # so without this line `env.product_set` (what get_product_from_leverage_span, i.e. the agent's
    # actual live trade decisions, queries) would stay frozen at whatever certificate universe existed
    # at process startup, silently never picking up this function's whole reason for existing (a fresh
    # daily onvista rebuild). Re-pointing it here keeps the two in sync going forward.
    env.product_set = portfolio
    chatter(f"Portfolio scrape complete: {report.n_success}/{report.n_total_candidates} clean, "
           f"{report.n_partial} partial, {report.n_failed} failed.")


@timed_callback_decorator(callback=chatter)
def ensure_leverage_coverage() -> None:
    """
    Check whether every (direction, leverage bucket) combination the agent's action space could
    produce is currently covered by at least one tradeable certificate in `env.product_set` -- and
    if not, search a fresh onvista scrape for a covering ISIN and add it to the wikifolio watchlist
    (2026-08-03, user request: "scrape a new corresponding ISIN if one of the leverage buckets that
    could result from an agent recommendation isn't covered").

    Uses `KOCertificateSet.check_current_leverage_coverage`, which calls the exact same
    `get_product_from_leverage_span` the live trading step (`env.step`) itself uses -- so "covered"
    here means precisely "the agent could actually execute a recommendation in this bucket right now",
    not an approximation.

    Scheduled right before `update_portfolio` (`function_schedule`) so a newly-added ISIN is picked
    up by THAT SAME day's `update_portfolio`/`predict_and_trade` scrapes rather than the next one.
    Adding a product to the watchlist (not placing a trade) matches the human-in-the-loop boundary
    already established for this project: real trade execution stays 2FA-gated and manual; this only
    ever expands what's available to recommend from.
    """
    # Advance to the latest step first, as predict_and_trade does: a freshly constructed env sits at its
    # episode start (2013), so after every restart this checked coverage there and reported all 8 buckets
    # uncovered (the unexplained "8 of 8" in FINDINGS_LEDGER #41; found 2026-10-24, #70).
    env.current_step = env.total_steps - 2
    coverage = env.product_set.check_current_leverage_coverage(
        date=env.current_step_timestamp, leverage_categories=list(env.leverage_categories),
        include_open_leverage_category=env.include_open_leverage_category)
    missing = coverage[~coverage['covered']]
    if missing.empty:
        chatter("Leverage coverage check: all buckets covered, nothing to do.")
        return

    chatter(f"Leverage coverage check: {len(missing)} bucket(s) uncovered -- "
           f"searching onvista for replacement product(s).")
    deadline = pretrade_deadline()   # same absolute cap as update_portfolio (min(now+35min, 16:50))
    onvista_frame = webinteraction.fetch_ko_certificates_from_onvista(deadline=deadline)

    # Wikifolio login is lazy: no browser session if every bucket has no candidate. Each candidate
    # goes in on its own, so that a rejected ISIN ("Kein Ergebnis") is persisted and the next-best
    # candidate is tried, instead of the same ISIN failing every day (FINDINGS_LEDGER.md #75).
    rejected_store = webinteraction.RejectedIsinStore(WIKIFOLIO_REJECTED_ISINS_FILE)
    driver_holder = []

    def _add_one(isin: str) -> None:
        if time.time() > deadline:
            raise webinteraction.ScrapeDeadlineExceeded("deadline passed before the next wikifolio add")
        if not driver_holder:
            driver_holder.append(webinteraction.login_to_wikifolio(WIKIFOLIO_USER_KEY[0], WIKIFOLIO_USER_KEY[1],
                                                                          page_load_timeout_s=45, command_timeout_s=60))
        webinteraction.add_products_to_wikifolio(driver_holder[0], [isin])

    try:
        added, still_missing, newly_rejected = webinteraction.fill_leverage_gaps(
            onvista_frame, list(zip(missing['direction'], missing['leverage_span'])), _add_one, rejected_store)
    finally:
        if driver_holder:
            driver_holder[0].quit()

    if newly_rejected:
        chatter(f"Wikifolio does not list {', '.join(newly_rejected)} -- recorded in "
               f"{WIKIFOLIO_REJECTED_ISINS_FILE.name}; excluded after a 2nd rejection (30-day expiry).")
    if still_missing:
        chatter(f"No addable onvista product currently exists for: {', '.join(still_missing)} "
               f"(none at this leverage, or all candidates rejected by wikifolio).")
    if added:
        chatter(f"Added {len(added)} new product(s) to cover previously-uncovered leverage "
               f"bucket(s): {', '.join(added)}.")


FINE_TUNE_UPDATE_CAP_S = 1200   # same as below but for the Saturday fine-tune (no 16:59 slot to protect, so more patient)
DATA_UPDATE_CAP_S = 600   # hard cap for the 16:59 price download (Alpha Vantage / yfinance / dukascopy)
WIKIFOLIO_CAP_S = 600   # hard wall-clock cap per wikifolio browser job (2026-12-07: an unbounded login blocked 16:59 for 60 min)


@timed_callback_decorator(callback=chatter)
@wall_clock_cap_decorator(WIKIFOLIO_CAP_S, on_timeout=webinteraction.quit_open_drivers)   # outside the retry: a cap hit is not retried
@retry_decorator(on_error_callback=chatter)
def update_env_from_scrape(add_missing_isins: bool = False) -> tuple[float, float, dict[str, float], dict[str, float]]:
    # set env where one more step can be executed:
    env.current_step = env.total_steps - 2
    #chatter(f"Environment now is at {env.current_step_timestamp} from {env.step_timestamp_list[-1]}")

    ### scrape and update portfolio data:
    driver = webinteraction.login_to_wikifolio(WIKIFOLIO_USER_KEY[0], WIKIFOLIO_USER_KEY[1],
                                                page_load_timeout_s=45, command_timeout_s=60)
    try:
        wf_cash, wf_value, wf_shares_p_isin, wf_price_p_isin = webinteraction.scrape_portfolio_holdings_from_wikifolio(
            driver)
        raise_if_cancelled("update_env_from_scrape")   # an orphan whose cap expired must not write env.cash/holdings

        # update environment accordingly:
        env.cash = wf_cash  # update env cash
        env.set_holdings(wf_shares_p_isin)  # replaces ALL positions: simulated, unexecuted trades must not persist (R8)

        # derive price deviations:
        closest_to_current_prices = env.product_set.price_frame.loc[:pd.Timestamp.now()].iloc[-1]
        print(f"-------------------- Simulated product price deviations --------------------")
        for isin, price in wf_price_p_isin.items():
            if isin in closest_to_current_prices.index:
                if price is None: continue
                deviation = (closest_to_current_prices[isin] / price - 1) * 100
                print(
                    f"{isin}:  {deviation:.2f}%\t\t(Env. price: {price:.2f},  \tWF price: {closest_to_current_prices[isin]:.2f})")

        # see whether all product_set isins are included in wikifolio:
        missing_isins = []
        for product in env.product_set.ko_certificates:
            if product.isin not in wf_shares_p_isin.keys():
                print(
                    f"Product {product.isin} not found in WF portfolio. {'Will be added.' if add_missing_isins else 'Consider adding.'}")
                missing_isins.append(product.isin)
        if add_missing_isins:
            raise_if_cancelled("update_env_from_scrape")
            webinteraction.add_products_to_wikifolio(driver, missing_isins)

        return wf_cash, wf_value, wf_shares_p_isin, wf_price_p_isin
    finally:
        try:   # the session used to stay open until process exit (one Chrome per day); quit it, orphans included
            driver.quit()
        except Exception:
            pass


def send_one_x_recommendation(wf_cash, wf_value, wf_shares_p_isin, wf_price_p_isin) -> None:
    """ Derive, log and send the production 1x long recommendation (ADR-0016). Never raises on sizing errors. """
    ### production recommendation (ADR-0016 B): 1x long, independent of the agent's decision
    cash_pct = f"{wf_cash / wf_value * 100:.2f}%" if wf_value else "n/a"   # a zero total must not raise before the plan
    chatter(f"Currently we have {wf_cash:.2f} EUR cash in the wikifolio ({cash_pct}).")
    try:
        plan = one_x_long_plan(env.product_set, env.current_step_timestamp, wf_cash, wf_shares_p_isin,
                               total_value=wf_value, held_prices=wf_price_p_isin)
    except Exception as e:  # never crash the evening run over the sizing step
        chatter(f"[{RECOMMENDATION_STAGE}] Could not derive the 1x long recommendation: {e!r}")
        plan = None
        try:
            log_production_plan(no_data_plan(f"sizing failed ({e!r})"))
        except Exception as e2:
            chatter(f"Production plan logging failed: {e2!r}")
    if plan is not None:
        prod = TradeImplementor()
        trade_str_list = []
        desk_isins = list(wf_shares_p_isin.keys())
        for t in plan['trades']:
            prod(isin=t['isin'], amount=t['amount'], action=t['action'])
            desk_str = (f"This is row {desk_isins.index(t['isin'])} in wikifolio's trading desk."
                        if t['isin'] in desk_isins else
                        "It is NOT on wikifolio's trading desk yet -- add it to the watchlist first.")
            trade_str_list.append(f"*{t['action']} {t['amount']:g} shares* of {t['isin']}. {desk_str}")
        try:
            log_trade_recommendations(prod.action_log)
        except Exception as e:
            chatter(f"Trade recommendation logging failed: {e!r}")
        try:  # every run, hold included: the dashboard shows TODAY's plan, never a stale trade
            log_production_plan(plan)
        except Exception as e:
            chatter(f"Production plan logging failed: {e!r}")
        chatter(recommendation_message(RECOMMENDATION_STAGE, plan))
        if trade_str_list:
            chatter(f"[{RECOMMENDATION_STAGE}] The resulting recommended trades are:")
            for trade_str in trade_str_list:
                chatter(trade_str)
                print(trade_str)
            chatter("Tap the following link to conduct the trades:")
            chatter("https://www.wikifolio.com/de/de/meine-wikifolios/trade/wfprtresen")


def run_research_signal() -> None:
    """
    The LSTM agent's decision as a RESEARCH signal (ADR-0016): predict, step the env, log, send the Telegram message.
    Isolated from the production 1x recommendation: `predict_and_trade` calls it inside try/except, so any failure
    here is tagged and the 1x plan still goes out (R11 hotfix).
    """
    ### infer new action:
    action, _ = agent.predict(env.current_observation)  # predict action
    # hidden=True -- this runs unattended/headless (nohup); hidden=False used to call plt.show()
    # unconditionally (a separate bug, since fixed) and hang the entire process forever waiting for a
    # GUI window nobody is there to close (found live 2026-07-31, see plot_current_predictions).
    env.plot_current_predictions(save_fig_directory=PREDICTION_PLOTS, hidden=True)  # save prediction plot

    # todo: implement try/except, to send prediction plot even if no concrete recommendation could be derived
    # try: (todo)

    # read out all required observations before stepping (because then new observations are yielded):
    potential_estimates = env.current_potential_estimates
    avg_potential = env.current_avg_scaled_predicted_potential

    # implement action:
    trade_implementor = TradeImplementor()  # log class
    new_obs, _, done, truncated, info = env.step(action, track_portfolio_exposure=False,
                                                 start_new_episode_if_finished=False,
                                                 trade_implementation_callback=trade_implementor)  # step env

    try:  # ADR-0016: the agent's decision is a RESEARCH signal; trade_log.csv holds the production recommendation
        log_research_signal(info['Action'], avg_potential, trade_implementor.action_log)
    except Exception as e:
        chatter(f"Research signal logging failed: {e!r}")

    # except: (todo)

    # status messages -- potentials carry an explicit "%/<horizon>d" unit (2026-08-06). Each predictor's
    # raw potential is over ITS OWN forecast horizon while the average is rescaled to
    # env.potential_horizon_days, so printing both as a bare "%" invited reading a 1-day and a 90-day
    # number as the same quantity. The per-predictor label names each one's own horizon; the average
    # names the common horizon it is scaled to.
    predictions_str_list = [
        f"{potential * 100:+.2f} %/{round(horizon_minutes / 60 / 14)}d"
        for potential, horizon_minutes in zip(potential_estimates, env.observation_horizons_minutes)]
    prediction_str = "\n".join(predictions_str_list)  # will be included in next str:
    explanatory_string = (f"Based on the *predictions*\n\n{prediction_str}\n\n"
                          f"-> an *average predicted potential of {avg_potential * 100:+.2f} %/"
                          f"{env.potential_horizon_days}d*, the agent would *{info['Action']}* (research signal, not the recommendation).")
    # image_path, not attachment_path/subject -- those were MailChatbot-specific kwargs TelegramChatbot's
    # send_message doesn't accept (2026-07-29, switch to Telegram-only); the subject line is folded into
    # the message text instead, since Telegram messages don't have a separate subject field.
    chatter.send_message(message=f"*TradingBot: Forschungssignal* [{RECOMMENDATION_STAGE}]\n\n{explanatory_string}",  # include prediction plot
                         image_path=filemgmt.most_recent_file(PREDICTION_PLOTS, ".png", "Prediction Visualisation"))


@timed_callback_decorator(callback=chatter)
@retry_decorator(on_error_callback=chatter)
def predict_and_trade(add_missing_isins: bool = False):
    ### scrape and update price data
    # update interpolated data with scraping. Bounded (R29): a hung download must not eat the 16:59 slot; on expiry the
    # run continues on the stored series and the data-staleness tag says so.
    update_timeout_note = None
    try:
        run_with_wall_clock_cap(lambda: data_manager.update(force_include_scraped=True), DATA_UPDATE_CAP_S, "data_manager.update")
    except (WallClockExceeded, UpdateBusy) as e:   # UpdateBusy: an orphan from an earlier capped update is still running
        update_timeout_note = f"Price update timed out ({e}); continuing with the stored price series -- check the staleness tag."
    log_intraday_download_result(data_manager)  # Phase 3.1 (agenda §6.3)
    env.price_series = data_manager.env_interp_prices
    # Every message of this run says so if the price feed is frozen (#62: 7 weeks unnoticed; smoke run 2026-11-22:
    # a recommendation was built on 4-week-old bars with only the model-age tag).
    chatter.message_tags['data'] = data_staleness_tag(env.price_series.index[-1], datetime.now())
    if update_timeout_note:   # every message of this run must say the feed was not refreshed, even if the stored bar looks fresh
        chatter.message_tags['data'] = chatter.message_tags['data'] or f"PRICE UPDATE TIMED OUT (last bar {env.price_series.index[-1].date().isoformat()})"
        chatter(update_timeout_note)   # after the tag, so the message carries it
    env.volume_series = data_manager.env_interp_volume  # was never refreshed after startup (found 2026-10-24)
    env.native_series = native_env_series()
    portfolio.update_all_price_series(data_manager.non_etf_env_interp_prices)

    # Advance the env to the LATEST step before doing anything that reads from it -- found 2026-08-04.
    # A freshly-constructed env sits at current_step 0, i.e. 2015-09-24 (the episode start), and the
    # only thing that ever moved it to "now" was `update_env_from_scrape()`, which runs BELOW this
    # point. So the prediction log below was capturing 2015 predictions on the first run after every
    # process restart, and on all later runs it re-derived those same 2015 keys and silently deduped
    # them away (log_live_predictions returned 0, and the `if n_logged:` guard meant not even a
    # message was emitted). Net effect: a real daily prediction was never once logged, so drift
    # monitoring could never have had any data to work with. Setting it here (same assignment
    # update_env_from_scrape makes) also keeps the log correct when the wikifolio scrape fails.
    env.current_step = env.total_steps - 2

    # log today's predictions for later drift resolution (PHASE2_IMPLEMENTATION_AGENDA.md §4a) --
    # independent of trading logic and must never break it, hence the broad except:
    try:
        pred_price_dict = env.compute_predicted_prices()  # NOT env.current_potential_estimates -- that
                                                           # silently skips unfillable predictors, which
                                                           # would misattribute rows in a log keyed by preset
        n_logged = log_live_predictions(pred_price_dict, env.predictor_instances,
                                        PREDICTION_TRACKING / "live_predictions.csv")
        # log the count unconditionally -- a silent 0 is exactly how the bug above hid for a week
        chatter(f"Logged {n_logged} live prediction(s) for drift monitoring"
               f"{' (all already logged for this timestamp)' if n_logged == 0 else ''}.")
    except Exception as e:
        chatter(f"Prediction logging failed: {e!r}")
    try:   # ADR-0019 B: c1/c2 are no longer in the env; their predictions are still logged as a shadow record
        n_shadow = log_shadow_predictions()
        if n_shadow: chatter(f"Logged {n_shadow} shadow prediction(s) ({', '.join(_shadow_presets())}).")
    except Exception as e:
        chatter(f"Shadow prediction logging failed: {e!r}")

    # scrape data from wikifolio
    half_execution = False
    try:
        wf_cash, wf_value, wf_shares_p_isin, wf_price_p_isin = update_env_from_scrape(add_missing_isins=add_missing_isins)
        for isin, shares in wf_shares_p_isin.items():  # every run, not only on the first sighting
            if shares and isin not in env.product_set.by_isin:
                chatter(f"[UNMANAGED HOLDING] {isin}: not in product set, excluded from exposure cap. Manage manually.")
        chatter("Hey! I just fetched wikifolio's statistics and today's price data. ")
        try:  # snapshot the REAL scraped position, not env's internal simulated bookkeeping --
              # monitoring must never break trading, hence the broad except:
            log_portfolio_snapshot(wf_cash, wf_value, wf_shares_p_isin)
        except Exception as e:
            chatter(f"Portfolio snapshot logging failed: {e!r}")
    except (urllib3.exceptions.HTTPError, selenium.common.WebDriverException):   # HTTPError covers MaxRetryError (hung chromedriver GET/DELETE: 4 x 60 s) and ReadTimeoutError
        chatter("Failed to fetch data from wikifolio.com...")
        half_execution = True

    # status message:
    chatter("Now inferring today's predictions.")
    chatter(f"Currently the environment is at {env.current_step_timestamp}.")

    ### production recommendation FIRST (R11b.5): nothing in the research block may delay it
    try:  # the sizing reads prices at the latest bar; the research step below needs the env one bar earlier
        env.current_step = env.total_steps - 1
    except Exception:
        pass
    if half_execution:
        chatter("Since information about cash and holdings is outdated, I cannot derive the respective trades.")
        try:   # the dashboard must say WHY there is no plan today
            log_production_plan(no_data_plan("wikifolio cash/holdings could not be fetched"))
        except Exception as e:
            chatter(f"Production plan logging failed: {e!r}")
    else:
        send_one_x_recommendation(wf_cash, wf_value, wf_shares_p_isin, wf_price_p_isin)

    ### research signal (agent) afterwards; a failure here is tagged and cannot affect the recommendation already sent
    env.current_step = env.total_steps - 2
    try:
        run_research_signal()
    except Exception as e:
        import traceback
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        chatter(f"[RESEARCH SIGNAL FAILED] {e!r} -- the 1x recommendation above is unaffected.")
        try:
            env.current_step = env.total_steps - 1
        except Exception:
            pass
    chatter(f"Now the environment is at {env.current_step_timestamp}.")


def tell_time():
    chatter(f"It is {datetime.now().hour}.{datetime.now().minute} and this is a test")


# change predictors to be included:
def toggle_b1_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'b1' in current_presets: current_presets.remove('b1'); chatter("Will not be included anymore.")
    else: current_presets.append('b1'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)
def toggle_b2_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'b2' in current_presets: current_presets.remove('b2'); chatter("Will not be included anymore.")
    else: current_presets.append('b2'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)
def toggle_c1_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'c1' in current_presets: current_presets.remove('c1'); chatter("Will not be included anymore.")
    else: current_presets.append('c1'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)
def toggle_c2_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'c2' in current_presets: current_presets.remove('c2'); chatter("Will not be included anymore.")
    else: current_presets.append('c2'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)
def toggle_d1_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'd1' in current_presets: current_presets.remove('d1'); chatter("Will not be included anymore.")
    else: current_presets.append('d1'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)
def toggle_d2_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'd2' in current_presets: current_presets.remove('d2'); chatter("Will not be included anymore.")
    else: current_presets.append('d2'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)
def toggle_d3_predictor():
    current_presets = env_config_manager.get_as_type('predictors_to_include', 'list')
    if 'd3' in current_presets: current_presets.remove('d3'); chatter("Will not be included anymore.")
    else: current_presets.append('d3'); chatter("Will now be included.")
    env_config_manager.change_entry('predictors_to_include', current_presets)


def update_env_predictors() -> None:
    """
    Updates the environment's predictors based on the specified types.
    """
    # status message:
    chatter("Updating env predictors from:")
    chatter(describe_env_predictors())

    # update:
    preds_to_include = _build_env_predictors()
    env.predictor_instances = preds_to_include

    # status message:
    chatter("to:")
    chatter(describe_env_predictors())
    chatter("Done!")


def log_execution(function):
    """
    Updates the schedule entry line in the diary file for the specified function name.
    If the function name line exists, it replaces it with the new line.
    If not, it appends the new line at the end.

    Parameters
    ----------
    function: callable
        Function to log execution for.

    Returns
    -------
    None
    """
    # current time and function name:
    now = datetime.now()
    schedule_diary_manager.change_entry(function.__name__, [now.day, now.weekday(), now.hour, now.minute])


###################### WORKFLOW DEFINITION ######################
# day (of month), weekday, hour, minute
function_schedule = {
    predict_and_trade: [None, [0, 1, 2, 3, 4], 16, 59],
    # 45min after relevant prices: 15min delayed prices + 30min to prevent errors

    update_portfolio: [None, [0, 1, 2, 3, 4], 16, 15],  # update portfolio details to prepare prediction

    # 10min before update_portfolio -- fills any leverage-bucket gap using YESTERDAY's product_set
    # (today's update_portfolio hasn't rebuilt it yet), so a freshly-added ISIN still gets picked up
    # by THAT SAME day's update_portfolio/predict_and_trade scrapes (2026-08-03):
    ensure_leverage_coverage: [None, [0, 1, 2, 3, 4], 16, 5],

    # Times below are spaced so nothing can collide with predict_and_trade (16:59, runs ~15min).
    # The scheduler is single-threaded and dispatches one function per tick: while predict_and_trade
    # blocks, any slot that falls inside its runtime is simply MISSED (check_schedule only fires on an
    # exact minute match). back_test_predictors and parametrize_predictors were both at 17:00 and were
    # therefore silently skipped on every day they coincided with a trading day (2026-08-16).
    fine_tune_predictors: [None, 0, 18, 30],      # Mon, after close + after predict_and_trade
    back_test_predictors: [[8, 22], None, 19, 0],
    parametrize_predictors: [15, None, 20, 0],
    # tell_time disabled (2026-07-29, user request) -- was a periodic "it is X.Y and this is a test"
    # notification twice daily; function itself is kept (still reachable manually if ever needed), just
    # no longer scheduled.

    # 1st Saturday of the month, 12:00 -- hours before fine_tune_predictors (Mon 17:54), clear of other
    # Saturday jobs (PHASE2_IMPLEMENTATION_AGENDA.md §4c):
    monitor_drift: [[1, 2, 3, 4, 5, 6, 7], 5, 12, 0],

    snapshot_wikifolio: [None, [0, 1, 2, 3, 4], 17, 35],   # W1: daily read-only record, right after the trade chain
    check_model_staleness: [None, None, 8, 0],   # daily: one alert while checkpoints are older than 30 days
}

# How long after its slot a missed run may still be caught up (FINDINGS_LEDGER.md #75): the Mac
# sleeps through slots, and a long-running function blocks the single-threaded scheduler. Absent
# entries keep the old exact-minute behaviour.
# Pre-trade chain: a step may START up to 16:45, and update_portfolio / ensure_leverage_coverage each stop
# their scraping at an absolute deadline of min(start + 35 min, 16:50) (`pretrade_deadline`). That bounds
# the page-level work, not a navigation already in flight (up to 3 x 30 s), so the chain is *designed* to hand
# over before 16:59 but not guaranteed to: ensure_leverage_coverage and update_portfolio run one after the
# other in the single-threaded scheduler and a slot that falls inside another function's runtime is queued,
# not skipped. (The earlier comment here claimed the chain "never delays a timely recommendation"; that was
# not true, and is corrected here, reviewer R2 2026-11-22.)
# predict_and_trade: 90 minutes (16:59 -> 18:29). Anything dispatched at/after 17:30 (XETRA close) is tagged
# "LATE, after close" (see the scheduler loop), because the recommendation then comes after the XETRA close.
CATCH_UP_WINDOWS = {
    ensure_leverage_coverage: pd.Timedelta(minutes=40).to_pytimedelta(),   # 16:05 -> 16:45
    update_portfolio: pd.Timedelta(minutes=30).to_pytimedelta(),           # 16:15 -> 16:45
    predict_and_trade: pd.Timedelta(minutes=90).to_pytimedelta(),          # 16:59 -> 18:29
    fine_tune_predictors: pd.Timedelta(hours=6).to_pytimedelta(),
    back_test_predictors: pd.Timedelta(hours=6).to_pytimedelta(),
    parametrize_predictors: pd.Timedelta(hours=6).to_pytimedelta(),
    monitor_drift: pd.Timedelta(hours=12).to_pytimedelta(),
    check_model_staleness: pd.Timedelta(hours=12).to_pytimedelta(),
    snapshot_wikifolio: pd.Timedelta(hours=6, minutes=24).to_pytimedelta(),  # 17:35 -> 23:59, same day: never crosses midnight        # daily 08:00 alert, caught up until 20:00
}

def validate_executions(execute_missed_functions: bool = False, verbose=True):
    """
    Compares scheduling information in a diary file to a provided dictionary.

    Notes
    -----
    Expects lines in the diary file to be formatted as: '<key> --- <schedule>'
    Only lines starting with keys in `function_schedule` will be compared.
    """
    chatter("Will check whether all functions have been executed according to schedule...")

    # iterate through function schedule and validate:
    check_result = check_schedule_diary(schedule_diary_manager, function_schedule, verbose, callback=chatter)

    # repeat missed executions:
    if execute_missed_functions:
        for func, missed in check_result.items():
            if missed:
                if func.__name__ != "predict_and_trade":
                    func(); log_execution(func)
                else:
                    print("predict_and_trade won't be repeated because the proposed trades are time-specific.")


request_map = {
    "describe portfolio": describe_portfolio,
    "describe agent": describe_agent,
    "describe open positions": describe_open_positions,
    "describe environment predictors": describe_env_predictors,
    "describe workflows": describe_workflows,
    "describe predictor presets": describe_predictor_presets,
    "describe best predictors": describe_best_predictors,
    "describe best backtests": describe_best_backtests,
    "describe predictors to include": describe_predictors_to_include,
    "describe intraday status": describe_intraday_status,
    "describe scrape status": describe_scrape_status,
    "describe drift status": describe_drift_status,
    "do update environment": update_env_from_scrape,
    "do update environment predictors": update_env_predictors,
    "do step environment": predict_and_trade,
    "do update portfolio": update_portfolio,
    "do ensure leverage coverage": ensure_leverage_coverage,
    # "do finetuning": fine_tune_predictors,  # shadow out computationally expensive steps that are also scheduled
    #"do backtesting": back_test_predictors,
    #"do parametrisation": parametrize_predictors,
    "do validate executions": validate_executions,
    "do toggle b1": toggle_b1_predictor,
    "do toggle b2": toggle_b2_predictor,
    "do toggle c1": toggle_c1_predictor,
    "do toggle c2": toggle_c2_predictor,
    "do toggle d1": toggle_d1_predictor,
    "do toggle d2": toggle_d2_predictor,
    "do toggle d3": toggle_d3_predictor,
}

###################### PROCESS DEFINITIONS ######################
def responsive_workflow_process(shared_input_str: multiprocessing.Array, shared_output_str: multiprocessing.Array,
                                input_lock: multiprocessing.Lock, output_lock: multiprocessing.Lock,
                                chatbot_input_event: multiprocessing.Event, response_ready_event: multiprocessing.Event):
    """
    Continuously handle scheduled task execution and process chatbot input/output through shared memory in a multiprocess environment.

    This function operates an infinite loop that checks and executes scheduled tasks, listens for chatbot input signals,
    processes the input by matching to predefined mapped functions or responses, and writes the responses back to shared memory with proper synchronization.
    Events and locks ensure inter-process communication is thread-safe.

    Parameters
    ----------
    shared_input_str : multiprocessing.Array
        Shared byte array containing input string data from chatbot interface.

    shared_output_str : multiprocessing.Array
        Shared byte array for placing chatbot output responses.

    input_lock : multiprocessing.Lock
        Lock used to synchronize reading from shared_input_str.

    output_lock : multiprocessing.Lock
        Lock used to synchronize writing to shared_output_str.

    chatbot_input_event : multiprocessing.Event
        Event indicating when new chatbot input data is available.

    response_ready_event : multiprocessing.Event
        Event indicating when chatbot response data is ready.

    Returns
    -------
    None

    Notes
    -----
    - Scheduled tasks execute based on timing criteria (day, weekday, hour, minute) without repeating multiple times per scheduled moment.
    - Chatbot input triggers processing against a request map to dispatch associated functions or provide predefined responses.
    - Shared memory strings are padded with null bytes for consistent memory size and safe inter-process sharing.
    """
    # prepare scheduler
    verify_schedule(function_schedule)
    was_executed = [False] * len(function_schedule.keys())  # bools to prevent multiple execution
    slot_ledger = SlotRunLedger(SLOT_LEDGER_FILE, function_schedule,
                                alert=lambda text: chatter(f"Scheduler warning: {text}"))

    # First message after every (re)start: what changed in behaviour, so a restart is never silent
    # (reviewer R2 item 3, Paul-approved cap 2 per ADR-0014). A failure here must not stop the scheduler.
    try:
        chatter(f"Workflow started. Recommendation: {PRODUCTION_STRATEGY} (ADR-0016). The LSTM agent runs as a research "
                f"signal only (cap {env.max_direction_exposure:g}, FINDINGS_LEDGER.md #74). "
                f"{describe_ensemble(SEED_ENSEMBLE_SIZES, SEED_ENSEMBLE_N)}.")
    except Exception as e:
        print(f"startup message failed: {e!r}", file=sys.stderr, flush=True)

    # prepare chatbot:
    last_chatbot_input = ""
    last_poll_error = None

    # run while loop:
    while True:
        #### SCHEDULER ####
        # The ledger mark/write happens INSIDE check_schedule_with_catchup, so it sits inside this try too:
        # an unexpected error there must cost one poll, not the scheduler process (reviewer R2 item 2).
        try:
            execute, func, was_executed, slot = check_schedule_with_catchup(
                function_schedule, was_executed, slot_ledger, CATCH_UP_WINDOWS)
            last_poll_error = None
        except Exception as e:
            # Alert ONCE per distinct error (the loop polls every second; reviewer R2b), and fall through
            # to the chatbot answerer below instead of `continue`-ing past it.
            execute, func, slot = False, None, None
            if repr(e) != last_poll_error:
                last_poll_error = repr(e)
                chatter(f"Scheduler check raised {e!r} -- skipping polls until it clears.")
        late_tag = ""
        if execute and slot is not None and datetime.now() - slot > pd.Timedelta(minutes=1):
            now_ = datetime.now()
            chatter(f"Catching up missed slot: {func.__name__} was due {slot:%H:%M}, running now "
                   f"({now_:%H:%M}).")
            if func is predict_and_trade and is_late_run(now_):
                late_tag = "LATE, after close"
        if execute:
            # A single scheduled function's unhandled exception used to kill this entire process --
            # confirmed live 2026-07-29: a KeyError deep in update_portfolio's certificate pricing
            # propagated all the way up through multiprocessing._bootstrap and terminated
            # WorkflowProcess outright, silently taking every future scheduled trigger (including that
            # day's predict_and_trade) down with it, with no supervisor to notice or restart it. One
            # bad function must never be able to do that again.
            chatter.message_tags['late'] = late_tag      # on every message of this run, cleared after
            try:
                func(); log_execution(func)
            except Exception as e:
                chatter(f"Scheduled function {func.__name__!r} raised {e!r} -- skipped, scheduler continues.")
            finally:
                chatter.message_tags['late'] = ""

        #### CHATBOT ANSWERER ####
        ##### at each iteration, check whether the connected chatbot process needs to read out information:
        if chatbot_input_event.is_set():
            # read out shared_input_str value and remove 0-byte-padding
            with input_lock:
                input_str = shared_input_str.value.rstrip(b"\x00").decode("utf-8")

            # compare mapping:
            last_chatbot_input, execute_func, describe_func, output_str = check_request_mapping(request_map, input_str, last_chatbot_input)

            # execute request:
            try:
                if describe_func is not None: output = describe_func()
                elif execute_func is not None: execute_func(); output = 'Done!'; log_execution(execute_func)
                elif output_str is not None: output = output_str
                else: output = 'Done!'
            except Exception as e:
                # same reasoning as the scheduler's try/except above (2026-07-29) -- a manually
                # triggered chatbot command must not be able to kill the whole process either
                # (found 2026-08-03 while auditing the scheduler loop for an unrelated CPU issue).
                output = f"Error: {e!r}"
                chatter(f"Chatbot-triggered command {input_str!r} raised {e!r} -- scheduler continues.")

            # write in shared memory (properly encoded to bytes)
            max_length = len(shared_output_str)  # Determine the maximum length
            truncated_output = output[:max_length]  # prepare overflow
            with output_lock:
                shared_output_str.value = truncated_output.encode("utf-8").ljust(max_length, b'\x00')

            # send event trigger to continue other process:
            response_ready_event.set()
            chatbot_input_event.clear()  # clear input event
            with input_lock:
                shared_input_str.value = b"\x00" * max_length  # clear output str

        # This loop had no sleep at all -- found 2026-08-03 while investigating why a day's scheduled
        # triggers appeared not to have fired: the process was permanently at ~100% CPU on one core,
        # spinning through check_schedule()/chatbot_input_event.is_set() as fast as physically possible,
        # forever (confirmed via a stack sample showing constant sem_trywait/sem_post churn with no
        # actual business-logic frames). check_schedule only needs minute-level resolution, so a short
        # sleep costs nothing in responsiveness while eliminating a needlessly pegged CPU core.
        time.sleep(1)


def responsive_chatbot_process(shared_input_str: multiprocessing.Array, shared_output_str: multiprocessing.Array,
                               input_lock: multiprocessing.Lock, output_lock: multiprocessing.Lock,
                               chatbot_input_event: multiprocessing.Event, response_ready_event: multiprocessing.Event):
    """
    Start a Flask app providing a chatbot interface that interacts through shared memory for input and output.

    This function initializes a Flask app with a custom response function that communicates with another process
    via shared memory buffers and synchronization primitives (locks and events). It listens for input strings
    from the shared input buffer, signals the other process to process the input, waits for the response,
    and then returns it.

    Parameters
    ----------
    shared_input_str : multiprocessing.Array
        Shared byte array for input string to the chatbot, used for inter-process communication.

    shared_output_str : multiprocessing.Array
        Shared byte array for output string from the chatbot, used for inter-process communication.

    input_lock : multiprocessing.Lock
        Lock object to synchronize access to the shared_input_str.

    output_lock : multiprocessing.Lock
        Lock object to synchronize access to the shared_output_str.

    chatbot_input_event : multiprocessing.Event
        Event to signal that new chatbot input has been placed in shared memory.

    response_ready_event : multiprocessing.Event
        Event to signal that a chatbot response is ready in shared memory.

    Returns
    -------
    None
    """
    print("Don't forget to turn on ngrok terminal process via\nngrok http 8000 --domain prompt-crayfish-cunning.ngrok-free.app")
    chatter.test_connection()
    print("Also, it is recommended to reply once to the chatbot template message, in case the number isn't verified anymore.")

    # initialise app:
    app = create_app()
    logging.info("Flask app started")

    # important! provide custom response logic via callable function:
    def chatbot_request(input_str):
        """ This function safes the input_str in shared memory, waits for the other process to trigger an event, and then returns the output_str."""
        # Truncate input_str to fit shared_input_str size to avoid overflow
        max_length = len(shared_input_str)  # Determine the maximum length
        truncated_input = input_str[:max_length]

        # trigger listening of other process:
        with output_lock:
            shared_output_str.value = b"\x00" * max_length  # clear output str
        chatbot_input_event.set()

        # amend shared_input_str to fill entire space allocated for shared_input_str and pads it with zero bytes
        with input_lock:
            shared_input_str.value = truncated_input.encode("utf-8").ljust(max_length, b'\x00')

        # retrieve output and again stripping it of the 0-byte-padding:
        response_ready_event.wait()  # wait for response event
        with output_lock:
            output = shared_output_str.value.rstrip(b'\x00').decode("utf-8")

        response_ready_event.clear()  # clear response event
        return output

    app.config["CUSTOM_RESPONSE_FUNCTION"] = chatbot_request

    # run app (loop)
    app.run(host="0.0.0.0", port=8000)


###################### PROCESS EXECUTION ######################
if __name__ == "__main__":
    #can the initialise shared memory for inter-process communication:
    fsm = FortifiedSharedMemory(str_len=3000)

    # define processes:
    p1 = multiprocessing.Process(
        target=responsive_workflow_process,
        args=(
            fsm.shared_input_str, fsm.shared_output_str,  # shared memory
            fsm.input_lock, fsm.output_lock,  # locks
            fsm.chatbot_input_event, fsm.response_ready_event  # events
        ), name="WorkflowProcess")
    p2 = multiprocessing.Process(
        target=responsive_chatbot_process,
        args=(
            fsm.shared_input_str, fsm.shared_output_str,
            fsm.input_lock, fsm.output_lock,
            fsm.chatbot_input_event, fsm.response_ready_event
        ), name="ChatbotProcess")

    # start processes:
    try:
        p1.start()
        p2.start()

        # Wait for processes with timeout
        p1.join()  #timeout=300)  # 5 minute timeout (unused currently, main script ends anyway)
        p2.join()  #timeout=300)

    except KeyboardInterrupt:
        print("Terminating processes...")
        p1.terminate()
        p2.terminate()
        p1.join()
        p2.join()

    finally:
        # Cleanup if using shared_memory
        print("Cleanup completed")



####### FUNCTION GRAVEYARD #######
"""
# todo: consider changing the structure -> chatbot as separate thread (restricted resources) and scheduler as main
# UNUSED. Unsafe together with the wall-clock caps (R29/R30): webinteraction.quit_open_drivers() quits EVERY open
# wikifolio session, and the scheduler thread here may run a browser job next to the chatbot thread's. Re-check the cap
# and cancel logic (function_decorators.run_with_wall_clock_cap) before ever wiring this process up.
def responsive_separated_workflow_process(shared_input_str, shared_output_str, input_lock, output_lock, chatbot_input_event, response_ready_event):
    ############# SCHEDULER THREAD ##############
    def execute_scheduled_functions():
        '''
        Separate function definition to run the scheduler in another thread.
        '''
        # prepare scheduler:
        verify_schedule(function_schedule)
        was_executed = [False] * len(function_schedule.keys())  # bools to prevent multiple execution

        # run schedule checker
        while True:
            #### SCHEDULER ####
            execute, func, was_executed = check_schedule(function_schedule, was_executed)
            if execute: func()

    # run scheduler in another thread:
    schedule_thread = threading.Thread(target=execute_scheduled_functions,
                                       daemon=True)  # daemon leads to termination of thread if main process terminates
    schedule_thread.start()

    ############# CHATBOT THREAD ##############
    global last_chatbot_input
    last_chatbot_input = ""
    while True:
        ##### at each iteration, check whether the connected chatbot process needs to read out information:
        if chatbot_input_event.is_set():
            # read out shared_input_str value and remove 0-byte-padding
            with input_lock:
                input_str = shared_input_str.value.rstrip(b"\x00").decode("utf-8")

            # compare mapping:
            last_chatbot_input, execute_func, describe_func, output_str = check_request_mapping(request_map, input_str, last_chatbot_input)

            # execute request:
            if describe_func is not None:
                output = describe_func()
            elif execute_func is not None:
                execute_func(); output = 'Done!'
            elif output_str is not None:
                output = output_str

            # write in shared memory (properly encoded to bytes)
            max_length = len(shared_output_str)  # Determine the maximum length
            truncated_output = output[:max_length]  # prepare overflow
            with output_lock:
                shared_output_str.value = truncated_output.encode("utf-8").ljust(max_length, b'\x00')

            # send event trigger to continue other process:
            response_ready_event.set()
            chatbot_input_event.clear()  # clear input event
            with input_lock:
                shared_input_str.value = b"\x00" * max_length  # clear output str
"""