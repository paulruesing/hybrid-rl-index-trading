"""
Read-only loader functions backing the dashboard (DASHBOARD_AGENDA.md §3, §7).

2026-10-24 redesign: this module no longer imports ``src.pipeline`` (``KOCertificateSet``,
``PredictorManager``, ``StockPriceDataManager``). Those imports pulled in PyTorch and the
ETF-era ``StockPriceDataManager`` configuration (which no longer matched production after the
pure-DAX switch, FINDINGS_LEDGER #61) and made the landing page slow. Everything here is plain
pandas over the files the live system already writes:

- ``data/prediction_tracking/*.csv``    -- live predictions, trade log, portfolio snapshots, drift
- ``data/intraday_price_downloads_dax`` -- newest hourly ^GDAXI archive (only Datetime/Close/Volume)
- ``data/portfolios/*Scraped Certificate Set.csv`` -- tradeable certificate universe
- ``data/saved_models/working_dir_pred_manager`` -- checkpoint *filenames* (never loaded)
- ``input/schedule_diary.txt``, ``input/env_configuration.txt`` -- last runs, ensemble config
- ``~/Library/Logs/hybrid_rl_trading/workflow.log`` (tail only) -- scheduled-task failures
- ``data/backtests/**``, ``output/stage_*``, ``FINDINGS_LEDGER.md`` -- research artefacts

Strictly read-only: nothing in ``src/dashboard`` writes a file, opens a network connection, or
triggers any workflow function. Every loader returns ``utils.LoadResult`` and never raises; missing
or iCloud-evicted files become a "Datei nicht verfügbar" message.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.utils import (
    FileUnavailable, LoadResult, dataless_files, file_mtime, newest_file, safe_read_csv, safe_read_text,
)

###################### PATHS (mirror workflow.py's path constants) ######################
_REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = _REPO_ROOT / "data"
OUTPUT = _REPO_ROOT / "output"
INPUT = _REPO_ROOT / "input"
LOG_DIR = Path.home() / "Library" / "Logs" / "hybrid_rl_trading"
WORKFLOW_LOG = LOG_DIR / "workflow.log"

PREDICTION_TRACKING_DIR = DATA / "prediction_tracking"
LIVE_PREDICTIONS_CSV = PREDICTION_TRACKING_DIR / "live_predictions.csv"
PORTFOLIO_SNAPSHOTS_CSV = PREDICTION_TRACKING_DIR / "portfolio_snapshots.csv"
TRADE_LOG_CSV = PREDICTION_TRACKING_DIR / "trade_log.csv"
RESEARCH_SIGNAL_CSV = PREDICTION_TRACKING_DIR / "research_signal_log.csv"
RESEARCH_CUTOVER_JSON = PREDICTION_TRACKING_DIR / "research_signal_cutover.json"
PRODUCTION_PLAN_CSV = PREDICTION_TRACKING_DIR / "production_plan_log.csv"
DRIFT_CHECKS_CSV = PREDICTION_TRACKING_DIR / "drift_checks.csv"

HOURLY_PRICES_DIR = DATA / "intraday_price_downloads_dax"
INTERPOLATED_PRICES_DIR = DATA / "interpolated_prices_dax"
ETF_DAILY_DIR = DATA / "minutely_price_downloads"
BACKFILL_STAGING_DIR = DATA / "intraday_backfill_staging"
INTRADAY_DOWNLOAD_LOG = DATA / "intraday_tracking" / "intraday_download_log.csv"
SCRAPE_RUN_LOG_CSV = DATA / "scrape_tracking" / "scrape_run_log.csv"
PORTFOLIOS_DIR = DATA / "portfolios"

WORKING_DIR_PREDICTORS = DATA / "saved_models" / "working_dir_pred_manager"
PREDICTION_PLOTS_DIR = OUTPUT / "prediction_plots"

SCHEDULE_DIARY = INPUT / "schedule_diary.txt"
ENV_CONFIGURATION = INPUT / "env_configuration.txt"

SAVED_BACKTESTS_DIR = DATA / "backtests"
BENCHMARK_63_DIR = SAVED_BACKTESTS_DIR / "2026-10-11 pure_dax_agent_benchmark"
STAGE_B_SWEEPS_DIR = OUTPUT / "stage_b_sweeps"
STAGE_C_WALK_FORWARD_DIR = OUTPUT / "stage_c_walk_forward"
FINDINGS_LEDGER = _REPO_ROOT / "FINDINGS_LEDGER.md"

# The predictor manager only loads checkpoints younger than this (workflow.py: not_older_than_n_days=30).
CHECKPOINT_LOADING_CUTOFF_DAYS = 30

# PredictorManager.preset_type_dict (src/pipeline/predictors.py) -- (sampling rate min, RW, FH).
# Duplicated rather than imported: importing predictors.py pulls in PyTorch (slow landing page).
PRESETS = {
    "b1": (60, 42, 14), "b2": (60, 70, 14),
    "c1": (840, 15, 3), "c2": (840, 40, 5),
    "d1": (4200, 16, 2), "d2": (4200, 24, 3), "d3": (4200, 48, 6),
}
PRESET_HORIZON_DE = {
    "b1": "14 Std.", "b2": "14 Std.", "c1": "3 Handelstage", "c2": "5 Handelstage",
    "d1": "2 Wochen", "d2": "3 Wochen", "d3": "6 Wochen",
}
PRESET_ORDER = list(PRESETS)

# Agent action space (RLTradingEnv defaults: leverage_categories=(1..5), no open category).
LEVERAGE_BUCKETS = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0)]


def _fail(message: str, data=None, error: Optional[str] = None) -> LoadResult:
    return LoadResult(ok=False, data=pd.DataFrame() if data is None else data, message=message, error=error)


###################### Configuration / scheduler ######################
def _research_split(configured: list) -> tuple:
    """
    (research presets, shadow presets, source). ADR-0019 B: from ``research_signal_cutover.json`` if it exists, else from the newest
    non-blank ``presets`` cell of research_signal_log.csv, else (before the cutover) the configured presets with no shadow.
    """
    try:
        j = json.loads(safe_read_text(RESEARCH_CUTOVER_JSON))
        return [p.lower() for p in j["research_presets"]], [p.lower() for p in j.get("shadow_presets", [])], "marker"
    except Exception:
        pass
    try:
        df = safe_read_csv(RESEARCH_SIGNAL_CSV, dtype=str, keep_default_na=False)
        cells = [c for c in df["presets"].tolist() if c] if "presets" in df.columns else []
        if cells:
            research = [p.lower() for p in cells[-1].split("+") if p]
            return research, [p for p in configured if p not in research], "log"
    except Exception:
        pass
    return list(configured), [], "config"


@st.cache_data(ttl=60)
def load_ensemble_config() -> LoadResult:
    """``input/env_configuration.txt``: which presets feed the live ensemble, and the thresholds."""
    try:
        text = safe_read_text(ENV_CONFIGURATION)
        cfg = {}
        for line in text.splitlines():
            if "---" in line:
                key, val = [s.strip() for s in line.split("---", 1)]
                cfg[key] = [v.strip() for v in val.split(",") if v.strip()]
        presets = [p.lower() for p in cfg.get("predictors_to_include", [])]
        research, shadow, source = _research_split(presets)      # ADR-0019 B: the config still lists c1, c2; the signal does not
        return LoadResult(ok=True, data={"presets": research, "shadow": shadow, "split_source": source,
                                         "configured": presets, "potential_steps": cfg.get("potential_steps", [])},
                          message=f"Ensemble: {', '.join(research)}" + (f" (Schatten: {', '.join(shadow)})" if shadow else ""),
                          source_path=ENV_CONFIGURATION,
                          mtime=file_mtime(ENV_CONFIGURATION))
    except FileUnavailable as e:
        return _fail(str(e), data={"presets": [], "potential_steps": []})
    except Exception as e:
        return _fail("Konfiguration nicht lesbar.", data={"presets": [], "potential_steps": []}, error=str(e))


def _reconstruct_diary_timestamp(day: int, weekday: int, hour: int, minute: int,
                                 now: datetime, not_after: Optional[datetime] = None) -> Optional[pd.Timestamp]:
    """
    ``schedule_diary.txt`` stores only (day of month, weekday, hour, minute) -- no month or year
    (workflow.py ``log_execution``). The most recent calendar date <= now (and <= the diary's own
    mtime, which can't predate any entry) with that day-of-month AND weekday is the only consistent
    reading; such (day, weekday) pairs recur only every few months, so this is unambiguous in practice.
    """
    limit = min(now, not_after) if not_after is not None else now
    d = limit.date()
    for _ in range(800):
        if d.day == day and d.weekday() == weekday:
            ts = datetime(d.year, d.month, d.day, hour, minute)
            if ts <= limit + timedelta(minutes=1):
                return pd.Timestamp(ts)
        d -= timedelta(days=1)
    return None


@st.cache_data(ttl=60)
def load_schedule_diary() -> LoadResult:
    """Last *successful* run per scheduled function (log_execution only fires after success)."""
    try:
        text = safe_read_text(SCHEDULE_DIARY)
        mtime = file_mtime(SCHEDULE_DIARY)
        now = datetime.now()
        rows = []
        for line in text.splitlines():
            if "---" not in line:
                continue
            name, vals = [s.strip() for s in line.split("---", 1)]
            try:
                day, weekday, hour, minute = [int(v) for v in vals.split(",")]
            except ValueError:
                continue
            ts = _reconstruct_diary_timestamp(day, weekday, hour, minute, now,
                                              not_after=mtime.to_pydatetime() if mtime is not None else None)
            rows.append({"function": name, "last_success": ts})
        df = pd.DataFrame(rows, columns=["function", "last_success"])
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Einträge", source_path=SCHEDULE_DIARY,
                          mtime=mtime)
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("Zeitplan-Tagebuch nicht lesbar.", error=str(e))


_FAIL_RE = re.compile(r"Scheduled function '(\w+)' raised (.*?) -- skipped")
_TG_DATE_RE = re.compile(r'"date":(\d{9,11})')
_LOG_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


@st.cache_data(ttl=60)
def load_workflow_failures(tail_bytes: int = 2_000_000) -> LoadResult:
    """
    Scheduled-task failures from the tail of workflow.log. The failure line itself has no
    timestamp; the Telegram API response that follows it carries the send time as a unix
    ``"date"`` field, which is used as the failure time (falls back to the nearest preceding
    timestamped log line).
    """
    try:
        text = safe_read_text(WORKFLOW_LOG, tail_bytes=tail_bytes)
        lines = text.splitlines()
        rows, last_ts = [], None
        for i, line in enumerate(lines):
            m_ts = _LOG_TS_RE.match(line)
            if m_ts:
                last_ts = pd.Timestamp(m_ts.group(1))
            if not line.startswith("Sending message: Scheduled function"):
                continue
            m = _FAIL_RE.search(line)
            if not m:
                continue
            ts = None
            for nxt in lines[i + 1:i + 8]:
                m_d = _TG_DATE_RE.search(nxt)
                if m_d:
                    ts = pd.Timestamp.fromtimestamp(int(m_d.group(1)))
                    break
            rows.append({"timestamp": ts if ts is not None else last_ts, "function": m.group(1),
                         "error": m.group(2)})
        df = pd.DataFrame(rows, columns=["timestamp", "function", "error"])
        return LoadResult(ok=True, data=df, message=f"{len(df)} Fehlermeldungen im Log-Ende",
                          source_path=WORKFLOW_LOG, mtime=file_mtime(WORKFLOW_LOG))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("workflow.log nicht lesbar.", error=str(e))


def explain_error(error: str) -> str:
    """Plain-German gloss for the recurring error types."""
    if "Resource deadlock avoided" in error or "OSError(11" in error:
        return "iCloud-Datei nicht lokal verfügbar (OSError 11)"
    if "TimeoutError" in error and "Locator" in error:
        return "Web-Scraping: Element nicht gefunden (Timeout)"
    if "yfinance" in error.lower() or "empty" in error.lower():
        return "Kursdownload lieferte keine Daten"
    return error[:140]


@st.cache_data(ttl=30)
def scheduler_process() -> LoadResult:
    """Is a ``workflow.py`` process running on this Mac? (psutil, read-only process listing)."""
    try:
        import psutil
        for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
            cmd = proc.info.get("cmdline") or []
            if any(c.endswith("workflow.py") for c in cmd) and any("python" in c for c in cmd[:1]):
                return LoadResult(ok=True, data={"alive": True, "pid": proc.info["pid"],
                                                 "started": pd.Timestamp.fromtimestamp(proc.info["create_time"])},
                                  message="läuft")
        return LoadResult(ok=True, data={"alive": False, "pid": None, "started": None}, message="läuft nicht")
    except Exception as e:
        return _fail("Prozessliste nicht lesbar.", data={"alive": None, "pid": None, "started": None}, error=str(e))


@st.cache_data(ttl=120)
def scan_evicted_files() -> LoadResult:
    """iCloud-evicted (dataless) files the live run needs: all of input/, tracking logs, newest prices."""
    try:
        groups = {
            "input/": [p for p in INPUT.glob("*") if p.is_file()],
            "data/prediction_tracking/": [p for p in PREDICTION_TRACKING_DIR.glob("*.csv")],
            "Kursdaten (neueste)": [p for p in [newest_file(HOURLY_PRICES_DIR), newest_file(ETF_DAILY_DIR)]
                                    + sorted(INTERPOLATED_PRICES_DIR.glob("*.csv"), key=lambda p: p.name)[-8:]
                                    if p is not None],
            "Modelle": list(WORKING_DIR_PREDICTORS.glob("**/*.pt")),
            "Zertifikate (neueste)": [p for p in [newest_file(PORTFOLIOS_DIR, contains="Scraped")] if p is not None],
        }
        result = {g: [p.name for p in dataless_files(paths)] for g, paths in groups.items()}
        result["_checked"] = {g: len(paths) for g, paths in groups.items()}
        n = sum(len(v) for k, v in result.items() if not k.startswith("_"))
        return LoadResult(ok=True, data=result, message=f"{n} ausgelagerte Datei(en)")
    except Exception as e:
        return _fail("iCloud-Prüfung fehlgeschlagen.", data={}, error=str(e))


###################### Prices ######################
@st.cache_data(ttl=300)
def load_hourly_prices() -> LoadResult:
    """Newest hourly ^GDAXI archive (the env's price source since #61) -- Datetime/Close/Volume only."""
    path = newest_file(HOURLY_PRICES_DIR, contains="GDAXI")
    if path is None:
        return _fail(f"Kein ^GDAXI-Kursarchiv in {HOURLY_PRICES_DIR.name}/ gefunden.")
    try:
        df = safe_read_csv(path, usecols=["Datetime", "Close", "Volume"])
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
        df = (df.dropna(subset=["Datetime", "Close"]).drop_duplicates("Datetime", keep="last")
              .sort_values("Datetime").set_index("Datetime"))
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Stundenkurse aus {path.name}",
                          source_path=path, mtime=file_mtime(path))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("Kursarchiv nicht lesbar.", error=str(e))


def daily_close(hourly: pd.DataFrame) -> pd.Series:
    """Last hourly close of each trading day."""
    return hourly["Close"].groupby(hourly.index.normalize()).last()


###################### Live tracking logs (written by predict_and_trade) ######################
@st.cache_data(ttl=60)
def load_live_predictions() -> LoadResult:
    try:
        df = safe_read_csv(LIVE_PREDICTIONS_CSV, parse_dates=["prediction_timestamp", "target_timestamp"])
        if df.empty:
            return _fail("live_predictions.csv ist leer.")
        df["resolved"] = df["resolved"].astype(str).str.lower().eq("true")
        df["hit"] = df["hit"].astype(str).str.lower().eq("true")  # only meaningful where resolved
        # Price source: the pre-#61 ETF proxy trades around 40-50, the pure DAX index around 25,000.
        df["source"] = np.where(df["reference_price"] > 1000, "DAX", "ETF-Proxy")
        df["predicted_change"] = df["predicted_ratio"] - 1.0
        return LoadResult(ok=True, data=df.sort_values("prediction_timestamp"),
                          message=f"{len(df)} geloggte Vorhersagen", source_path=LIVE_PREDICTIONS_CSV,
                          mtime=file_mtime(LIVE_PREDICTIONS_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("live_predictions.csv nicht lesbar.", error=str(e))


@st.cache_data(ttl=60)
def load_trade_log() -> LoadResult:
    try:
        df = safe_read_csv(TRADE_LOG_CSV)
        if df.empty:
            return _fail("trade_log.csv ist leer.")
        df["timestamp"] = pd.to_datetime(df["recommendation_timestamp"], format="%Y-%m-%d %H_%M_%S", errors="coerce")
        df["completed"] = df["completed"].astype(str).str.lower().eq("true")
        return LoadResult(ok=True, data=df.sort_values("timestamp"), message=f"{len(df)} Empfehlungen",
                          source_path=TRADE_LOG_CSV, mtime=file_mtime(TRADE_LOG_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("trade_log.csv nicht lesbar.", error=str(e))


@st.cache_data(ttl=60)
def load_production_plan() -> LoadResult:
    """ ADR-0016: one row per run with the 1x-long plan (hold included), strategy column, trades as JSON. """
    try:
        df = safe_read_csv(PRODUCTION_PLAN_CSV)
        if df.empty:
            return _fail("production_plan_log.csv ist leer.")
        df["timestamp"] = pd.to_datetime(df["plan_timestamp"], format="%Y-%m-%d %H_%M_%S", errors="coerce")
        return LoadResult(ok=True, data=df.sort_values("timestamp"), message=f"{len(df)} Pläne",
                          source_path=PRODUCTION_PLAN_CSV, mtime=file_mtime(PRODUCTION_PLAN_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("production_plan_log.csv nicht lesbar.", error=str(e))


@st.cache_data(ttl=60)
def load_research_signal() -> LoadResult:
    """ ADR-0016: the LSTM agent's daily decision, logged as a research signal (not the recommendation). """
    try:
        df = safe_read_csv(RESEARCH_SIGNAL_CSV)
        if df.empty:
            return _fail("research_signal_log.csv ist leer.")
        df["timestamp"] = pd.to_datetime(df["signal_timestamp"], format="%Y-%m-%d %H_%M_%S", errors="coerce")
        return LoadResult(ok=True, data=df.sort_values("timestamp"), message=f"{len(df)} Forschungssignale",
                          source_path=RESEARCH_SIGNAL_CSV, mtime=file_mtime(RESEARCH_SIGNAL_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("research_signal_log.csv nicht lesbar.", error=str(e))


@st.cache_data(ttl=60)
def load_portfolio_snapshots() -> LoadResult:
    try:
        df = safe_read_csv(PORTFOLIO_SNAPSHOTS_CSV, parse_dates=["snapshot_timestamp"])
        if df.empty:
            return _fail("portfolio_snapshots.csv ist leer.")

        def _n_positions(s):
            try:
                return len(json.loads(s)) if isinstance(s, str) and s.strip() else 0
            except Exception:
                return np.nan

        df["n_positions"] = df["holdings_json"].apply(_n_positions)
        return LoadResult(ok=True, data=df.sort_values("snapshot_timestamp"), message=f"{len(df)} Snapshots",
                          source_path=PORTFOLIO_SNAPSHOTS_CSV, mtime=file_mtime(PORTFOLIO_SNAPSHOTS_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("portfolio_snapshots.csv nicht lesbar.", error=str(e))


WIKIFOLIO_SNAPSHOTS_CSV = PORTFOLIOS_DIR / "wikifolio_snapshots.csv"


@st.cache_data(ttl=60)
def load_wikifolio_snapshots() -> LoadResult:
    """ Daily read-only record of the real wikifolio holdings (W1); written by `snapshot_wikifolio` at 17:35. """
    try:
        df = safe_read_csv(WIKIFOLIO_SNAPSHOTS_CSV, parse_dates=["snapshot_timestamp"])
        if df.empty:
            return _fail("wikifolio_snapshots.csv ist leer.")
        return LoadResult(ok=True, data=df.sort_values("snapshot_timestamp"), message=f"{len(df)} Wikifolio-Snapshots",
                          source_path=WIKIFOLIO_SNAPSHOTS_CSV, mtime=file_mtime(WIKIFOLIO_SNAPSHOTS_CSV))
    except FileUnavailable:
        return _fail("Noch keine Wikifolio-Snapshots (der erste entsteht werktags um 17:35).")
    except Exception as e:
        return _fail("wikifolio_snapshots.csv nicht lesbar.", error=str(e))


@st.cache_data(ttl=60)
def load_drift_checks() -> LoadResult:
    try:
        df = safe_read_csv(DRIFT_CHECKS_CSV)
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Drift-Checks",
                          source_path=DRIFT_CHECKS_CSV, mtime=file_mtime(DRIFT_CHECKS_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("drift_checks.csv nicht lesbar.", error=str(e))


###################### Certificate universe ######################
def _latest_base_price(row: pd.Series) -> tuple[float, Optional[pd.Timestamp], float]:
    """
    (base price, its date, drift per day) from a scraped-certificate row. The CSV stores two
    (date, base price) observations plus an optional last-scrape value; the base price drifts
    (financing), so the slope between the two observations is used to extrapolate to "now".
    """
    pts = []
    for d_col, p_col in [("date_base_price_tuple_0", "date_base_price_tuple_1"),
                         ("date_base_price_tuple2_0", "date_base_price_tuple2_1"),
                         ("last_scrape_date", "last_scrape_base_price")]:
        d, p = pd.to_datetime(row.get(d_col), errors="coerce"), pd.to_numeric(row.get(p_col), errors="coerce")
        if pd.notna(d) and pd.notna(p):
            pts.append((d, float(p)))
    if not pts:
        return (np.nan, None, 0.0)
    pts.sort()
    slope = 0.0
    if len(pts) >= 2 and (pts[-1][0] - pts[0][0]).days > 0:
        slope = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]).days
    return (pts[-1][1], pts[-1][0], slope)


def approx_leverage(direction: str, underlying: float, base: float) -> float:
    """KO-certificate leverage = S / |S - B| (long: B < S; short: B > S); NaN if knocked out."""
    if any(pd.isna(v) for v in (underlying, base)):
        return np.nan
    gap = (underlying - base) if direction == "long" else (base - underlying)
    return underlying / gap if gap > 0 else np.nan


@st.cache_data(ttl=300)
def load_certificate_universe(underlying: Optional[float] = None,
                              at: Optional[pd.Timestamp] = None) -> LoadResult:
    """
    Newest "Scraped Certificate Set" CSV plus an approximate current leverage per certificate.

    Approximation (labelled as such in the UI): base price extrapolated linearly from its two
    scraped observations to ``at``; leverage = S/|S-B|. The live system computes the exact value
    via KOCertificateSet.leverage_series; this is for orientation only.
    """
    path = newest_file(PORTFOLIOS_DIR, contains="Scraped Certificate Set")
    if path is None:
        return _fail("Keine 'Scraped Certificate Set'-Datei gefunden.")
    try:
        df = safe_read_csv(path)
        at = pd.Timestamp(at) if at is not None else pd.Timestamp.now()
        bases = df.apply(_latest_base_price, axis=1, result_type="expand")
        df["base_price"], df["base_date"], df["base_drift_per_day"] = bases[0], bases[1], bases[2]
        df["base_now"] = [b + s * max(0, (at - d).days) if d is not None and pd.notna(b) else b
                          for b, d, s in zip(df["base_price"], df["base_date"], df["base_drift_per_day"])]
        df["leverage"] = [approx_leverage(dirn, underlying, b) for dirn, b in zip(df["direction"], df["base_now"])]
        return LoadResult(ok=True, data=df, message=f"{len(df)} Zertifikate aus {path.name}",
                          source_path=path, mtime=file_mtime(path))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("Zertifikatsliste nicht lesbar.", error=str(e))


def leverage_coverage(universe: pd.DataFrame) -> pd.DataFrame:
    """Per (direction, bucket): is there a certificate with approx. leverage inside it?"""
    rows = []
    for direction in ("long", "short"):
        sub = universe[universe["direction"] == direction]
        for lo, hi in LEVERAGE_BUCKETS:
            cand = sub[(sub["leverage"] >= lo) & (sub["leverage"] <= hi)].sort_values("leverage")
            rows.append({"direction": direction, "bucket": f"{lo:g}–{hi:g}x", "n": len(cand),
                         "isin": cand["isin"].iloc[0] if len(cand) else None})
    return pd.DataFrame(rows)


###################### Model checkpoints (filenames only) ######################
_CKPT_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}_\d{2}_\d{2}) (?P<arch>\w+) Model SR(?P<sr>\d+) RW(?P<rw>\d+) "
    r"FH(?P<fh>\d+).*?TrainHR(?P<trainhr>[\d.]+)\s*ValHR(?P<valhr>[\d.]+)\.pt$")


@st.cache_data(ttl=300)
def load_checkpoints() -> LoadResult:
    """Every .pt under working_dir_pred_manager, parsed from its filename (preset, ValHR, date)."""
    try:
        if not WORKING_DIR_PREDICTORS.is_dir():
            return _fail(f"{WORKING_DIR_PREDICTORS} existiert nicht.")
        lookup = {v: k for k, v in PRESETS.items()}
        rows = []
        for p in WORKING_DIR_PREDICTORS.glob("**/*.pt"):
            m = _CKPT_RE.match(p.name)
            if not m:
                continue
            key = (int(m["sr"]), int(m["rw"]), int(m["fh"]))
            rows.append({
                "preset": lookup.get(key, "custom"),
                "architecture": m["arch"],
                "trained": pd.Timestamp(f"{m['date']} {m['time'].replace('_', ':')}"),
                "val_hr": float(m["valhr"].rstrip(".")),
                "train_hr": float(m["trainhr"].rstrip(".")),
                "file": p.name,
                "subdir": str(p.parent.relative_to(WORKING_DIR_PREDICTORS)),
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return _fail("Keine .pt-Checkpoints gefunden.")
        df["age_days"] = (pd.Timestamp.now() - df["trained"]).dt.total_seconds() / 86400
        return LoadResult(ok=True, data=df.sort_values("trained"), message=f"{len(df)} Checkpoints",
                          source_path=WORKING_DIR_PREDICTORS, mtime=df["trained"].max())
    except Exception as e:
        return _fail("Checkpoint-Verzeichnis nicht lesbar.", error=str(e))


@st.cache_data(ttl=120)
def latest_prediction_plot() -> LoadResult:
    path = newest_file(PREDICTION_PLOTS_DIR, pattern="*.png")
    if path is None:
        return _fail("Keine Vorhersage-Grafik gefunden.", data=None)
    return LoadResult(ok=True, data=str(path), message=path.name, source_path=path, mtime=file_mtime(path))


###################### Data coverage ######################
_SPAN_RE = re.compile(r"(\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})")


@st.cache_data(ttl=300)
def hourly_coverage_stats() -> LoadResult:
    """Span, last bar, gaps and zero-volume share for the hourly ^GDAXI archive."""
    res = load_hourly_prices()
    if not res.ok:
        return res
    df = res.data
    idx = df.index
    weekdays = pd.bdate_range(idx.min().normalize(), idx.max().normalize())
    have = set(idx.normalize())
    missing = [d for d in weekdays if d not in have]
    last_year = pd.Timestamp(idx.max()) - pd.Timedelta(days=365)
    diffs = pd.Series(idx[1:] - idx[:-1], index=idx[1:])
    largest = diffs.idxmax() if len(diffs) else None
    vol = df["Volume"]
    recent = df[df.index >= idx.max() - pd.Timedelta(days=90)]["Volume"]
    zero_runs_start = None
    if (vol > 0).any():
        last_nonzero = vol[vol > 0].index.max()
        if last_nonzero < idx.max():
            zero_runs_start = last_nonzero
    return LoadResult(ok=True, data={
        "start": idx.min(), "end": idx.max(), "n_bars": len(df),
        "missing_weekdays_total": len(missing),
        "missing_weekdays_last_year": sum(1 for d in missing if d >= last_year),
        "largest_gap": diffs.max() if len(diffs) else None,
        "largest_gap_end": largest,
        "zero_volume_share": float((vol.fillna(0) == 0).mean()),
        "zero_volume_share_90d": float((recent.fillna(0) == 0).mean()) if len(recent) else np.nan,
        "volume_zero_since": zero_runs_start,
        "file": res.source_path.name,
    }, message=res.message, source_path=res.source_path, mtime=res.mtime)


@st.cache_data(ttl=300)
def interpolated_coverage() -> LoadResult:
    """Newest interpolated file per (series, resolution) -- span parsed from the filename only."""
    try:
        if not INTERPOLATED_PRICES_DIR.is_dir():
            return _fail(f"{INTERPOLATED_PRICES_DIR.name}/ existiert nicht.")
        newest = {}
        for p in INTERPOLATED_PRICES_DIR.glob("*.csv"):
            m = re.search(r"DAX (open|volume) Interpolated Prices at (\w+) from", p.name)
            if not m:
                continue
            key = (m.group(1), m.group(2))
            if key not in newest or p.name > newest[key].name:
                newest[key] = p
        rows = []
        for (series, res), p in newest.items():
            span = _SPAN_RE.search(p.name)
            rows.append({"series": series, "resolution": res, "file": p.name,
                         "start": pd.Timestamp(span.group(1)) if span else pd.NaT,
                         "end": pd.Timestamp(span.group(2)) if span else pd.NaT,
                         "written": file_mtime(p)})
        df = pd.DataFrame(rows)
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Reihen")
    except Exception as e:
        return _fail("Interpolierte Kurse nicht lesbar.", error=str(e))


@st.cache_data(ttl=300)
def other_source_spans() -> LoadResult:
    """Filename-derived spans of the other price sources (no parsing of file contents)."""
    rows = []
    try:
        etf = newest_file(ETF_DAILY_DIR, contains="DAX price data")
        if etf is not None:
            span = _SPAN_RE.search(etf.name)
            rows.append({"source": "ETF-Proxy (Alpha Vantage, Tageskurse)", "file": etf.name,
                         "start": pd.Timestamp(span.group(1)) if span else pd.NaT,
                         "end": pd.Timestamp(span.group(2)) if span else pd.NaT, "written": file_mtime(etf)})
        summary = BACKFILL_STAGING_DIR / "backfill_summary.json"
        if summary.exists():
            try:
                js = json.loads(safe_read_text(summary))
                rows.append({"source": "Dukascopy-Backfill (Staging, stündlich)", "file": summary.name,
                             "start": pd.Timestamp(js.get("start")), "end": pd.Timestamp(js.get("end")),
                             "written": file_mtime(summary)})
            except FileUnavailable:
                pass
        return LoadResult(ok=bool(rows), data=pd.DataFrame(rows), message=f"{len(rows)} Quellen")
    except Exception as e:
        return _fail("Quellen nicht lesbar.", error=str(e))


@st.cache_data(ttl=120)
def load_intraday_download_log() -> LoadResult:
    try:
        df = safe_read_csv(INTRADAY_DOWNLOAD_LOG, parse_dates=["run_timestamp"])
        df["succeeded"] = df["succeeded"].astype(str).str.lower().eq("true")
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Downloads",
                          source_path=INTRADAY_DOWNLOAD_LOG, mtime=file_mtime(INTRADAY_DOWNLOAD_LOG))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("Download-Log nicht lesbar.", error=str(e))


@st.cache_data(ttl=120)
def load_scrape_log() -> LoadResult:
    try:
        df = safe_read_csv(SCRAPE_RUN_LOG_CSV, parse_dates=["run_timestamp"])
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Scrape-Läufe",
                          source_path=SCRAPE_RUN_LOG_CSV, mtime=file_mtime(SCRAPE_RUN_LOG_CSV))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("Scrape-Log nicht lesbar.", error=str(e))


###################### Benchmark #63 ######################
ARM_LABELS = {
    "A_prod_equal": "Agent (Produktion)",
    "B_all7_equal": "Alle 7 Modelle",
    "C_all7_minvar": "Alle 7, Min-Varianz",
    "D1_buyhold_1x": "Buy & Hold 1x",
    "D2_MA_default": "Gleitender Durchschnitt",
    "_index_hodl": "DAX-Index (ohne Kosten)",
}


@st.cache_data(ttl=600)
def load_benchmark_63() -> LoadResult:
    """Arm summaries, paired-bootstrap CIs and significance metadata for both seeds of #63."""
    try:
        if not BENCHMARK_63_DIR.is_dir():
            return _fail(f"{BENCHMARK_63_DIR.name} nicht gefunden.", data={})
        out = {"arms": [], "boot": [], "meta": {}, "monthly": {}}
        for seed in ("seed0", "seed1"):
            d = BENCHMARK_63_DIR / seed
            arms = safe_read_csv(d / "arm_summary.csv", index_col=0)
            arms["seed"] = seed
            out["arms"].append(arms.reset_index().rename(columns={"index": "arm"}))
            boot = safe_read_csv(d / "paired_bootstrap.csv", index_col=0)
            boot["seed"] = seed
            out["boot"].append(boot.reset_index().rename(columns={"index": "comparison"}))
            try:
                out["meta"][seed] = json.loads(safe_read_text(d / "significance.json"))
            except (FileUnavailable, json.JSONDecodeError):
                out["meta"][seed] = {}
            try:
                mon = safe_read_csv(d / "monthly_policy_returns.csv", index_col=0)
                mon.index = pd.to_datetime(mon.index, errors="coerce")
                out["monthly"][seed] = mon
            except FileUnavailable:
                pass
        out["arms"] = pd.concat(out["arms"], ignore_index=True)
        out["boot"] = pd.concat(out["boot"], ignore_index=True)
        return LoadResult(ok=True, data=out, message="Benchmark #63 geladen", source_path=BENCHMARK_63_DIR,
                          mtime=file_mtime(BENCHMARK_63_DIR / "WRITEUP.md"))
    except FileUnavailable as e:
        return _fail(str(e), data={})
    except Exception as e:
        return _fail("Benchmark-Dateien nicht lesbar.", data={}, error=str(e))


###################### Research: ledger, sweeps, legacy backtest DB ######################
def _ledger_status_tag(status: str) -> str:
    """Coarse German status tag from the ledger's free-text Status column (keyword rules, in order)."""
    s = status.lower()
    rules = [
        (("rejected", "informative null", "does not replicate"), "Verworfen / Null-Ergebnis"),
        (("not adopted", "not-adopted", "not yet adopted", "not yet wired", "candidate for adoption"),
         "Validiert, nicht übernommen"),
        (("partially",), "Teilweise übernommen"),
        (("not yet implemented", "not fixed", "no code change", "documented", "deferred", "pending", "open"),
         "Offen"),
        (("adopted", "fixed", "resolved", "removed", "built"), "Übernommen / umgesetzt"),
        (("validated", "confirmed", "measured", "read", "gate", "confirms"), "Gemessen / validiert"),
    ]
    for keys, tag in rules:
        if any(k in s for k in keys):
            return tag
    return "Sonstiges"


def _ledger_area(category: str) -> str:
    c = category.lower()
    if any(k in c for k in ("agent", "ensembl", "backtest", "methodology", "pipeline")):
        return "Agent & Backtests"
    if any(k in c for k in ("infra", "deployment", "process")):
        return "Betrieb & Infrastruktur"
    if "data" in c:
        return "Daten"
    return "Modelle & Training"


@st.cache_data(ttl=300)
def load_findings_ledger() -> LoadResult:
    try:
        text = safe_read_text(FINDINGS_LEDGER)
        rows = []
        for line in text.splitlines():
            if not re.match(r"^\|\s*\d+\s*\|", line):
                continue
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) < 7:
                continue
            if len(parts) > 7:  # a stray '|' inside a cell -- fold the extras into the effect column
                parts = parts[:4] + [" | ".join(parts[4:-2])] + parts[-2:]
            num, date, category, lever, effect, status, source = parts
            cat_main, _, headline = category.partition(" — ")
            date_parsed = pd.to_datetime(re.sub(r"[^\d-]", "", date)[:10], errors="coerce")
            rows.append({"nr": int(num), "date_raw": date, "date": date_parsed, "category": cat_main.strip(),
                         "headline": headline.strip(), "area": _ledger_area(cat_main), "lever": lever, "effect": effect, "status": status,
                         "status_tag": _ledger_status_tag(status), "source": source})
        df = pd.DataFrame(rows).sort_values("nr", ascending=False)
        return LoadResult(ok=not df.empty, data=df, message=f"{len(df)} Einträge", source_path=FINDINGS_LEDGER,
                          mtime=file_mtime(FINDINGS_LEDGER))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("FINDINGS_LEDGER.md nicht lesbar.", error=str(e))


def _concat_csvs(directory: Path, pattern: str, label: str, strip_suffix: str) -> LoadResult:
    if not directory.is_dir():
        return _fail(f"{directory.name}/ existiert nicht.")
    files = sorted(directory.glob(pattern))
    frames, failed = [], []
    for f in files:
        try:
            df = safe_read_csv(f)
        except Exception as e:
            failed.append(f.name)
            continue
        df.insert(0, label, f.name[:-len(strip_suffix)] if f.name.endswith(strip_suffix) else f.stem)
        frames.append(df)
    if not frames:
        return _fail("Keine lesbaren Dateien.")
    msg = f"{len(frames)} Läufe" + (f" ({len(failed)} nicht lesbar)" if failed else "")
    return LoadResult(ok=True, data=pd.concat(frames, ignore_index=True, sort=False), message=msg,
                      source_path=directory, mtime=max((file_mtime(f) for f in files), default=None))


@st.cache_data(ttl=300)
def load_stage_b_sweeps() -> LoadResult:
    return _concat_csvs(STAGE_B_SWEEPS_DIR, "*.csv", "Sweep-Lauf", ".csv")


@st.cache_data(ttl=300)
def load_stage_c_summaries() -> LoadResult:
    return _concat_csvs(STAGE_C_WALK_FORWARD_DIR, "*summary.csv", "Validierungslauf", "_summary.csv")


@st.cache_data(ttl=600)
def load_backtest_database() -> LoadResult:
    """Newest legacy 'Backtest Database' CSV (pre-#61, ETF era), deduplicated."""
    path = newest_file(SAVED_BACKTESTS_DIR, contains="Backtest Database")
    if path is None:
        return _fail("Keine Backtest-Database-Datei gefunden.")
    try:
        df = safe_read_csv(path).drop_duplicates(keep="first")
        return LoadResult(ok=True, data=df, message=f"{len(df)} Zeilen aus {path.name}", source_path=path,
                          mtime=file_mtime(path))
    except FileUnavailable as e:
        return _fail(str(e))
    except Exception as e:
        return _fail("Backtest-Database nicht lesbar.", error=str(e))
