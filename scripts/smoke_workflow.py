"""
Smoke run of the REAL src/workflow.py before a restart (DEPLOY_RUNBOOK.md; reviewer R2b, 2026-11-22).

Everything happens in a throwaway root, so nothing live can be touched or sent:
  - code: a copy of this checkout's `src/` (so it tests the branch being deployed);
  - data/input/private: copies of the live data directories, with FAKE credentials (fake Telegram token and
    chat id, fake Alpha Vantage key, fake wikifolio login); `postgres.env` is copied, so price reads go to the
    local Postgres READ-ONLY (the only live thing touched; nothing here writes to it: `data_manager.update` is stubbed);
  - network: `requests.post/get` replaced by a recorder (every "Telegram message" is captured, none sent);
    `login_to_wikifolio` raises during import and is stubbed during (c); `data_manager.update` is a no-op.

Steps (exit code 0 only if every check passes):
  (a) import src.workflow with cwd=<root>/src: no startup hold, c1/c2/d1/d2/d3 loaded, the STALE tag matches the
      checkpoint ages, env.max_direction_exposure == 2.0;
  (b) run `responsive_workflow_process` for 60 s: first message is "Workflow started. Recommendation: 1x long ...", no traceback,
      the slot ledger is seeded; then `check_schedule_with_catchup` at Mon 08:00 / 16:05 / 16:15 / 16:59 / 17:35 / 18:30 with the
      real schedule dispatches each expected function exactly once; `log_execution(check_model_staleness)` works;
  (d) W1: `snapshot_wikifolio()` with the scraper stubbed writes a row and closes the browser; the Performance page
      (headless Streamlit AppTest) renders the 'Empfohlen vs. tatsächlich gehalten' card from synthetic snapshots.
  (c) `predict_and_trade()` once, wikifolio scraping stubbed with the latest portfolio_snapshots row: no exception,
      "[DEVELOPMENT]" in the messages; any trim/sell orders are printed.

Usage:  python scripts/smoke_workflow.py --live-root <checkout holding data/ input/ private/> [--keep]
Limits: (c) runs on whatever price data the live Postgres/CSV hold (stale data is reported, not hidden); wikifolio and
onvista code paths (login, scraping, adding products) are NOT exercised.
"""
import argparse
import contextlib
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIVE_DATA_DIRS = ["interpolated_prices_dax", "intraday_price_downloads_dax", "daily_price_downloads_dax",
                  "scraped_raw_downloads_archive", "saved_models", "portfolios", "prediction_tracking",
                  "scrape_tracking", "intraday_tracking", "walk_forward_baselines"]
LIVE_PRESETS = ["c1", "c2", "d1", "d2", "d3"]
FAKE_TOKEN = "1234567890:AAH-fakeFakeFAKEfake_fakeFAKEfake123"
RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(ok)


def build_root(live: Path, root: Path) -> None:
    shutil.copytree(REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for d in ("input", "private", "output/prediction_plots", "output/rl_training_logs", "data/minutely_price_downloads",
              "data/scheduler", "data/backtests"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for d in LIVE_DATA_DIRS:
        src = live / "data" / d
        if src.is_dir():
            shutil.copytree(src, root / "data" / d)
        else:
            (root / "data" / d).mkdir(parents=True, exist_ok=True)
    for f in ("env_configuration.txt", "schedule_diary.txt", "postgres.env"):
        shutil.copy2(live / "input" / f, root / "input" / f)
    (root / "input" / "chatbot.env").write_text(f"TELEGRAM_BOT_TOKEN={FAKE_TOKEN}\nTELEGRAM_CHAT_ID=1\n")
    (root / "input" / "Alpha Vantage API Key.txt").write_text("FAKE")
    (root / "private" / "Wikifolio key.txt").write_text("fake-user\nfake-pass")


class Recorder:
    """ Replaces requests.post/get: records Telegram texts, answers like a healthy Telegram API. """

    def __init__(self):
        self.sent = []

    class _Resp:
        status_code = 200
        text = '{"ok":true,"result":{}}'
        headers = {"content-type": "application/json"}

        def json(self):
            return {"ok": True, "result": {}}

    def post(self, url, data=None, files=None, json=None, **kw):
        payload = data or json or {}
        self.sent.append({"text": str(payload.get("text") or payload.get("caption") or ""), "url_tail": str(url)[-20:],
                          "photo": files is not None})
        return self._Resp()

    get = post

    def texts(self, start: int = 0) -> list:
        return [m["text"] for m in self.sent[start:]]


def import_workflow(timeout_s: float):
    holder = {}

    def run():
        try:
            holder["wf"] = importlib.import_module("src.workflow")
        except BaseException:
            holder["err"] = traceback.format_exc()

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout_s)
    return holder, th.is_alive()


def step_a(wf, rec) -> None:
    from src.pipeline import processing_tools as pt
    print("\n== (a) import / startup ==")
    check("a1 import returned (no startup hold)", True)
    missing = pt.missing_predictor_presets(wf.pred_manager, LIVE_PRESETS)
    check("a2 c1,c2,d1,d2,d3 all loaded", not missing, f"missing={missing}")
    n_inst = len(wf.env.predictor_instances)
    check("a3 env built with 3 predictor instances (ADR-0019 B: d1-d3; c is shadow-logged)", n_inst == 3, f"n={n_inst}")
    ages = pt.preset_checkpoint_ages(wf.pred_manager, [p for p in LIVE_PRESETS if p.startswith('d')])   # the staleness tag covers the research presets
    expected_tag = pt.staleness_tag(ages, wf.MODEL_MAX_AGE_DAYS)
    newest = max(pt.checkpoint_date(f) for f in wf.SAVED_MODELS.glob("**/*.pt"))
    # independent expectation: ages of the newest generation = days since the newest checkpoint file date
    indep = (datetime.now() - newest).days
    tag = wf.chatter.message_tags.get("stale", "")
    ok = tag == expected_tag and (not tag or tag == f"STALE MODELS (age {indep}d)")
    check("a4 stale tag matches checkpoint ages", ok, f"tag={tag!r} ages={ages} newest_file_age={indep}d")
    check("a5 env.max_direction_exposure == 2.0", wf.env.max_direction_exposure == 2.0, str(wf.env.max_direction_exposure))


def step_b(wf, rec, root: Path) -> None:
    from src.pipeline import processing_tools as pt
    print("\n== (b) scheduler loop 60 s, then synthetic slots ==")

    class _Stop(BaseException):
        pass

    t0 = time.time()
    real_time = time

    class LimitedTime:
        def __getattr__(self, name):
            return getattr(real_time, name)

        def sleep(self, s):
            if real_time.time() - t0 > 60:
                raise _Stop()
            real_time.sleep(s)

    fsm = pt.FortifiedSharedMemory(str_len=3000)
    buf = io.StringIO()
    start_idx = len(rec.sent)
    stopped = False
    wf.time = LimitedTime()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            wf.responsive_workflow_process(fsm.shared_input_str, fsm.shared_output_str, fsm.input_lock, fsm.output_lock,
                                           fsm.chatbot_input_event, fsm.response_ready_event)
    except _Stop:
        stopped = True
    except BaseException:
        buf.write(traceback.format_exc())
    finally:
        wf.time = real_time
    out = buf.getvalue()
    check("b1 loop ran 60 s and stopped only because we stopped it", stopped, f"elapsed={time.time() - t0:.0f}s")
    check("b2 no traceback in the loop output", "Traceback" not in out, out[-300:].replace("\n", " ") if "Traceback" in out else "")
    msgs = rec.texts(start_idx)
    check("b3 first message is the startup line with the cap",
          bool(msgs) and "Workflow started. Recommendation: 1x long" in msgs[0], (msgs[0][:110] if msgs else "no message"))
    ledger = wf.SLOT_LEDGER_FILE
    seeded = ledger.exists() and isinstance(json.loads(ledger.read_text()), dict)
    check("b4 slot ledger seeded", seeded, f"{ledger.name}: {ledger.read_text()[:120] if ledger.exists() else 'missing'}".replace("\n", " "))

    led = pt.SlotRunLedger(root / "synthetic_ledger.json", wf.function_schedule, now=datetime(2026, 11, 23, 0, 0))
    flags = [False] * len(wf.function_schedule)
    plan = [(datetime(2026, 11, 23, 8, 0), "check_model_staleness"), (datetime(2026, 11, 23, 16, 5), "ensure_leverage_coverage"),
            (datetime(2026, 11, 23, 16, 15), "update_portfolio"), (datetime(2026, 11, 23, 16, 59), "predict_and_trade"),
            (datetime(2026, 11, 23, 17, 35), "snapshot_wikifolio"),
            (datetime(2026, 11, 23, 18, 30), "fine_tune_predictors")]
    seen = []
    for now_, expected in plan:
        fired = []
        for _ in range(3):   # three polls inside the same minute
            ex, f, flags, _slot = pt.check_schedule_with_catchup(wf.function_schedule, flags, led, wf.CATCH_UP_WINDOWS, now=now_)
            if ex:
                fired.append(f.__name__)
        seen += fired
        check(f"b5 {now_:%a %H:%M} dispatches exactly [{expected}]", fired == [expected], f"got {fired}")
    check("b6 each function dispatched once over the whole day", len(seen) == len(set(seen)), str(seen))
    wf.log_execution(wf.check_model_staleness)
    diary = wf.SCHEDULE_DIARY_FILE.read_text()
    check("b7 log_execution(check_model_staleness) writes the diary", "check_model_staleness ---" in diary,
          next((l for l in diary.splitlines() if l.startswith("check_model_staleness")), "no entry"))


def step_c(wf, rec, root: Path) -> None:
    import pandas as pd
    import src.pipeline.web_interaction as wi
    print("\n== (c) predict_and_trade once ==")
    snap_path = wf.PREDICTION_TRACKING / "portfolio_snapshots.csv"
    row = pd.read_csv(snap_path).iloc[-1]
    cash, value = float(row["cash"]), float(row["value"])
    holdings = json.loads(row["holdings_json"]) if isinstance(row["holdings_json"], str) else {}
    print(f"   snapshot {row['snapshot_timestamp']}: cash={cash:.2f} value={value:.2f} holdings={holdings}")
    wi.login_to_wikifolio = lambda *a, **k: object()
    wi.scrape_portfolio_holdings_from_wikifolio = lambda driver: (cash, value, dict(holdings), {})
    wf.data_manager.update = lambda *a, **k: None          # no downloads, no Postgres writes
    wf.log_intraday_download_result = lambda dm: None
    # c6b anchor: the timestamp log_shadow_predictions writes is the one env.compute_predicted_prices returns for the shadow predictors
    # (predictor_input.index.max()), so take it from the env at that call, never from the CSV (the env's timestamp is only known
    # inside the run). Self-test: at that call, delete the c1/c2 rows at that timestamp from this smoke's copy of
    # live_predictions.csv, so log_live_predictions must write them back (after a same-day production run they would otherwise
    # already exist and the check would be vacuous).
    shadow_ts, removed = set(), [0]
    lp_path = wf.PREDICTION_TRACKING / "live_predictions.csv"
    _orig_cpp = wf.env.compute_predicted_prices
    def _spy_cpp(*a, **k):
        res = _orig_cpp(*a, **k)
        if k.get("predictors") is not None and any(getattr(q, "preset_type", "") in ("c1", "c2") for q in k["predictors"]):
            ts = {str(inp.index.max()) for inp, _ in res.values()}
            shadow_ts.update(ts)
            _lp = pd.read_csv(lp_path)
            drop = _lp["prediction_timestamp"].astype(str).isin(ts) & _lp["preset_type"].isin(["c1", "c2"])
            removed[0] += int(drop.sum())
            _lp[~drop].to_csv(lp_path, index=False)
        return res
    wf.env.compute_predicted_prices = _spy_cpp
    start = len(rec.sent)
    buf = io.StringIO()
    err = None
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            wf.predict_and_trade()
    except BaseException:
        err = traceback.format_exc()
    wf.env.compute_predicted_prices = _orig_cpp
    out = buf.getvalue()
    check("c1 predict_and_trade returned without exception", err is None, (err or "")[-400:].replace("\n", " "))
    msgs = rec.texts(start)
    check("c2 '[DEVELOPMENT]' in the messages", any("[DEVELOPMENT]" in m for m in msgs), f"{len(msgs)} messages")
    last_bar = str(wf.data_manager.env_interp_prices.index[-1].date())
    import numpy as np   # same weekday rule as processing_tools.data_staleness_tag (more than 1 weekday old), not calendar days
    stale_expected = int(np.busday_count(datetime.fromisoformat(last_bar).date(), datetime.now().date())) > 1
    has_tag = bool(msgs) and all(f"STALE DATA (last bar {last_bar})" in m.split("]")[0] for m in msgs)   # in EVERY message
    check("c2b STALE DATA tag present iff the newest bar is stale", has_tag == stale_expected,
          f"last_bar={last_bar} tag_present={has_tag}")
    check("c3 no 'raised'/'failed' message from the workflow", not [m for m in msgs if "raised" in m or "failed" in m.lower()],
          "; ".join(m[:90] for m in msgs if "raised" in m or "failed" in m.lower())[:300])
    for m in msgs:
        print("   MSG:", m[:150].replace("\n", " | "))
    check("c4 research signal message 'Forschungssignal' sent and logged to research_signal_log.csv",
          any("Forschungssignal" in m for m in msgs) and (wf.PREDICTION_TRACKING / "research_signal_log.csv").exists(),
          f"messages={sum('Forschungssignal' in m for m in msgs)}")
    check("c5 production recommendation message names 1x long (ADR-0016)",
          any("Recommendation: 1x long" in m and "[DEVELOPMENT]" in m for m in msgs), "")
    i_rec = next((i for i, m in enumerate(msgs) if "Recommendation: 1x long" in m), None)
    i_res = next((i for i, m in enumerate(msgs) if "Forschungssignal" in m), None)
    check("c5b the 1x recommendation is sent BEFORE the research signal (R11b.5)",
          i_rec is not None and i_res is not None and i_rec < i_res, f"recommendation at {i_rec}, research at {i_res}")
    plan_log = wf.PREDICTION_TRACKING / "production_plan_log.csv"
    check("c6 production_plan_log.csv has today's plan row with the strategy column",
          plan_log.exists() and "1x long" in plan_log.read_text().splitlines()[-1] and "strategy" in plan_log.read_text().splitlines()[0],
          plan_log.read_text().splitlines()[-1][:120] if plan_log.exists() else "missing")
    # ADR-0019 B: research signal = d1-d3; c1/c2 only as a shadow record in live_predictions.csv; cutover marker; presets column
    import pandas as _pd
    lp = _pd.read_csv(wf.PREDICTION_TRACKING / "live_predictions.csv")
    rs = _pd.read_csv(wf.PREDICTION_TRACKING / "research_signal_log.csv", dtype=str, keep_default_na=False)
    env_presets = sorted({p.preset_type for p in wf.env.predictor_instances})
    check("c6b ADR-0019: env d1-d3 only, presets column d1+d2+d3, cutover marker, c shadow rows logged",
          env_presets == ["d1", "d2", "d3"] and rs["presets"].iloc[-1] == "d1+d2+d3"
          and (wf.PREDICTION_TRACKING / "research_signal_cutover.json").exists()
          and bool(shadow_ts) and all(set(lp.loc[lp["prediction_timestamp"].astype(str) == t, "preset_type"]) >= {"c1", "c2"} for t in shadow_ts),
          f"env={env_presets} presets={rs['presets'].iloc[-1] if 'presets' in rs.columns else 'n/a'} shadow prediction timestamps={sorted(shadow_ts)} "
          f"c presets there={ {t: sorted(set(lp.loc[(lp['prediction_timestamp'].astype(str) == t) & lp['preset_type'].isin(['c1','c2']), 'preset_type'])) for t in shadow_ts} } (self-test removed {removed[0]} c rows before the write)")
    trades = (wf.PREDICTION_TRACKING / "trade_log.csv")
    print("   trade_log tail:", trades.read_text().splitlines()[-1][:120] if trades.exists() else "none")
    sells = [l for l in out.splitlines() if "Trimmed" in l or "sell" in l.lower()]
    print("   trim/sell lines:", sells if sells else "none")

    # R11 hotfix: an agent that raises must not stop the 1x recommendation
    orig_predict = wf.agent.predict
    wf.agent.predict = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("agent exploded (smoke)"))
    start2 = len(rec.sent)
    err2 = None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wf.predict_and_trade()
    except BaseException:
        err2 = traceback.format_exc()
    finally:
        wf.agent.predict = orig_predict
    msgs2 = rec.texts(start2)
    import selenium.common
    plan_path = wf.PREDICTION_TRACKING / "production_plan_log.csv"
    # R14: wikifolio scrape fails -> no_data row with the reason, research still runs
    orig_scrape = wi.scrape_portfolio_holdings_from_wikifolio
    n_rows = len(plan_path.read_text().splitlines())
    wi.scrape_portfolio_holdings_from_wikifolio = lambda d: (_ for _ in ()).throw(selenium.common.WebDriverException("smoke: wikifolio down"))
    start3, err3 = len(rec.sent), None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wf.predict_and_trade()
    except BaseException:
        err3 = traceback.format_exc()
    last_row = plan_path.read_text().splitlines()[-1]
    check("c8 wikifolio scrape fails: 'no_data' plan row with reason, research signal still sent",
          err3 is None and len(plan_path.read_text().splitlines()) == n_rows + 1 and ",no_data," in last_row and "could not be fetched" in last_row
          and any("Forschungssignal" in m for m in rec.texts(start3))
          and not any("Recommendation: 1x long" in m or "LONG 1" in m for m in rec.texts(start3)), (err3 or last_row)[-200:])
    # R28: a hung chromedriver surfaces as urllib3 MaxRetryError (not a WebDriverException): same no_data outcome
    import urllib3
    wi.scrape_portfolio_holdings_from_wikifolio = lambda d: (_ for _ in ()).throw(
        urllib3.exceptions.MaxRetryError(None, "http://localhost:1234/session/x", "smoke: read timed out"))
    n_rows_b, start3b, err3b = len(plan_path.read_text().splitlines()), len(rec.sent), None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wf.predict_and_trade()
    except BaseException:
        err3b = traceback.format_exc()
    last_row_b = plan_path.read_text().splitlines()[-1]
    check("c8b MaxRetryError from the scrape: 'no_data' plan row, research signal still sent, nothing escapes",
          err3b is None and len(plan_path.read_text().splitlines()) == n_rows_b + 1 and ",no_data," in last_row_b
          and any("Forschungssignal" in m for m in rec.texts(start3b)), (err3b or last_row_b)[-200:])
    # R29: a hung price download is capped; the run continues on the stored series and still plans
    import time as _time
    wi.scrape_portfolio_holdings_from_wikifolio = lambda d: (cash, value, dict(holdings), {})
    orig_update, orig_cap = wf.data_manager.update, wf.DATA_UPDATE_CAP_S
    wf.data_manager.update = lambda **k: _time.sleep(6)
    wf.DATA_UPDATE_CAP_S = 0.5
    start3c, err3c = len(rec.sent), None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wf.predict_and_trade()
    except BaseException:
        err3c = traceback.format_exc()
    finally:
        wf.data_manager.update, wf.DATA_UPDATE_CAP_S = orig_update, orig_cap
    msgs3c = rec.texts(start3c)
    tag = "PRICE UPDATE TIMED OUT"
    rec_msgs = [m for m in msgs3c if "Recommendation:" in m or "Keine Empfehlung" in m]
    res_msgs = [m for m in msgs3c if "Forschungssignal" in m]
    check("c8c hung price download: capped, run continues, a plan row is written, "
          "recommendation + research messages carry the PRICE UPDATE TIMED OUT / stale tag",
          err3c is None and any("Price update timed out" in m for m in msgs3c)
          and len(plan_path.read_text().splitlines()) == n_rows_b + 2
          and rec_msgs and res_msgs
          and all((tag in m or "STALE DATA" in m) for m in rec_msgs + res_msgs),
          (err3c or f"rec={len(rec_msgs)} res={len(res_msgs)} untagged={[m[:60] for m in rec_msgs + res_msgs if tag not in m and 'STALE DATA' not in m][:2]}")[-300:])
    # R14: a zero total value must not raise before the plan
    wi.scrape_portfolio_holdings_from_wikifolio = lambda d: (cash, 0.0, dict(holdings), {})
    start4, err4 = len(rec.sent), None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wf.predict_and_trade()
    except BaseException:
        err4 = traceback.format_exc()
    check("c9 zero wikifolio total: no exception, plan still derived", err4 is None
          and any("Recommendation: 1x long" in m or "Could not derive" in m for m in rec.texts(start4)), (err4 or "")[-200:])
    wi.scrape_portfolio_holdings_from_wikifolio = orig_scrape
    check("c7 raising agent: predict_and_trade returns, failure tagged, 1x recommendation still sent",
          err2 is None and any("[RESEARCH SIGNAL FAILED]" in m for m in msgs2)
          and any("Recommendation: 1x long" in m and "[DEVELOPMENT]" in m for m in msgs2),
          (err2 or "")[-300:].replace("\n", " ") or f"{len(msgs2)} messages")


def step_d(wf, rec, root: Path) -> None:
    """ W1: snapshot_wikifolio() with the scraper stubbed, then the Performance page (Streamlit AppTest, headless). """
    import pandas as pd
    import src.pipeline.web_interaction as wi
    from datetime import timedelta
    from src.pipeline import wikifolio_record as wr
    print("\n== (d) wikifolio snapshot + Performance card ==")

    class _Drv:
        quit_called = False

        def quit(self):
            self.quit_called = True

    drv = _Drv()
    wi.login_to_wikifolio = lambda *a, **k: drv
    wi.scrape_portfolio_holdings_from_wikifolio = lambda d: (1000.0, 5000.0, {"DE000SMOKE001": 12.0}, {"DE000SMOKE001": 3.5})
    path = wf.WIKIFOLIO_SNAPSHOTS_FILE
    start = len(rec.sent)
    rows_before = len(pd.read_csv(path)) if path.exists() else 0  # live root may already hold daily snapshots
    wf.snapshot_wikifolio()
    allowed = wr.snapshot_allowed(datetime.now())
    rows = len(pd.read_csv(path)) if path.exists() else 0
    check("d1 snapshot_wikifolio(): row written iff outside 16:00-17:30, browser closed", (rows - rows_before == 1) == allowed and (drv.quit_called == allowed),
          f"allowed={allowed} rows={rows} quit={drv.quit_called} msg={rec.texts(start)[-1][-70:] if rec.texts(start) else None}")
    # two synthetic earlier days so the comparison has something to compare, then render the page headless
    # two consecutive WEEKDAYS in the past (the comparison only pairs consecutive trading days), whatever today is
    d1 = datetime.now() - timedelta(days=1)
    while d1.weekday() >= 5:
        d1 -= timedelta(days=1)
    d0 = d1 - timedelta(days=1)
    while d0.weekday() >= 5:
        d0 -= timedelta(days=1)
    wr.append_snapshot(path, 1000.0, 5000.0, {}, {}, now=d0.replace(hour=17, minute=35), source="smoke")
    wr.append_snapshot(path, 900.0, 5000.0, {"DE000SMOKE001": 12.0}, {"DE000SMOKE001": 3.5}, now=d1.replace(hour=17, minute=35), source="smoke")
    tl = wf.PREDICTION_TRACKING / "trade_log.csv"
    with open(tl, "a") as f:
        f.write(f"{d1:%Y-%m-%d} 17_10_00,DE000SMOKE001,12.0,buy,False\n")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(root / "src" / "dashboard" / "pages" / "performance.py"), default_timeout=180).run()
    subs = [x.value for x in at.subheader]
    check("d2 Performance page renders without exception", not at.exception, "; ".join(str(e.value)[:150] for e in at.exception))
    check("d3 card 'Empfohlen vs. tatsächlich gehalten' present with a table", "Empfohlen vs. tatsächlich gehalten" in subs
          and any("umgesetzt" in str(df.value) for df in at.dataframe), f"subheaders={subs[:6]}")
    # ADR-0019 B: Heute "Signal je Modell" counts the research presets (d1-d3), not the configured c1, c2 (R24 item 3)
    at2 = AppTest.from_file(str(root / "src" / "dashboard" / "pages" / "heute.py"), default_timeout=180).run()
    html = " ".join(str(m.value) for m in at2.markdown)
    import re as _re
    m_ = _re.search(r"<b>(\d+) von (\d+)</b> Ensemble-Modellen", html)
    check("d4 Heute 'Signal je Modell' counts 3 ensemble members (d1-d3), c is Schattenprotokoll",
          not at2.exception and m_ is not None and m_.group(2) == "3" and "Schattenprotokoll" in html,
          f"match={m_.group(0) if m_ else None} exc={[str(e.value)[:100] for e in at2.exception]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live-root", required=True, type=Path, help="checkout holding the live data/, input/, private/")
    ap.add_argument("--keep", action="store_true", help="keep the throwaway root")
    ap.add_argument("--import-timeout", type=float, default=900)
    args = ap.parse_args()

    os.environ["MPLBACKEND"] = "Agg"
    work = Path(tempfile.mkdtemp(prefix="smoke_workflow_"))
    root = work / "root"
    print(f"smoke root: {root}")
    try:
        build_root(args.live_root, root)
        os.chdir(root / "src")
        sys.path.insert(0, str(root))
        rec = Recorder()
        import requests
        requests.post, requests.get = rec.post, rec.get
        import src.pipeline.web_interaction as wi

        def _login_raises(*a, **k):
            raise RuntimeError("smoke: wikifolio login disabled")
        wi.login_to_wikifolio = _login_raises

        holder, hung = import_workflow(args.import_timeout)
        if hung:
            check("a1 import returned (no startup hold)", False, f"still running after {args.import_timeout:.0f}s")
        elif "err" in holder:
            check("a1 import returned (no startup hold)", False, holder["err"][-600:].replace("\n", " "))
        else:
            wf = holder["wf"]
            step_a(wf, rec)
            step_b(wf, rec, root)
            step_c(wf, rec, root)
            step_d(wf, rec, root)
    finally:
        if args.keep:
            print(f"kept: {work}")
        else:
            os.chdir(Path.home())
            shutil.rmtree(work, ignore_errors=True)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nSMOKE: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)    # daemon threads / multiprocessing resources from the imported workflow must not keep us alive
