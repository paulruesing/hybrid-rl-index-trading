"""
Pinned tests for the reviewer-R2 fixes (2026-11-22, FINDINGS_LEDGER.md #75): stale-but-flagged model loading,
SlotRunLedger I/O failure handling, the absolute pre-trade deadline, late-run tagging, the 90-minute
predict_and_trade window, the 2-hit/30-day rejected-ISIN rule, the fine-tune script's written-files report and
AST-kwargs evaluation, and the cap-2 dry run.

No network, no pytest dependency: run with `python tests/test_r2_fixes.py`.
"""
import importlib.util
import io
import json
import re
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.pipeline import processing_tools as pt
from src.pipeline import web_interaction as wi
from src.pipeline.chatbot import TelegramChatbot
from src.pipeline.predictors import PredictorManager


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _ckpt(dirpath: Path, date: str, sr: int, rw: int, fh: int, hr: float = 0.55) -> Path:
    f = dirpath / f"{date} 10_00_00 LSTM Model SR{sr} RW{rw} FH{fh} Layers3 Size64 TrainL1.0 ValL1.0 TrainHR0.5 ValHR{hr}.pt"
    f.write_bytes(b"x")
    return f


# ------------------------------------------------------------------ 1. stale-but-flagged loading
PRESETS = {"c1": (840, 15, 3), "c2": (840, 40, 5), "d1": (4200, 16, 2), "d2": (4200, 24, 3), "d3": (4200, 48, 6)}
LIVE = list(PRESETS)
AGE_NOW = datetime(2026, 11, 22)


def _live_pm(d: Path):
    return pt.load_live_predictor_manager(None, d, 30, now=AGE_NOW)


def test_stale_fallback_loads_newest_generation_not_best_old_one():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        _ckpt(d, "2026-08-18", 840, 15, 3, hr=0.60)       # older, HIGHER hit rate: must not outrank the newest
        for p, (sr, rw, fh) in PRESETS.items():
            _ckpt(d, "2026-10-11", sr, rw, fh, hr=0.55)
        pm = _live_pm(d)
        assert pt.missing_predictor_presets(pm, LIVE) == []                         # all 5 load although 42d old
        ages = pt.preset_checkpoint_ages(pm, LIVE, now=AGE_NOW)
        assert ages == {p: 42 for p in LIVE}, ages          # the Oct-11 c1, not the Aug-18 one with the better HR
        assert pt.staleness_tag(ages, 30) == "STALE MODELS (age 42d)"


def test_partial_fine_tune_c_fresh_d_stale_all_five_load_nothing_holds():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        for p, (sr, rw, fh) in PRESETS.items():
            _ckpt(d, "2026-10-11", sr, rw, fh, hr=0.60)   # previous generation, all presets (better HR)
        for p in ("c1", "c2"):
            _ckpt(d, "2026-11-20", *PRESETS[p], hr=0.52)  # fine-tune finished c1/c2 only
        pm = _live_pm(d)
        assert pt.missing_predictor_presets(pm, LIVE) == [], "nothing may hold after a partial fine-tune"
        ages = pt.preset_checkpoint_ages(pm, LIVE, now=AGE_NOW)
        assert ages == {"c1": 2, "c2": 2, "d1": 42, "d2": 42, "d3": 42}, ages
        assert pt.staleness_tag(ages, 30) == "STALE MODELS (age 42d)"                # tag reflects the oldest
        loaded = {Path(i["file_path"]).name[:10] for i in pm.predictors.values()}
        assert "2026-10-11" in loaded and "2026-11-20" in loaded
        c1 = pm.get_predictors_by_type_sorted(architecture="LSTM", preset_type="c1", return_instances=False)
        assert [Path(i["file_path"]).name[:10] for i in c1] == ["2026-11-20"], "stale c1 must not ride along"


def test_fresh_models_have_no_tag_and_empty_dir_still_holds():
    assert pt.staleness_tag({"c1": 3, "d1": 29}, 30) == ""
    assert pt.staleness_tag({"c1": None}, 30) == ""
    with tempfile.TemporaryDirectory() as t:
        pm = _live_pm(Path(t))                                                       # no checkpoint at all
        assert pt.missing_predictor_presets(pm, ["c1"]) == ["c1"]                    # the only hold case
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); _ckpt(d, "2026-10-11", *PRESETS["c1"])                          # d* have none of any age
        assert pt.missing_predictor_presets(_live_pm(d), LIVE) == ["c2", "d1", "d2", "d3"]


def test_message_tags_prefix_every_message():
    bot = TelegramChatbot.__new__(TelegramChatbot)
    bot.message_tags = {}
    assert bot._tagged("hello") == "hello"
    bot.message_tags = {"stale": "STALE MODELS (age 42d)", "late": ""}
    assert bot._tagged("hello") == "[STALE MODELS (age 42d)] hello"
    bot.message_tags["late"] = "LATE, after close"
    assert bot._tagged("hello") == "[STALE MODELS (age 42d) | LATE, after close] hello"


# ------------------------------------------------------------------ 2. SlotRunLedger failure handling
SCHED = {(lambda: None): [None, None, 16, 59]}
SCHED_FN = next(iter(SCHED))
SCHED_FN.__name__ = "predict_and_trade"
NOW = datetime(2026, 11, 23, 17, 10)       # Monday, after the 16:59 slot


def test_corrupt_ledger_seeds_like_first_start_and_alerts():
    alerts = []
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "slot_ledger.json"
        path.write_text("{not json")
        ledger = pt.SlotRunLedger(path, SCHED, now=NOW, alert=alerts.append)
        assert len(alerts) == 1 and "unreadable" in alerts[0]
        ex, f, _, _ = pt.check_schedule_with_catchup(SCHED, [False], ledger, {SCHED_FN: timedelta(minutes=90)}, now=NOW)
        assert not ex, "a corrupt ledger must not cause a catch-up"
        assert json.loads(path.read_text())            # and the file is repaired by the seeding write


def test_unreadable_ledger_oserror_seeds_and_alerts():
    alerts = []
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "slot_ledger.json"
        path.mkdir()                                    # open() -> IsADirectoryError, an OSError
        ledger = pt.SlotRunLedger(path, SCHED, now=NOW, alert=alerts.append)
        assert len(alerts) >= 1 and "unreadable" in alerts[0]
        assert ledger.already_dispatched("predict_and_trade", NOW.replace(hour=16, minute=59))


def test_missing_file_is_a_normal_first_start_without_alert():
    alerts = []
    with tempfile.TemporaryDirectory() as t:
        pt.SlotRunLedger(Path(t) / "slot_ledger.json", SCHED, now=NOW, alert=alerts.append)
    assert alerts == []


def test_write_failure_keeps_state_in_memory_and_alerts_once():
    alerts = []
    with tempfile.TemporaryDirectory() as t:
        blocker = Path(t) / "blocker"
        blocker.write_text("a file, so mkdir(parents) under it fails")
        ledger = pt.SlotRunLedger(blocker / "sub" / "slot_ledger.json", SCHED,
                                  now=NOW.replace(hour=8), alert=alerts.append)    # morning: seeds nothing, 1st write fails
        n_after_init = len(alerts)
        slot = NOW.replace(hour=16, minute=59)
        ledger.mark_dispatched("predict_and_trade", slot)
        ledger.mark_dispatched("update_portfolio", slot)
        assert len(alerts) == max(n_after_init, 1) and "not writable" in alerts[0]    # once per failure streak
        assert ledger.already_dispatched("predict_and_trade", slot)                   # no double dispatch in-process
        ex, *_ = pt.check_schedule_with_catchup(SCHED, [False], ledger, {SCHED_FN: timedelta(minutes=90)}, now=NOW)
        assert not ex


def test_poll_error_alerts_once_and_does_not_skip_the_chatbot():
    src = (REPO / "src" / "workflow.py").read_text()
    loop = src[src.index("    while True:\n        #### SCHEDULER ####"):]
    guard = loop[:loop.index("#### CHATBOT ANSWERER ####")]
    assert "if repr(e) != last_poll_error:" in guard and not re.search(r"^\s+continue\s*$", guard, re.M), "must fall through to the chatbot"
    assert "last_poll_error = None" in guard                                       # cleared when polling works again
    assert re.search(r"check_model_staleness: pd\.Timedelta\(hours=12\)", src)    # daily alert is caught up too


def test_workflow_loop_has_ledger_alert_and_guarded_check():
    src = (REPO / "src" / "workflow.py").read_text()
    assert "SlotRunLedger(SLOT_LEDGER_FILE, function_schedule,\n                                alert=" in src
    loop = src[src.index("    while True:\n        #### SCHEDULER ####"):]
    assert loop.index("try:\n            execute, func, was_executed, slot = check_schedule_with_catchup(") < loop.index("except Exception as e:")


# ------------------------------------------------------------------ 3/5. deadlines
def test_pretrade_deadline_is_min_of_budget_and_1650():
    d = lambda h, m: pt.pretrade_deadline(datetime(2026, 11, 23, h, m), minutes=35)
    assert d(16, 5) == datetime(2026, 11, 23, 16, 40).timestamp()
    assert d(16, 30) == datetime(2026, 11, 23, 16, 50).timestamp()       # cap wins
    assert d(17, 5) == datetime(2026, 11, 23, 17, 40).timestamp()        # after the cap: plain budget, not expired


def test_onvista_scrape_stops_at_deadline_before_any_navigation():
    fake = mock.MagicMock()
    with mock.patch.object(wi, "sync_playwright") as sp, mock.patch.object(wi, "_goto_with_retry") as goto:
        sp.return_value.__enter__.return_value = fake
        try:
            wi.fetch_ko_certificates_from_onvista(deadline=0.0)
            raise AssertionError("expected ScrapeDeadlineExceeded")
        except wi.ScrapeDeadlineExceeded:
            pass
        goto.assert_not_called()
    assert issubclass(wi.ScrapeDeadlineExceeded, RuntimeError)          # existing total-failure handling applies


def test_update_portfolio_and_coverage_use_the_absolute_deadline():
    src = (REPO / "src" / "workflow.py").read_text()
    up = src[src.index("def update_portfolio("):src.index("def ensure_leverage_coverage(")]
    assert "pretrade_deadline(minutes=max_runtime_minutes)" in up
    assert "fetch_ko_certificates_from_onvista(deadline=deadline)" in up and "stammdaten_deadline=deadline" in up
    ens = src[src.index("def ensure_leverage_coverage("):src.index("def update_env_from_scrape(")]
    assert "pretrade_deadline()" in ens and "fetch_ko_certificates_from_onvista(deadline=deadline)" in ens
    assert "time.time() > deadline" in ens                              # also before each wikifolio add


# ------------------------------------------------------------------ 4. predict_and_trade window / late tag
def test_predict_window_is_at_most_90_minutes_and_late_means_after_1730():
    src = (REPO / "src" / "workflow.py").read_text()
    m = re.search(r"predict_and_trade: pd\.Timedelta\(minutes=(\d+)\)", src)
    assert m and int(m.group(1)) <= 90, "predict_and_trade catch-up window must be <= 90 minutes"
    assert not pt.is_late_run(datetime(2026, 11, 23, 17, 29)) and pt.is_late_run(datetime(2026, 11, 23, 17, 30))


# ------------------------------------------------------------------ data staleness tag (R2c)
def test_data_staleness_tag_thresholds():
    tag = pt.data_staleness_tag
    tue = datetime(2026, 11, 24, 16, 59)
    assert tag(datetime(2026, 11, 24, 16, 0), tue) == ""                       # today's bar
    assert tag(datetime(2026, 11, 23, 17, 0), tue) == ""                       # 1 trading day old: tolerated
    assert tag(datetime(2026, 11, 20, 17, 0), datetime(2026, 11, 23, 16, 59)) == ""   # Friday bar, Monday run
    assert tag(datetime(2026, 11, 20, 17, 0), tue) == "STALE DATA (last bar 2026-11-20)"
    assert tag(datetime(2026, 10, 23, 17, 0), datetime(2026, 11, 22, 13, 0)) == "STALE DATA (last bar 2026-10-23)"
    assert tag(__import__("pandas").Timestamp("2026-10-23 17:00"), tue).startswith("STALE DATA")   # pandas input


def test_predict_and_trade_sets_data_tag_after_update_before_first_message():
    src = (REPO / "src" / "workflow.py").read_text()
    body = src[src.index("def predict_and_trade("):]
    body = body[:body.index("\n@", 10)] if "\n@" in body[10:] else body
    i_update = body.index("data_manager.update(")
    i_tag = body.index("chatter.message_tags['data'] = data_staleness_tag(env.price_series.index[-1]")
    i_first_msg = body.index("chatter(")
    assert i_update < i_tag < i_first_msg


# ------------------------------------------------------------------ 7. rejected ISINs: 2 hits, 30 days
def test_rejected_store_two_hits_thirty_day_expiry():
    d0 = datetime(2026, 11, 1)
    with tempfile.TemporaryDirectory() as t:
        s = wi.RejectedIsinStore(Path(t) / "r.json")
        s.add("X", "Kein Ergebnis", now=d0)
        s.add("X", "again same day", now=d0)                       # same calendar day: still one hit
        assert not s.is_excluded("X", now=d0)
        s.add("X", "Kein Ergebnis", now=d0 + timedelta(days=1))    # second distinct day
        assert s.is_excluded("X", now=d0 + timedelta(days=1)) and "X" in wi.RejectedIsinStore(Path(t) / "r.json")._entries
        assert s.is_excluded("X", now=d0 + timedelta(days=29))
        assert not s.is_excluded("X", now=d0 + timedelta(days=32)), "exclusion must lapse after 30 days"
        s.add("X", "back again", now=d0 + timedelta(days=40))      # old hits expired: this is hit #1 of a new window
        assert not s.is_excluded("X", now=d0 + timedelta(days=40))


def test_rejected_store_unreadable_file_fails_open():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "r.json"; p.write_text("garbage")
        with redirect_stdout(io.StringIO()):
            assert wi.RejectedIsinStore(p).isins() == set()


# ------------------------------------------------------------------ 8/9. fine-tune script
ft = _load("ft", "scripts/fine_tune_predictors.py")


def test_script_reports_written_checkpoints_per_preset():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        before = {_ckpt(d, "2026-10-11", 840, 15, 3)}
        new_c1 = _ckpt(d, "2026-11-23", 840, 15, 3)
        new_d1 = _ckpt(d, "2026-11-23", 4200, 16, 2)
        written = ft.written_by_preset(before, ft.checkpoints(d), ["c1", "c2", "d1"])
    assert written["c1"] == [new_c1.name] and written["d1"] == [new_d1.name] and written["c2"] == []


def test_script_exit_code_1_when_a_preset_wrote_nothing():
    pm = mock.MagicMock()
    with mock.patch.object(ft, "build_data_manager", return_value=mock.MagicMock()), \
         mock.patch.object(ft, "source_manager", return_value=(pm, False)), \
         mock.patch.object(ft, "checkpoints", side_effect=[set(), set()]), \
         mock.patch.object(ft, "written_by_preset", return_value={"c1": ["a.pt"], "c2": []}), \
         redirect_stdout(io.StringIO()) as out:
        rc = ft.main(["--presets", "c1", "c2"])
    assert rc == 1 and "c2: NO NEW CHECKPOINT" in out.getvalue() and "1/2 presets wrote a checkpoint" in out.getvalue()
    with mock.patch.object(ft, "build_data_manager", return_value=mock.MagicMock()), \
         mock.patch.object(ft, "source_manager", return_value=(pm, False)), \
         mock.patch.object(ft, "checkpoints", side_effect=[set(), set()]), \
         mock.patch.object(ft, "written_by_preset", return_value={"c1": ["a.pt"], "c2": ["b.pt"]}), \
         redirect_stdout(io.StringIO()):
        assert ft.main(["--presets", "c1", "c2"]) == 0


def test_script_evaluates_ast_kwargs_with_stubbed_data_manager():
    captured = {}

    class Stub:
        def __init__(self, **kw): captured.update(kw)

    with mock.patch("src.pipeline.preprocessing.StockPriceDataManager", Stub):
        ft.build_data_manager(av_key="KEY")
    assert set(captured) == set(ft.data_manager_kwargs_ast()), "every kwarg in workflow.py must be evaluated"
    assert captured["alpha_vantage_api_key"] == "KEY" and captured["price_source"] == "dukascopy_index"
    assert captured["env_sampling_rate_minutes"] == 60 and captured["manual_operating_h_tuple"] == (9, 18)
    for k in ("download_dir", "interpolated_files_dir", "scrape_raw_download_dir", "intraday_download_dir",
              "daily_download_dir"):
        assert Path(captured[k]).parent == ft.DATA, (k, captured[k])


# ------------------------------------------------------------------ 3. cap-2 dry run
def test_cap2_dry_run_has_no_trims_for_an_empty_book():
    dr = _load("dr", "scripts/dry_run_cap2.py")
    with tempfile.TemporaryDirectory() as t:
        csv = Path(t) / "portfolio_snapshots.csv"
        csv.write_text("snapshot_timestamp,cash,value,holdings_json\n2026-08-26 16:59:30,1134279.88,1134279.88,{}\n")
        snap = dr.latest_snapshot(csv)
        res = dr.run(snap)
    assert snap["holdings"] == {} and not [o for _, orders, *_ in res for o in orders if o[0] == "TRIM"]
    assert max(r[2] for r in res) <= 2.0 + 1e-9 and max(r[3] for r in res) <= 2.0 + 1e-9


def test_staleness_tag_pins_a_sunday_and_smoke_c2b_uses_the_same_weekday_rule():
    from datetime import datetime
    sunday = datetime(2026, 12, 6, 12, 0)
    assert pt.data_staleness_tag(datetime(2026, 12, 3).date(), now=sunday).startswith("STALE DATA")   # Thu bar: 2 weekdays
    assert pt.data_staleness_tag(datetime(2026, 12, 4).date(), now=sunday) == ""                       # Fri bar: 1 weekday
    smoke = (Path(__file__).resolve().parents[1] / "scripts" / "smoke_workflow.py").read_text()
    seg = smoke[smoke.index("stale_expected ="): smoke.index("has_tag =")]
    assert "busday_count" in seg and "> 1" in seg and ".days > 3" not in seg

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
