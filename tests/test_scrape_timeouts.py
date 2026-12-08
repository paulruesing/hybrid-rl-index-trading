"""R27 (2026-12-08): wikifolio login bounded + redesigned-page locators, wall-clock caps, seed bootstrap scope."""
import ast
import re
import sys
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selenium.common.exceptions import WebDriverException

from src.pipeline import web_interaction as wi
from src.utils.function_decorators import (WallClockExceeded, run_with_wall_clock_cap, wall_clock_cap_decorator,
                                           retry_decorator)

ROOT = Path(__file__).resolve().parents[1]


def _func_source(path: Path, name: str) -> str:
    src = path.read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(name)


def test_cap_returns_value_and_propagates_errors():
    assert run_with_wall_clock_cap(lambda: 7, 5) == 7
    try:
        run_with_wall_clock_cap(lambda: (_ for _ in ()).throw(KeyError("k")), 5)
        raise AssertionError("expected KeyError")
    except KeyError:
        pass


def test_cap_raises_a_webdriver_exception_when_the_call_hangs():
    t = time.time()
    try:
        run_with_wall_clock_cap(lambda: time.sleep(5), 0.3, "login")
        raise AssertionError("expected WallClockExceeded")
    except WallClockExceeded as e:
        assert isinstance(e, WebDriverException)        # predict_and_trade's except clause catches it
        assert "login" in str(e)
    assert time.time() - t < 2


def test_cap_outside_retry_is_not_retried():
    calls = []

    @wall_clock_cap_decorator(0.3)
    @retry_decorator(on_error_callback=lambda m: None, retries=2, delay=0)
    def hang():
        calls.append(1)
        time.sleep(3)

    try:
        hang()
        raise AssertionError("expected WallClockExceeded")
    except WallClockExceeded:
        pass
    assert len(calls) == 1


def test_update_env_from_scrape_and_snapshot_are_capped():
    src = (ROOT / "src/workflow.py").read_text()
    m = re.search(r"((?:@\w+[^\n]*\n)+)def update_env_from_scrape", src)
    decos = m.group(1)
    assert decos.index("wall_clock_cap_decorator") < decos.index("retry_decorator")   # cap outside the retry
    assert "run_with_wall_clock_cap(" in _func_source(ROOT / "src/workflow.py", "snapshot_wikifolio")


def test_every_workflow_login_passes_both_timeouts():
    src = (ROOT / "src/workflow.py").read_text()
    calls = re.findall(r"login_to_wikifolio\((.*?)\)\)?\n", src, flags=re.S)
    bodies = [m.group(0) for m in re.finditer(r"webinteraction\.login_to_wikifolio\(.*?command_timeout_s=\d+\)", src, flags=re.S)]
    assert src.count("webinteraction.login_to_wikifolio(") == 3 == len(bodies)
    assert all("page_load_timeout_s=" in b for b in bodies)


def test_login_does_not_use_the_removed_absolute_xpaths():
    body = _func_source(ROOT / "src/pipeline/web_interaction.py", "login_to_wikifolio")
    assert "/html/body" not in body                     # the 2026-12 redesign removed them (all timed out)
    assert "login-email" in body and "login-password" in body and "CybotCookiebot" in body


def test_seed_bootstrap_is_limited_to_live_research_presets():
    body = _func_source(ROOT / "src/workflow.py", "fine_tune_predictors")
    call = body[body.index("refresh_seed_lineages("):][:400]
    assert "_live_presets()" in call
    assert "research_presets(presets_to_include)" not in call      # b1/b2 are in the fine-tune list, not live


def test_seed_bootstrap_scope_values():
    from src.pipeline.research_cutover import research_presets
    configured = ["c1", "c2", "d1", "d2", "d3"]
    fine_tune = ["b1", "b2", "c1", "c2", "d1", "d2", "d3"]
    live = research_presets(configured)
    assert [p for p in live if p in fine_tune] == ["d1", "d2", "d3"]
    assert research_presets(fine_tune) == ["b1", "b2", "d1", "d2", "d3"]    # the old (buggy) scope


def test_predict_and_trade_catches_urllib3_http_errors_from_a_hung_scrape():
    import urllib3
    assert issubclass(urllib3.exceptions.MaxRetryError, urllib3.exceptions.HTTPError)
    body = _func_source(ROOT / "src/workflow.py", "predict_and_trade")
    assert "except (urllib3.exceptions.HTTPError, selenium.common.WebDriverException)" in body   # smoke c8b runs it for real


# ------------------------------------------------------------------ R29
def test_cancel_flag_and_on_timeout_cleanup_for_an_orphaned_worker():
    import threading
    from src.utils.function_decorators import is_cancelled, raise_if_cancelled
    seen, cleaned, release = {}, [], threading.Event()

    def worker():
        release.wait(5)
        seen['cancelled'] = is_cancelled()
        try:
            raise_if_cancelled("job")
            seen['wrote'] = True            # the side effect an orphan must NOT perform
        except WallClockExceeded:
            seen['wrote'] = False

    try:
        run_with_wall_clock_cap(worker, 0.2, "job", on_timeout=lambda: cleaned.append(1))
        raise AssertionError("expected WallClockExceeded")
    except WallClockExceeded:
        pass
    assert cleaned == [1]
    release.set(); time.sleep(0.3)
    assert seen == {'cancelled': True, 'wrote': False}
    assert is_cancelled() is False                  # the main thread is never flagged


def test_a_failing_cleanup_does_not_mask_the_cap_error():
    try:
        run_with_wall_clock_cap(lambda: time.sleep(3), 0.2, "x", on_timeout=lambda: 1 / 0)
        raise AssertionError("expected WallClockExceeded")
    except WallClockExceeded:
        pass


def test_update_env_from_scrape_checks_cancel_before_writing_env_and_always_quits_the_driver():
    body = _func_source(ROOT / "src/workflow.py", "update_env_from_scrape")
    assert body.index("raise_if_cancelled") < body.index("env.cash = wf_cash") < body.index("env.set_holdings")
    assert "finally:" in body and "driver.quit()" in body
    src = (ROOT / "src/workflow.py").read_text()
    assert "on_timeout=webinteraction.quit_open_drivers" in src and src.count("on_timeout=webinteraction.quit_open_drivers") == 2


def test_quit_open_drivers_quits_every_tracked_session():
    d1, d2 = mock.MagicMock(), mock.MagicMock()
    d2.quit.side_effect = RuntimeError("already gone")
    wi._OPEN_DRIVERS[:] = [d1, d2]
    assert wi.quit_open_drivers() == 2 and wi._OPEN_DRIVERS == []
    time.sleep(0.2)
    d1.quit.assert_called_once(); d2.quit.assert_called_once()


def test_holdings_table_is_found_by_content_with_the_legacy_xpath_as_fallback():
    calls = []

    def fake_wait(driver, xpath=None, id=None, timeout=20):
        calls.append(xpath)
        if xpath == wi._HOLDINGS_TABLE_XPATH:
            raise wi.TimeoutException()
        return "tbody"
    with mock.patch.object(wi, "wait_for_then_locate_element", fake_wait):
        assert wi.locate_holdings_table(object()) == "tbody"
    assert calls == [wi._HOLDINGS_TABLE_XPATH, wi._HOLDINGS_TABLE_LEGACY_XPATH]
    assert "Kurs (Bid)" in wi._HOLDINGS_TABLE_XPATH and "'Cash'" in wi._HOLDINGS_TABLE_XPATH
    assert "locate_holdings_table(driver)" in _func_source(ROOT / "src/pipeline/web_interaction.py", "scrape_portfolio_holdings_from_wikifolio")


def test_the_price_download_in_predict_and_trade_is_capped_and_degrades_to_the_stored_series():
    body = _func_source(ROOT / "src/workflow.py", "predict_and_trade")
    assert "run_with_wall_clock_cap(lambda: data_manager.update(force_include_scraped=True), DATA_UPDATE_CAP_S" in body
    assert "except (WallClockExceeded, UpdateBusy)" in body            # smoke c8c runs the hang for real


def test_update_is_serialised_and_an_orphan_stops_before_the_interpolated_store():
    import threading
    from src.pipeline import preprocessing as pp
    from src.utils.function_decorators import run_with_wall_clock_cap

    class DM:       # the minimum update() touches
        downloaded_data_time_range = interp_data_time_range = (0, 0)
        intraday_download_dir = daily_download_dir = None
        include_scraped_downloads = False
        stored = []
        release = threading.Event()

        def download_new_data(self):
            self.release.wait(5)
        def update_interpolated_data(self):
            self.stored.append(1)
    DM._update_locked = pp.StockPriceDataManager._update_locked
    dm = DM()
    upd = lambda: pp.StockPriceDataManager.update(dm)
    try:
        run_with_wall_clock_cap(upd, 0.2, "update")
        raise AssertionError("expected the cap")
    except WallClockExceeded:
        pass
    try:                                    # a second update beside the live orphan
        upd()
        raise AssertionError("expected UpdateBusy")
    except pp.UpdateBusy:
        pass
    dm.release.set(); time.sleep(0.5)       # the orphan wakes up, is cancelled, never writes
    assert dm.stored == []
    upd()                                   # the lock was released by the orphan's finally
    assert dm.stored == [1]


def test_timeout_tag_and_unused_process_comment_are_in_place():
    body = _func_source(ROOT / "src/workflow.py", "predict_and_trade")
    assert "PRICE UPDATE TIMED OUT" in body and "except (WallClockExceeded, UpdateBusy)" in body
    assert body.index("message_tags['data'] =") < body.index("chatter(update_timeout_note)")
    src = (ROOT / "src/workflow.py").read_text()
    assert "quit_open_drivers() quits EVERY open" in src[:src.index("def responsive_separated_workflow_process")][-700:]


# ------------------------------------------------------------------ R31
def test_every_http_call_in_chatbot_has_a_timeout():
    src = (ROOT / "src/pipeline/chatbot.py").read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in ("get", "post", "put", "delete") and getattr(n.func.value, "id", "") == "requests"]
    assert len(calls) >= 6
    assert all(any(k.arg == "timeout" for k in c.keywords) for c in calls), [c.lineno for c in calls if not any(k.arg == "timeout" for k in c.keywords)]


def test_fine_tune_price_update_is_capped_with_the_same_lock_and_degrades():
    body = _func_source(ROOT / "src/workflow.py", "fine_tune_predictors")
    assert "run_with_wall_clock_cap(lambda: data_manager.update(), FINE_TUNE_UPDATE_CAP_S" in body
    assert "except (WallClockExceeded, UpdateBusy)" in body
    assert "data_manager.update()\n" not in body.replace("lambda: data_manager.update()", "")      # no bare call left
    assert "FINE_TUNE_UPDATE_CAP_S =" in (ROOT / "src/workflow.py").read_text()


def test_login_has_no_driver_executable_path_parameter():
    import inspect
    assert "driver_executable_path" not in inspect.signature(wi.login_to_wikifolio).parameters
    assert "Service()" in _func_source(ROOT / "src/pipeline/web_interaction.py", "login_to_wikifolio")


def test_fine_tune_is_skipped_on_a_stale_feed_after_a_failed_update_and_runs_on_a_fresh_one():
    from datetime import datetime
    import pandas as pd
    import importlib.util
    src = (ROOT / "src/workflow.py").read_text()
    # the pure gate, executed without importing the whole workflow
    ns = {"datetime": datetime}
    from src.pipeline.processing_tools import data_staleness_tag
    ns["data_staleness_tag"] = data_staleness_tag
    exec(_func_source(ROOT / "src/workflow.py", "fine_tune_gate_after_failed_update"), ns)
    gate = ns["fine_tune_gate_after_failed_update"]
    sat = datetime(2026, 12, 12, 18, 30)
    skip, msg = gate(pd.Timestamp("2026-12-11 16:00"), sat, "cap")             # Friday bar on a Saturday: normal
    assert skip is False and "2026-12-11" in msg and "not stale" in msg
    skip, msg = gate(pd.Timestamp("2026-12-04 16:00"), sat, "cap")             # a week old: frozen
    assert skip is True and "STALE DATA (last bar 2026-12-04)" in msg and "SKIPPED" in msg and "2026-12-04" in msg
    body = _func_source(ROOT / "src/workflow.py", "fine_tune_predictors")
    assert "fine_tune_gate_after_failed_update(" in body and "if skip:" in body and "return" in body[body.index("if skip:"):][:120]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
