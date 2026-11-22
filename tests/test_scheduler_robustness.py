"""
Pinned tests for the three scheduler-robustness fixes from FINDINGS_LEDGER.md #75.

(a) `check_schedule_with_catchup` + `SlotRunLedger`: a slot missed during sleep or a blocked
    scheduler is caught up inside its window. It is dispatched at most once per slot, including
    across restarts. Outside a window, or with no window configured, behaviour is the old
    exact-minute one.
(b) `KOCertificateSet.from_onvista_scrape(stammdaten_deadline=...)`: no per-ISIN Stammdaten fetch
    starts once the deadline has passed.
(c) `RejectedIsinStore` + `fill_leverage_gaps`: an ISIN wikifolio rejects is persisted, skipped on
    later runs, and the next candidate is tried.

No network, no pytest dependency (rl_env has none): run with `python tests/test_scheduler_robustness.py`.
"""
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.processing_tools import SlotRunLedger, check_schedule_with_catchup, check_schedule
from src.pipeline import web_interaction as wi
from src.pipeline.financial_products import KOCertificateSet


# ---------------------------------------------------------------- (a) catch-up scheduler
def predict_and_trade(): pass
def update_portfolio(): pass
def ensure_leverage_coverage(): pass
def hourly_list(): pass

SCHEDULE = {
    predict_and_trade: [None, [0, 1, 2, 3, 4], 16, 59],
    update_portfolio: [None, [0, 1, 2, 3, 4], 16, 15],
    ensure_leverage_coverage: [None, [0, 1, 2, 3, 4], 16, 5],
}
WINDOWS = {predict_and_trade: timedelta(hours=3), update_portfolio: timedelta(minutes=30),
           ensure_leverage_coverage: timedelta(minutes=40)}
MON = datetime(2026, 11, 23)  # a Monday


def _ledger(tmp, now):
    return SlotRunLedger(Path(tmp) / "slot_ledger.json", SCHEDULE, now=now)


def _simulate(tmp, awake, schedule=SCHEDULE, windows=WINDOWS, start=MON, days=1, restart_at=None):
    """ Poll once per simulated minute while `awake(t)`; return [(t, func_name)] dispatched. """
    ledger = _ledger(tmp, start)            # deploy at 00:00 -> nothing yet passed, nothing seeded
    flags = [False] * len(schedule)
    out = []
    t = start
    while t < start + timedelta(days=days):
        if restart_at is not None and t == restart_at:
            ledger = SlotRunLedger(Path(tmp) / "slot_ledger.json", schedule, now=t)
            flags = [False] * len(schedule)
        if awake(t):
            for _ in range(3):             # several polls inside the same minute
                ex, f, flags, _slot = check_schedule_with_catchup(schedule, flags, ledger, windows, now=t)
                if ex:
                    out.append((t, f.__name__))
        t += timedelta(minutes=1)
    return out


def test_always_awake_runs_each_slot_exactly_once_on_time():
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: True, days=2)
    names = [n for _, n in out]
    assert names.count("predict_and_trade") == 2, out
    assert names.count("update_portfolio") == 2 and names.count("ensure_leverage_coverage") == 2
    assert all((t.hour, t.minute) in {(16, 59), (16, 15), (16, 5)} for t, _ in out), out


def test_slept_through_slot_is_caught_up_once_on_wake():
    # asleep 15:00-17:20 (the 2026-11 pattern): coverage/portfolio windows have closed, predict hasn't
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: not (15 <= t.hour < 17 or (t.hour == 17 and t.minute < 20)))
    assert out == [(MON.replace(hour=17, minute=20), "predict_and_trade")], out


def test_catch_up_order_is_earliest_slot_first():
    # asleep 16:00-16:20: on wake, coverage (16:05) before portfolio (16:15), then predict on time
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: not (t.hour == 16 and t.minute < 20))
    assert [n for _, n in out] == ["ensure_leverage_coverage", "update_portfolio", "predict_and_trade"], out
    assert out[2][0] == MON.replace(hour=16, minute=59)


def test_window_expired_means_no_run():
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: not (16 <= t.hour < 20))   # wake 20:00 > 16:59 + 3h
    assert out == [], out


def test_no_window_configured_keeps_exact_minute_behaviour():
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: not (t.hour == 16 and t.minute == 59), windows={})
    assert "predict_and_trade" not in [n for _, n in out], out


def test_restart_after_run_never_double_sends():
    # predict ran at 16:59; the process restarts at 17:30 (inside the 3h window): must not re-run
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: True, restart_at=MON.replace(hour=17, minute=30))
    assert [n for _, n in out].count("predict_and_trade") == 1, out


def test_restart_during_missed_window_catches_up_once():
    # asleep through 16:59, restart at 17:30 with an existing ledger: one catch-up, then nothing
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: not (16 <= t.hour < 17 or (t.hour == 17 and t.minute < 30)),
                        restart_at=MON.replace(hour=17, minute=30))
    assert out == [(MON.replace(hour=17, minute=30), "predict_and_trade")], out


def test_first_start_without_ledger_file_does_not_catch_up():
    # deploy at 17:30, no ledger file yet: today's passed slots are seeded, nothing fires
    with tempfile.TemporaryDirectory() as tmp:
        now = MON.replace(hour=17, minute=30)
        ledger = SlotRunLedger(Path(tmp) / "slot_ledger.json", SCHEDULE, now=now)
        ex, f, _, _ = check_schedule_with_catchup(SCHEDULE, [False] * 3, ledger, WINDOWS, now=now)
        assert not ex, f
        assert (Path(tmp) / "slot_ledger.json").exists()


def test_weekend_never_dispatches_weekday_jobs():
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: True, start=datetime(2026, 11, 21), days=2)  # Sat+Sun
    assert out == [], out


def test_legacy_list_hour_entries_still_use_exact_match():
    sched = dict(SCHEDULE)
    sched[hourly_list] = [None, None, [9, 10], 0]
    with tempfile.TemporaryDirectory() as tmp:
        out = _simulate(tmp, awake=lambda t: True, schedule=sched)
    assert [t.hour for t, n in out if n == "hourly_list"] == [9, 10], out


# ---------------------------------------------------------------- (b) update_portfolio budget
def _implausible_frame(n=3):
    # leverage missing -> algebraic derivation impossible -> Stammdaten fallback would be attempted
    return pd.DataFrame({"isin": [f"DE000TEST{i:03d}" for i in range(n)], "direction": "long",
                         "base_price": 20000.0, "leverage": np.nan, "ask_price": 5.0})


def _underlying():
    return pd.Series([24000.0, 24100.0], index=pd.to_datetime(["2026-11-19", "2026-11-20"]))


def test_deadline_passed_skips_every_stammdaten_fetch():
    with mock.patch.object(wi, "fetch_stammdaten_from_deutsche_boerse",
                           side_effect=AssertionError("fetch must not start after the deadline")):
        _, report = KOCertificateSet.from_onvista_scrape(
            _implausible_frame(), _underlying(), stammdaten_deadline=0.0)   # epoch 0: long passed
    assert len(report.stammdaten_skipped_deadline_isins) == 3
    assert report.stammdaten_fallback_isins == []


def test_no_deadline_keeps_old_fallback_behaviour():
    with mock.patch.object(wi, "fetch_stammdaten_from_deutsche_boerse", side_effect=RuntimeError("offline")) as m:
        _, report = KOCertificateSet.from_onvista_scrape(_implausible_frame(), _underlying())
    assert m.call_count == 3 and len(report.stammdaten_fallback_isins) == 3
    assert report.stammdaten_skipped_deadline_isins == []


def test_deadline_reached_mid_run_stops_further_fetches():
    # each (mocked) fetch "takes" 30s of wall clock; a 50s budget allows exactly two fetches to start
    t0 = 1_000_000.0
    clock = {"t": t0}

    def slow_fetch(isin):
        clock["t"] += 30.0
        raise RuntimeError("offline")

    with mock.patch("src.pipeline.financial_products.time.time", side_effect=lambda: clock["t"]), \
         mock.patch.object(wi, "fetch_stammdaten_from_deutsche_boerse", side_effect=slow_fetch) as m:
        _, report = KOCertificateSet.from_onvista_scrape(_implausible_frame(), _underlying(),
                                                         stammdaten_deadline=t0 + 50.0)
    assert m.call_count == 2 and report.stammdaten_skipped_deadline_isins == ["DE000TEST002"], report


# ---------------------------------------------------------------- (c) wikifolio-rejected ISINs
def _onvista_short():
    return pd.DataFrame({"isin": ["DE000GW1P177", "DE000NEXT001", "DE000NEXT002"],
                         "direction": "short", "leverage": [1.08, 1.3, 1.9]})


def test_rejected_isin_is_persisted_and_next_candidate_added():
    # first rejection: the ISIN is skipped for the rest of THIS run (next candidate added) but is not yet
    # excluded; a 2nd rejection on a later day excludes it (reviewer R2: 2 hits)
    with tempfile.TemporaryDirectory() as tmp:
        store = wi.RejectedIsinStore(Path(tmp) / "rej.json")
        calls = []

        def add(isin):
            calls.append(isin)
            if isin == "DE000GW1P177":
                raise wi.WikifolioProductNotFound("Kein Ergebnis")

        added, missing, rejected = wi.fill_leverage_gaps(_onvista_short(), [("short", (1.0, 2.0))], add, store)
        assert calls == ["DE000GW1P177", "DE000NEXT001"] and added == ["DE000NEXT001"]
        assert rejected == ["DE000GW1P177"] and missing == []

        # next day, fresh process: one earlier hit only -> tried again, rejected again -> now excluded
        store2 = wi.RejectedIsinStore(Path(tmp) / "rej.json")
        assert "DE000GW1P177" not in store2
        tomorrow = datetime.now() + timedelta(days=1)
        store2.add("DE000GW1P177", "Kein Ergebnis", now=tomorrow)
        store3 = wi.RejectedIsinStore(Path(tmp) / "rej.json")
        assert store3.is_excluded("DE000GW1P177", now=tomorrow)
        calls.clear()
        wi.fill_leverage_gaps(_onvista_short(), [("short", (1.0, 2.0))], add, store3)
        assert calls == ["DE000NEXT001"], calls


def test_all_candidates_rejected_reports_bucket_missing():
    with tempfile.TemporaryDirectory() as tmp:
        store = wi.RejectedIsinStore(Path(tmp) / "rej.json")

        def add(isin):
            raise wi.WikifolioProductNotFound("Kein Ergebnis")

        added, missing, rejected = wi.fill_leverage_gaps(_onvista_short(), [("short", (1.0, 2.0))], add, store)
        assert added == [] and missing == ["short (1.0, 2.0)"] and len(rejected) == 3
        assert store.isins() == set()          # one hit each: nothing excluded yet (needs 2 hits)


def test_other_errors_propagate_and_are_not_recorded_as_rejections():
    with tempfile.TemporaryDirectory() as tmp:
        store = wi.RejectedIsinStore(Path(tmp) / "rej.json")

        def add(isin):
            raise TimeoutError("login page did not load")

        try:
            wi.fill_leverage_gaps(_onvista_short(), [("short", (1.0, 2.0))], add, store)
            raise AssertionError("expected TimeoutError")
        except TimeoutError:
            pass
        assert store.isins() == set()


def test_find_isin_exclusion_and_rejection_is_still_a_valueerror():
    assert wi.find_isin_for_leverage_gap(_onvista_short(), "short", (1.0, 2.0),
                                         exclude_isins={"DE000GW1P177"}) == "DE000NEXT001"
    assert wi.find_isin_for_leverage_gap(_onvista_short(), "short", (1.0, 2.0)) == "DE000GW1P177"
    assert issubclass(wi.WikifolioProductNotFound, ValueError)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
