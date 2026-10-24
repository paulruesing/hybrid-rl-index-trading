"""
System-health verdict for the landing page: a handful of independent checks, each with a
green/amber/red status and a plain-German reason. The overall traffic light is the worst check.

Thresholds are deliberately simple and stated in the reason text, so the verdict is never a
black box:

- Scheduler: a ``workflow.py`` process must be running.
- Last successful ``predict_and_trade`` (from schedule_diary.txt): counted in missed weekday runs
  (it is scheduled Mon-Fri 16:59). 0 missed = green, 1 = amber, >= 2 = red.
- Price data: weekdays since the last hourly bar. <= 1 green, <= 3 amber, else red.
- Task failures in workflow.log over the last 3 days: a failed predict_and_trade is red, other
  failures amber.
- iCloud-evicted files: anything in input/ is red (the run cannot read its config), elsewhere amber.
- Model checkpoints: the predictor manager only loads checkpoints < 30 days old; an ensemble preset
  whose newest checkpoint is older than that is red, older than 21 days amber.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from src.dashboard import data_access as da
from src.dashboard.theme import worst
from src.dashboard.utils import business_days_between, fmt_age, fmt_date

PREDICT_HOUR, PREDICT_MINUTE = 16, 59
FAILURE_WINDOW_DAYS = 3


def _missed_predict_runs(last_success: Optional[pd.Timestamp], now: pd.Timestamp) -> int:
    """How many scheduled weekday 16:59 runs have passed since ``last_success``."""
    if last_success is None or pd.isna(last_success):
        return 10 ** 6
    missed = business_days_between(last_success, now)
    # today's run isn't due yet (or still running -- it takes ~15 min) -> don't count today
    due_at = now.normalize() + pd.Timedelta(hours=PREDICT_HOUR, minutes=PREDICT_MINUTE + 20)
    if now.weekday() < 5 and now < due_at:
        missed = max(0, missed - 1)
    return missed


def compute_health(now: Optional[pd.Timestamp] = None) -> dict:
    now = now or pd.Timestamp.now()
    checks = []

    # 1. scheduler process
    proc = da.scheduler_process()
    alive = proc.data.get("alive") if isinstance(proc.data, dict) else None
    if alive is True:
        started = proc.data.get("started")
        checks.append({"key": "scheduler", "status": "green", "title": "Scheduler läuft",
                       "detail": f"workflow.py (PID {proc.data.get('pid')}) läuft seit {fmt_date(started, True)}."})
    elif alive is False:
        checks.append({"key": "scheduler", "status": "red", "title": "Scheduler läuft nicht",
                       "detail": "Kein workflow.py-Prozess gefunden – es werden keine Aufgaben ausgeführt."})
    else:
        checks.append({"key": "scheduler", "status": "grey", "title": "Scheduler-Status unbekannt",
                       "detail": proc.message})

    # 2. last successful predict_and_trade
    diary = da.load_schedule_diary()
    last_pt = None
    if diary.ok:
        row = diary.data[diary.data["function"] == "predict_and_trade"]
        if len(row):
            last_pt = row["last_success"].iloc[0]
    if last_pt is None:
        checks.append({"key": "predict", "status": "grey", "title": "Letzte Vorhersage unbekannt",
                       "detail": diary.message or "Kein Eintrag für predict_and_trade im Zeitplan-Tagebuch."})
    else:
        missed = _missed_predict_runs(last_pt, now)
        status = "green" if missed == 0 else "amber" if missed == 1 else "red"
        title = ("Tägliche Vorhersage aktuell" if missed == 0
                 else f"Tägliche Vorhersage: {missed} Lauf ausgefallen" if missed == 1
                 else f"Tägliche Vorhersage: {missed} Läufe ausgefallen")
        checks.append({"key": "predict", "status": status, "title": title,
                       "detail": f"Letzter erfolgreicher predict_and_trade: {fmt_date(last_pt, True, True)} "
                                 f"({fmt_age(last_pt, now)})."})

    # 3. price freshness
    prices = da.load_hourly_prices()
    if prices.ok:
        last_bar = prices.data.index.max()
        bdays = business_days_between(last_bar, now)
        status = "green" if bdays <= 1 else "amber" if bdays <= 3 else "red"
        checks.append({"key": "prices", "status": status,
                       "title": "Kursdaten aktuell" if status == "green" else "Kursdaten veraltet",
                       "detail": f"Letzter Stundenkurs: {fmt_date(last_bar, True, True)} "
                                 f"({bdays} Handelstag{'e' if bdays != 1 else ''} her)."})
    else:
        checks.append({"key": "prices", "status": "red", "title": "Kursdaten nicht lesbar", "detail": prices.message})

    # 4. recent task failures
    fails = da.load_workflow_failures()
    if fails.ok:
        df = fails.data
        recent = df[df["timestamp"] >= now - pd.Timedelta(days=FAILURE_WINDOW_DAYS)] if len(df) else df
        if recent.empty:
            checks.append({"key": "failures", "status": "green", "title": "Keine Task-Fehler",
                           "detail": f"Keine fehlgeschlagenen Aufgaben in den letzten {FAILURE_WINDOW_DAYS} Tagen."})
        else:
            funcs = recent["function"].value_counts()
            parts = [f"{f} ({n}×)" for f, n in funcs.items()]
            reasons = sorted({da.explain_error(e) for e in recent["error"]})
            status = "red" if "predict_and_trade" in funcs.index else "amber"
            checks.append({"key": "failures", "status": status,
                           "title": f"{len(recent)} fehlgeschlagene Aufgabe{'n' if len(recent) != 1 else ''} "
                                    f"(letzte {FAILURE_WINDOW_DAYS} Tage)",
                           "detail": f"{', '.join(parts)}. Ursache: {'; '.join(reasons)}. "
                                     f"Zuletzt {fmt_date(recent['timestamp'].max(), True, True)}."})
    else:
        checks.append({"key": "failures", "status": "grey", "title": "Log nicht lesbar", "detail": fails.message})

    # 5. iCloud-evicted files
    ev = da.scan_evicted_files()
    if ev.ok:
        groups = {g: v for g, v in ev.data.items() if not g.startswith("_") and v}
        if not groups:
            checks.append({"key": "icloud", "status": "green", "title": "Alle Dateien lokal verfügbar",
                           "detail": "Keine von iCloud ausgelagerten Dateien in input/, Logs, Kursen oder Modellen."})
        else:
            status = "red" if "input/" in groups else "amber"
            detail = "; ".join(f"{g}: {', '.join(v[:3])}{' …' if len(v) > 3 else ''}" for g, v in groups.items())
            checks.append({"key": "icloud", "status": status, "title": "iCloud hat Dateien ausgelagert",
                           "detail": detail + " – im Terminal mit cat <Datei> > /dev/null wieder laden."})
    else:
        checks.append({"key": "icloud", "status": "grey", "title": "iCloud-Prüfung fehlgeschlagen", "detail": ev.message})

    # 6. model freshness (ensemble presets only)
    ck = da.load_checkpoints()
    ens = da.load_ensemble_config()
    if ck.ok:
        presets = ens.data.get("presets") or sorted(ck.data["preset"].unique())
        newest = ck.data.groupby("preset")["age_days"].min()
        ages = {p: newest.get(p) for p in presets}
        too_old = [p for p, a in ages.items() if a is None or pd.isna(a) or a > da.CHECKPOINT_LOADING_CUTOFF_DAYS]
        aging = [p for p, a in ages.items() if p not in too_old and a > 21]
        max_age = max((a for a in ages.values() if a is not None and not pd.isna(a)), default=None)
        if too_old:
            checks.append({"key": "models", "status": "red", "title": "Modelle zu alt",
                           "detail": f"{', '.join(too_old)}: neuester Checkpoint älter als "
                                     f"{da.CHECKPOINT_LOADING_CUTOFF_DAYS} Tage – wird nicht mehr geladen."})
        elif aging:
            checks.append({"key": "models", "status": "amber", "title": "Modelle altern",
                           "detail": f"{', '.join(aging)}: älter als 21 Tage (Ladegrenze "
                                     f"{da.CHECKPOINT_LOADING_CUTOFF_DAYS} Tage)."})
        else:
            checks.append({"key": "models", "status": "green", "title": "Modelle frisch",
                           "detail": f"Ältester Ensemble-Checkpoint: {max_age:.0f} Tage "
                                     f"(Grenze {da.CHECKPOINT_LOADING_CUTOFF_DAYS})." if max_age is not None else ""})
    else:
        checks.append({"key": "models", "status": "grey", "title": "Checkpoints nicht lesbar", "detail": ck.message})

    overall = worst(c["status"] for c in checks)
    n_bad = sum(c["status"] in ("red", "amber") for c in checks)
    title = {"green": "Alles in Ordnung", "amber": "Läuft, aber mit Warnungen",
             "red": "Störung – Handlung nötig", "grey": "Status unklar"}[overall]
    subtitle = (f"{len(checks)} von {len(checks)} Prüfungen bestanden" if n_bad == 0
                else f"{n_bad} von {len(checks)} Prüfungen auffällig")
    # most severe first, so the phone screen shows the problem at the top
    order = {"red": 0, "amber": 1, "grey": 2, "green": 3}
    checks.sort(key=lambda c: order.get(c["status"], 9))
    return {"status": overall, "title": title, "subtitle": subtitle, "checks": checks, "last_predict": last_pt}
