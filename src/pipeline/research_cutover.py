"""
ADR-0019 B: the research signal is d1-d3 only; c1/c2 stay trained and logged as a SHADOW record (live_predictions.csv).

The preset selection lives in code (no edit of the runtime config input/env_configuration.txt is needed at merge):
``predictors_to_include`` still lists c1, c2, and `research_presets` / `shadow_presets` split it.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SHADOW_PRESETS = ("c1", "c2")          # ADR-0019 B (Paul 2026-12-06): dropped from the research signal, still trained + logged


def research_presets(configured: Sequence[str]) -> List[str]:
    """ Presets that feed the env / research agent: the configured ones minus the shadow presets. """
    return [p for p in configured if p not in SHADOW_PRESETS]


def shadow_presets(configured: Sequence[str]) -> List[str]:
    """ Configured presets that are only logged (shadow record), never part of the research signal. """
    return [p for p in configured if p in SHADOW_PRESETS]


def presets_label(presets: Sequence[str]) -> str:
    """ Value of the ``presets`` column in research_signal_log.csv, e.g. 'd1+d2+d3'. """
    return "+".join(presets)


def note_research_cutover(path: Path, research: Sequence[str], shadow: Sequence[str], now: Optional[datetime] = None) -> bool:
    """
    Write ``research_signal_cutover.json`` once: the date of the first research signal without c. Rows of
    research_signal_log.csv before it were c+d (their ``presets`` cell is blank); comparisons across it must use this marker.
    Returns True if newly written.
    """
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"first_run_without_c": (now or datetime.now()).strftime('%Y-%m-%d'),
                                "research_presets": list(research), "shadow_presets": list(shadow), "adr": "ADR-0019 B",
                                "note": "research_signal_log.csv rows before this date were c1+c2+d1+d2+d3 (blank 'presets' cell); "
                                        "c keeps logging to live_predictions.csv as a shadow record"}, indent=1))
    return True


def describe_active_presets(research: Sequence[str], shadow: Sequence[str]) -> str:
    """ One line for Telegram / member listings. """
    return f"Research presets: {', '.join(research) or 'none'}" + (f" (shadow, logged only: {', '.join(shadow)})" if shadow else "")


def shadow_skip_note(problems: Dict[str, str], today, state: dict) -> Optional[str]:
    """
    The one line a day that says the c shadow record skipped a preset (missing/stale checkpoint, unfillable window). From the
    cutover on, nothing else reports c (not the staleness tag, not the startup hold, not the dashboard model check).
    Returns the line the first time per ``today`` for a given set of problems, else None; ``state`` is the caller's memory.
    """
    if not problems:
        state.pop("last", None)
        return None
    key = (str(today), tuple(sorted(problems.items())))
    if state.get("last") == key:
        return None
    state["last"] = key
    return "[shadow skipped] " + "; ".join(f"{p}: {why}" for p, why in sorted(problems.items())) + f" ({today}; c is shadow-only, ADR-0019)"
