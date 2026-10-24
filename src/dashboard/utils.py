"""
Cross-cutting, project-code-free helpers shared by every dashboard page.

Deliberately kept free of any ``src.pipeline`` import (DASHBOARD_AGENDA.md §7.1): this module only
knows about files, dates, German formatting and the ``LoadResult`` contract every loader in
``data_access.py`` returns.

2026-10-24 redesign: adds iCloud-aware safe file reading. The repo lives in iCloud Drive; a file
macOS has evicted ("dataless", ``SF_DATALESS`` flag) raises ``OSError(11, 'Resource deadlock
avoided')`` when read from a sandboxed process -- the exact error that has been killing the
scheduled ``predict_and_trade`` runs since 2026-10-12. Every read here turns that into a clear
"Datei nicht verfügbar" message instead of a traceback.
"""
from __future__ import annotations

import errno
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

SF_DATALESS = 0x40000000  # macOS st_flags bit: file content lives only in iCloud, not on disk


@dataclass
class LoadResult:
    """
    Uniform return contract for every loader in ``data_access.py``.

    Every loader returns one of these instead of raising, so a missing, evicted or malformed file
    degrades to a clear message rather than a page-killing traceback (DASHBOARD_AGENDA.md §7.4).

    Attributes
    ----------
    ok : bool
        True if the loader produced usable data.
    data : Any
        The payload -- always an empty-safe value (empty DataFrame/dict/list) when ``ok`` is False.
    message : str
        Human-readable (German) status line for the UI.
    error : str, optional
        Underlying exception text, only set for genuine errors (not for "no data yet").
    source_path : Path, optional
        The file or directory the data came from.
    mtime : pandas.Timestamp, optional
        Modification time of the newest contributing file.
    """
    ok: bool
    data: Any = None
    message: str = ""
    error: Optional[str] = None
    source_path: Optional[Path] = None
    mtime: Optional[pd.Timestamp] = None


# --------------------------------------------------------------------------------------------
# iCloud-aware file helpers
# --------------------------------------------------------------------------------------------
class FileUnavailable(Exception):
    """Raised by the safe readers when a file is missing or evicted from local iCloud storage."""


def is_dataless(path: Path) -> bool:
    """True if macOS reports the file as evicted to iCloud (content not on local disk)."""
    try:
        return bool(getattr(os.stat(path), "st_flags", 0) & SF_DATALESS)
    except OSError:
        return False


def dataless_files(paths: Iterable[Path]) -> list[Path]:
    """Subset of ``paths`` that are currently iCloud-evicted."""
    return [p for p in paths if is_dataless(p)]


def describe_os_error(path: Path, exc: BaseException) -> str:
    """German one-liner for an OSError while reading ``path``."""
    if isinstance(exc, OSError) and exc.errno == errno.EDEADLK:
        return (f"Datei nicht verfügbar: '{path.name}' liegt nur in iCloud (nicht lokal geladen). "
                f"Abhilfe im Terminal: cat \"{path}\" > /dev/null")
    if isinstance(exc, FileNotFoundError):
        return f"Datei nicht verfügbar: '{path.name}' existiert nicht."
    return f"Datei nicht verfügbar: '{path.name}' ({exc})"


def safe_read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """``pd.read_csv`` that converts missing/evicted-file errors into ``FileUnavailable``."""
    path = Path(path)
    if not path.exists():
        raise FileUnavailable(f"Datei nicht verfügbar: '{path.name}' existiert nicht.")
    try:
        return pd.read_csv(path, **kwargs)
    except OSError as e:
        raise FileUnavailable(describe_os_error(path, e)) from e


def safe_read_text(path: Path, tail_bytes: Optional[int] = None) -> str:
    """Read a text file (optionally only its last ``tail_bytes``), raising ``FileUnavailable``."""
    path = Path(path)
    if not path.exists():
        raise FileUnavailable(f"Datei nicht verfügbar: '{path.name}' existiert nicht.")
    try:
        with open(path, "rb") as fh:
            if tail_bytes is not None:
                size = fh.seek(0, os.SEEK_END)
                fh.seek(max(0, size - tail_bytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError as e:
        raise FileUnavailable(describe_os_error(path, e)) from e


def file_mtime(path: Path) -> Optional[pd.Timestamp]:
    try:
        return pd.Timestamp.fromtimestamp(Path(path).stat().st_mtime)
    except OSError:
        return None


def newest_file(directory: Path, pattern: str = "*.csv", contains: Optional[str] = None) -> Optional[Path]:
    """
    Newest file in ``directory`` matching ``pattern`` (and containing ``contains`` in its name).

    Files in this project start with a ``YYYY-MM-DD HH_MM_SS`` timestamp, so the lexicographically
    largest name is the newest one -- sorting by name avoids stat-ing (and possibly tripping over)
    every file in large directories.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    files = [p for p in directory.glob(pattern) if p.is_file() and (contains is None or contains in p.name)]
    return max(files, key=lambda p: p.name) if files else None


# --------------------------------------------------------------------------------------------
# German formatting
# --------------------------------------------------------------------------------------------
_WEEKDAYS_DE = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]


def fmt_date(ts, with_time: bool = False, with_weekday: bool = False) -> str:
    """26.08.2026 / Mi 26.08.2026 16:59"""
    if ts is None or pd.isna(ts):
        return "–"
    ts = pd.Timestamp(ts)
    s = ts.strftime("%d.%m.%Y")
    if with_weekday:
        s = f"{_WEEKDAYS_DE[ts.weekday()]} {s}"
    if with_time:
        s += ts.strftime(" %H:%M")
    return s


def fmt_age(ts, now: Optional[pd.Timestamp] = None) -> str:
    """'vor 3 Std.' / 'vor 59 Tagen' / 'heute'."""
    if ts is None or pd.isna(ts):
        return "unbekannt"
    now = now or pd.Timestamp.now()
    delta = now - pd.Timestamp(ts)
    secs = delta.total_seconds()
    if secs < 0:
        return "in der Zukunft"
    if secs < 3600:
        return f"vor {int(secs // 60)} Min."
    if secs < 86400:
        return f"vor {int(secs // 3600)} Std."
    days = int(secs // 86400)
    return "vor 1 Tag" if days == 1 else f"vor {days} Tagen"


def fmt_num(x, decimals: int = 0) -> str:
    """German thousands/decimal separators: 1.134.279,88"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pct(x, decimals: int = 1, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x * 100:+.{decimals}f}" if signed else f"{x * 100:.{decimals}f}"
    return s.replace(".", ",") + " %"


def business_days_between(start, end) -> int:
    """Number of weekdays strictly after ``start``'s date up to and including ``end``'s date."""
    if start is None or pd.isna(start):
        return 10 ** 6
    s = pd.Timestamp(start).normalize() + pd.Timedelta(days=1)
    e = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    if e <= s:
        return 0
    return int(np.busday_count(s.date(), e.date()))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (honest for small n)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
