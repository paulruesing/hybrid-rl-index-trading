"""
Data-quality gate for every series entering the pipeline (2026-08-12).

Why this exists
---------------
Every check here is derived from a failure this project actually shipped, not from a generic
data-quality checklist. The gate would have caught each one at ingest instead of months later:

| check          | the incident it would have caught                                              |
|----------------|--------------------------------------------------------------------------------|
| `fidelity`     | #59 — the AV ETF proxy correlates only **0.805** with the DAX (66% of DAX vol is |
|                | tracking error), and the synthetic 60min series only **0.352** with real hourly. |
|                | Every c/d predictor was trained on a ~35%-not-the-index target for the project's |
|                | entire life.                                                                     |
| `capacity`     | #53 — b1 fitted 100,033 parameters to **54 samples** (1,852 params/sample).       |
| `alignment`    | #51 — price carried scraped intraday rows while volume did not, so price ran ~1  |
|                | trading day ahead; every volume-feature predictor became untrainable.            |
| `freshness`    | the 4-month silent scraper outage; #44's prediction log frozen at 2015.          |
| `integrity`    | general NaN / non-positive / degenerate-series protection.                       |
| `consistency`  | this session — b-presets trained on pure DAX (level ~26,466) while the env and    |
|                | backtest stepped on ETF-derived prices (level ~47.2). Nothing compared them.      |

Design: two layers
------------------
1. **This module — deterministic, in-path, runs on every download.** Fast, reproducible, no network
   or model calls, fails loudly. This is the actual gate.
2. **An LLM auditor (`.claude/agents/data-quality-auditor.md`) — out-of-path, periodic.** Reviews
   gate output, investigates anomalies the fixed thresholds only flag rather than explain, and
   reasons about failure modes nobody has encoded yet. Deliberately NOT in the data path: an LLM
   there would be slow, non-deterministic and expensive, and a gate that is any of those gets
   disabled the first time it is inconvenient.

The consistency mechanism
-------------------------
Stage mismatches are invisible to any single-series check, so each series carries a
`SeriesFingerprint` and each stage (train / backtest / deploy) *registers* the fingerprint it used.
`check_consistency` then compares them. That is what makes "same instrument everywhere" verifiable
rather than assumed — the failure this session was precisely that nobody could see the two levels
side by side.
"""
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Optional
import hashlib
import json

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Fingerprints
# --------------------------------------------------------------------------------------
@dataclass
class SeriesFingerprint:
    """Identity + shape of one series, cheap enough to record at every stage."""
    name: str
    source: str            # e.g. 'dukascopy:E_DAAX', 'alphavantage:DAX(ETF)', 'yfinance:^GDAXI'
    instrument: str        # the ECONOMIC thing it represents, e.g. 'DAX index' vs 'DAX ETF (USD)'
    resolution: str
    n_points: int
    start: str
    end: str
    median_level: float    # order-of-magnitude signature: ~26,466 (index) vs ~47 (ETF share)
    return_std: float
    value_hash: str        # exact-content hash, so silent mutation is detectable

    @classmethod
    def from_series(cls, series: pd.Series, name: str, source: str, instrument: str,
                    resolution: str) -> "SeriesFingerprint":
        s = series.dropna()
        if s.empty:
            raise ValueError(f"cannot fingerprint an empty series ({name!r}).")
        rets = np.log(s.astype(float)).diff().dropna()
        h = hashlib.sha256(np.ascontiguousarray(s.values, dtype="float64").tobytes()).hexdigest()[:16]
        return cls(name=name, source=source, instrument=instrument, resolution=resolution,
                   n_points=len(s), start=str(s.index.min()), end=str(s.index.max()),
                   median_level=float(np.median(s.values)),
                   return_std=float(rets.std()) if len(rets) else float("nan"),
                   value_hash=h)


@dataclass
class QualityIssue:
    check: str
    severity: str          # 'fail' blocks ingest/promotion; 'warn' is recorded and surfaced
    message: str


@dataclass
class QualityReport:
    fingerprint: Optional[SeriesFingerprint]
    issues: list = field(default_factory=list)
    checked_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def failed(self) -> bool:
        return any(i.severity == "fail" for i in self.issues)

    @property
    def passed(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        if not self.issues:
            return "PASS — no issues"
        head = "FAIL" if self.failed else "PASS (with warnings)"
        return head + "\n" + "\n".join(f"  [{i.severity}] {i.check}: {i.message}" for i in self.issues)


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------
def check_integrity(series: pd.Series, max_zero_move_frac: float = 0.30) -> list:
    """NaNs, non-positive prices, duplicate/unsorted index, degenerate (flat) series."""
    out = []
    s = series
    if s.empty:
        return [QualityIssue("integrity", "fail", "series is empty")]
    if s.isna().any():
        out.append(QualityIssue("integrity", "fail", f"{int(s.isna().sum())} NaN values"))
    if (s.dropna() <= 0).any():
        out.append(QualityIssue("integrity", "fail", f"{int((s.dropna() <= 0).sum())} non-positive values"))
    if not s.index.is_monotonic_increasing:
        out.append(QualityIssue("integrity", "fail", "index is not sorted ascending"))
    if s.index.has_duplicates:
        out.append(QualityIssue("integrity", "fail", f"{int(s.index.duplicated().sum())} duplicate timestamps"))
    rets = np.log(s.dropna().astype(float)).diff().dropna()
    if len(rets):
        zero_frac = float((rets == 0).mean())
        if zero_frac > max_zero_move_frac:
            out.append(QualityIssue("integrity", "warn",
                                    f"{zero_frac:.1%} of returns are exactly zero — possible stale/padded data"))
        if rets.std() == 0:
            out.append(QualityIssue("integrity", "fail", "series is completely flat (zero variance)"))
    return out


def check_freshness(series: pd.Series, max_age_days: float, now: pd.Timestamp = None) -> list:
    """Staleness relative to what this series' own cadence implies. Catches silent feed outages."""
    now = pd.Timestamp.now() if now is None else now
    age = (now - pd.Timestamp(series.index.max())).total_seconds() / 86400.0
    if age > max_age_days:
        return [QualityIssue("freshness", "fail",
                             f"last observation is {age:.1f}d old (limit {max_age_days:.1f}d) — feed may be dead")]
    return []


def check_fidelity(series: pd.Series, reference: pd.Series, min_return_corr: float = 0.97,
                   label: str = "reference") -> list:
    """
    Does this series actually represent what we think it represents?

    THE check that was missing. A proxy can look perfectly healthy on every other axis — no NaNs,
    fresh, plausible vol — while tracking something materially different. Compared on RETURNS, since
    levels differ legitimately (index points vs ETF share price) but returns must agree if the two
    represent the same economic exposure.
    """
    j = pd.DataFrame({"a": series, "b": reference}).dropna()
    if len(j) < 30:
        return [QualityIssue("fidelity", "warn", f"only {len(j)} overlapping points with {label}; not comparable")]
    r = np.log(j).diff().dropna()
    corr = float(np.corrcoef(r["a"], r["b"])[0, 1])
    te = float((r["a"] - r["b"]).std())
    rel_te = te / float(r["b"].std()) if r["b"].std() else float("inf")
    out = []
    if corr < min_return_corr:
        out.append(QualityIssue("fidelity", "fail",
                                f"return correlation with {label} is {corr:.4f} (< {min_return_corr}); "
                                f"tracking error {rel_te:.1%} of reference vol — this series is not a "
                                f"faithful stand-in"))
    elif rel_te > 0.25:
        out.append(QualityIssue("fidelity", "warn",
                                f"corr {corr:.4f} acceptable but tracking error is {rel_te:.1%} of reference vol"))
    return out


def check_alignment(primary: pd.Series, secondary: pd.Series, primary_name: str = "price",
                    secondary_name: str = "volume") -> list:
    """Two series that must be usable together (e.g. price + volume) actually share coverage."""
    if primary.empty or secondary.empty:
        return [QualityIssue("alignment", "fail", "one of the series is empty")]
    p_end, s_end = pd.Timestamp(primary.index.max()), pd.Timestamp(secondary.index.max())
    out = []
    if p_end != s_end:
        out.append(QualityIssue("alignment", "warn",
                                f"{primary_name} ends {p_end} but {secondary_name} ends {s_end} — "
                                f"callers must clip to common coverage before joint use"))
    missing = primary.index.difference(secondary.index)
    if len(missing):
        frac = len(missing) / max(len(primary), 1)
        sev = "fail" if frac > 0.02 else "warn"
        out.append(QualityIssue("alignment", sev,
                                f"{len(missing)} {primary_name} timestamps ({frac:.2%}) absent from {secondary_name}"))
    return out


def check_capacity(n_samples: int, n_parameters: int, min_samples_per_param: float = 1.0) -> list:
    """
    Is there enough data to fit this model at all?

    Ratios below ~1 sample/parameter mean the model can memorise its training set; #53 measured
    b1 at 1,852 parameters PER SAMPLE, and it duly scored worse than random until the data was fixed.
    """
    if n_samples <= 0:
        return [QualityIssue("capacity", "fail", "zero training samples")]
    ratio = n_samples / max(n_parameters, 1)
    if ratio < min_samples_per_param:
        return [QualityIssue("capacity", "fail",
                             f"{n_samples:,} samples for {n_parameters:,} parameters "
                             f"({n_parameters / n_samples:,.0f} params/sample) — severely overparameterised")]
    return []


# --------------------------------------------------------------------------------------
# The gate + the cross-stage consistency registry
# --------------------------------------------------------------------------------------
def gate_download(series: pd.Series, name: str, source: str, instrument: str, resolution: str,
                  max_age_days: float, reference: pd.Series = None, reference_label: str = "reference",
                  min_return_corr: float = 0.97) -> QualityReport:
    """
    Run every applicable check on a freshly downloaded series. Call BEFORE persisting or promoting.

    Returns a report rather than raising, so the caller decides whether a `fail` blocks the write —
    but the intended use is `if not report.passed: refuse to promote`.
    """
    issues = []
    issues += check_integrity(series)
    if not any(i.severity == "fail" for i in issues):     # freshness on a broken series is noise
        issues += check_freshness(series, max_age_days)
    if reference is not None:
        issues += check_fidelity(series, reference, min_return_corr=min_return_corr, label=reference_label)
    fp = None
    try:
        fp = SeriesFingerprint.from_series(series, name, source, instrument, resolution)
    except ValueError as e:
        issues.append(QualityIssue("fingerprint", "fail", str(e)))
    return QualityReport(fingerprint=fp, issues=issues)


def register_stage(fingerprint: SeriesFingerprint, stage: str, registry_path: Path) -> None:
    """
    Record which data a stage used. `stage` is one of 'train' / 'backtest' / 'deploy'.

    Cheap by design so it can be called unconditionally — the whole point is that a mismatch becomes
    visible without anyone having to suspect one.
    """
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(registry_path.read_text()) if registry_path.exists() else []
    rows.append({"stage": stage, "recorded_at": datetime.now().isoformat(), **asdict(fingerprint)})
    registry_path.write_text(json.dumps(rows, indent=2))


def check_consistency(registry_path: Path, series_name: str, level_tolerance: float = 0.05) -> QualityReport:
    """
    Compare the most recent fingerprint each stage registered for one logical series.

    Catches the exact class of bug that produced this module: training on one instrument while
    backtesting/deploying on another. `median_level` is the strongest signal — an index at ~26,466
    against an ETF share at ~47 is a 500x gap that no threshold tuning would ever explain away.
    """
    registry_path = Path(registry_path)
    if not registry_path.exists():
        return QualityReport(None, [QualityIssue("consistency", "warn", f"no registry at {registry_path}")])
    rows = [r for r in json.loads(registry_path.read_text()) if r["name"] == series_name]
    if not rows:
        return QualityReport(None, [QualityIssue("consistency", "warn", f"no entries for {series_name!r}")])

    latest = {}
    for r in rows:                                    # rows are appended chronologically
        latest[r["stage"]] = r
    issues = []
    stages = sorted(latest)
    if len(stages) < 2:
        issues.append(QualityIssue("consistency", "warn",
                                   f"only stage(s) {stages} registered for {series_name!r} — nothing to compare"))
    for a, b in [(stages[i], stages[j]) for i in range(len(stages)) for j in range(i + 1, len(stages))]:
        ra, rb = latest[a], latest[b]
        if ra["instrument"] != rb["instrument"]:
            issues.append(QualityIssue("consistency", "fail",
                                       f"{a} used instrument {ra['instrument']!r} but {b} used {rb['instrument']!r}"))
        if ra["source"] != rb["source"]:
            issues.append(QualityIssue("consistency", "warn",
                                       f"{a} sourced from {ra['source']!r} but {b} from {rb['source']!r}"))
        lo, hi = sorted((ra["median_level"], rb["median_level"]))
        if hi > 0 and (hi - lo) / hi > level_tolerance:
            issues.append(QualityIssue("consistency", "fail",
                                       f"{a} median level {ra['median_level']:,.2f} vs {b} "
                                       f"{rb['median_level']:,.2f} — differ by {(hi - lo) / hi:.1%}"))
    return QualityReport(latest[stages[-1]] if stages else None, issues)
