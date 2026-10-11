"""
Interpolation / preprocessing gate (2026-08-16).

Why a separate gate from `data_quality.py`
------------------------------------------
`data_quality.py` validates a *series*: is it the right instrument, fresh, complete, big enough.
This gate validates a *transformation*: was filling these gaps legitimate?

That distinction matters because interpolation is not uniformly good or bad — it depends entirely on
**where** the gaps are, **how long** they run, and **how often**:

* One missing hourly print inside an otherwise-observed trading day — filling it is reasonable.
* Six consecutive hours across a European morning where the instrument barely trades — filling that
  manufactures a price history that never existed.
* Any fill spanning a weekend or exchange holiday — never legitimate; there was no market.

This project has already been burned by the aggregate version of this: the synthetic 60min series,
built by interpolating daily closes up to hourly, correlates only **0.352** with real hourly returns
(`FINDINGS_LEDGER.md` #59). It passed every freshness/NaN/integrity check, because on those axes it
was flawless. The information simply wasn't there.

The coverage signal
-------------------
The gate's second job — arguably the more valuable one — is to emit a per-timestamp record of what
was **observed** versus **filled**, so downstream consumers can act on it rather than being unable to
tell the difference. `coverage_series()` and `hourly_coverage()` are that output.

Two intended uses in the trading layer:

1. **As a feature** — the model can learn that a thinly-observed window is less informative, instead
   of treating a filled bar as equally real.
2. **As a trade filter** — refuse to act on a signal whose rolling window is mostly manufactured.
   `is_window_trustworthy()` supports exactly this check at decision time.

Without it, an interpolated bar and a genuine print are indistinguishable everywhere downstream —
which is precisely how the synthetic-60min problem survived as long as it did.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.pipeline.data_quality import QualityIssue


@dataclass
class InterpolationReport:
    """What a resampling/interpolation step actually did, and whether it was defensible."""
    n_output: int
    n_observed: int
    n_filled: int
    filled_fraction: float
    max_consecutive_filled: int
    longest_gap_hours: float
    weekend_or_holiday_spans: int
    hourly_coverage: dict = field(default_factory=dict)     # hour-of-day -> observed fraction
    issues: list = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(i.severity == "fail" for i in self.issues)

    @property
    def passed(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        head = (f"{self.n_observed:,} observed / {self.n_filled:,} filled "
                f"({self.filled_fraction:.1%} manufactured), "
                f"longest run {self.max_consecutive_filled} bars")
        if not self.issues:
            return "PASS — " + head
        verdict = "FAIL" if self.failed else "PASS (with warnings)"
        return (f"{verdict} — {head}\n"
                + "\n".join(f"  [{i.severity}] {i.check}: {i.message}" for i in self.issues))


def _observed_mask(interpolated_index: pd.DatetimeIndex, raw: pd.Series,
                   tolerance: pd.Timedelta) -> np.ndarray:
    """True where an output timestamp is backed by a raw observation within `tolerance`."""
    if raw.empty:
        return np.zeros(len(interpolated_index), dtype=bool)
    raw_idx = raw.dropna().index
    pos = raw_idx.get_indexer(interpolated_index, method="nearest")
    delta = np.abs((raw_idx[pos] - interpolated_index).to_numpy(dtype="timedelta64[ns]"))
    return delta <= np.timedelta64(tolerance)


def gate_interpolation(raw: pd.Series, interpolated: pd.Series,
                       max_filled_fraction: float = 0.50,
                       max_consecutive_filled: int = 4,
                       tolerance: pd.Timedelta = None,
                       label: str = "series") -> InterpolationReport:
    """
    Judge whether an interpolation step produced defensible data.

    Parameters
    ----------
    raw : pd.Series
        The observed series the interpolation was built FROM.
    interpolated : pd.Series
        The resampled/filled output.
    max_filled_fraction : float
        Above this share of manufactured bars the output is not a measurement of the market any more.
        Default 0.50 — deliberately permissive, because upsampling legitimately fills a lot; the
        synthetic 60min series sat far above it.
    max_consecutive_filled : int
        Longest tolerable run of consecutive filled bars. A long unbroken run means a real gap was
        bridged rather than a print being patched.
    tolerance : pd.Timedelta, optional
        How close a raw observation must be to count as backing an output bar. Defaults to half the
        output's own sampling interval.
    """
    issues = []
    if interpolated.empty:
        return InterpolationReport(0, 0, 0, float("nan"), 0, float("nan"), 0,
                                   issues=[QualityIssue("interpolation", "fail", "empty output")])

    idx = pd.DatetimeIndex(interpolated.index)
    if tolerance is None:
        step = pd.Series(idx).diff().dropna().median()
        tolerance = (step / 2) if pd.notna(step) else pd.Timedelta(minutes=30)

    observed = _observed_mask(idx, raw, tolerance)
    n_obs, n_out = int(observed.sum()), len(idx)
    n_fill = n_out - n_obs
    frac = n_fill / n_out

    # longest unbroken run of manufactured bars
    longest, run = 0, 0
    for ok in observed:
        run = 0 if ok else run + 1
        longest = max(longest, run)

    # largest gap in the RAW data that interpolation had to bridge
    raw_gaps = pd.Series(raw.dropna().index).diff().dropna()
    longest_gap_h = float(raw_gaps.max().total_seconds() / 3600) if len(raw_gaps) else 0.0

    # fills spanning a weekend/holiday: no market existed, so no value can be inferred
    weekend_spans, weekend_bars = 0, 0
    if len(raw_gaps):
        raw_idx = raw.dropna().index
        for i, gap in enumerate(raw_gaps, start=1):
            if gap > pd.Timedelta(days=1):
                bridged = idx[(idx > raw_idx[i - 1]) & (idx < raw_idx[i])]
                if len(bridged):
                    weekend_spans += 1
                    weekend_bars += len(bridged)

    if frac > max_filled_fraction:
        issues.append(QualityIssue("interpolation", "fail",
                                   f"{frac:.1%} of {label} is manufactured (limit {max_filled_fraction:.0%}) — "
                                   f"this is mostly inference, not observation"))
    elif frac > max_filled_fraction / 2:
        issues.append(QualityIssue("interpolation", "warn",
                                   f"{frac:.1%} of {label} is manufactured"))
    if longest > max_consecutive_filled:
        issues.append(QualityIssue("interpolation", "fail",
                                   f"{longest} consecutive filled bars (limit {max_consecutive_filled}) — "
                                   f"a real gap was bridged, not a single print patched"))
    if weekend_spans:
        # Severity scales with how much was manufactured, not merely that it happened: a single
        # forward-filled bar just past a Friday close is a minor artefact, whereas bridging a whole
        # closed weekend fabricates a price path for a market that did not exist.
        bars_per_span = weekend_bars / weekend_spans
        sev = "warn" if bars_per_span <= 2 else "fail"
        issues.append(QualityIssue("interpolation", sev,
                                   f"{weekend_spans} fill(s) span a >1-day gap (weekend/holiday), "
                                   f"{bars_per_span:.1f} bars each — no market existed to interpolate across"))

    # per-hour observed fraction: the coverage signal, and the thing that reveals a SYSTEMATIC
    # (rather than scattered) shortfall -- e.g. a US-listed instrument thin every European morning.
    cov = {}
    for h in sorted(set(idx.hour)):
        sel = idx.hour == h
        cov[int(h)] = float(observed[sel].mean()) if sel.any() else 0.0
    thin = [h for h, c in cov.items() if c < 0.25]
    if thin:
        issues.append(QualityIssue("interpolation", "warn",
                                   f"hours {thin} are <25% observed — coverage is systematically thin "
                                   f"there, not randomly missing"))

    return InterpolationReport(n_output=n_out, n_observed=n_obs, n_filled=n_fill,
                               filled_fraction=frac, max_consecutive_filled=longest,
                               longest_gap_hours=longest_gap_h,
                               weekend_or_holiday_spans=weekend_spans,
                               hourly_coverage=cov, issues=issues)


# --------------------------------------------------------------------------------------
# The coverage signal, for consumption by the trading layer
# --------------------------------------------------------------------------------------
def coverage_series(raw: pd.Series, interpolated: pd.Series,
                    tolerance: pd.Timedelta = None) -> pd.Series:
    """
    Per-timestamp coverage: 1.0 where the bar is backed by a real observation, 0.0 where manufactured.

    This is the artefact the trading layer needs and currently does not have — without it an
    interpolated bar and a genuine print are indistinguishable everywhere downstream. Use as a model
    feature, or aggregate it with `is_window_trustworthy` as a trade filter.
    """
    idx = pd.DatetimeIndex(interpolated.index)
    if tolerance is None:
        step = pd.Series(idx).diff().dropna().median()
        tolerance = (step / 2) if pd.notna(step) else pd.Timedelta(minutes=30)
    return pd.Series(_observed_mask(idx, raw, tolerance).astype(float), index=idx, name="coverage")


def is_window_trustworthy(coverage: pd.Series, window_end, window_size: int,
                          min_observed_fraction: float = 0.60) -> bool:
    """
    Decision-time check: is the rolling window feeding this prediction mostly real?

    Intended for `predict_and_trade` — a recommendation derived from a largely manufactured window
    should be suppressed rather than traded, in the same spirit as the existing `half_execution`
    guard that withholds trades when cash/holdings data is stale.
    """
    window = coverage.loc[:window_end].tail(window_size)
    if len(window) < window_size:
        return False                      # not enough history to judge -> do not trade on it
    return float(window.mean()) >= min_observed_fraction
