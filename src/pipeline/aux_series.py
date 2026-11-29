"""
Daily FX and implied-volatility series for PHASE2_PLAN (steps P2-D1/P2-D2). Research code only; not imported
by `workflow.py`.

Stored raw per source in Postgres table `aux_daily` (`series_id`, `obs_date`, `value`, `unit`, `source`,
`source_key`, `fetched_at`) and spliced on read.

| series_id          | unit              | span               | source |
|--------------------|-------------------|--------------------|--------|
| `dem_per_usd_bbk`  | DEM per 1 USD     | 1948 -> 1998-12-30 | Bundesbank BBEX3.D.USD.DEM.AA.AC.000 (Frankfurt official fixing, ~13:00 CET) |
| `dem_per_gbp_bbk`  | DEM per 1 GBP     | 1949 -> 1998-12-30 | Bundesbank BBEX3.D.GBP.DEM.AA.AC.000 |
| `dem_per_100jpy_bbk` | DEM per 100 JPY | 1969 -> 1998-12-30 | Bundesbank BBEX3.D.JPY.DEM.AA.AC.000 |
| `usd_per_eur_ecb`  | USD per 1 EUR     | 1999-01-04 ->      | ECB EXR.D.USD.EUR.SP00.A (reference rate, 14:15 CET) |
| `gbp_per_eur_ecb`  | GBP per 1 EUR     | 1999-01-04 ->      | ECB EXR.D.GBP.EUR.SP00.A |
| `jpy_per_eur_ecb`  | JPY per 1 EUR     | 1999-01-04 ->      | ECB EXR.D.JPY.EUR.SP00.A |
| `usd_per_gbp_fred` | USD per 1 GBP     | 1971 ->            | FRED DEXUSUK (NY noon; cross-check only) |
| `jpy_per_usd_fred` | JPY per 1 USD     | 1971 ->            | FRED DEXJPUS (cross-check only) |
| `usd_per_eur_fred` | USD per 1 EUR     | 1999 ->            | FRED DEXUSEU (cross-check only) |
| `vix_fred`         | index points      | 1990-01-02 ->      | FRED VIXCLS (Cboe VIX close, 15:15 CT = 22:15 CET) |
| `vix_yf`           | index points      | 1990-01-02 ->      | yfinance ^VIX close (second source) |
| `v2tx_stoxx`       | index points      | 1999-01-04 ->      | STOXX `h_v2tx.txt` (VSTOXX; sensitivity only) |
| `v1x_stoxx`        | index points      | 2005-02-01 ->      | STOXX `h_v1x.txt` (VDAX-NEW; sensitivity only) |
| `fr_{uk,japan,germany}_{wdiv,xdiv}_m` | % return per month | 1975-01 -> 2025-12 | Kenneth French data library, International Countries (value-weight, **local-currency** returns, "All 4 Data Items Not Reqd" block), with and without dividends. **Monthly**, stamped on the 1st of the month. |

The French with-minus-without-dividend difference is the country market's monthly dividend return
(PHASE2_PLAN P2-D3). It is a broad-market dividend series, not the FTSE 100's or Nikkei 225's own.
**Licences:** STOXX data is STOXX copyright, and the French data is free academic data (cite it). Both stay in
the local Postgres only and are never committed to the repo. MSCI and Nikkei TR were not stored: their terms
forbid populating a database.

FRED's DEM/USD daily series `DEXGEUS` returns an error page (checked 2026-11-29, 3 URL forms, retried);
the Bundesbank Frankfurt fixings replace it (PHASE2_PLAN P2-A1 item 2).

**Pre-1999 EUR conversion:** the irrevocable rate 1 EUR = 1.95583 DEM. Local currency per EUR =
1.95583 / (DEM per local unit). FX is used for return conversion only, never as a signal (PHASE2_PLAN §3).
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from sqlalchemy import text
from sqlalchemy.engine import Engine

DEM_PER_EUR = 1.95583
_BBK = "https://api.statistiken.bundesbank.de/rest/data/BBEX3/{key}?format=csv&lang=en"
_ECB = "https://data-api.ecb.europa.eu/service/data/EXR/{key}?format=csvdata"
_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={key}"

SOURCES = {
    "dem_per_usd_bbk": dict(kind="bbk", key="D.USD.DEM.AA.AC.000", unit="DEM per 1 USD", source="Deutsche Bundesbank"),
    "dem_per_gbp_bbk": dict(kind="bbk", key="D.GBP.DEM.AA.AC.000", unit="DEM per 1 GBP", source="Deutsche Bundesbank"),
    "dem_per_100jpy_bbk": dict(kind="bbk", key="D.JPY.DEM.AA.AC.000", unit="DEM per 100 JPY", source="Deutsche Bundesbank"),
    "usd_per_eur_ecb": dict(kind="ecb", key="D.USD.EUR.SP00.A", unit="USD per 1 EUR", source="ECB Data Portal"),
    "gbp_per_eur_ecb": dict(kind="ecb", key="D.GBP.EUR.SP00.A", unit="GBP per 1 EUR", source="ECB Data Portal"),
    "jpy_per_eur_ecb": dict(kind="ecb", key="D.JPY.EUR.SP00.A", unit="JPY per 1 EUR", source="ECB Data Portal"),
    "usd_per_gbp_fred": dict(kind="fred", key="DEXUSUK", unit="USD per 1 GBP", source="FRED"),
    "jpy_per_usd_fred": dict(kind="fred", key="DEXJPUS", unit="JPY per 1 USD", source="FRED"),
    "usd_per_eur_fred": dict(kind="fred", key="DEXUSEU", unit="USD per 1 EUR", source="FRED"),
    "vix_fred": dict(kind="fred", key="VIXCLS", unit="index points", source="FRED (Cboe)"),
    "vix_yf": dict(kind="yf", key="^VIX", unit="index points", source="yfinance"),
    "v2tx_stoxx": dict(kind="stoxx", key="h_v2tx", unit="index points", source="STOXX"),
    "v1x_stoxx": dict(kind="stoxx", key="h_v1x", unit="index points", source="STOXX"),
}
_FRENCH_FILES = {"uk": "UK.Dat", "japan": "Japan.Dat", "germany": "Germany.Dat"}
_FRENCH_ZIP = {"wdiv": "F-F_International_Countries", "xdiv": "F-F_International_Countries_Wout_Div"}
for _c, _f in _FRENCH_FILES.items():
    for _v, _z in _FRENCH_ZIP.items():
        SOURCES[f"fr_{_c}_{_v}_m"] = dict(kind="french", key=f"{_z}.zip:{_f}", unit="% return per month (local ccy)",
                                          source="Kenneth French data library")
# (pre-1999 Bundesbank series, DEM-per-unit scale, 1999+ ECB series)
FX_SPLICE = {"USD": ("dem_per_usd_bbk", 1.0, "usd_per_eur_ecb"),
             "GBP": ("dem_per_gbp_bbk", 1.0, "gbp_per_eur_ecb"),
             "JPY": ("dem_per_100jpy_bbk", 100.0, "jpy_per_eur_ecb")}


# ---------------------------------------------------------------- parse / fetch
def parse(series_id: str, raw: str) -> pd.Series:
    """
    Parse one source body into a float Series indexed by observation date (sorted, de-duplicated, NaN dropped).

    Bundesbank CSVs carry ~8 metadata rows before the data; only rows starting with an ISO date are data,
    and '.' marks a missing value. ECB csvdata uses TIME_PERIOD/OBS_VALUE; FRED uses DATE,VALUE with '.'.
    """
    kind = SOURCES[series_id]["kind"]
    if kind == "bbk":
        rows = [ln.split(",")[:2] for ln in raw.splitlines() if len(ln) >= 10 and ln[:4].isdigit() and ln[4] == "-"]
        s = pd.Series(pd.to_numeric([r[1] for r in rows], errors="coerce"),
                      index=pd.to_datetime([r[0] for r in rows]))
    elif kind == "ecb":
        df = pd.read_csv(io.StringIO(raw))
        s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=pd.to_datetime(df["TIME_PERIOD"]))
    elif kind == "stoxx":
        rows = [ln.split(";") for ln in raw.splitlines()[1:] if ln.count(";") == 2]
        s = pd.Series(pd.to_numeric([r[2] for r in rows], errors="coerce"),
                      index=pd.to_datetime([r[0] for r in rows], format="%d.%m.%Y"))
    elif kind == "french":
        return parse_french_local_monthly(raw).rename(series_id)
    elif kind == "fred":
        df = pd.read_csv(io.StringIO(raw))
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    else:
        raise ValueError(kind)
    s = s.dropna().sort_index()
    s = s[s > 0]
    return s[~s.index.duplicated(keep="last")].rename(series_id)


def parse_french_local_monthly(raw: str) -> pd.Series:
    """
    The monthly 'Mkt' column of the **Value-Weight Local Returns, All 4 Data Items Not Reqd** block of a
    French international country file (% per month), indexed on the 1st of each month.

    The file holds 8 blocks: monthly {Dollar, Local} x {Not Reqd, Required}, then the same annually. The block
    is located by its header text, not by position, and ends at the first non-YYYYMM row.
    """
    lines = raw.splitlines()
    start = next(i for i, ln in enumerate(lines) if "Value-Weight Local" in ln and "Not Reqd" in ln)
    out = {}
    for ln in lines[start + 3:]:
        tok = ln.split()
        if not tok or not (tok[0].isdigit() and len(tok[0]) == 6):
            break
        out[pd.Timestamp(year=int(tok[0][:4]), month=int(tok[0][4:]), day=1)] = float(tok[1])
    s = pd.Series(out, dtype=float).sort_index()
    return s[s > -99.0]  # -99.99 = missing


def fetch(series_id: str, timeout: int = 120) -> pd.Series:
    """ Download one source. Raises on HTTP errors, a non-data body (e.g. an HTML error page) or no observations. """
    meta = SOURCES[series_id]
    if meta["kind"] == "yf":
        import yfinance as yf
        d = yf.Ticker(meta["key"]).history(period="max", auto_adjust=False)
        idx = pd.DatetimeIndex(d.index)
        idx = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        s = pd.Series(d["Close"].values, index=idx).dropna().sort_index()
        s = s[~s.index.duplicated(keep="last")].rename(series_id)
    elif meta["kind"] == "french":
        import zipfile
        zname, member = meta["key"].split(":")
        r = requests.get(f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{zname}", timeout=timeout,
                         headers={"User-Agent": "curl/8.7.1"})
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:  # read in memory; nothing is extracted or executed
            s = parse(series_id, z.read(member).decode("latin-1"))
    else:
        url = {"bbk": _BBK, "ecb": _ECB, "fred": _FRED,
               "stoxx": "https://www.stoxx.com/document/Indices/Current/HistoricalData/{key}.txt"}[meta["kind"]].format(key=meta["key"])
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "curl/8.7.1"})
        r.raise_for_status()
        if r.text.lstrip().lower().startswith("<!doctype html"):
            raise ValueError(f"{series_id}: source returned an HTML page, not data ({url})")
        s = parse(series_id, r.text)
    if s.empty:
        raise ValueError(f"{series_id}: no observations")
    return s


# ---------------------------------------------------------------- Postgres store
def ensure_schema(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS aux_daily (
                series_id  TEXT NOT NULL,
                obs_date   DATE NOT NULL,
                value      DOUBLE PRECISION NOT NULL,
                unit       TEXT NOT NULL,
                source     TEXT NOT NULL,
                source_key TEXT NOT NULL,
                fetched_at TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (series_id, obs_date)
            )"""))


def upsert(engine: Engine, series_id: str, s: pd.Series, fetched_at: datetime) -> int:
    from psycopg2.extras import execute_values
    meta = SOURCES[series_id]
    ensure_schema(engine)
    rows = [(series_id, d.date(), float(v), meta["unit"], meta["source"], meta["key"], fetched_at) for d, v in s.items()]
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            execute_values(cur, """
                INSERT INTO aux_daily (series_id, obs_date, value, unit, source, source_key, fetched_at) VALUES %s
                ON CONFLICT (series_id, obs_date) DO UPDATE SET value=EXCLUDED.value, unit=EXCLUDED.unit,
                    source=EXCLUDED.source, source_key=EXCLUDED.source_key, fetched_at=EXCLUDED.fetched_at""",
                           rows, page_size=5000)
        raw.commit()
    finally:
        raw.close()
    return len(rows)


def read(engine: Engine, series_id: str) -> pd.Series:
    df = pd.read_sql(text("SELECT obs_date, value FROM aux_daily WHERE series_id = :s ORDER BY obs_date"),
                     engine, params={"s": series_id}, parse_dates=["obs_date"])
    return pd.Series(df["value"].values, index=df["obs_date"], name=series_id)


# ---------------------------------------------------------------- accessors
def local_per_eur(ccy: str, sources: dict[str, pd.Series]) -> pd.Series:
    """
    Daily units of `ccy` per 1 EUR, 1969/1971+ (pre-1999 via the DEM fixing and 1.95583 DEM/EUR, ECB after).

    Parameters
    ----------
    ccy : str
        'USD', 'GBP' or 'JPY'. ('EUR' returns nothing; no conversion is needed.)
    sources : dict[str, pd.Series]
        series_id -> raw series (from `read` or `fetch`).

    Returns
    -------
    pd.Series
        Observation dates only (no fill). Pre-1999 values end 1998-12-30, ECB values start 1999-01-04.
    """
    bbk, scale, ecb = FX_SPLICE[ccy]
    pre = DEM_PER_EUR / (sources[bbk] / scale)
    pre = pre[pre.index <= "1998-12-31"]
    post = sources[ecb][sources[ecb].index >= "1999-01-01"]
    return pd.concat([pre, post]).rename(f"{ccy.lower()}_per_eur")


def coverage_report(sources: dict[str, pd.Series], fetched_at: datetime) -> str:
    """ Per-series span/count/gaps, plus cross-source checks (BBK crosses vs FRED, ECB vs FRED, VIX FRED vs yfinance). """
    lines = [f"Aux daily series coverage report (PHASE2_PLAN P2-D1/D2), fetched_at {fetched_at.isoformat()}", ""]
    for sid, s in sources.items():
        m = SOURCES[sid]
        if m["kind"] == "french":
            lines.append(f"{sid:20s} {m['source']} [{m['key']}]: {s.index.min().date()} -> {s.index.max().date()}, "
                         f"n={len(s)} months")
            continue
        gaps = np.busday_count(s.index[:-1].values.astype("datetime64[D]"), s.index[1:].values.astype("datetime64[D]"))
        big = int((gaps > 5).sum())
        r = np.log(s).diff().abs()
        lines.append(f"{sid:20s} {m['source']} [{m['key']}] {m['unit']}: {s.index.min().date()} -> {s.index.max().date()}, "
                     f"n={len(s)}, gaps >5 bd {big} (max {int(gaps.max()) if len(gaps) else 0}), "
                     f"|1d log chg| > 10%: {int((r > np.log(1.10)).sum())}")
    lines.append("")

    def cmp(a, b, label, lo=None, hi=None):
        j = pd.concat([a, b], axis=1, join="inner").loc[lo:hi].dropna()
        d = np.log(j.iloc[:, 0] / j.iloc[:, 1])
        ra, rb = np.log(j.iloc[:, 0]).diff(), np.log(j.iloc[:, 1]).diff()
        mra, mrb = np.log(j.iloc[:, 0].resample("ME").last()).diff(), np.log(j.iloc[:, 1].resample("ME").last()).diff()
        lines.append(f"{label} (n={len(j)}, {j.index.min().date()}..{j.index.max().date()}): median |level log-diff| "
                     f"{np.median(np.abs(d)):.4f}, p99 {np.quantile(np.abs(d), 0.99):.4f}; daily-return corr "
                     f"{ra.corr(rb):.4f}; month-end-return corr {mra.corr(mrb):.4f}")

    # Pre-1999: BBK-implied USD per GBP and JPY per USD vs FRED (different fixing times: Frankfurt ~13:00 vs NY noon)
    cmp(sources["dem_per_gbp_bbk"] / sources["dem_per_usd_bbk"], sources["usd_per_gbp_fred"],
        "USD per GBP, BBK cross vs FRED DEXUSUK", "1971-01-01", "1998-12-31")
    cmp(sources["dem_per_usd_bbk"] / (sources["dem_per_100jpy_bbk"] / 100), sources["jpy_per_usd_fred"],
        "JPY per USD, BBK cross vs FRED DEXJPUS", "1971-01-01", "1998-12-31")
    cmp(sources["usd_per_eur_ecb"], sources["usd_per_eur_fred"], "USD per EUR, ECB vs FRED DEXUSEU", "1999-01-01")
    cmp(sources["vix_fred"], sources["vix_yf"], "VIX, FRED VIXCLS vs yfinance ^VIX")
    # French: implied annual dividend return (with - without) per country and decade
    for c in _FRENCH_FILES:
        d = (sources[f"fr_{c}_wdiv_m"] - sources[f"fr_{c}_xdiv_m"]).dropna()
        dec = d.groupby((d.index.year // 10) * 10).mean() * 12
        lines.append(f"French {c}: implied dividend return % p.a. by decade " +
                     ", ".join(f"{k}s {v:.2f}" for k, v in dec.items()) + f"; months with diff < 0: {int((d < -0.005).sum())}")
    cmp(sources["v2tx_stoxx"], sources["v1x_stoxx"], "VSTOXX vs VDAX-NEW (not the same index; level relation only)")
    # Splice continuity: last pre-1999 vs first ECB value per currency
    for c in FX_SPLICE:
        x = local_per_eur(c, sources)
        a, b = x[:"1998-12-31"].iloc[-1], x["1999-01-01":].iloc[0]
        lines.append(f"Splice {c}/EUR: 1998-12-30 {a:.4f} -> 1999-01-04 {b:.4f} (log chg {np.log(b / a):+.4f})")
    return "\n".join(lines)


def refresh_and_report(engine: Engine, report_path=None) -> str:
    fetched_at = datetime.now(timezone.utc)
    for sid in SOURCES:
        upsert(engine, sid, fetch(sid), fetched_at)
    rep = coverage_report({sid: read(engine, sid) for sid in SOURCES}, fetched_at)
    if report_path is not None:
        with open(report_path, "w") as fh:
            fh.write(rep + "\n")
    return rep
