"""
Pinned tests for `src/pipeline/aux_series.py` (PHASE2_PLAN P2-D1/D2) and the long-rate sources in `rates.py`.

What is pinned: (1) parsing of the Bundesbank, ECB and FRED formats, including metadata rows and '.' gaps;
(2) an HTML error body is rejected, not parsed as empty data; (3) the pre-1999 EUR conversion
(1.95583 DEM/EUR, JPY quoted per 100) and the splice boundary; (4) OECD long rates parse like call money
and keep the M+2 publication lag. No network, no database.

Run with `python tests/test_aux_series.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import aux_series as ax
from src.pipeline import rates

BBK = '''﻿"",BBEX3.D.JPY.DEM.AA.AC.000,BBEX3.D.JPY.DEM.AA.AC.000_FLAGS
"",Exchange rates on the Frankfurt exchange / JPY 100 = DEM ... / Japan,
Comment (in english),"From 1 December 1969 to 30 December 1998 official quotation, 1999-01-01 euro",
Decimals,4,
unit,DEM,
last update,2023-09-20 14:25:49,
1998-12-28,1.4400,
1998-12-29,.,No value available
1998-12-30,1.4505,
'''
ECB = ("KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
       "EXR.D.JPY.EUR.SP00.A,D,JPY,EUR,SP00,A,1999-01-04,133.73\n"
       "EXR.D.JPY.EUR.SP00.A,D,JPY,EUR,SP00,A,1999-01-05,130.96\n")
FRED = "observation_date,VIXCLS\n1990-01-02,17.24\n1990-01-03,.\n1990-01-04,19.22\n"


def test_parse_bbk_skips_metadata_and_gaps():
    s = ax.parse("dem_per_100jpy_bbk", BBK)
    assert list(s.index.strftime("%Y-%m-%d")) == ["1998-12-28", "1998-12-30"], s
    # the comment row contains '1999-01-01' mid-line; it must not be read as data
    assert s.loc["1998-12-30"] == 1.4505


def test_parse_ecb_and_fred():
    e = ax.parse("jpy_per_eur_ecb", ECB)
    assert e.iloc[0] == 133.73 and len(e) == 2
    f = ax.parse("vix_fred", FRED)
    assert len(f) == 2 and f.index[1] == pd.Timestamp("1990-01-04")


def test_html_body_rejected():
    class R:
        text = "<!DOCTYPE html>\n<html><title>Error - St. Louis Fed</title></html>"
        def raise_for_status(self): pass
    orig = ax.requests.get
    ax.requests.get = lambda *a, **k: R()
    try:
        try:
            ax.fetch("usd_per_eur_fred")
        except ValueError as exc:
            assert "HTML" in str(exc)
        else:
            raise AssertionError("HTML body was accepted")
    finally:
        ax.requests.get = orig


def test_local_per_eur_conversion_and_splice():
    src = {"dem_per_100jpy_bbk": ax.parse("dem_per_100jpy_bbk", BBK), "jpy_per_eur_ecb": ax.parse("jpy_per_eur_ecb", ECB)}
    x = ax.local_per_eur("JPY", src)
    # 1.95583 DEM/EUR / (1.4505 DEM per 100 JPY) * ... = JPY per EUR
    assert np.isclose(x.loc["1998-12-30"], 1.95583 / 0.014505), x
    assert x.index.max() == pd.Timestamp("1999-01-05") and x.loc["1999-01-04"] == 133.73
    assert x.index.is_monotonic_increasing and not x.index.duplicated().any()
    # scale sanity: pre/post splice within 2% (actual JPY/EUR end-1998 vs ECB first fixing)
    assert abs(np.log(x.loc["1999-01-04"] / x.loc["1998-12-30"])) < 0.02


def test_long_rates_parse_and_lag():
    raw = "observation_date,IRLTLT01JPM156N\n2026-08-01,1.6\n2026-09-01,1.7\n"
    s = rates.parse_source("jp_longrate_m", raw)
    assert len(s) == 2 and rates.SOURCES["jp_longrate_m"]["freq"] == "M"
    avail = rates.available_from(s.index, "M")
    assert avail[1] == pd.Timestamp("2026-11-02")  # Sept obs usable from first business day of November
    # at decision k = 2026-11-02 with signals <= k-1 (2026-10-30), the newest usable month is August = m-3
    asof = rates.single_series_asof(pd.DatetimeIndex(["2026-10-30"]), s, "M")
    assert asof.iloc[0] == 1.6, asof


FRENCH = """
     Value-Weight Dollar Returns      All 4 Data Items Not Reqd
                -- BE/ME --
          Mkt   High
197501   5.27   4.03
197502  14.90  16.21

     Value-Weight Local  Returns      All 4 Data Items Not Reqd
                -- BE/ME --
          Mkt   High
197501  53.09  50.82
197502 -99.99  31.09
197503   1.50   1.00

     Value-Weight Dollar Returns      All 4 Data Items Required
          Mkt   High
197501   9.99   9.99
"""


def test_french_local_block_and_missing():
    s = ax.parse("fr_uk_wdiv_m", FRENCH)
    assert list(s.values) == [53.09, 1.50] and s.index[1] == pd.Timestamp("1975-03-01"), s


def test_stoxx_parse():
    s = ax.parse("v2tx_stoxx", "Date;Symbol;Indexvalue\n04.01.1999;V2TX;18.2033\n05.01.1999;V2TX;29.6912\n")
    assert s.index[0] == pd.Timestamp("1999-01-04") and s.iloc[1] == 29.6912


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"{len(fns)} passed")
