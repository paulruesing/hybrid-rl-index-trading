import src.utils.str_conversion as strconv
import src.utils.file_management as filemgmt

from typing import Union, Optional, Literal
import json
import os
from datetime import datetime
import time
import re
import threading
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support.select import Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import ElementClickInterceptedException, TimeoutException

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

from pathlib import Path
import numpy as np
import pandas as pd

###################### PLAYWRIGHT SCRAPING FUNCTIONS (SCRAPER_MIGRATION_AGENDA.md) ######################
# New functions live alongside the Selenium ones (see §2 of the agenda for why this is not a silent
# in-place swap): fetch_stammdaten_from_deutsche_boerse is the secondary/fallback per-ISIN source,
# fetch_ko_certificates_from_onvista is the primary bulk source.

def fetch_stammdaten_from_deutsche_boerse(isin: str, timeout_ms: int = 8000) -> dict:
    """
    Secondary/optional per-ISIN source (live.deutsche-boerse.com Stammdaten tab,
    SCRAPER_MIGRATION_AGENDA.md §1.2.2-3, §3.1).

    Parameters
    ----------
    isin : str
        The ISIN of the certificate to fetch Stammdaten for.
    timeout_ms : int, optional
        Timeout in milliseconds for the "total failure" navigation/tab-click points. Defaults to 8000.

    Returns
    -------
    dict
        ``{'risk_premium': float|None, 'subscription_ratio': float|None, 'base_price': float|None,
        'issue_date': str|None}`` -- each key is independently ``None`` if that field's row/cell could
        not be located or parsed. A missing ``Ausgabedatum`` must never block ``Basispreis`` (§4.5).

    Raises
    ------
    RuntimeError
        Only for TOTAL page failure: navigation timeout, or the "Stammdaten" tab button/table itself
        not found/clickable/rendered -- a different failure mode than "found the page, one field's row
        moved" (§4.3's fallback chain distinguishes the two).

    Notes
    -----
    ``issue_date`` is returned as the raw string, deliberately NOT run through
    ``str_to_float`` -- that function mangles date strings like ``'20.05.20'`` into ``200520.0``
    by stripping dots as thousands separators (§1.2.3).
    """
    result = {'risk_premium': None, 'subscription_ratio': None, 'base_price': None, 'issue_date': None}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        try:
            try:
                page.goto(f"https://live.deutsche-boerse.com/zertifikat/{isin.lower()}",
                         wait_until="domcontentloaded", timeout=timeout_ms)
            except PlaywrightTimeoutError as e:
                raise RuntimeError(f"Stammdaten fetch for {isin}: page navigation timed out ({e})")

            try:
                page.get_by_role("button", name="Akzeptieren").click(timeout=3000)
            except PlaywrightTimeoutError:
                pass  # cookie banner didn't appear this time -- not an error

            try:  # interstitial ad overlay, observed once, not reliably reproducible (§1.2.3)
                page.locator('[data-test-id="interactive-frame"]').get_by_role("button", name="Close").click(timeout=2000)
            except PlaywrightTimeoutError:
                pass

            try:
                page.get_by_role("button", name="Stammdaten").click(timeout=timeout_ms)
                # explicit condition wait (§3.3) replacing the illustrative page.wait_for_timeout(1500):
                page.get_by_role("row").filter(has_text="Basispreis").first.wait_for(state="visible", timeout=5000)
            except PlaywrightTimeoutError as e:
                raise RuntimeError(
                    f"Stammdaten fetch for {isin}: 'Stammdaten' tab not found/clickable, or its table "
                    f"never rendered ({e})")

            def _fetch_field(label: str, target_key: str, is_numeric: bool = True):
                try:
                    row = page.get_by_role("row").filter(has_text=label).first
                    raw = row.get_by_role("cell").nth(1).inner_text(timeout=2000)
                    result[target_key] = strconv.str_to_float(raw) if is_numeric else raw
                except (PlaywrightTimeoutError, ValueError):
                    pass  # this field's row moved/vanished -- leave None, do not touch the others

            _fetch_field("Aufgeld absolut", "risk_premium")
            _fetch_field("Bezugsverhältnis", "subscription_ratio")
            _fetch_field("Basispreis", "base_price")
            _fetch_field("Ausgabedatum", "issue_date", is_numeric=False)   # raw string, NOT str_to_float (§1.2.3)
        finally:
            browser.close()
    return result


# Confirmed onvista finder-table header order (SCRAPER_MIGRATION_AGENDA.md §1.2.4, re-confirmed live 2026-10-24):
# WKN, Basispreis, K.O.-Schwelle, Bewertungstag, Geld Kurs, Brief Kurs, Hebel (Brief), Spread,
# Merkmale, Emittent, Info, Einstellungen.
# Column positions are re-derived from the header row at scrape time (never hardcoded), so a future
# column reorder is *detected* (missing key in the map, field degrades to NaN) rather than silently
# mis-mapped (§3.2).
_ONVISTA_COLUMN_SPECS = [
    ('wkn', ('WKN',), False),
    ('base_price', ('Basispreis',), True),
    ('ko_threshold', ('K.O.-Schwelle', 'KO-Schwelle'), True),
    ('valuation_date', ('Bewertungstag',), False),
    ('bid_price', ('Geld Kurs', 'Geld'), True),
    ('ask_price', ('Brief Kurs', 'Brief'), True),
    ('leverage', ('Hebel',), True),
    ('spread_pct', ('Spread',), True),
    ('features_raw', ('Merkmale',), False),
    ('issuer', ('Emittent',), False),
]
# Columns without which a scraped row is useless to `KOCertificateSet.from_onvista_scrape` (its §4.2
# algebraic derivation needs all three) -- if any of these vanishes from the header, every row would
# fall through to a slow per-ISIN Stammdaten fetch, so this is treated as a site-structure change and
# raised on, rather than degraded to NaN like the other columns (2026-10-24):
_ONVISTA_CRITICAL_COLUMNS = ('base_price', 'ask_price', 'leverage')
_ONVISTA_ISIN_RE = re.compile(r'DE000[A-Z0-9]{6}[0-9]')
# onvista's `idExerciseRight` URL parameter (confirmed live 2026-10-24: the "Short" radio button just
# navigates to `?idExerciseRight=1`; long products are `2`, and also the unparameterised default):
_ONVISTA_DIRECTION_PARAM = {'long': '2', 'short': '1'}
# Consent dialog (Sourcepoint, served from cdn.privacy-mgmt.com inside an iframe). The accept button was
# renamed "Akzeptieren" -> "Zustimmen und weiter" (consent-or-pay layout, found 2026-10-24) -- which
# silently broke the old exact-name click, left the dialog up, and made it intercept every later click.
# Matched by regex over the known/likely variants so a further minor rewording still works:
_CONSENT_ACCEPT_BUTTON_RE = re.compile(r'^\s*(Zustimmen|Akzeptieren|Alle akzeptieren|Accept|Agree)', re.IGNORECASE)
# One JS round-trip per table instead of one Playwright call per cell (~1000 calls per page before):
_ONVISTA_TABLE_JS = """table => ({
    header: [...table.querySelectorAll('thead th')].map(th => th.innerText.trim()),
    rows: [...table.querySelectorAll('tbody tr')].map(tr => ({
        cells: [...tr.querySelectorAll('td')].map(td => td.innerText.trim()),
        hrefs: [...tr.querySelectorAll('a[href]')].map(a => a.getAttribute('href')),
    })),
})"""


def _map_onvista_header_columns(header_texts: list) -> dict:
    """
    Maps the finder table's header texts to ``{column_name: cell_index}``, matching each expected
    column (``_ONVISTA_COLUMN_SPECS``) by substring against the header's own text rather than a
    hardcoded position.
    """
    column_index_map = {}
    for col_name, match_substrings, _ in _ONVISTA_COLUMN_SPECS:
        for i, text in enumerate(header_texts):
            if any(sub in text for sub in match_substrings):
                column_index_map[col_name] = i
                break
    return column_index_map


def dismiss_consent_dialog(page, timeout_ms: int = 5000) -> bool:
    """
    Accepts a Sourcepoint/privacy-mgmt.com cookie-consent dialog if one is shown (used by onvista; the
    dialog lives inside an iframe and covers the whole page with a click-intercepting overlay).

    Parameters
    ----------
    page : playwright.sync_api.Page
        The page the dialog may be shown on.
    timeout_ms : int, optional
        How long to wait for the dialog's iframe to appear. Defaults to 5000.

    Returns
    -------
    bool
        True if a dialog was found and accepted, False if none appeared (not an error).

    Raises
    ------
    RuntimeError
        If the dialog IS shown but no accept button matching ``_CONSENT_ACCEPT_BUTTON_RE`` can be
        clicked -- i.e. the consent UI changed again. Raised rather than swallowed because a dialog
        left open blocks every later click on the page (the 2026-08/10 failure mode).
    """
    consent_iframe = page.locator('iframe[id^="sp_message_iframe"], iframe[src*="privacy-mgmt.com"]').first
    try:
        consent_iframe.wait_for(state="attached", timeout=timeout_ms)
    except PlaywrightTimeoutError:
        return False   # no consent dialog this time (e.g. consent cookie already set in this context)

    try:
        consent_iframe.content_frame.get_by_role("button", name=_CONSENT_ACCEPT_BUTTON_RE).first.click(timeout=timeout_ms)
        page.locator('[id^="sp_message_container"]').first.wait_for(state="detached", timeout=timeout_ms)
    except PlaywrightTimeoutError as e:
        try:
            button_texts = consent_iframe.content_frame.get_by_role("button").all_inner_texts()
        except Exception:
            button_texts = "<unreadable>"
        raise RuntimeError(
            f"Cookie-consent dialog shown but could not be accepted -- the consent UI probably changed. "
            f"Buttons found: {button_texts}; expected one matching {_CONSENT_ACCEPT_BUTTON_RE.pattern!r} "
            f"(web_interaction._CONSENT_ACCEPT_BUTTON_RE). ({e})")
    return True


class ScrapeDeadlineExceeded(RuntimeError):
    """ The wall-clock deadline passed before the scrape finished (FINDINGS_LEDGER.md #75, reviewer R2). """


def _goto_with_retry(page, url: str, timeout_ms: int, attempts: int = 3, backoff_s: float = 5.0,
                     deadline: Optional[float] = None) -> None:
    """ ``page.goto`` with a few retries on navigation timeout (onvista occasionally hangs on load). """
    for attempt in range(1, attempts + 1):
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            return
        except PlaywrightTimeoutError as e:
            if attempt == attempts:
                raise RuntimeError(f"page navigation timed out {attempts}x for {url} ({e})")
            if deadline is not None and time.time() > deadline:
                raise ScrapeDeadlineExceeded(f"deadline passed while retrying {url}")
            time.sleep(backoff_s * attempt)


def _default_onvista_leverage_ranges(leverage_categories: tuple = (1.0, 2.0, 3.0, 4.0, 5.0),
                                     margin: float = 0.2) -> list:
    """
    One leverage range per action-space bucket ``[c_i, c_i+1]`` (same bucket construction as
    ``KOCertificateSet._leverage_span_tuples`` with ``include_open_leverage_category=False``), shrunk
    by ``margin`` on both sides so the scraped candidates sit well inside the bucket rather than on its
    edge -- onvista's ``Hebel (Brief)`` uses its live quote, while the agent's leverage is recomputed
    from the project's own underlying series, so an edge product (e.g. exactly 2.00x) can land in the
    neighbouring bucket.
    """
    return [(lo + margin, hi - margin) for lo, hi in zip(leverage_categories[:-1], leverage_categories[1:])]


def fetch_ko_certificates_from_onvista(underlying_name: str = "DAX",
                                       directions: tuple = ("long", "short"),
                                       leverage_ranges: Optional[list] = None,
                                       rows_per_leverage_view: int = 20,
                                       include_default_view: bool = True,
                                       timeout_ms: int = 30000,
                                       deadline: Optional[float] = None) -> pd.DataFrame:
    """
    Bulk primary source (SCRAPER_MIGRATION_AGENDA.md §1.2.4, §3.2): scrapes onvista's KO-certificate
    finder table for the given underlying.

    Every view is loaded by URL query parameters rather than by clicking filter controls (rewritten
    2026-10-24, FINDINGS_LEDGER.md): ``idExerciseRight`` selects the direction, ``gearingAskRange=lo;hi``
    the leverage range, ``sort=gearingAsk&order=ASC|DESC`` the sort order. The previous click-based
    Short toggle broke once the consent dialog's button was renamed (the dialog stayed up and
    intercepted the click), and the unfiltered default view alone only ever lists ~100 mostly
    100x+-leverage products -- almost never anything in the agent's 1-5x buckets.

    Per direction, scrapes: the default (unfiltered) view, as before, plus -- for every range in
    ``leverage_ranges`` -- the ``rows_per_leverage_view`` lowest- AND highest-leverage products inside
    that range, so every action-space bucket gets candidates near both ends.

    Parameters
    ----------
    underlying_name : str, optional
        Name of the underlying as it appears in onvista's URL scheme. Defaults to "DAX".
    directions : tuple, optional
        Which directions to scrape, in order. Defaults to ``("long", "short")``.
    leverage_ranges : list of (float, float), optional
        Leverage ranges to scrape explicitly. Defaults to ``_default_onvista_leverage_ranges()``, i.e.
        the production action-space buckets 1-2, 2-3, 3-4, 4-5 (each shrunk by 0.2 on both sides).
        Pass ``[]`` to scrape the default view only.
    rows_per_leverage_view : int, optional
        Rows kept from each sorted leverage-range view (each page shows ~100). Bounds the downstream
        cost in ``from_onvista_scrape``, which may run a per-ISIN Stammdaten fetch per new certificate.
        Defaults to 20.
    include_default_view : bool, optional
        Whether to also scrape the unfiltered default view per direction. Defaults to True.
    deadline : float, optional
        Wall-clock epoch seconds (`time.time()`). Checked before every view and between navigation retries;
        once passed, raises `ScrapeDeadlineExceeded` (a RuntimeError, so callers' existing total-failure
        handling applies; a partial frame would fail the direction self-checks below anyway). A navigation
        already in flight is not interrupted. None = no limit.
    timeout_ms : int, optional
        Timeout in milliseconds for each page navigation (retried, see ``_goto_with_retry``) and for
        the table to render. Defaults to 30000.

    Returns
    -------
    pd.DataFrame
        One row per unique (certificate, direction), columns: ``isin, wkn, direction
        ('long'/'short'), base_price, ko_threshold, valuation_date, bid_price, ask_price, leverage,
        spread_pct, issuer, features_raw, scrape_timestamp``. Non-critical per-field extraction
        failures degrade to NaN (§4.5). Ad/non-product rows (no onvista product link with an ISIN)
        are filtered out, not raised on.

    Raises
    ------
    RuntimeError
        With an explicit "site structure changed" message if: navigation keeps timing out; the
        consent dialog cannot be accepted; the default view renders no table; a critical column
        (``_ONVISTA_CRITICAL_COLUMNS``) is missing from the header; a direction yields no products at
        all; or the direction filter looks like a no-op (identical ISIN sets, or long products not
        having lower base prices than short ones).
    """
    if leverage_ranges is None:
        leverage_ranges = _default_onvista_leverage_ranges()
    base_url = f"https://www.onvista.de/derivate/Knock-Outs/Knock-Outs-auf-{underlying_name}"
    structure_hint = ("onvista page structure may have changed -- open the URL in a browser and compare "
                      "with web_interaction.fetch_ko_certificates_from_onvista / SCRAPER_MIGRATION_AGENDA.md")

    def _view_specs(direction: str) -> list:
        """ (description, query string, max rows or None) per view to scrape for one direction. """
        exercise_param = f"idExerciseRight={_ONVISTA_DIRECTION_PARAM[direction]}"
        specs = [(f"{direction} default view", exercise_param, None)] if include_default_view else []
        for lo, hi in leverage_ranges:
            for order in ("ASC", "DESC"):
                specs.append((f"{direction} leverage {lo:g}-{hi:g} {order}",
                              f"{exercise_param}&gearingAskRange={lo:g};{hi:g}&sort=gearingAsk&order={order}",
                              rows_per_leverage_view))
        return specs

    rows_out = []
    per_direction_isins = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(locale="de-DE")
        page = context.new_page()
        try:
            consent_handled = False
            for direction in directions:
                if direction not in _ONVISTA_DIRECTION_PARAM:
                    raise ValueError(f"direction must be one of {list(_ONVISTA_DIRECTION_PARAM)}, got {direction!r}")
                direction_isins = set()
                for view_name, query, max_rows in _view_specs(direction):
                    url = f"{base_url}?{query}"
                    if deadline is not None and time.time() > deadline:
                        raise ScrapeDeadlineExceeded(f"deadline passed before view {view_name!r}")
                    try:
                        _goto_with_retry(page, url, timeout_ms=timeout_ms, deadline=deadline)
                    except ScrapeDeadlineExceeded:
                        raise
                    except RuntimeError as e:
                        raise RuntimeError(f"onvista finder table ({view_name}): {e}")
                    if not consent_handled:   # the consent cookie then persists in this context
                        dismiss_consent_dialog(page)
                        consent_handled = True

                    # the table is in the DOM right after load when it has products; a filtered view
                    # with zero matching products renders no table at all (confirmed live), which is
                    # legitimate for a leverage view but a structure failure for the default view:
                    table = page.locator("table:has(thead th)").first
                    try:
                        table.locator("tbody tr").first.wait_for(state="attached",
                                                                 timeout=timeout_ms if max_rows is None else 5000)
                    except PlaywrightTimeoutError:
                        if max_rows is None:
                            raise RuntimeError(f"onvista finder table ({view_name}): no table rendered at {url} "
                                               f"-- {structure_hint}")
                        continue   # no products in this leverage range right now -- not an error

                    table_data = table.evaluate(_ONVISTA_TABLE_JS)
                    column_index_map = _map_onvista_header_columns(table_data['header'])
                    missing_critical = [c for c in _ONVISTA_CRITICAL_COLUMNS if c not in column_index_map]
                    if missing_critical:
                        raise RuntimeError(
                            f"onvista finder table ({view_name}): header {table_data['header']} lacks the "
                            f"critical column(s) {missing_critical} -- {structure_hint}")

                    n_view_products = 0
                    for row in table_data['rows']:
                        # ISIN from the row's own onvista product link only -- sponsor/issuer links in
                        # the same row (e.g. onemarkets.de/productpage.html/<ISIN>) are not used:
                        isin_match = next((m for href in row['hrefs'] if href and '/derivate/' in href
                                           for m in [_ONVISTA_ISIN_RE.search(href)] if m), None)
                        if isin_match is None:
                            continue   # ad row / disclaimer row / non-product row
                        isin = isin_match.group(0)
                        if isin in direction_isins:
                            continue   # already scraped from an earlier view of this direction
                        record = {'isin': isin, 'direction': direction, 'scrape_timestamp': pd.Timestamp.now()}
                        cells = row['cells']
                        for col_name, _, is_numeric in _ONVISTA_COLUMN_SPECS:
                            col_idx = column_index_map.get(col_name)
                            if col_idx is None or col_idx >= len(cells):
                                record[col_name] = np.nan   # degrade, don't crash (§4.5)
                                continue
                            raw = cells[col_idx]
                            try:
                                # strconv.str_to_float does not strip '%' ('Spread' is e.g. '0,01 %'):
                                record[col_name] = strconv.str_to_float(raw.replace('%', '')) if is_numeric else raw
                            except ValueError:
                                record[col_name] = np.nan   # this field alone is missing -- row still usable (§4.5)
                        rows_out.append(record)
                        direction_isins.add(isin)
                        n_view_products += 1
                        if max_rows is not None and n_view_products >= max_rows:
                            break

                if not direction_isins:
                    raise RuntimeError(f"onvista finder table: no products found at all for direction={direction} "
                                       f"-- {structure_hint}")
                per_direction_isins[direction] = direction_isins
        finally:
            browser.close()

    frame = pd.DataFrame(rows_out)
    # Direction-filter self-checks (§9.2): a direction parameter that silently stopped working would
    # otherwise double-count one direction's products as the other's.
    if 'long' in per_direction_isins and 'short' in per_direction_isins:
        if per_direction_isins['long'] == per_direction_isins['short']:
            raise RuntimeError("onvista finder table: long and short views returned the exact same ISIN set -- "
                               f"the idExerciseRight direction filter appears to be a no-op. {structure_hint}")
        median_base = frame.groupby('direction')['base_price'].median()
        if not median_base['long'] < median_base['short']:
            raise RuntimeError(
                f"onvista finder table: median base price of 'long' products ({median_base['long']:.0f}) is not "
                f"below that of 'short' products ({median_base['short']:.0f}) -- the idExerciseRight direction "
                f"mapping {_ONVISTA_DIRECTION_PARAM} looks inverted or ignored. {structure_hint}")
    return frame


class WikifolioProductNotFound(ValueError):
    """
    Wikifolio's product search shows no suggestion for an ISIN ("Kein Ergebnis"): the product is
    not in wikifolio's investable universe. A ValueError subclass, so existing `except ValueError`
    callers are unaffected. FINDINGS_LEDGER.md #75: DE000GW1P177 (GS X-Turbo short on DAX/XDAX,
    live on onvista) was rejected this way every day.
    """


class RejectedIsinStore:
    """
    Persisted record of ISINs that wikifolio rejected (`WikifolioProductNotFound`), so that
    `find_isin_for_leverage_gap` stops proposing them (FINDINGS_LEDGER.md #75).

    A single "Kein Ergebnis" can be a transient typeahead failure, so an ISIN is only EXCLUDED once it
    has been rejected on at least `min_hits` distinct days within the last `expiry_days` days (reviewer
    R2, 2026-11-22: 2 hits, 30 days). The exclusion lapses by itself when the latest hit is older than that,
    so a product wikifolio later adds gets another chance. Within one run `fill_leverage_gaps` already
    never retries a rejected ISIN, so a first hit costs nothing but one extra search the next day.

    A JSON file ``{isin: {"hits": ["YYYY-MM-DD", ...], "reason": str}}``, written atomically
    (tmp + os.replace). I/O errors on read mean "no history" (fail open: the worst case is one more
    wikifolio search), and on write are swallowed after being printed.
    """

    def __init__(self, path: Union[Path, str], min_hits: int = 2, expiry_days: int = 30):
        self.path = Path(path)
        self.min_hits = min_hits
        self.expiry_days = expiry_days
        self._entries = {}
        try:
            if self.path.exists():
                with open(self.path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self._entries = loaded
        except (OSError, ValueError) as e:
            print(f"RejectedIsinStore: could not read {self.path.name} ({e!r}); starting empty")

    def _active_hits(self, isin: str, now: datetime) -> list:
        cutoff = (now - pd.Timedelta(days=self.expiry_days)).strftime("%Y-%m-%d")
        return sorted({h for h in self._entries.get(isin, {}).get("hits", []) if h > cutoff})

    def is_excluded(self, isin: str, now: datetime = None) -> bool:
        return len(self._active_hits(isin, now or datetime.now())) >= self.min_hits

    def __contains__(self, isin: str) -> bool:
        return self.is_excluded(isin)

    def isins(self, now: datetime = None) -> set:
        """ ISINs currently excluded (>= min_hits distinct hit days within expiry_days). """
        now = now or datetime.now()
        return {i for i in self._entries if self.is_excluded(i, now)}

    def add(self, isin: str, reason: str = "", now: datetime = None) -> None:
        """ Record one rejection (at most one hit per calendar day). """
        now = now or datetime.now()
        today = now.strftime("%Y-%m-%d")
        entry = self._entries.setdefault(isin, {"hits": [], "reason": ""})
        if today in entry["hits"]:
            return
        entry["hits"] = sorted(self._active_hits(isin, now) + [today])
        entry["reason"] = reason[:300]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, indent=1, sort_keys=True)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"RejectedIsinStore: could not write {self.path.name} ({e!r}); kept in memory")


def find_isin_for_leverage_gap(onvista_df: pd.DataFrame, direction: Literal['long', 'short'],
                               leverage_span: (float, float),
                               exclude_isins: Optional[set] = None) -> Optional[str]:
    """
    Pick a candidate ISIN to fill one uncovered (direction, leverage_span) bucket
    (`KOCertificateSet.check_current_leverage_coverage`, 2026-08-03), from a bulk onvista scrape
    (`fetch_ko_certificates_from_onvista`'s own return shape: `isin`, `direction`, `leverage` columns).

    Picks the smallest-leverage match inside the span, mirroring
    `KOCertificateSet.get_product_from_leverage_span`'s own `search_ascending=True` convention, so a
    newly-added product sits at the same "closest to the bucket's lower bound" position the live
    trading step would itself prefer once the product becomes tradeable.

    Parameters
    ----------
    onvista_df : pd.DataFrame
        Output of `fetch_ko_certificates_from_onvista`.
    direction : {'long', 'short'}
    leverage_span : (float, float)
        Inclusive lower/upper leverage bounds (upper may be `np.inf`).
    exclude_isins : set, optional
        ISINs never to return, e.g. `RejectedIsinStore.isins()` plus candidates already tried
        this run (FINDINGS_LEDGER.md #75).

    Returns
    -------
    str or None
        The chosen ISIN, or None if no candidate in `onvista_df` falls inside the span (e.g. the
        market genuinely doesn't offer a product at that leverage right now, or every one is excluded).
    """
    candidates = onvista_df[onvista_df['direction'] == direction].dropna(subset=['leverage'])
    if exclude_isins:
        candidates = candidates[~candidates['isin'].isin(list(exclude_isins))]
    candidates = candidates[(candidates['leverage'] >= leverage_span[0]) & (candidates['leverage'] <= leverage_span[1])]
    if candidates.empty:
        return None
    return candidates.sort_values('leverage', ascending=True).iloc[0]['isin']


def fill_leverage_gaps(onvista_df: pd.DataFrame, missing: list, add_isin, rejected_store: RejectedIsinStore,
                       max_attempts_per_bucket: int = 5) -> (list, list, list):
    """
    For each uncovered (direction, leverage_span) bucket, add the best candidate ISIN to wikifolio.
    Skips persisted rejections, and when wikifolio rejects a candidate, persists that and tries the
    next one (FINDINGS_LEDGER.md #75).

    Parameters
    ----------
    onvista_df : pd.DataFrame
        Output of `fetch_ko_certificates_from_onvista`.
    missing : list of (direction, leverage_span)
        The uncovered buckets.
    add_isin : callable(str) -> None
        Adds one ISIN to the wikifolio, raising `WikifolioProductNotFound` if wikifolio doesn't list
        it. Any other exception propagates (it says nothing about the product itself).
    rejected_store : RejectedIsinStore
    max_attempts_per_bucket : int, optional
        Upper bound on wikifolio searches per bucket per run. Defaults to 5.

    Returns
    -------
    (added, still_missing, newly_rejected)
        ISINs added; "direction span" labels left uncovered; ISINs rejected during this run.
    """
    added, still_missing, newly_rejected = [], [], []
    for direction, leverage_span in missing:
        tried = set()
        for _ in range(max_attempts_per_bucket):
            isin = find_isin_for_leverage_gap(onvista_df, direction, leverage_span,
                                              exclude_isins=rejected_store.isins() | tried | set(added))
            if isin is None:
                break
            tried.add(isin)
            try:
                add_isin(isin)
            except WikifolioProductNotFound as e:
                rejected_store.add(isin, reason=str(e))
                newly_rejected.append(isin)
                continue
            added.append(isin)
            break
        else:
            isin = None
        if isin is None:
            still_missing.append(f"{direction} {leverage_span}")
    return added, still_missing, newly_rejected


# DEPRECATED (SCRAPER_MIGRATION_AGENDA.md §2): superseded by Playwright's bundled/auto-managed
# Chromium, which needs no equivalent driver-options object; scheduled for removal once the
# Playwright path has run in production for >= 2 consecutive weeks without a fallback to this
# function being needed.
def get_driver_options(raw_download_dir: Union[Path, str] = None) -> webdriver.ChromeOptions:
    """
    Configures and returns ChromeDriver options, allowing customization for download directory, headless execution, and other browser settings.

    Parameters
    ----------
    raw_download_dir : Union[Path, str], optional
        Path to the directory where download files should be saved. If specified, the browser will save files to this directory without prompting the user. If None, default browser behavior is applied.

    Returns
    -------
    webdriver.ChromeOptions
        Configured ChromeDriver options object.
    """
    chrome_options = webdriver.ChromeOptions()

    if raw_download_dir is not None:  # set download dir of driver instance
        prefs = {"download.default_directory": str(raw_download_dir),
                 "download.prompt_for_download": False,
                 "download.directory_upgrade": True,
                 "safebrowsing.enabled": True}
        chrome_options.add_experimental_option("prefs", prefs)

    # enable background run:
    #chrome_options.add_argument("--headless")  # Enables headless mode
    #chrome_options.add_argument("--disable-gpu")  # Disables GPU rendering (useful for older versions Windows)
    # currently leads to issues!

    chrome_options.add_argument("--window-size=1920x1080")  # Sets window size to avoid rendering issues

    return chrome_options


# DEPRECATED (SCRAPER_MIGRATION_AGENDA.md §2): superseded by fetch_stammdaten_from_deutsche_boerse;
# scheduled for removal once the Playwright path has run in production for >= 2 consecutive weeks
# without a fallback to this function being needed.
def fetch_future_info_from_boerse_fra(isin: str, driver_executable_path: str):
    """
    Fetches and extracts details about a financial product from the Börse Frankfurt website using
    a web scraping approach.

    This function retrieves specific data points for the given financial product:
    risk premium, subscription ratio, base price, and issue date. The function uses a web driver
    to navigate through pages, interact with elements, and extract the required data.

    The function leverages auxiliary functions, element highlighting, and CSS selectors
    to perform targeted data scraping, ensuring accurate data fetching from the website's structure.

    Parameters
    ----------
    isin : str
        The International Securities Identification Number (ISIN) of the financial product
        to fetch data for.
    driver_executable_path : str
        The file path for the web driver executable required to control the browser.

    Returns
    -------
    tuple[float, float, float, str]
        A tuple containing the following:
        - risk_premium (float): The absolute risk premium of the financial product.
        - subscription_ratio (float): The subscription ratio of the financial product.
        - base_price (float): The base price of the financial product.
        - issue_date (str): The issue date of the financial product in string format.
    """
    # auxiliary functions:
    def highlight_element(element):
        driver.execute_script(
            "arguments[0].style.border='3px solid red'; arguments[0].style.background='yellow';",
            element
        )

    def fetch_table_element(elements: [], keyword: str) -> str:
        for element in elements:
            label = element.find_element(By.CSS_SELECTOR, '.widget-table-cell').text
            if keyword not in label: continue  # search until keyword match
            element =  element.find_element(By.CSS_SELECTOR, '.widget-table-cell.text-end')
            highlight_element(element)
            return element.text
        raise KeyError(f"No element with label {keyword} found!")

    # create url (based on known structure):
    url = f"https://www.boerse-frankfurt.de/zertifikat/{isin.lower()}"

    # initialise driver and open url:
    service = Service(executable_path=driver_executable_path)
    driver = webdriver.Chrome(service=service, options=get_driver_options())  # opens window, do not close!
    driver.get(url)

    # Set zoom to 50% (zoom out) to prevent display size issues
    driver.execute_script("document.body.style.zoom='50%'")

    # wait until page is loaded (based on presence of "button" table):
    WebDriverWait(driver, 5).until(
        EC.presence_of_element_located((By.CSS_SELECTOR,
                                        ".ng-star-inserted .d-flex.flex-nowrap .widget-container-v2 .content-wrapper .ng-star-inserted"))
    )

    # navigate to product information ("Stammdaten") tab:
    stammdaten_button = driver.find_elements(By.CSS_SELECTOR,
                                             ".ng-star-inserted .d-flex.flex-nowrap .widget-container-v2 .content-wrapper .ng-star-inserted")[7]  # .find_elements(By.CSS_SELECTOR, ".")
    highlight_element(stammdaten_button)
    safe_click_element(driver, stammdaten_button)

    # wait until new page is loaded (based on presence of "kennzahlen" table):
    WebDriverWait(driver, 5).until(
        EC.presence_of_element_located((By.CSS_SELECTOR,
                                        ".ng-star-inserted .d-flex .widget-container-v2 .content-wrapper .ng-star-inserted .col-12 .ar-mt .row .col-12 .table-responsive .table.widget-table .widget-table-row.ng-star-inserted"))
    )

    # locate, highlight and fetch risk_premium:
    kennzahlen_table_entries = driver.find_elements(By.CSS_SELECTOR,
                                                    '.ng-star-inserted .d-flex .widget-container-v2 .content-wrapper .ng-star-inserted .col-12 .ar-mt .row .col-12 .table-responsive .table.widget-table .widget-table-row.ng-star-inserted')
    risk_premium = fetch_table_element(kennzahlen_table_entries, "Aufgeld absolut")

    # subscription_ratio:
    basiswert_table_entries = driver.find_elements(By.CSS_SELECTOR,
                                                   '.ng-star-inserted .d-flex .widget-container-v2 .content-wrapper .ng-star-inserted .col-12 .ar-mt .row .col-12 .table-responsive .table.widget-table')[
        1].find_elements(By.CSS_SELECTOR, '.widget-table-row.ng-star-inserted')
    subscription_ratio = fetch_table_element(basiswert_table_entries, 'Bezugsverhältnis')

    # base_price and issue_date:
    stammdaten_table_entries = driver.find_elements(By.CSS_SELECTOR,
                                                    '.ng-star-inserted .d-flex .widget-container-v2 .content-wrapper .ng-star-inserted .col-12.col-lg-6.ar-half-pr-lg .widget.ar-p .row .col-12 .table-responsive .table.widget-table .widget-table-row')  # .ar-mt') .row')# .col-12')# .table-responsive .table.widget-table')[1].find_elements(By.CSS_SELECTOR, '.widget-table-row.ng-star-inserted')
    base_price = fetch_table_element(stammdaten_table_entries, 'Basispreis')
    issue_date = fetch_table_element(stammdaten_table_entries, 'Ausgabedatum')

    # close driver and return:
    driver.quit()
    return strconv.str_to_float(risk_premium), strconv.str_to_float(subscription_ratio), strconv.str_to_float(base_price), issue_date


def fetch_price_from_comdirect(raw_download_dir: Path,
                               url: str = "https://www.comdirect.de/inf/fonds/detail/chart.html?ID_NOTATION=115802659&",
                               driver_executable_path: str = "", verbose: bool = True) -> pd.Series:
    """
    Fetches daily price data from Comdirect and returns it as a pandas Series.

    This function uses Selenium WebDriver to navigate the Comdirect website, accept cookies,
    and download historical price data in CSV format. The downloaded data is then processed
    and returned as a pandas Series with datetime index.

    Parameters
    ----------
    raw_download_dir : Path
        Directory where the downloaded CSV file will be stored.
    url : str, optional
        URL of the Comdirect page to fetch the data from. Default is a specific fund page for DAX ETF.
        Beware, functioning with different URLs hasn't been tested yet.
    driver_executable_path : str, optional
        Path to the Selenium WebDriver executable for Chrome.
    verbose : bool, optional
        If True, prints a message upon successful completion.

    Returns
    -------
    pd.Series
        A pandas Series with datetime index representing the price data sorted in ascending order.

    Raises
    ------
    TimeoutException
        If any of the web elements fail to load within the specified wait time using Selenium.
    FileNotFoundError
        If the downloaded CSV file is not found in the specified directory.
    ValueError
        If the downloaded CSV file does not contain valid data for processing.
    """
    service = Service(executable_path=driver_executable_path)
    driver = webdriver.Chrome(service=service, options=get_driver_options(raw_download_dir))  # opens window, do not close!
    driver.get(url)

    # Set zoom to 50% (zoom out) to prevent display size issues
    driver.execute_script("document.body.style.zoom='50%'")

    # wait until page is loaded (based on presence of cookie pop-up):
    pop_up = wait_for_then_locate_element(driver, "/html/body/com-consent-layer")
    pop_up = pop_up.shadow_root  # access shadow subtree
    cookie_button = pop_up.find_element(By.CSS_SELECTOR,
                                        "dialog div div com-button-area com-button")  # > div:nth-child(2) > div:nth-child(2) > com-button-area > com-button:nth-child(1)")
    safe_click_element(driver, cookie_button)

    # open quote list button:
    quote_button = wait_for_then_locate_element(driver, id="openQuoteListButton")
    safe_click_element(driver, quote_button)

    # amend time resolution of quotes:
    interval_dropdown_element = wait_for_then_locate_element(driver, xpath="""//*[@id="FORM_KURSDATEN"]/div[2]/div/div[2]/div[2]/div/div/select""")
    interval_dropdown = Select(interval_dropdown_element)
    interval_dropdown.select_by_visible_text("15 Minuten")

    update_button = wait_for_then_locate_element(driver, """//*[@id="FORM_KURSDATEN"]/div[3]/div/button""")
    safe_click_element(driver, update_button)
    time.sleep(2)
    # wait until download pop-up is loaded (based on presence of "button" table):
    download_button = wait_for_then_locate_element(driver, xpath="""//*[@id="id_pricedata-layer_trigger-aria-description-wrapper"]/div[2]/div/div/div/div/div/div/div[2]/div/a""")
    safe_click_element(driver, download_button)
    time.sleep(10)  # wait until download is done

    if verbose: print("Successfully downloaded price data from comdirect.")

    # fetch download:
    downloaded_frame = pd.read_csv(filemgmt.most_recent_file(raw_download_dir, ".csv", search_by='meta-data'),
                                   sep=";", encoding="latin-1")

    # format frame:
    formatted_frame = downloaded_frame.reset_index().iloc[1:, :]
    # close price is level_5:
    formatted_frame.rename(columns={'level_0': 'date', 'level_1': 'time', 'level_5': 'price'}, inplace=True)

    # type conversion:
    formatted_frame['datetime'] = pd.to_datetime(
        formatted_frame['date'].astype(str) + ' ' + formatted_frame['time'].astype(str), dayfirst=True)
    formatted_frame['price'] = pd.to_numeric(formatted_frame['price'].str.replace(',', '.'), errors='coerce')

    # return sorted series:
    price_series = formatted_frame.set_index('datetime')['price']
    return price_series.sort_index()

# DEPRECATED (SCRAPER_MIGRATION_AGENDA.md §2): superseded by Playwright's built-in auto-waiting
# click behavior (locators retry/scroll-into-view automatically); still reused by the Wikifolio
# functions (§3.4), so cannot be removed yet; scheduled for removal once the Playwright path has run
# in production for >= 2 consecutive weeks without a fallback to this function being needed.
def safe_click_element(driver: webdriver.Chrome, element):
    """
    Attempts to safely click on a web element by scrolling it into view and retrying up to three times
    before raising an exception. This is useful for handling cases where elements are not immediately
    clickable due to overlays or timing issues.

    Parameters
    ----------
    driver : webdriver.Chrome
        The instance of the Chrome WebDriver interacting with the web page.
    element
        The web element to be clicked.

    Raises
    ------
    ElementClickInterceptedException
        Raised if the element cannot be clicked successfully after three attempts.
    """
    driver.execute_script("arguments[0].scrollIntoView(true);", element)

    # 3 attempts to click:
    for attempt in range(3):
        try:
            element.click()
            return
        except ElementClickInterceptedException:
            time.sleep(2)

    # otherwise raise error:
    raise ElementClickInterceptedException("Failed to click element.")

# DEPRECATED (SCRAPER_MIGRATION_AGENDA.md §2): superseded by Playwright's built-in locator/
# auto-waiting API (no separate explicit-wait-then-locate step is needed); still reused by the
# Wikifolio functions (§3.4), so cannot be removed yet; scheduled for removal once the Playwright
# path has run in production for >= 2 consecutive weeks without a fallback to this function being
# needed.
def wait_for_then_locate_element(driver: webdriver.Chrome, xpath: str = None, id: str = None, timeout: int = 20):
    """
    Waits for an element to become present in the DOM and then locates it using either its
    XPath or ID. This function employs WebDriverWait to ensure the desired web element
    is available before attempting to locate it. If neither `xpath` nor `id` is provided, it
    raises a ValueError.

    Parameters
    ----------
    driver : webdriver.Chrome
        The Selenium WebDriver instance used to interact with the browser.
    xpath : str, optional
        The XPath of the web element to locate. Defaults to None.
    id : str, optional
        The ID of the web element to locate. Defaults to None.
    timeout : int, optional
        The maximum time to wait (in seconds) for the element to appear in the DOM.
        Defaults to 20 seconds.

    Returns
    -------
    WebElement
        The located web element using the provided XPath or ID.

    Raises
    ------
    ValueError
        If neither `xpath` nor `id` is provided.
    """
    if xpath is not None:
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.XPATH, xpath))
        )
        return driver.find_element(By.XPATH, xpath)
    elif id is not None:
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.ID, id))
        )
        return driver.find_element(By.ID, id)
    else:
        raise ValueError("Either xpath or id must be provided!")


_OPEN_DRIVERS: list = []   # wikifolio sessions opened by login_to_wikifolio, so a wall-clock cap can quit an orphan's Chrome


def quit_open_drivers() -> int:
    """ Quit every session ``login_to_wikifolio`` opened and not yet closed, each in a daemon thread (a hung session's
    quit() can itself block up to the command timeout). Returns how many were asked to quit. Best-effort. """
    drivers = list(_OPEN_DRIVERS)
    _OPEN_DRIVERS.clear()
    for d in drivers:
        threading.Thread(target=lambda d=d: _quiet_quit(d), daemon=True).start()
    return len(drivers)


def _quiet_quit(driver) -> None:
    try:
        driver.quit()
    except Exception:
        pass


def _click_if_present(driver, locator, timeout: float = 5) -> bool:
    """ Click ``locator`` if it becomes clickable within ``timeout`` s; False (no error) when it never shows up. """
    try:
        WebDriverWait(driver, timeout).until(EC.element_to_be_clickable(locator)).click()
        return True
    except TimeoutException:
        return False


def login_to_wikifolio(username: str, password: str, wikifolio_id: str = "wfprtresen",
                       driver_executable_path="", page_load_timeout_s: Optional[float] = 45,
                       command_timeout_s: Optional[float] = 60) -> webdriver.Chrome:
    """
    Logs into the specified Wikifolio account and navigates to the desired page.

    This function automates the process of logging into a Wikifolio account using a given set
    of credentials and navigates to a specific Wikifolio ID page using a Selenium-based web driver.
    The function also handles common popups like cookie notices and region confirmation dialogs.

    Parameters
    ----------
    username : str
        The username or email address used for logging into the Wikifolio account.
    password : str
        The password associated with the specified username.
    wikifolio_id : str, optional
        The ID of the target Wikifolio page to be accessed after login.
        Defaults to "wfprtresen".
    driver_executable_path : str, optional
        Path to the ChromeDriver executable. If not provided, Selenium will use the default
        configured executable.
    page_load_timeout_s : float, optional
        Page-load timeout for this session (default 45 s; Selenium's own default is unbounded, which let a hung login
        block the 16:59 chain for an hour on 2026-12-07). None keeps Selenium's unbounded default.
    command_timeout_s : float, optional
        Timeout for every single chromedriver HTTP command (default 60 s); None keeps Selenium's default.

    Returns
    -------
    webdriver.Chrome
        An instance of the active Chrome WebDriver session after a successful login.

    Notes
    -----
    If anything fails after the browser was opened, the driver is quit before the exception propagates (it used to
    be left running, one orphaned Chrome per failed login).
    """
    url = f"https://www.wikifolio.com/de/de/meine-wikifolios/trade/{wikifolio_id.lower()}"

    service = Service(executable_path=driver_executable_path)
    driver = webdriver.Chrome(service=service, options=get_driver_options())  # opens window, do not close!
    del _OPEN_DRIVERS[:-4]            # bounded; normally-closed sessions are not tracked further
    _OPEN_DRIVERS.append(driver)
    try:
        if command_timeout_s is not None:       # a hung chromedriver command now raises instead of blocking for good
            driver.command_executor.client_config.timeout = command_timeout_s   # per instance, read on every request
        if page_load_timeout_s is not None:
            driver.set_page_load_timeout(page_load_timeout_s)
        driver.get(url)

        # The 2026-12 wikifolio redesign (found 2026-12-08, FINDINGS_LEDGER): a Cookiebot dialog, then a Chakra login
        # modal ("Mit E-Mail Adresse einloggen"), then a region confirmation ("Einverstanden") that resets the modal
        # to its first screen, then the form (#login-email / #login-password / submit "Log in"). The old absolute
        # XPaths no longer exist and timed out for ~30 s each. Locate by id / visible text, every dialog optional.
        time.sleep(2)
        _click_if_present(driver, (By.ID, "CybotCookiebotDialogBodyButtonDecline"), timeout=8)   # decline = fewest cookies

        email_login = (By.XPATH, "//button[normalize-space()='Mit E-Mail Adresse einloggen']")
        region_ok = (By.XPATH, "//button[normalize-space()='Einverstanden']")
        email_field = (By.ID, "login-email")
        for _ in range(3):                      # open the form; the region dialog may reset the modal once
            if driver.find_elements(*email_field):
                break
            _click_if_present(driver, email_login, timeout=10)
            _click_if_present(driver, region_ok, timeout=3)
        email_el = WebDriverWait(driver, 15).until(EC.visibility_of_element_located(email_field))
        email_el.send_keys(username)
        driver.find_element(By.ID, "login-password").send_keys(password)
        safe_click_element(driver, driver.find_element(
            By.XPATH, "//form[.//input[@id='login-password']]//button[@type='submit'][normalize-space()='Log in']"))

        # Wait for the post-login redirect to actually land on the target page -- found 2026-07-28, live:
        # this function used to return immediately after the submit click, but wikifolio's own redirect
        # chain (login form -> /home?ReturnUrl=... -> the real target URL) is asynchronous, so a caller
        # acting immediately (e.g. add_products_to_wikifolio) could hit the page mid-redirect and fail to
        # find elements that are genuinely there a moment later.
        try:
            WebDriverWait(driver, 15).until(EC.url_contains(f"/trade/{wikifolio_id.lower()}"))
        except TimeoutException:
            raise TimeoutException(
                f"Login submitted but never redirected to the target page ({url}); ended up at "
                f"{driver.current_url!r} -- login likely failed or requires an additional step "
                f"(e.g. 2FA) this function does not handle.")

        return driver
    except BaseException:
        try:
            driver.quit()
        except Exception:
            pass
        raise


def add_products_to_wikifolio(driver: webdriver.Chrome, isins_to_add: list[str], timeout: int = 10) -> None:
    """
    Adds a list of products identified by their ISINs to a wikifolio, via the "Neue Wertpapiere zum
    wikifolio hinzufügen" search box (a Twitter-Typeahead autocomplete widget).

    Live-verified 2026-07-27/28 against the real account (`FINDINGS_LEDGER.md` #33): the real control
    is ``input[name="add-underlyings-input"]``, with matches appearing in a
    ``div.tt-suggestion.tt-selectable`` dropdown -- this replaces an old hardcoded absolute-XPath
    implementation that was confirmed stale (never found on the live page). ``element.clear()`` does
    not reliably reset this widget's internal JS query state (a second search appended to the first
    instead of replacing it, e.g. producing "DE000SX0LHS4DE000SX0LHS4" and a "Kein Ergebnis" dropdown)
    -- the input is cleared via a direct JS value reset + dispatched ``input`` event instead, which the
    framework's own listener picks up correctly.

    Parameters
    ----------
    driver : webdriver.Chrome
        An instance of Chrome WebDriver, already logged in via ``login_to_wikifolio``.
    isins_to_add : list[str]
        ISINs to add. If an ISIN is already included in the wikifolio, re-adding it is a no-op on
        wikifolio's own side (confirmed live) -- safe to call unconditionally.
    timeout : int, optional
        Seconds to wait for the typeahead dropdown to render a suggestion after typing an ISIN.
        Defaults to 10.

    Raises
    ------
    ValueError
        If no suggestion whose text contains the queried ISIN appears within ``timeout`` seconds
        (invalid ISIN, an untradeable product, or a genuine "Kein Ergebnis") -- raised explicitly
        rather than silently clicking an unrelated suggestion or timing out uninformatively.
    """
    if not isins_to_add:
        return

    input_selector = 'input[name="add-underlyings-input"]'
    suggestion_selector = '.tt-suggestion.tt-selectable'

    for isin in isins_to_add:
        # WebDriverWait, not a bare find_element: login_to_wikifolio's final redirect (login page ->
        # home -> the actual trade page) is asynchronous, so the input may not be in the DOM yet the
        # instant this function is called right after login (found 2026-07-28, live).
        add_isin_input = WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, input_selector))
        )
        driver.execute_script(
            "arguments[0].value = ''; arguments[0].dispatchEvent(new Event('input', {bubbles:true}));",
            add_isin_input)
        add_isin_input.send_keys(isin)

        try:
            WebDriverWait(driver, timeout).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, suggestion_selector))
            )
        except TimeoutException:
            raise WikifolioProductNotFound(
                f"No product suggestion appeared for ISIN {isin!r} within {timeout}s "
                f"(invalid ISIN, or the product is untradeable/unrecognised -- 'Kein Ergebnis').")

        # The page has >1 Twitter-Typeahead widget (this add-products box, and a separate, unrelated
        # trade-history filter further down the page) -- the CSS selector alone doesn't scope to just
        # this widget's dropdown, and a stale/hidden suggestion in the OTHER widget's menu can also
        # match on ISIN text (found 2026-07-28, live: this caused safe_click_element to scroll to and
        # try clicking a hidden element in the "Offene Orders" section, raising
        # ElementClickInterceptedException). is_displayed() correctly excludes suggestions whose
        # dropdown ancestor is hidden, since Selenium's visibility check accounts for ancestor display.
        matching_suggestions = [s for s in driver.find_elements(By.CSS_SELECTOR, suggestion_selector)
                                if isin in s.text and s.is_displayed()]
        if not matching_suggestions:
            raise ValueError(
                f"Typeahead dropdown rendered for ISIN {isin!r}, but no *visible* suggestion's text "
                f"contained that ISIN -- refusing to click a hidden/unrelated product.")
        # A direct JS click, not safe_click_element -- found 2026-07-28, live: safe_click_element's
        # scrollIntoView(true) call triggers a page scroll event that this typeahead widget listens for
        # to auto-close its own dropdown (a common close-on-scroll UX pattern), so by the time
        # safe_click_element's retry loop actually clicks, the suggestion has already been detached/
        # hidden -- confirmed via a screenshot showing the page scrolled well past the search box with
        # no dropdown in sight. The widget is already within the initial viewport at page-load scroll
        # position, so no scroll is needed at all; a script-dispatched click also sidesteps normal
        # mouse-coordinate interception entirely.
        driver.execute_script("arguments[0].click();", matching_suggestions[0])
        time.sleep(1)  # let the widget reset before the next ISIN


_HOLDINGS_TABLE_XPATH = ("//table[contains(normalize-space(.), 'Kurs (Bid)') and .//*[normalize-space()='Cash'] "
                         "and .//*[normalize-space()='Gesamt']]/tbody")
_HOLDINGS_TABLE_LEGACY_XPATH = "/html/body/div[3]/main/div[3]/div[2]/div[1]/div/div/div[1]/div[2]/div/div/div[1]/div/div/table/tbody"


def locate_holdings_table(driver: webdriver.Chrome, timeout: int = 20):
    """
    The holdings table's ``tbody``, found by its content (header "Kurs (Bid)" plus the "Cash" and "Gesamt" rows) so a
    layout shuffle doesn't break it; the former absolute XPath (verified 2026-12-08) is the fallback. R29 / reviewer R28.
    """
    try:
        return wait_for_then_locate_element(driver, _HOLDINGS_TABLE_XPATH, timeout=timeout)
    except TimeoutException:
        return wait_for_then_locate_element(driver, _HOLDINGS_TABLE_LEGACY_XPATH, timeout=5)


def scrape_portfolio_holdings_from_wikifolio(driver: webdriver.Chrome) -> tuple[float, float, dict[str, float], dict[str, float]]:
    """
    Scrapes portfolio holdings data, including cash, total portfolio value, and holdings details, from a logged-in Wikifolio account.

    Parameters
    ----------
    driver : webdriver.Chrome
        Selenium WebDriver instance logged into a Wikifolio account.

    Returns
    -------
    tuple
        A tuple containing the following:
        - wf_cash (float): The cash amount available in the portfolio.
        - wf_total (float): The total value of the portfolio.
        - shares_p_isin_dict (dict[str, float]): A dictionary mapping ISINs to the count of shares held.
        - price_p_isin_dict (dict[str, float]): A dictionary mapping ISINs to the price per share.

    Notes
    -----
    This method assumes that the WebDriver has already been logged into a Wikifolio account using an appropriate login method.
    """
    # Set zoom to 50% (zoom out) to prevent display size issues
    driver.execute_script("document.body.style.zoom='50%'")

    # driver has to be logged into wikifolio (login_to_wikifolio method) already

    # prepare per isin dicts:
    shares_p_isin_dict = {}; price_p_isin_dict = {}

    # locate relevant table:
    product_table = locate_holdings_table(driver)
    product_table_rows = product_table.find_elements(By.XPATH, "tr")

    # iterate over table rows to fetch values:
    for row_ind, row in enumerate(product_table_rows):
        # skip irrelevant rows
        if row_ind == 0:
            continue  # column label row
        elif row_ind == len(product_table_rows) - 2:  # cash
            wf_cash_entry = row.find_element(By.XPATH, "td[4]/div")
            wf_cash = strconv.str_to_float(wf_cash_entry.text)
            continue
        elif row_ind == len(product_table_rows) - 1:  # portfolio value
            wf_total_entry = row.find_element(By.XPATH, "td[4]/div")
            wf_total = strconv.str_to_float(wf_total_entry.text)
            continue

        # fetch and convert relevant entries:
        isin_entry = row.find_element(By.XPATH, "td[1]/div/div/div")
        isin = isin_entry.text

        price_entry = row.find_element(By.XPATH, "td[2]/span/div")
        try:
            price = strconv.str_to_float(price_entry.text)
        except ValueError:
            print(f"Error in price conversion for ISIN {isin}. Wikifolio seems to not display such.")
            price = None

        shares_count_entry = row.find_element(By.XPATH, "td[3]/div")
        shares_count = strconv.str_to_float(shares_count_entry.text)

        shares_p_isin_dict[isin] = shares_count
        price_p_isin_dict[isin] = price

    wf_cash = max(0, wf_cash)  # because sometimes, neg. prices can arise in wikifolio -> this prevents weird behaviour

    return wf_cash, wf_total, shares_p_isin_dict, price_p_isin_dict