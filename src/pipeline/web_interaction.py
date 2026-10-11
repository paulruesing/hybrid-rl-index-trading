import src.utils.str_conversion as strconv
import src.utils.file_management as filemgmt

from typing import Union, Optional, Literal
import time
import re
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


# Confirmed onvista finder-table header order (SCRAPER_MIGRATION_AGENDA.md §1.2.4):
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
_ONVISTA_ISIN_RE = re.compile(r'DE000[A-Z0-9]{6}[0-9]')


def _map_onvista_header_columns(header_row) -> dict:
    """
    Reads the finder table's header row and returns ``{column_name: cell_index}``, matching each
    expected column by substring against the header's own text rather than a hardcoded position.
    Tries ``role="cell"`` first (matching the data-row extraction pattern), falls back to
    ``role="columnheader"`` -- confirmed live that the header row's cells are plain ``<th>``
    elements exposing an *implicit* ARIA ``columnheader`` role (no explicit ``role`` attribute), so
    a CSS attribute-selector fallback would silently find nothing; ``get_by_role`` resolves the
    implicit role correctly and must be used instead.
    """
    header_cells = header_row.get_by_role("cell")
    if header_cells.count() == 0:
        header_cells = header_row.get_by_role("columnheader")
    n_header_cells = header_cells.count()
    header_texts = []
    for i in range(n_header_cells):
        try:
            header_texts.append(header_cells.nth(i).inner_text(timeout=1000))
        except PlaywrightTimeoutError:
            header_texts.append("")

    column_index_map = {}
    for col_name, match_substrings, _ in _ONVISTA_COLUMN_SPECS:
        for i, text in enumerate(header_texts):
            if any(sub in text for sub in match_substrings):
                column_index_map[col_name] = i
                break
    return column_index_map


def fetch_ko_certificates_from_onvista(underlying_name: str = "DAX",
                                       directions: tuple = ("long", "short"),
                                       timeout_ms: int = 15000) -> pd.DataFrame:
    """
    Bulk primary source (SCRAPER_MIGRATION_AGENDA.md §1.2.4, §3.2): scrapes onvista's KO-certificate
    finder table for the given underlying. One page load for the default (long) view; if 'short' is
    requested, additionally clicks the Short filter (``aria-label="Short,false,false"``) and
    re-scrapes -- NOT independently confirmed to correctly re-render the table (§9.2 smoke test), so
    this function raises if a subsequent direction's recovered ISIN set is identical to the
    immediately preceding direction's (i.e. the toggle looks like a no-op), rather than silently
    returning a zero-short-products / duplicated-long-products result.

    Parameters
    ----------
    underlying_name : str, optional
        Name of the underlying as it appears in onvista's URL scheme. Defaults to "DAX".
    directions : tuple, optional
        Which directions to scrape, in order. Defaults to ``("long", "short")``.
    timeout_ms : int, optional
        Timeout in milliseconds for the page-navigation total-failure point. Defaults to 15000.

    Returns
    -------
    pd.DataFrame
        One row per certificate x per requested direction, columns: ``isin, wkn, direction
        ('long'/'short'), base_price, ko_threshold, valuation_date, bid_price, ask_price, leverage,
        spread_pct, issuer, features_raw, scrape_timestamp``. Per-field extraction is independently
        try/except-guarded -- a broken column must not drop the row (§4.5); missing fields are NaN.
        Ad/non-product rows (no ISIN recoverable from the row's href) are filtered out, not raised on.

    Raises
    ------
    RuntimeError
        If the table itself (role="row" locator) cannot be found at all for a direction (total
        page-structure failure), or if the Short-filter toggle appears to be a no-op (§9.2).
    """
    rows_out = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        try:
            try:
                page.goto(f"https://www.onvista.de/derivate/Knock-Outs/Knock-Outs-auf-{underlying_name}",
                         wait_until="domcontentloaded", timeout=timeout_ms)
            except PlaywrightTimeoutError as e:
                raise RuntimeError(f"onvista finder table: page navigation timed out ({e})")

            try:  # cookie consent lives inside an iframe on THIS page (§1.2.4) -- different pattern than the Stammdaten fetcher
                page.locator('iframe[title="Iframe title"]').content_frame.get_by_role(
                    "button", name="Akzeptieren").click(timeout=3000)
            except (PlaywrightTimeoutError, AttributeError):
                pass

            # explicit condition wait: the finder table is client-rendered, so domcontentloaded alone
            # does not guarantee it is present yet -- wait for at least one row before ever evaluating
            # "no rows found" as a total-failure condition:
            try:
                page.get_by_role("row").first.wait_for(state="visible", timeout=timeout_ms)
            except PlaywrightTimeoutError as e:
                raise RuntimeError(f"onvista finder table: no rows ever appeared after page load ({e})")

            # NOT documented in the agenda: a HubSpot marketing popup (role="dialog", containing an
            # iframe with data-test-id="interactive-frame", same test-id pattern as §1.2.3's
            # deutsche-boerse interstitial) appears ~1s after load and covers the whole page with a
            # click-intercepting overlay (#hs-interactives-modal-overlay) -- this blocks the Short
            # filter click below if not dismissed first. Confirmed live this session; handle
            # defensively, same as the deutsche-boerse interstitial.
            try:
                page.locator('[data-test-id="interactive-frame"]').content_frame.get_by_role(
                    "button", name="Close").click(timeout=3000)
            except (PlaywrightTimeoutError, AttributeError):
                pass

            previous_direction_name = None
            previous_direction_isins = None
            for direction in directions:
                if direction == "short":
                    prior_row_count = page.get_by_role("row").count()
                    # the HubSpot popup above can (re-)appear during the preceding direction's scrape
                    # (observed live: it re-covers the page again after the first dismissal, likely a
                    # retriggered/looping widget) and would otherwise block this click -- retry the
                    # same defensive dismissal immediately before clicking:
                    try:
                        page.locator('[data-test-id="interactive-frame"]').content_frame.get_by_role(
                            "button", name="Close").click(timeout=2000)
                    except (PlaywrightTimeoutError, AttributeError):
                        pass
                    page.get_by_label("Short,false,false").click(timeout=5000)   # §9.2: verify this actually re-renders
                    # explicit condition wait (§3.3) replacing the illustrative page.wait_for_timeout(1000):
                    # poll the row count for a change instead of a fixed delay
                    deadline = time.time() + 5.0
                    while time.time() < deadline and page.get_by_role("row").count() == prior_row_count:
                        page.wait_for_timeout(250)

                table_rows = page.get_by_role("row")   # total-failure point if this locator finds nothing at all
                n = table_rows.count()
                if n == 0:
                    raise RuntimeError(f"onvista finder table: no rows found for direction={direction}")

                # (re-)derive the column mapping from the header row every direction pass, since the
                # Short toggle re-renders the table and could, in principle, change its structure too:
                column_index_map = _map_onvista_header_columns(table_rows.nth(0))

                direction_isins = set()
                for i in range(1, n):  # row 0 is the header row
                    row = table_rows.nth(i)
                    try:
                        href = row.locator("a").first.get_attribute("href", timeout=1000) or ""
                        isin_match = _ONVISTA_ISIN_RE.search(href)
                        if isin_match is None: continue   # ad row / non-product row, not a product
                        isin = isin_match.group(0)
                    except PlaywrightTimeoutError:
                        continue  # can't even get an ISIN -> not a usable row, skip (does not raise)

                    record = {'isin': isin, 'direction': direction, 'scrape_timestamp': pd.Timestamp.now()}
                    cells = row.get_by_role("cell")
                    for col_name, _, is_numeric in _ONVISTA_COLUMN_SPECS:
                        col_idx = column_index_map.get(col_name)
                        if col_idx is None:
                            record[col_name] = np.nan  # column not found in header this run -- degrade, don't crash (§4.5)
                            continue
                        try:
                            raw = cells.nth(col_idx).inner_text(timeout=1000)
                            # strconv.str_to_float only drops alphabetic characters, not '%' (which is
                            # neither a letter nor part of its GER-format handling) -- 'Spread' is
                            # rendered as e.g. '0,01 %', so it must be stripped here or every spread_pct
                            # value silently comes back NaN via the except-guard below:
                            record[col_name] = strconv.str_to_float(raw.replace('%', '')) if is_numeric else raw
                        except (PlaywrightTimeoutError, ValueError):
                            record[col_name] = np.nan   # this field alone is missing -- row still usable (§4.5)

                    rows_out.append(record)
                    direction_isins.add(isin)

                # Short-toggle correctness self-check (§9.2, unconfirmed live behaviour): a genuinely
                # re-rendered table must recover a materially different ISIN set from the direction
                # that preceded it -- otherwise treat this half of the scrape as a total failure
                # rather than silently double-counting long products as short.
                if previous_direction_isins is not None and direction_isins == previous_direction_isins:
                    raise RuntimeError(
                        f"onvista finder table: direction={direction} recovered the exact same ISIN set as "
                        f"direction={previous_direction_name} -- the Short-filter toggle appears to be a "
                        f"no-op (§9.2 unconfirmed behaviour); treating this half of the scrape as a total "
                        f"failure rather than silently double-counting products.")
                previous_direction_name = direction
                previous_direction_isins = direction_isins
        finally:
            browser.close()
    return pd.DataFrame(rows_out)


def find_isin_for_leverage_gap(onvista_df: pd.DataFrame, direction: Literal['long', 'short'],
                               leverage_span: (float, float)) -> Optional[str]:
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

    Returns
    -------
    str or None
        The chosen ISIN, or None if no candidate in `onvista_df` falls inside the span (e.g. the
        market genuinely doesn't offer a product at that leverage right now).
    """
    candidates = onvista_df[onvista_df['direction'] == direction].dropna(subset=['leverage'])
    candidates = candidates[(candidates['leverage'] >= leverage_span[0]) & (candidates['leverage'] <= leverage_span[1])]
    if candidates.empty:
        return None
    return candidates.sort_values('leverage', ascending=True).iloc[0]['isin']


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


def login_to_wikifolio(username: str, password: str, wikifolio_id: str = "wfprtresen",
                       driver_executable_path="") -> webdriver.Chrome:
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

    Returns
    -------
    webdriver.Chrome
        An instance of the active Chrome WebDriver session after a successful login.
    """
    url = f"https://www.wikifolio.com/de/de/meine-wikifolios/trade/{wikifolio_id.lower()}"

    service = Service(executable_path=driver_executable_path)
    driver = webdriver.Chrome(service=service, options=get_driver_options())  # opens window, do not close!
    driver.get(url)

    # Set zoom to 50% (zoom out) to prevent display size issues
    driver.execute_script("document.body.style.zoom='50%'")

    # cookie button -- found 2026-07-27: this popup only appears on a fresh browser profile/session
    # (not once a cookie-consent choice is already recorded), so a hard-required wait_for_then_locate_element
    # here would time out and abort the whole login on an already-consented session. Optional, not mandatory:
    try:
        cookie_button = wait_for_then_locate_element(driver, "/html/body/div[1]/div/div[4]/div[1]/div/div[2]/button[2]", timeout=5)
        safe_click_element(driver, cookie_button)
    except TimeoutException:
        pass  # already consented / popup didn't appear this session -- not an error

    # region button (appears after mouse movement) -- same conditional-popup reasoning as the cookie
    # button above; also optional.
    time.sleep(1)
    actions = webdriver.ActionChains(driver)
    actions.move_by_offset(10, 5).perform()  # moves mouse 10px right, 5px down from current position
    try:
        region_button = wait_for_then_locate_element(driver, "/html/body/div[7]/div[3]/div/section/footer/div/button", timeout=5)
        safe_click_element(driver, region_button)
    except TimeoutException:
        pass

    # login query button:
    login_query_button = wait_for_then_locate_element(driver, "/html/body/div[5]/div[3]/div/section/div/div[1]/button")
    safe_click_element(driver, login_query_button)

    # input login data:
    wait_for_then_locate_element(driver, "/html/body/div[5]/div[3]/div/section/div/form/div/div[1]/input").send_keys(
        username)
    wait_for_then_locate_element(driver, "/html/body/div[5]/div[3]/div/section/div/form/div/div[2]/input").send_keys(
        password)
    # submit:
    submit_button = wait_for_then_locate_element(driver, "/html/body/div[5]/div[3]/div/section/div/form/div/button")
    safe_click_element(driver, submit_button)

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
            raise ValueError(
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
    product_table = wait_for_then_locate_element(driver,
                                                 "/html/body/div[3]/main/div[3]/div[2]/div[1]/div/div/div[1]/div[2]/div/div/div[1]/div/div/table/tbody")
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