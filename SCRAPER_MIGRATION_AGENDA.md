# Scraper Migration Agenda — Selenium → Playwright, onvista as primary source, failure monitoring

Elaborated 2026-07-21 for direct handoff to a coding agent. Ground-truth web findings below were
confirmed via live Playwright testing performed by the user in this session (not by a coding
agent, and not to be re-verified by re-scraping — treat as fixed input). Code-level claims are
re-verified against the actual files as of this writing; line numbers are current-session snapshots
— navigate by symbol once they drift, same convention as `MULTI_FEATURE_VOLUME_AGENDA.md` and
`VOLATILITY_AUXILIARY_HEAD_AGENDA.md`, whose rigor/structure this document mirrors.

**Verdict in one paragraph.** Selenium is replaced by Playwright using its own bundled/auto-managed
Chromium (`playwright install chromium`) — this structurally eliminates the entire bug class that
caused the actual production outage (an unsigned, Gatekeeper-blocked `input/chromedriver` binary
that nothing even points at, since every call site relies on the `driver_executable_path=""`
default; §1.1). The bulk finder table at `onvista.de/derivate/Knock-Outs/Knock-Outs-auf-DAX`
becomes the **primary** data source (one scrape covers the whole DAX KO-certificate universe,
long + short, in two page loads), with `subscription_ratio` and `risk_premium` derived
**algebraically** from onvista's own columns plus this project's own DAX level — removing the need
to visit ~100+ individual detail pages per run (§4). The old per-ISIN `boerse-frankfurt.de` detail
scrape is replaced by its domain-migrated, DOM-redesigned successor
(`live.deutsche-boerse.com/zertifikat/{isin}`, confirmed extraction pattern in §1.2) and demoted to
a **secondary**, on-demand fallback used only when the algebraic derivation looks implausible, or
for `issue_date` (itself found, on closer reading, to be *already unused* by production — a genuine
finding, §5.4). New Playwright functions live **alongside** the existing Selenium functions in
`web_interaction.py` (not a silent in-place swap — §2), with the Selenium originals marked
deprecated and slated for removal after a burn-in period. `update_portfolio`'s per-certificate
Selenium loop is replaced by a **bulk rebuild-and-merge** against the previous CSV (§7), and a
scrape failure can never again go silent: every run is logged, counted, and alerted on past a
threshold, mirroring the `monitor_drift` pattern from `PHASE2_IMPLEMENTATION_AGENDA.md` §4 (§6).

---

## §0. Scope in one paragraph

This pass touches exactly: `web_interaction.py` (new Playwright functions, Selenium functions
marked deprecated), `financial_products.py` (`KOCertificate` constructor's scrape branch,
`update_product_details_from_scrape`, two new bookkeeping fields, `KOCertificateSet.save_to_csv`/
`load_from_csv` schema, one new classmethod), `workflow.py` (`update_portfolio` rewritten, new
failure-log helper, one `function_schedule`/`request_map` entry), and `environment.yml`. It does
**not** touch `RLTradingEnv`, `MultiProductAgent`, backtest logic, `StockPriceDataManager` itself
(only reads one of its properties), or the RL/predictor pipeline in any way (§10). Wikifolio
login/trading scraping is scoped but explicitly **not implemented** in this pass (§3.4) — flagged
for a careful, separate follow-up given live-credential and live-trade blast radius.

---

## §1. Ground truth (session-verified findings + re-verified current code)

### 1.1 Confirmed root cause of the 4-month silent staleness (not yet fixed in code)

`input/chromedriver` is a quarantined, unsigned, x86_64 Mach-O binary; `spctl` rejects it
("no usable signature") and it hangs indefinitely when invoked — macOS Gatekeeper blocks it
silently with no dialog in non-interactive contexts. **But no code path anywhere in the repo
actually passes a `driver_executable_path`/`scrape_driver_executable_path` argument at any call
site** — every one of `fetch_future_info_from_boerse_fra` (`web_interaction.py` L50, param at L67),
`KOCertificate.__init__`'s scrape branch (`financial_products.py` L64/L113-114), and
`update_product_details_from_scrape` (`financial_products.py` L763/L772-773) falls through to the
function-default empty string `""`, so `Service(executable_path="")` (`web_interaction.py` L99) is
what actually runs — Selenium's own bundled driver-resolution fallback, not this specific broken
file. Combined with `update_portfolio`'s per-certificate
`except (WebDriverException, KeyError): continue` (`workflow.py` L483-485 — swallows the failure,
increments nothing, logs nothing but a generic chatter line, no counter, no persisted state), this
explains the observed symptom precisely: `update_portfolio` has been scheduled and *running*
weekdays at 16:15 (`function_schedule`, `workflow.py` L703) for four-plus months, silently producing
zero successful per-certificate updates each time, with **no signal anywhere** that anything was
wrong. **Playwright's bundled Chromium sidesteps this entire bug class structurally** — there is no
externally-managed driver binary of any kind to go stale, get quarantined, or need a path argument.

### 1.2 Live Playwright findings (session-confirmed ground truth — design around these, do not re-verify)

1. **`playwright==1.61.0`** installed via pip into the `rl_env` conda environment this session, plus
   `python -m playwright install chromium` (downloads Playwright's own managed browser build — no
   chromedriver-equivalent binary needed at all). **Neither step is yet in `environment.yml`** (§8).
2. `https://www.boerse-frankfurt.de/zertifikat/{isin}` now **redirects** to
   `https://live.deutsche-boerse.com/zertifikat/{isin}-{slug}` (confirmed via `page.url` post-navigation;
   same content/title, platform rebrand). The old CSS-class selectors
   (`.widget-table-cell`, `.widget-table-row`, hardcoded `[7]` tab index — `web_interaction.py`
   L86-92, L113-114, L125-139) do **not** match the new markup at all; the new page uses genuine
   ARIA `role="row"`/`role="cell"` tables instead.
3. **Confirmed working Stammdaten extraction pattern** (tested against `DE000TT2CH77`):
   ```python
   page.goto(f"https://live.deutsche-boerse.com/zertifikat/{isin.lower()}", wait_until="domcontentloaded")
   page.get_by_role("button", name="Akzeptieren").click(timeout=3000)   # cookie consent, may not always appear
   page.get_by_role("button", name="Stammdaten").click()
   page.wait_for_timeout(1500)                                          # placeholder; improve with an explicit wait (§3.1)
   row = page.get_by_role("row").filter(has_text=label).first
   value = row.get_by_role("cell").nth(1).inner_text(timeout=2000)      # cell 0 is the label itself
   ```
   Real confirmed values for `DE000TT2CH77`: `Aufgeld absolut` → `'-0,1108 PKT'`,
   `Bezugsverhältnis` → `'0,0100'`, `Basispreis` → `'13.944,2590 PKT'`, `Ausgabedatum` → `'20.05.20'`.
   **Checked this session:** `strconv.str_to_float` (unchanged) already handles all four numeric
   formats correctly with no extension needed — verified by direct execution:
   `str_to_float('-0,1108 PKT') == -0.1108`, `str_to_float('0,0100') == 0.01`,
   `str_to_float('13.944,2590 PKT') == 13944.259`. **`issue_date` is not, and must not be, run
   through `str_to_float`** — `str_to_float('20.05.20')` returns the nonsense `200520.0` (it strips
   dots as thousands separators). The existing code already avoids this (`fetch_future_info_from_boerse_fra`
   returns `issue_date` as the raw string, untouched — `web_interaction.py` L143); the new Stammdaten
   fetcher must preserve this and parse the date separately if a `date` object is ever wanted (format
   is `%d.%m.%y`, e.g. `datetime.strptime('20.05.20', '%d.%m.%y')`).
   An interstitial ad overlay (`[data-test-id="interactive-frame"]`, needs a "Close" click) appeared
   once in a manual session — handle defensively (try/except; not independently re-confirmed as
   reliably reproducible).
4. **`onvista.de/derivate/Knock-Outs/Knock-Outs-auf-DAX`** — single finder table, 106 rows / 104 real
   product rows (ad-row filtering needed). Confirmed header:
   `WKN, Basispreis, K.O.-Schwelle, Bewertungstag, Geld Kurs, Brief Kurs, Hebel (Brief), Spread,
   Merkmale, Emittent, Info, Einstellungen`. Confirmed sample row: `WKN=SQ07SC,
   Basispreis="9.083,25 Pkt.", KO-Schwelle="9.083,25 Pkt.", Bewertungstag="open end",
   Geld="159,830 EUR", Brief="159,840 EUR", Hebel="1,57", Spread="0,01 %",
   Emittent="Société Générale"`. **Full ISIN is recoverable from the row's own link href**
   (`/derivate/Knock-Outs/232896402-SQ07SC-DE000SQ07SC6`, regex `DE000[A-Z0-9]{6}[0-9]`) — no
   separate ISIN column needed, and no per-ISIN page visit needed to resolve WKN→ISIN.
   Defaults to LONG products only (confirmed: all ~103 parsed base prices below current DAX spot
   ≈25000); a Short filter exists (`aria-label="Short,false,false"`,
   `page.get_by_label("Short,false,false").click()`, via codegen recording) — **the filter's effect
   on the rendered table is NOT independently confirmed** (only that the control exists and is
   clickable); this is a named smoke-test item, not an assumption (§9.2). Cookie consent on this
   page lives **inside an iframe**
   (`page.locator("iframe[title=\"Iframe title\"]").content_frame.get_by_role("button", name="Akzeptieren").click()`),
   unlike the direct top-level button on `live.deutsche-boerse.com` — both patterns must be handled,
   defensively, since they differ per site.
5. **`KO-Schwelle` (barrier) equals `Basispreis` (strike) in the confirmed sample row** — consistent
   with this codebase's `KOCertificate` model, which has no separate barrier concept from base price
   (`is_ko_series`, `financial_products.py` L625-636, compares `underlying_price_series` directly
   against `base_price_series`). This migration continues to assume standard, uncapped KO
   certificates matching that model; `Merkmale` (a features/tags column, exact values not confirmed
   this session) is a candidate future filter for excluding exotic product types (capped, stop-loss,
   etc.) the current pricing model does not represent — flagged as a manual-inspection smoke-test
   item (§9.6), not designed into the ingestion filter yet since its actual value strings are
   unverified.

### 1.3 Current code inventory (re-verified against the actual files, this session)

- **`web_interaction.py`**: `get_driver_options` (L17), `fetch_future_info_from_boerse_fra` (L50),
  `fetch_price_from_comdirect` (L146), `safe_click_element` (L233), `wait_for_then_locate_element`
  (L264), `login_to_wikifolio` (L307), `add_products_to_wikifolio` (L370),
  `scrape_portfolio_holdings_from_wikifolio` (L398). All Selenium; all take/default an unused
  `driver_executable_path`.
- **`financial_products.py`**: `KOCertificate.__init__` (L52) has an isin-triggered scrape branch
  (L112-115) that unconditionally unpacks a 4-tuple from `fetch_future_info_from_boerse_fra` and
  overwrites `risk_premium`/`subscription_ratio`/`date_base_price_tuple` — no per-field fault
  tolerance today. `update_product_details_from_scrape` (L752) does the same unconditional-unpack
  for a live re-scrape, with an `update_issue_date: bool = False` **default-off** switch (L753) that
  is never turned on at the only production call site (`workflow.py` L482) — so the real scraped
  issue date has **always** been discarded in production; more on why this matters in §5.4.
  `base_price_series` (L540) does two-point `interp1d(..., fill_value='extrapolate')` given
  `date_base_price_tuple`/`date_base_price_tuple2`, with a built-in single-point fallback
  (L556-571) that synthesizes a second point ±364d/±28d away using `abs_base_price_change_per_annum`
  (constructor default `0.02`, L58) when only one point is supplied.
  `KOCertificateSet.save_to_csv`/`load_from_csv` (L854/L891) persist exactly:
  `isin, direction, issue_date, subscription_ratio, risk_premium, date_base_price_tuple_0/1,
  date_base_price_tuple2_0/1` — no field distinguishes a *real observed* calibration point from a
  *synthetic extrapolated* one (why this matters in §5.2).
- **`workflow.py`**: `data_manager` (L75-87), `portfolio`/`backtest_portfolio` construction via
  `KOCertificateSet.load_from_csv` keyed on `most_recent_file(..., ["Scraped"])` /
  `["Artificial"]` (L95-101). `update_portfolio` (L468-497): loops `portfolio.ko_certificates`,
  calls `update_product_details_from_scrape(use_as_2nd_base_price=False)` per cert (L482) — which,
  read closely, means each successful scrape sets `date_base_price_tuple = (today, new_price)`
  (the *else* branch of `use_as_2nd_base_price`, `financial_products.py` L780-781), **then**
  `workflow.py` immediately **wipes** `date_base_price_tuple2 = None` (L486) and re-derives it via
  `enforce_base_price_increase_per_annum(abs_increase_pa=.03)` (L487) — a **fixed 3%/annum assumed
  slope**, not the previous scrape's real value. So today's production behaviour *already discards*
  any real two-point history on every single successful run, which is the key fact §5 designs
  around. `issue_date` is then unconditionally overwritten to `now - 50 days` (L488,
  `issue_date_offset_days` default), independent of anything scraped. `function_schedule` (L699-709)
  and `request_map` (L742-756) are the two registration points a new monitoring hook must touch.

---

## §2. Module structure decision: new functions alongside, staged deprecation

**Decision: introduce new Playwright functions alongside the existing Selenium ones in
`web_interaction.py`, not a silent in-place swap; update the small number of call sites in
`financial_products.py` explicitly; mark the Selenium originals deprecated with a removal
timeline.** Rejected: literal same-name/same-signature in-place replacement, for three reasons:

1. **The signature itself is a lie under Playwright.** Every Selenium function threads a
   `driver_executable_path: str` parameter that Playwright has no equivalent for (bundled Chromium
   is auto-managed) — keeping a meaningless string parameter "for compatibility" is worse than
   dropping it: it invites someone to pass a real path expecting it to matter (recreating exactly
   §1.1's bug class in spirit) and there are only **two** call sites of
   `fetch_future_info_from_boerse_fra` in the entire repo (`financial_products.py` L113, L772),
   both first-party and both edited in this same pass (§3.1) — the "zero-call-site-changes" payoff
   of in-place replacement is not worth the misleading signature.
2. **The return-type contract changes on purpose (§4's robustness requirement).** The old function
   returns a bare 4-tuple that the caller unconditionally unpacks — a single missing/malformed field
   currently either raises or silently corrupts an unrelated attribute. The new Stammdaten fetcher
   returns a `dict` with independently-`None`-able keys precisely so a per-field failure degrades
   gracefully instead of raising (§1.2.3, §4.5) — this is a genuine, deliberate interface change, not
   a drop-in swap, so it should look like one in the code.
3. **A new primary source needs a new function that has no old counterpart at all** — the onvista
   bulk-table scrape (§3.2) is not a "replace X" story, it is new capability; naming it as a fresh
   addition alongside the (soon-secondary) Stammdaten fetcher keeps the "primary vs. secondary" role
   distinction visible in the code, not just in this document.

**New functions, in the same file** (not a new module — the transition is temporary and a second
scraping module for a few weeks of overlap adds import friction across exactly two call sites for no
benefit; same "don't over-abstract for a temporary state" discipline as other agendas in this repo):

- `fetch_stammdaten_from_deutsche_boerse(isin: str, timeout_ms: int = 8000) -> dict` — secondary
  source (§3.1).
- `fetch_ko_certificates_from_onvista(underlying_name: str = "DAX", directions: tuple = ("long", "short"), timeout_ms: int = 15000) -> pd.DataFrame` —
  primary source (§3.2).

**Deprecation plan for the Selenium functions** (`get_driver_options`, `fetch_future_info_from_boerse_fra`,
`safe_click_element`, `wait_for_then_locate_element` — the latter two are also reused by the Wikifolio
functions, §3.4, so they cannot be deleted yet): add a module-level comment block above each,
`# DEPRECATED (SCRAPER_MIGRATION_AGENDA.md §2): superseded by <new fn>; scheduled for removal once
the Playwright path has run in production for >= 2 consecutive weeks without a fallback to this
function being needed.` Do not delete in this pass — `fetch_future_info_from_boerse_fra` stays
importable (unused by the new primary path, but still a documented, working fallback if Playwright
itself needs to be rolled back) until that burn-in window passes; track removal as a follow-up,
not part of this agenda's deliverable.

**Sync API, not async.** Every existing scraping call site in this codebase is a synchronous call
inside a scheduled batch function run from `WorkflowProcess`'s cron-like loop (`workflow.py`
`check_schedule`), not an asyncio event loop. `playwright.sync_api.sync_playwright()` matches this
calling convention with zero ripple into the process/threading model; adopting the async API would
only pay off for concurrent multi-page scraping, which is not a requirement here (the onvista scrape
is exactly 1-2 sequential page loads per run) and would force an `asyncio.run()` wrapper at every
call site for no benefit.

---

## §3. New Playwright scraping functions

### 3.1 Secondary source: `fetch_stammdaten_from_deutsche_boerse`

```python
def fetch_stammdaten_from_deutsche_boerse(isin: str, timeout_ms: int = 8000) -> dict:
    """
    Secondary/optional per-ISIN source (live.deutsche-boerse.com Stammdaten tab, §1.2.2-3).
    Returns {'risk_premium': float|None, 'subscription_ratio': float|None, 'base_price': float|None,
    'issue_date': str|None} -- each key independently None if that field's row/cell could not be
    located or parsed. Never raises for a single missing field (Robustness requirement, §4.5:
    a missing Ausgabedatum must not block Basispreis). Raises RuntimeError only for TOTAL page
    failure: navigation timeout, or the "Stammdaten" tab button itself not found/clickable --
    that is a different failure mode from "found the page, one field's row moved" and callers
    (§4.3's fallback chain) need to distinguish the two.
    """
    result = {'risk_premium': None, 'subscription_ratio': None, 'base_price': None, 'issue_date': None}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(f"https://live.deutsche-boerse.com/zertifikat/{isin.lower()}", wait_until="domcontentloaded")
        try:
            page.get_by_role("button", name="Akzeptieren").click(timeout=3000)
        except PlaywrightTimeoutError:
            pass  # cookie banner didn't appear this time -- not an error
        try:  # interstitial ad overlay, observed once, not reliably reproducible (§1.2.3)
            page.locator('[data-test-id="interactive-frame"]').get_by_role("button", name="Close").click(timeout=2000)
        except PlaywrightTimeoutError:
            pass
        page.get_by_role("button", name="Stammdaten").click(timeout=timeout_ms)  # total-failure point: let this raise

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
        browser.close()
    return result
```

Illustrative body, normative contract: independent per-field try/except, `dict` return with all
four keys always present (possibly `None`), `RuntimeError` propagated only from the two
total-failure points (page nav, tab click).

### 3.2 Primary source: `fetch_ko_certificates_from_onvista`

```python
def fetch_ko_certificates_from_onvista(underlying_name: str = "DAX",
                                       directions: tuple = ("long", "short"),
                                       timeout_ms: int = 15000) -> pd.DataFrame:
    """
    Bulk primary source (§1.2.4): scrapes onvista's KO-certificate finder table for the given
    underlying. One page load for the default (long) view; if 'short' is requested, additionally
    clicks the Short filter (aria-label="Short,false,false") and re-scrapes -- NOT yet independently
    confirmed to correctly re-render the table (§9.2 smoke test), so callers must check the
    'direction' column actually contains 'short' rows post-toggle and treat an all-long result as a
    total failure of that half of the scrape, not a silent zero-short-products result.

    Returns one row per certificate x per requested direction, columns:
      isin, wkn, direction ('long'/'short'), base_price, ko_threshold, valuation_date,
      bid_price, ask_price, leverage, spread_pct, issuer, features_raw, scrape_timestamp
    Per-field extraction is independently try/except-guarded -- a broken column must not drop the
    row (Robustness requirement, §4.5); missing fields are NaN. Ad/non-product rows (no ISIN
    recoverable from the row's href) are filtered out, not raised on.
    Raises RuntimeError only if the table itself (role="row" locator under the results container)
    cannot be found at all -- total page-structure failure, distinct from per-field/per-row gaps.
    """
    ISIN_RE = re.compile(r'DE000[A-Z0-9]{6}[0-9]')
    rows_out = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(f"https://www.onvista.de/derivate/Knock-Outs/Knock-Outs-auf-{underlying_name}",
                 wait_until="domcontentloaded", timeout=timeout_ms)
        try:  # cookie consent lives inside an iframe on THIS page (§1.2.4) -- different pattern than §3.1
            page.locator('iframe[title="Iframe title"]').content_frame.get_by_role(
                "button", name="Akzeptieren").click(timeout=3000)
        except (PlaywrightTimeoutError, AttributeError):
            pass

        for direction in directions:
            if direction == "short":
                page.get_by_label("Short,false,false").click(timeout=3000)   # §9.2: verify this actually re-renders
                page.wait_for_timeout(1000)  # replace with an explicit row-count/content wait once confirmed (§3.3)
            table_rows = page.get_by_role("row")   # total-failure point if this locator finds nothing at all
            n = table_rows.count()
            if n == 0: raise RuntimeError(f"onvista finder table: no rows found for direction={direction}")
            for i in range(n):
                row = table_rows.nth(i)
                try:
                    href = row.locator("a").first.get_attribute("href", timeout=1000) or ""
                    isin_match = ISIN_RE.search(href)
                    if isin_match is None: continue   # ad row / header row, not a product
                    isin = isin_match.group(0)
                except PlaywrightTimeoutError:
                    continue  # can't even get an ISIN -> not a usable row, skip (does not raise)
                record = {'isin': isin, 'direction': direction, 'scrape_timestamp': pd.Timestamp.now()}
                cells = row.get_by_role("cell")
                for col_name, col_idx, is_numeric in [
                    ('wkn', 0, False), ('base_price', 1, True), ('ko_threshold', 2, True),
                    ('valuation_date', 3, False), ('bid_price', 4, True), ('ask_price', 5, True),
                    ('leverage', 6, True), ('spread_pct', 7, True), ('features_raw', 8, False),
                    ('issuer', 9, False),
                ]:
                    try:
                        raw = cells.nth(col_idx).inner_text(timeout=1000)
                        record[col_name] = strconv.str_to_float(raw) if is_numeric else raw
                    except (PlaywrightTimeoutError, ValueError):
                        record[col_name] = np.nan   # this field alone is missing -- row still usable (§4.5)
                rows_out.append(record)
        browser.close()
    return pd.DataFrame(rows_out)
```

Illustrative body; column indices are placeholders for the confirmed header order
(`WKN, Basispreis, K.O.-Schwelle, Bewertungstag, Geld Kurs, Brief Kurs, Hebel (Brief), Spread,
Merkmale, Emittent, Info, Einstellungen`) and must be re-derived from the header row at
implementation time (do not hardcode positional indices without reading the header row first —
add a header-row read-and-assert step so a future column reorder is *detected*, not silently
mis-mapped; this is exactly the kind of "table entry changes" failure mode the user flagged).

### 3.3 Improve the placeholder waits before shipping

Both functions above use `page.wait_for_timeout(...)` as an illustrative placeholder (matching the
prompt's own confirmed pattern). Before production use, replace with an explicit condition:
for the Stammdaten tab, `page.get_by_role("row").filter(has_text="Basispreis").first.wait_for(state="visible", timeout=5000)`;
for the onvista Short toggle, wait for the row count or a `direction`-bearing cell's text to
actually change (e.g. poll `table_rows.count()` or a known long-ISIN's absence) rather than a fixed
delay — this is also the mechanism that lets §9.2 assert the toggle worked at all.

### 3.4 `fetch_price_from_comdirect` and Wikifolio functions — explicitly scoped, not migrated now

**`fetch_price_from_comdirect` (`web_interaction.py` L146): defer, low priority.** It fetches the
underlying DAX price (unrelated to certificates) and is already **dormant in production** —
`data_manager` is constructed with `include_scraped_downloads=False` (`workflow.py` L85, comment
`#(scenario == "deployment")`), so this function's call site never executes today. It shares
§1.1's root-cause bug in principle (same `driver_executable_path=""` fallback) but has zero current
blast radius. Recommendation: leave it Selenium for now, migrate as a small separate follow-up
*before* ever flipping `include_scraped_downloads=True` back on — do not re-enable that flag before
its own Playwright migration lands, since it would silently reintroduce §1.1's failure mode on a
currently-safe path.

**Wikifolio functions (`login_to_wikifolio`, `add_products_to_wikifolio`,
`scrape_portfolio_holdings_from_wikifolio`): scope now, implement later, as a separate follow-up.**
Justification for *not* bundling into this pass, in order of weight: (1) **unverified live DOM** —
unlike the two sources actually tested this session, wikifolio's own markup has not been
re-confirmed against the existing hardcoded absolute XPaths (`web_interaction.py` L344, L351, L355,
L359-361, L364, L389-393, L429-462) — a blind Playwright port of unverified selectors is exactly as
likely to silently break as leaving Selenium in place, so there is no clean win available *right
now*; (2) **credentials + live trading blast radius** — a scraping bug on this path can misread
cash/holdings or (via `add_products_to_wikifolio`) submit unintended actions against a live trading
account, categorically higher risk than a certificate-metadata read; (3) it is logically
separable — nothing in §2-§7 depends on these functions changing. Recommendation: a small,
dedicated follow-up agenda, gated on (a) this pass's onvista/Stammdaten migration proving itself in
production for the same burn-in window as §2's deprecation timeline, and (b) a manual, low-stakes
verification pass against the live wikifolio DOM (e.g. Playwright codegen against the login/holdings
pages, mirroring how this session's onvista/deutsche-boerse findings were obtained) before any
automated port is written.

---

## §4. Source merge / fallback logic (the redundancy design)

### 4.1 Field-to-source mapping

| `KOCertificate` field | Primary (onvista, always attempted) | Secondary (Stammdaten, conditional) | Tertiary |
|---|---|---|---|
| `base_price` | `Basispreis` column, direct | `Basispreis` row (cross-check only) | carry forward old value |
| `direction` | supplied explicitly per scrape pass (`long`/`short`) — **not** inferred | n/a | n/a |
| `subscription_ratio` | **algebraic derivation** (§4.2) | `Bezugsverhältnis` row, only if algebraic implausible (§4.3) | carry forward old value |
| `risk_premium` | **algebraic derivation** (§4.2) | `Aufgeld absolut` row, only if algebraic implausible (§4.3) | carry forward old value |
| `issue_date` | not provided by onvista | `Ausgabedatum` row, best-effort only | left `None` / `now - issue_date_offset_days` (§5.4 — found to be already unused in production) |
| `last_scrape_date`/`last_scrape_base_price` | new bookkeeping fields, always set from this run's onvista `base_price` on success (§5.2) | n/a | n/a |

### 4.2 Algebraic derivation (already-approved, restated precisely)

Given onvista's own `leverage`, `base_price`, `ask_price` (canonical `price`, chosen over `bid_price`
because `KOCertificate.price_series` — `financial_products.py` L734-750 — models an acquisition
cost basis, i.e. what a trader pays to open the position, matching "ask"/"Brief" semantics), and the
project's own current DAX level `U = data_manager.non_etf_env_interp_prices.iloc[-1]`
(`preprocessing.py` L298-305 — this is the *only* read this migration makes of
`StockPriceDataManager`, per §10):

```
subscription_ratio = leverage * ask_price / U
intrinsic_value    = abs(U - base_price) * subscription_ratio
risk_premium        = ask_price - intrinsic_value
```

This is the algebraic inverse of `KOCertificate.leverage_series`
(`(underlying * subscription_ratio / price)`, L671-672) and `.intrinsic_value_series`/`.price_series`
(L714-715, L745) — re-derives the two scraped-only quantities from three already-scraped onvista
columns plus one already-available project series, with **zero new page loads** for the ~100+
certificates in the common case.

### 4.3 Fallback order and "implausible" definition

Per certificate, per run:

1. **Compute algebraically (§4.2).** Always attempted first — cheapest, needs nothing beyond data
   already in hand.
2. **Plausibility check** (`subscription_ratio` implausible if *any* of):
   - non-finite (NaN/Inf) — e.g. `ask_price` or `leverage` missing/zero from onvista;
   - `subscription_ratio <= 0`;
   - outside `[1e-6, 100]` — a generous order-of-magnitude envelope around the one confirmed real
     value (`0.0100`), wide enough (4+ orders of magnitude either side) to tolerate legitimately
     different products' ratios, narrow enough to catch genuine garbage (e.g. a near-zero `ask_price`
     on a freshly-knocked-out certificate blowing the ratio up);
   - derived `risk_premium` implausible if `abs(risk_premium) > ask_price` — i.e. the "premium" would
     exceed the entire acquisition price, which never happens for a real product (confirmed sample:
     premium ≈ −0.11 vs. price ≈ 159.84, i.e. < 0.1% of price).
3. **If plausible:** use the algebraic values; no Stammdaten fetch for this certificate this run.
4. **If implausible:** attempt `fetch_stammdaten_from_deutsche_boerse(isin)` for **this ISIN only**.
   If it returns a non-`None` `subscription_ratio`/`risk_premium`, use those instead; log which
   source won (run-level report, §6).
5. **If Stammdaten also fails/returns `None`:** carry forward this ISIN's previously-persisted
   `subscription_ratio`/`risk_premium` from the prior CSV, if this ISIN was previously known. Log as
   `carried_forward`, not `failed`.
6. **If brand-new AND both sources fail:** drop the certificate from this cycle's portfolio (do not
   invent a value for a never-before-seen product) and count it in the run-level `failed` bucket
   (§6) — the certificate reappears automatically once one of these sources works for it on a later
   run, since it is re-discovered from onvista's table every time.

**Expected Stammdaten call volume under this design is naturally small** (see §5.4's finding): the
only routine trigger is an implausible algebraic derivation, which should be rare in steady state.
This resolves, by construction, a concern that would otherwise need an explicit per-run cap on
detail-page visits.

### 4.4 Cross-validation tolerance (for the small audit sample, §9.5)

When both sources are available for the same certificate (the deliberate audit sample, not the
common no-Stammdaten-needed path), log a warning if
`abs(subscription_ratio_algebraic - subscription_ratio_stammdaten) / subscription_ratio_stammdaten > 0.05`
(5%). Justification: onvista displays `leverage` to two decimal places (`Hebel="1,57"`) and prices/
base-prices to limited significant digits; two-decimal leverage rounding alone contributes well
under 1% relative error to the derived ratio for typical values, so 5% leaves comfortable headroom
for compounded rounding across three onvista fields while still catching a genuine mismatch (wrong
row matched, stale underlying price, or an actual page-structure regression in one of the two
sources).

### 4.5 Graceful degradation — the explicit contract

Stated normatively, per the user's stated concern ("if a table entry changes, does everything
immediately crash?"): **no single missing or malformed field, in either source, may raise past its
own extraction call.** Both new Playwright functions (§3.1, §3.2) enforce this at the per-field
level (independent try/except per cell/row); §4.3's fallback chain enforces it at the per-certificate
level (algebraic → Stammdaten → carry-forward → drop-and-retry-next-run); §6 enforces it at the
run level (a run that finds fewer usable rows than before degrades to fewer successfully-updated
certificates plus a logged/alerted count, never an unhandled exception that aborts the whole
`update_portfolio` call). A full redesign of *either* source's page structure degrades this system to
"fewer fields populated, logged, alerted past a threshold" — never a crash — by construction of
these three nested layers, not by a single top-level `try/except Exception`.

---

## §5. Base-price two-point calibration across scrape cycles

### 5.1 Why the current mechanism cannot simply be "kept as-is" for the new bulk path

`update_product_details_from_scrape`'s `use_as_2nd_base_price=True` default (`financial_products.py`
L766-769) is *designed* to feed a new scrape into `date_base_price_tuple2` while leaving
`date_base_price_tuple` (the older anchor) alone — a genuine two-point calibration mechanism.
**But the only production call site does not use it that way** (§1.3): `update_portfolio` passes
`use_as_2nd_base_price=False`, which routes the new scrape into `date_base_price_tuple` (L780-781)
instead, and then immediately nulls `date_base_price_tuple2` (`workflow.py` L486) and
resynthesizes it from a fixed 3%/annum assumption (L487) — discarding any real second data point
every single cycle. A literal "keep the mechanism as it already exists" migration would therefore
reproduce this exact flaw. The redesign below fixes it, using a fact only the bulk-rebuild pattern
makes convenient: the previous cycle's persisted CSV is now available *before* the new scrape is
merged in (unlike the old per-certificate in-place-mutation loop).

### 5.2 The ambiguity that must be resolved first: which persisted tuple is "real"?

Naively reusing whichever of the old CSV's two persisted date/base-price tuples is more recent is
**unsound**: `base_price_series`'s built-in single-point fallback (L556-571) can synthesize
`date_base_price_tuple2` up to 364 days *in the future* relative to when it was generated, with a
price computed from the assumed per-annum rate — not a real observation. Blindly picking "the more
recent persisted date" would silently pick up that synthetic point and treat its assumed-rate price
as if it were newly observed, permanently cementing the assumption instead of ever converging to a
measured empirical rate (i.e. reproducing today's flaw in a different shape). The CSV schema as it
stands (`date_base_price_tuple_0/1`, `date_base_price_tuple2_0/1`) has no field distinguishing
"real, scraped" from "synthetic, extrapolated" — this ambiguity must be broken, not reasoned around.

**Resolution: add two new bookkeeping columns**, `last_scrape_date` and `last_scrape_base_price`,
tracking *only* each certificate's own most recent **real** observation — kept separate from
`date_base_price_tuple`/`date_base_price_tuple2`, which remain the (possibly-synthetic)
interpolation anchors actually used for pricing. `KOCertificate` gets two matching optional
constructor/instance attributes (pure metadata, not read by any pricing formula); `save_to_csv`/
`load_from_csv` persist them; a CSV from before this migration simply lacks the columns, which
`load_from_csv` must treat as `None` (backward-compatible — a pre-migration certificate is treated
as "never really observed", i.e. exactly like a brand-new certificate on its first post-migration
cycle, which is a safe degrade, not a crash).

### 5.3 The calibration rule, precisely

For each certificate matched by ISIN against the previous CSV (`KOCertificateSet.by_isin`,
`financial_products.py` L1138-1143), on a successful onvista `base_price` read this cycle:

```python
old_real = (prev_row['last_scrape_date'], prev_row['last_scrape_base_price'])   # may be (None, None)
new_real = (today, new_base_price)

if old_real != (None, None):
    date_base_price_tuple  = old_real     # older REAL anchor
    date_base_price_tuple2 = new_real     # newer REAL anchor -> empirically measured slope
else:
    date_base_price_tuple  = new_real     # only one real point known yet
    date_base_price_tuple2 = None         # -> built-in single-point fallback, §5.4's assumed rate

# always, regardless of the branch above:
last_scrape_date, last_scrape_base_price = new_real
```

This makes `date_base_price_tuple`/`date_base_price_tuple2` a genuine, always-real, one-cycle-wide
sliding pair for every previously-known certificate — `base_price_change_per_annum`
(`financial_products.py` L479-534) then computes an **empirically measured** rate every cycle
instead of workflow.py's current fixed 3% assumption, exactly answering the "genuinely tricky"
question the task poses. **Brand-new certificates** (first time seen in onvista's table, no ISIN
match in the previous CSV) fall back to the constructor's existing single-point mechanism unchanged
— i.e. this is not a new code path, just the existing one, correctly reached only for certificates
that truly have no history yet.

### 5.4 `abs_base_price_change_per_annum` for brand-new certificates, and why `issue_date` turns out low-priority

Workflow.py's current explicit choice for the assumed drift is **3%/annum**
(`enforce_base_price_increase_per_annum(abs_increase_pa=.03)`, L487) — not the constructor's own
default of 2% (`financial_products.py` L58). The redesigned bulk-rebuild function must pass
`abs_base_price_change_per_annum=0.03` explicitly for brand-new certificates, to preserve this
established production assumption rather than silently reverting to the class default.

**A genuine finding worth flagging explicitly:** production has *never* actually used the real
scraped `issue_date` — `update_product_details_from_scrape`'s `update_issue_date` parameter defaults
`False` and the only call site (`workflow.py` L482) never overrides it, so the fetched `issue_date`
is discarded every cycle; `update_portfolio` then unconditionally overwrites `issue_date` to
`now - issue_date_offset_days` (50 days) for every certificate regardless of its true issue date
(L488). **This migration should preserve that behaviour by default** — apply the same synthetic
`issue_date_offset_days` policy uniformly during the bulk rebuild — which means the Stammdaten
secondary source's `issue_date` field is genuinely optional/nice-to-have, not load-bearing, further
justifying §4.3's "only fetch Stammdaten when the algebraic derivation looks implausible" policy:
the *only* routine reason left to visit a per-ISIN detail page is the subscription_ratio/risk_premium
cross-check, which should be rare in steady state. (If a future pass wants real issue dates, e.g.
to stop synthetically resetting `issue_date` and instead use `fix_initial_knockout(by='issue_date')`'s
intended real-KO-history behaviour, that is a separate, deliberate change to flag and design later —
not an incidental side effect of this migration.)

---

## §6. Failure monitoring / alerting

Mirrors `PHASE2_IMPLEMENTATION_AGENDA.md` §4's `monitor_drift` design (same log-then-compare
pattern, same `chatter` channel, same "the file *is* the state" persistence idiom) but is
structurally **simpler**: drift monitoring needs a two-phase log-then-resolve design because a
prediction's correctness is only knowable after its forecast horizon elapses; a scrape's
success/failure is known **synchronously**, at scrape time, so no resolution phase is needed.

### 6.1 New path constant and log schema

`SCRAPE_TRACKING = DATA / "scrape_tracking"` (mirrors `PREDICTION_TRACKING = DATA / "prediction_tracking"`'s
naming convention exactly), file `scrape_run_log.csv`, append-only, one row per `update_portfolio`
run:

| column | content |
|---|---|
| `run_timestamp` | when this run completed |
| `n_total_candidates` | rows returned by onvista (both directions) |
| `n_success` | certificates updated via algebraic derivation or Stammdaten cross-check, no fallback needed |
| `n_partial` | updated, but via carried-forward `subscription_ratio`/`risk_premium` (§4.3 step 5) |
| `n_carried_forward_missing` | previously-known certificates absent from this run's onvista table, carried forward unchanged (§7) |
| `n_failed` | brand-new certificates dropped this cycle (§4.3 step 6), or certificates with no usable `base_price` at all |
| `failed_isins` | semicolon-joined, truncated to a fixed max length (mirrors the sidecar-repr truncation convention in `predictors.py`'s sweep harness) |
| `consecutive_zero_success_runs` | see §6.2 |
| `alerted` | bool |

### 6.2 Pure trigger-logic function (testable without files, per the `evaluate_drift` precedent)

```python
def evaluate_scrape_streak(n_success: int, prev_consecutive_zero_success: int) -> tuple[bool, int, bool]:
    """
    Pure function, no I/O -- factored out exactly so it is unit-testable without a real scrape or
    a real log file (mirrors evaluation.evaluate_drift, PHASE2_IMPLEMENTATION_AGENDA.md §4b item 3).
    Returns (all_failed_this_run, new_consecutive_count, should_alert).
    """
    all_failed = (n_success == 0)
    consecutive = prev_consecutive_zero_success + 1 if all_failed else 0
    return all_failed, consecutive, consecutive >= 3
```

**Alert trigger, exactly**: zero successful certificate updates for **3 consecutive scheduled runs**
of `update_portfolio` (i.e. `consecutive_zero_success_runs >= 3`, read from the last row of
`scrape_run_log.csv` — the file *is* the state, no separate state object, identical idiom to
`monitor_drift`'s `drift_checks.csv`). First-ever run with no prior log row: treat
`prev_consecutive_zero_success = 0`.

### 6.3 Alert and summary messages

- **Alert** (fires only on the 3rd-consecutive all-failure run, not every failed run):
  `chatter(f"*SCRAPE ALERT*: zero successful certificate updates for {consecutive} consecutive "
  f"scheduled runs (this run: {n_total_candidates} onvista candidates, {n_failed} failed/unmatched). "
  f"Check onvista/deutsche-boerse page structure and the Playwright/Chromium install "
  f"(playwright install chromium) -- see SCRAPER_MIGRATION_AGENDA.md.")`
- **Run-level summary** (sent whenever `n_failed + n_partial > 0`, i.e. anything short of a clean
  run — but *not* on a fully clean run, to avoid daily noise): `chatter(f"Portfolio scrape: "
  f"{n_success}/{n_total_candidates} certificates updated cleanly, {n_partial} via carried-forward "
  f"ratios, {n_failed} failed: {failed_isins[:10]}{'...' if len(failed_isins) > 10 else ''}")`.
- Always append the log row to `scrape_run_log.csv` regardless of whether a chatter message was
  sent, so the history exists even on quiet runs (needed for the consecutive-count logic itself).

### 6.4 Scheduling / request_map integration

No new `function_schedule` entry is needed — unlike `monitor_drift` (a separate monthly rollup over
many daily-logged predictions), this logging/evaluation/alerting happens **inline at the end of the
redesigned `update_portfolio`** (§7), since it already runs on the existing weekdays-16:15 schedule
and persistence only needs to survive *across* those runs, which the CSV already does. Add
`"describe scrape status"` to `request_map` (`workflow.py` L742-756), returning a formatted tail of
`scrape_run_log.csv` — read-only, mirrors `"describe drift status"`'s role exactly. Do not add a
`do`-verb entry for the internal logging function itself (same reasoning as `monitor_drift`'s
omission: the schedule owns it).

---

## §7. Integration with `workflow.py`

### 7.1 New `KOCertificateSet` classmethod: `from_onvista_scrape`

Following the same "bulk construction from external parameters lives on the class, orchestration in
`workflow.py` stays thin" precedent already established by `load_from_csv` (classmethod,
`financial_products.py` L891) and `initialise_products_from_leverage` (instance method, L976):

```python
@dataclass
class ScrapeReport:
    n_total_candidates: int
    n_success: int
    n_partial: int
    n_carried_forward_missing: int
    n_failed: int
    failed_isins: list[str]
    stammdaten_fallback_isins: list[str]
    tolerance_warnings: list[str]

@classmethod
def from_onvista_scrape(cls, onvista_frame: pd.DataFrame, underlying_price_series: pd.Series,
                        previous_set: "KOCertificateSet" = None,
                        abs_base_price_change_per_annum: float = 0.03,
                        stammdaten_fallback: bool = True,
                        subscription_ratio_tolerance: float = 0.05,
                        issue_date_offset_days: int = 50,
                        ) -> tuple["KOCertificateSet", ScrapeReport]:
    """
    Rebuilds a full KOCertificateSet from a bulk onvista scrape (§3.2), merging against
    previous_set (matched by ISIN, KOCertificateSet.by_isin) for:
      - base-price two-point calibration using each certificate's own real scrape history (§5.3),
      - subscription_ratio/risk_premium via the algebraic-first fallback chain (§4.3),
      - carry-forward for certificates absent from this run's onvista_frame but present in
        previous_set (logged, not silently dropped -- see §7.2).
    Certificates in previous_set but absent from onvista_frame this run are kept unchanged
    (their date_base_price_tuple/2 continue extrapolating from whatever anchors they already had).
    Returns (new_set, report) -- report feeds §6's logging/alerting directly, not via any global.
    """
```

Body is illustrative (iterate `onvista_frame` rows, apply §4.2-§4.3 and §5.3 per row, construct
each `KOCertificate(..., scrape_data_if_possible=False, ...)` exactly like `load_from_csv` already
does, accumulate `ScrapeReport` counts); the normative parts are the signature, the return type,
and the "carry-forward absent certificates rather than drop them" contract.

### 7.2 Redesigned `update_portfolio`

```python
@timed_callback_decorator(callback=chatter)
def update_portfolio(issue_date_offset_days: int = 50) -> None:
    """
    Full-portfolio rebuild from a bulk onvista scrape, merged against the previous saved
    'Scraped Certificate Set' CSV (SCRAPER_MIGRATION_AGENDA.md §7). Replaces the old
    per-certificate Selenium loop; a single onvista failure no longer silently drops the whole run
    (the old bare except-continue is gone -- failures are now counted, logged, and alerted on).
    """
    global portfolio
    chatter("Fetching updated certificate data from onvista (primary) / deutsche-boerse (fallback).")

    try:
        onvista_frame = webinteraction.fetch_ko_certificates_from_onvista()
    except Exception as e:   # total scrape failure -- log a full-failure run, don't crash the schedule
        chatter(f"onvista scrape failed entirely: {e}")
        onvista_frame = pd.DataFrame(columns=[...])   # empty -> every previously-known cert becomes carried-forward

    new_portfolio, report = KOCertificateSet.from_onvista_scrape(
        onvista_frame=onvista_frame,
        underlying_price_series=data_manager.non_etf_env_interp_prices,
        previous_set=portfolio,
        issue_date_offset_days=issue_date_offset_days,
    )

    log_scrape_run(report, SCRAPE_TRACKING / "scrape_run_log.csv")   # §6.1-6.3, inline, no separate schedule entry

    new_portfolio.save_to_csv(SAVED_PORTFOLIOS / filemgmt.file_title("Scraped Certificate Set", ".csv"))
    portfolio = KOCertificateSet.load_from_csv(
        file_path=filemgmt.most_recent_file(SAVED_PORTFOLIOS, ".csv", ["Scraped"]),
        underlying_price_series=data_manager.non_etf_env_interp_prices)
    chatter(f"Portfolio scrape complete: {report.n_success}/{report.n_total_candidates} clean, "
           f"{report.n_partial} partial, {report.n_failed} failed.")
```

Note: `@retry_decorator` is **dropped** from this function — retrying a whole-portfolio bulk rebuild
on a transient error is a different failure mode than the old per-certificate retry, and would risk
double-counting a run in `scrape_run_log.csv`; the `try/except` around the onvista call already
degrades gracefully to an all-carried-forward run, which is the correct behaviour for a bulk scrape
(unlike the old per-cert loop, there is no cheap per-item retry unit left once the design is
bulk-first). The existing `load_from_csv`→`save_to_csv`→`load_from_csv` round trip is preserved
unchanged (`filemgmt.most_recent_file`'s file-discovery convention is untouched — the new CSV still
matches on the `"Scraped"` keyword and timestamp-sorts the same way).

---

## §8. `environment.yml` and setup documentation

`environment.yml`'s `pip:` list (checked, current structure: `notebook, gymnasium, selenium,
stable-baselines3, shimmy, rich, alpha_vantage, flask, python-dotenv`) gets one addition:

```yaml
  - pip:
      - notebook
      - gymnasium
      - selenium          # kept: still used by Wikifolio functions (§3.4) until their own migration
      - stable-baselines3
      - shimmy
      - rich
      - alpha_vantage
      - flask
      - python-dotenv
      - playwright        # NEW -- also requires a one-time `python -m playwright install chromium`
```

`playwright` cannot install its browser binary via the conda/pip dependency resolution step alone —
`python -m playwright install chromium` is a required, separate, one-time step after
`conda env create`/`pip install`. Document it in `CLAUDE.md`'s **Setup** section, immediately after
the existing `conda env create -f environment.yml` / `conda activate rl_env` block:

```markdown
## Setup

​```bash
conda env create -f environment.yml
conda activate rl_env
python -m playwright install chromium   # one-time: downloads Playwright's managed Chromium build
​```
```

(Illustrative diff; apply when this agenda is implemented, not as part of this planning pass.)

---

## §9. Verification / smoke-test plan

Mirrors this repo's established discipline (throwaway scripts, not committed, unless stated
otherwise; pinned assertions where exactness is claimable).

1. **Dry-run scrape to a throwaway path.** Run `fetch_ko_certificates_from_onvista()` and
   `KOCertificateSet.from_onvista_scrape(...)`, save via `save_to_csv` to a scratch path (e.g. the
   session scratchpad, **not** `data/portfolios/`). Hand-check 2-3 real certificates field-by-field
   against a manual look at the live onvista table (WKN/ISIN, base_price, leverage, direction) and
   against a manual Stammdaten page load for the same ISINs.
2. **Short-filter toggle correctness (flagged unverified in §1.2.4).** After clicking
   `page.get_by_label("Short,false,false")`, assert the resulting rows' recovered ISINs are a
   materially different set from the long-view rows (not just re-labelled) and that a manually
   cross-checked known short certificate's base price sits *above* the current DAX level (the
   direction-defining property, `financial_products.py` L639-654) — if the toggle is a no-op, this
   assertion catches it immediately rather than silently double-counting long products as "short."
3. **Algebraic-vs-Stammdaten agreement.** For 3-5 real ISINs, compute `subscription_ratio`/
   `risk_premium` both algebraically (§4.2) and via `fetch_stammdaten_from_deutsche_boerse`; assert
   agreement within §4.4's 5% tolerance; if any exceed it, inspect by hand before trusting the
   algebraic path in production (this is the single most important "does the core idea actually
   work" check in this whole migration).
4. **Base-price calibration correctness (§5.3), synthetic two-cycle test.** Construct a
   `KOCertificateSet` from a fabricated "cycle 1" onvista frame (fresh certificates, no
   `previous_set`) — assert every certificate's `last_scrape_date/base_price` is set and
   `date_base_price_tuple2 is None` (single-point fallback path). Feed the saved result back in as
   `previous_set` for a fabricated "cycle 2" frame with different base prices — assert
   `date_base_price_tuple`/`date_base_price_tuple2` are now **both** real observed points (cycle 1's
   and cycle 2's), and that `base_price_change_per_annum` recomputes to the actual measured rate
   between them (hand-computed), not the fixed 0.03 default.
5. **Graceful degradation under a simulated page break.** Monkey-patch one field's extraction in
   `fetch_ko_certificates_from_onvista` (e.g. force the `leverage` cell read to raise) for a subset
   of rows; assert those rows still appear in the output with `NaN` leverage and all *other* fields
   populated, and that `KOCertificateSet.from_onvista_scrape` correctly routes those certificates
   through the Stammdaten-fallback / carried-forward path (§4.3) rather than crashing or silently
   dropping them.
6. **Failure-alerting fires correctly on a simulated all-failures run.** Using
   `evaluate_scrape_streak` (§6.2, pure function, no files needed): call it 3 times in sequence with
   `n_success=0`; assert `should_alert` is `False, False, True` on runs 1/2/3 respectively, and that
   a single `n_success > 0` call anywhere in the sequence resets `consecutive` to 0. Separately, an
   end-to-end dry run: force `fetch_ko_certificates_from_onvista` to raise on 3 successive
   `update_portfolio` calls (mocked) and confirm the chatter alert fires exactly on the 3rd.
7. **Manual `Merkmale`-column inspection.** Since its actual string values were not confirmed this
   session (§1.2.5), manually read a sample of `Merkmale` values from the live table before deciding
   whether/how to filter out non-standard (capped, stop-loss) product types at ingestion — do not
   guess filter strings from this document alone.
8. **Regression: `KOCertificateSet.load_from_csv` on a pre-migration CSV.** Load one of the existing
   `data/portfolios/*Scraped Certificate Set*.csv` files (which lack `last_scrape_date`/
   `last_scrape_base_price`) through the updated `load_from_csv`; assert it does not raise and that
   every certificate's `last_scrape_date`/`last_scrape_base_price` come back `None` (the documented
   backward-compatible degrade, §5.2).

---

## §10. Explicit non-goals

1. **No changes to `RLTradingEnv`, `MultiProductAgent`, or backtest logic** — separate, later work
   per the user's own stated sequencing (scraper fix → Stage D → agent sweep).
2. **No changes to `StockPriceDataManager`** beyond reading `non_etf_env_interp_prices` as an input
   to §4.2's algebraic derivation — its own scraped-download path (`fetch_price_from_comdirect`,
   `include_scraped_downloads`) is untouched (§3.4).
3. **No Wikifolio credential/live-trading changes** beyond the scoping decision in §3.4 — no
   Playwright port of `login_to_wikifolio`/`add_products_to_wikifolio`/
   `scrape_portfolio_holdings_from_wikifolio` in this pass.
4. **No removal of the Selenium functions** in this pass — deprecated and flagged (§2), removed only
   after the stated burn-in window, as a follow-up commit.
5. **No `Merkmale`-based product-type filtering implemented** — flagged for manual inspection first
   (§9.7), not designed blind.
6. **No change to `predict_and_trade`, `update_env_from_scrape`, fine-tuning, or backtesting
   schedules/logic** beyond `update_portfolio` itself and the two `request_map`/no-new-schedule
   additions in §6.4.

---

## §11. Order of operations (commit-sized)

1. `environment.yml`: add `playwright`; `CLAUDE.md`: document the `playwright install chromium`
   step (§8) — pure config/doc, no code dependencies, lands first so the environment is ready.
2. `web_interaction.py`: add `fetch_stammdaten_from_deutsche_boerse` and
   `fetch_ko_certificates_from_onvista` (§3.1-3.3); mark existing Selenium functions deprecated
   (comment-only, §2). No existing symbol behaviour changes.
3. `financial_products.py`: add `last_scrape_date`/`last_scrape_base_price` to `KOCertificate`
   (constructor + `save_to_csv`/`load_from_csv`, §5.2); add `KOCertificateSet.from_onvista_scrape`
   + `ScrapeReport` dataclass (§7.1). Run §9.4 and §9.8 before proceeding.
4. `workflow.py`: add `evaluate_scrape_streak` + `log_scrape_run` (§6.2-6.3, new
   `SCRAPE_TRACKING` path constant); rewrite `update_portfolio` (§7.2); add `"describe scrape
   status"` to `request_map` (§6.4). Run §9.6 before proceeding.
5. Run §9.1-9.3, 9.5, 9.7 (the scrape-correctness verification suite) against a throwaway save path
   — fix anything before pointing at `data/portfolios/` for real.
6. Enable `update_portfolio` on the real schedule; monitor `scrape_run_log.csv` and chatter for the
   first 1-2 weeks (the same window §2 and §3.4 both reference as the burn-in period) before
   removing the deprecated Selenium functions or starting the Wikifolio follow-up.

## §12. 2026-10-24 — onvista scraper broken since ~2026-08-26; re-fixed (FINDINGS_LEDGER #69)

**Symptoms.** No `Scraped Certificate Set.csv` after 2026-08-25. `ensure_leverage_coverage` (16:05)
failed daily with `TimeoutError` on `get_by_label("Short,false,false")`. `update_portfolio` (16:15)
logged "onvista scrape failed entirely" (Short-click timeout, once a 15 s `Page.goto` timeout) and then
crashed on iCloud Errno 11 (fixed separately).

**Root causes (reproduced live with Playwright's managed Chromium):**
1. **Consent button renamed.** onvista's Sourcepoint dialog (`iframe#sp_message_iframe_*`,
   cdn.privacy-mgmt.com) changed to a consent-or-pay layout. Its buttons are now `Zustimmen und weiter` /
   `Jetzt abonnieren` / `Einstellungen`, so the `name="Akzeptieren"` click silently timed out (inside a
   swallowing `try/except`). The dialog stayed up and intercepted the Short-radio click. Selectors, table,
   and header were unchanged. No bot blocking was seen: headless Chromium got HTTP 200 and the full table.
2. **Navigation timeout:** not reproducible (page loads in 0.4-2 s). Treated as transient; navigation now
   retries 3× at 30 s.
3. **Structural gap, independent of the breakage:** the unfiltered finder view lists only ~100
   products, nearly all 100x+ leverage (1-3 rows in 1-5x). That's why `short 1-2x` was never covered
   (#41) and why 2-5x coverage relied on carried-forward legacy certificates.

**Fix (`web_interaction.py`).** Every view is now loaded **by URL parameters, no clicks**:
`idExerciseRight=2|1` (long|short, confirmed: the Short radio just navigates to `?idExerciseRight=1`),
`gearingAskRange=lo;hi`, `sort=gearingAsk&order=ASC|DESC`. Per direction it scrapes the default view
(as before) plus, for each action-space bucket 1-2/2-3/3-4/4-5 (shrunk by 0.2 at both ends), the 20
lowest- and 20 highest-leverage products. Table extraction is one JS evaluate per page. Other changes:
- New `dismiss_consent_dialog`, a regex over accept-button variants. It **raises** with the buttons it
  found if a dialog is shown but can't be accepted.
- A missing critical column (`Basispreis`/`Brief`/`Hebel`) raises "site structure changed".
- Direction self-checks: the ISIN sets must differ, and the long median base price must be below the
  short one.
- An empty leverage view (onvista then renders no table) is legitimate; an empty default view raises.

**Verified 2026-10-24.** `fetch_ko_certificates_from_onvista()` returned 526 rows in 30 s, 40-41 per
bucket per direction, all algebraically plausible. The full `update_portfolio` body ran into a temp dir:
391/526 clean, 135 failed (all 50x+ default-view rows whose Stammdaten fallback also failed on a
weekend). Coverage at the latest env step: 8/8 buckets covered (was 7/8, `short 1-2x` missing).

**Open follow-ups (not done here):**
- `ensure_leverage_coverage` (workflow.py) never advances the env. After any restart it checks
  coverage at step 0 (2013-05-09), sees 8/8 uncovered, and always scrapes and tries to add 8 ISINs to
  wikifolio. This is the root cause of #41's "8 of 8" caveat. Fix: set
  `env.current_step = env.total_steps - 2` first, as `predict_and_trade` does.
- `update_portfolio` takes ~29 min, almost all of it sequential per-ISIN Stammdaten fallbacks for 50x+
  default-view rows.
- Carried-forward legacy certificates (no `last_scrape_date`) never expire (2172 carried this run) and
  can win the bucket pick over fresh ones.
- `#tag-SL` products (K.O.-Schwelle ≠ Basispreis) are not modelled by `KOCertificate`.
