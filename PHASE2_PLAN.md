# Phase 2 Plan: multi-index long base (A) and new-information overlays (B), pre-registration

**Status:** PRE-REGISTRATION, written 2026-11-29 by trading-agent-02 before any Phase 2 code, data pull or
result. This is the plan only. It implements Paul's 2026-11-29 direction call (A + B, relayed by
trading-chief) and is scoped by **ADR-0017 (Proposed)**. trading-reviewer challenges it before any compute.
After the first result, every change goes into a dated **Amendment** section at the end with a reason
(the #73 and PHASE1_PLAN convention).

**Data looked at so far (cumulative):**
- Everything in Phase 1 (PHASE1_PLAN "Data looked at").
- #80's local-currency basket results for **1999-01 → 2026-09**. These were seen, so that window is not
  fresh for H-A (see §4).
- Today's availability probes (date ranges and row counts only; no returns computed): FRED VIXCLS,
  IRLTLT01{DE,US,JP,GB}M156N, DEXUSEU/DEXJPUS/DEXUSUK and EXGEUS; ECB EXR USD/EUR; yfinance ^VIX and five
  Xetra ETFs (§7).
- **Not yet looked at:** any basket or overlay return before 1999-01, any EUR-converted return, and any
  VIX, long-rate or US-lead signal against returns.

## 0. What is closed and is not re-tested here

| Closed item | Where | Consequence for Phase 2 |
|---|---|---|
| Trend filter T on DAX and per index (tail gain = lower exposure) | #78, #80 | No trend arm. The own-index 1-month return enters only as the **control C3** for B3. |
| Time-series vol-targeting V, D5, VT (HAR skill did not become strategy value) | #77, #79 | No σ*/σ̂ arm. Inverse-vol **cross-sectional** weights in A_ER keep gross exposure at 1×, so they are not vol-targeting. B1 uses implied *minus* forecast variance (VRP), not σ̂ alone. |
| Leverage > 1 as the base, D4_cap, A_cap, LSTM timing | #73, #74, #79, ADR-0016 | The base is 1× (ADR-0016). The LSTM stays a logged research signal and is not a Phase 2 arm. |
| Pooling indices as training samples for the direction LSTM | #55, ADR-0011 | Not done. Other indices enter as **traded assets (A)** or **signals (B)**, never as LSTM samples. |
| DATA_STRATEGY §6.3's 8-feature direction classifier (Brier) | not run | **Superseded in scope** by this plan (ADR-0017): B tests a few signals as *sizing overlays* scored on P&L, not a classifier. Constituent breadth and correlation (D7), Chronos/TimesFM and the overnight-gap feature are deferred (§10). |

## 1. Hypotheses

- **H-A (diversified base).** For a EUR investor, a 1× long basket of developed-market equity indices,
  measured net of product and FX effects, has a higher Sharpe than 1× DAX buy-and-hold, with a tail no
  worse at equal volatility. #80 measured +0.19 [+0.01, +0.37] in local currency, without FX or costs, on
  1999+. H-A re-measures it in EUR terms on a longer window that includes 1991–1998, which has not been
  looked at.
- **H-B1 (variance risk premium).** A high global VRP (VIX² minus the HAR forecast of S&P 500 realised
  variance) predicts higher next-month equity returns, so exposure should tilt up when VRP is high
  (Bollerslev–Tauchen–Zhou 2009; Bollerslev–Marrone–Xu–Zhou 2014 international evidence).
- **H-B2 (rates).** Each country's term spread (+) and relative short rate (short rate minus its 12-month
  average, −) predict that country's next-month equity return (Campbell 1987/1991; Ang–Bekaert 2007).
- **H-B3 (US lead).** The S&P 500's previous-month excess return predicts the next-month return of the
  non-US indices beyond each index's own previous-month return (Rapach–Strauss–Zhou 2013).
- **"US overnight" as literally stated** (the US session after the DAX close predicting the next DAX day) is
  a **report-only diagnostic**, not an arm. At our daily-to-monthly cadence, that information is already in
  the DAX open before any 16:00 decision can use it, so a tradeable effect would contradict a well-tested
  lead–lag result (§2.4).

## 2. Arms (fixed; no parameter search)

### 2.1 Universe (fixed by rule, not by performance)
**U4 = {DAX, S&P 500, FTSE 100, Nikkei 225}.** The rule picks one broad benchmark per major developed
currency bloc that has an EUR-tradeable ETF and KO, and history from ≤ 1988 in `index_daily`. The other
indices are sensitivities only (report-only, no gate):
- **EURO STOXX 50** joins from 2007-03. Its yfinance history starts there, and it is ~30% overlapping with
  the DAX.
- **Nasdaq-100** is a US sector-concentrated sub-index, and its 1999–2026 strength is hindsight.

### 2.2 Layer A: base candidates (1× gross, monthly rebalance)

| Arm | Weights | Role |
|---|---|---|
| **D1** | 100% DAX TR | benchmark = production per ADR-0016 |
| **A_EW** | 1/4 each | candidate (simplest) |
| **A_ER** | ∝ 1/σ_i, with σ_i the trailing-36-month vol of index i's monthly EUR excess return (≤ m−1), normalised to sum 1 | candidate (= #80's equal-risk rule) |

**Benchmarks (not candidates):**
- **D1_vm**, a vol-matched DAX: k_m × DAX + (1−k_m) × EUR cash, where k_m = σ_A*/σ_DAX on trailing 36
  months (ex-ante, tradeable). It answers "is the basket only holding less risk?" (the #78 lesson).
- **W**, MSCI World via the EUNL ETF from 2009-09. It is report-only and answers "would a world ETF do the
  same?"
- **A_ER_local**, a replica of #80 for reconciliation.

### 2.3 Layer B: overlays on the base A*
**A\*** is the Layer-A winner, or D1 if none passes (the PHASE1_PLAN A1.10 overlay rule).

Each overlay multiplies index i's weight by m_{i,m} = 0.5 + p_{i,m}, where p is the expanding-window
percentile rank of the signal against its own history ≤ m−1 (minimum 60 months; sign fixed below).
Consequences of this mapping:
- m lies in [0.5, 1.5] with mean ≈ 1, so **average gross exposure ≈ 1 by construction**. This removes the
  "better tail by holding less" confound of #78/#80.
- Gross exposure below 1 leaves the rest in EUR cash. Above 1, the excess is costed as financing (§3).
- There is no re-normalisation across indices.

| Arm | Signal at end of month m−1 (sign) | Applies to |
|---|---|---|
| **B1 VRP** | VIX²/10⁴ on the last trading day of m−1, minus the annualised HAR forecast of 22-day S&P 500 Parkinson RV (`vol_forecast.har_forecast`, expanding monthly refit, as #77) (+) | all indices, one global multiplier |
| **B2 Rates** | mean of the two expanding percentiles: own-country term spread (long − short, +), and relative short rate (short − its 12-month MA, −). OECD monthly, published-by rule M+2 (`rates.available_from`) | each index, own country |
| **B3 US lead** | S&P 500 excess TR over month m−1 (+) | non-US indices; US m = 1 |
| **C3 control** | own-index excess TR over month m−1 (+). This is the closed trend family and is never adoptable. | non-US indices; US m = 1 |

**n_configs_evaluated = 6** (A_EW, A_ER, B1, B2, B3, C3). The noise hurdle is SE · √(2 ln 6) = 1.89 SE.
Sensitivities and benchmarks do not count and cannot be adopted. If ≥ 2 B arms pass, their averaged
multiplier is reported as post-hoc and not adoptable without a new pre-registration.

### 2.4 Report-only diagnostic D-ON ("US overnight")
- **Sample:** S, hourly, 2013+.
- **Test:** daily information coefficient of the US-session return (DAX close 17:30 → US close 22:00 CET,
  day D−1; from Dukascopy hourly CFDs if available, otherwise not computable before 2013) for the DAX
  16:00 D → 16:00 D+1 return. The control is the same US return for DAX 09:00 D → 16:00 D.
- **Expectation:** ≈ 0.
- **Promotion:** only a block-bootstrap CI > 0 promotes it, and then only to a new pre-registration.

## 3. Mechanics (fixed)

- **Currency and returns.** The investor is in EUR. The **primary** variant is **unhedged**: EUR return =
  (1 + r_local)(1 + r_FX) − 1. The **secondary** is hedged: r_local − r_cash,local + r_cash,EUR − 0.10% p.a.
  hedge cost. Sharpe, CVaR and the inverse-vol weights all use **EUR excess returns over EUR cash**
  (`rates.cash_rate_realised`). This fixes #80's "EUR cash vs local returns" limit.
- **Total return.**
  - DAX is a performance index. The S&P 500 uses actual ^SP500TR.
  - For FTSE and Nikkei, the primary source is a free actual TR series if §7 step P2-D3 finds one. Otherwise
    synthetic TR at the A5.1 yields y, with y ± 1 pp sensitivities.
  - **A pass that fails at y − 1 is provisional**, as in A7.
  - Monthly Kenneth French country returns, which include dividends, validate any synthetic TR: the mean
    gap must be ≤ 0.5 pp/yr, otherwise the result is flagged.
- **Timing (A6 convention, monthly).**
  - The decision day k is the first Xetra trading day of month m.
  - Every signal uses only data ≤ k−1. VIX is the close of k−1 (22:15 CET). Monthly rates follow the M+2
    rule.
  - Each index fills at its own as-of close on k. Nikkei's close precedes 16:00 and the US close follows
    it, but neither is a signal input, so both are conservative.
  - FX is used for return conversion only, never as a signal. The ECB 14:15 CET fixing applies from 1999;
    before that, the daily DEM/USD and USD crosses (§7).
  - `signal_lag_days = 1` is asserted in `resolved_config.json` per arm.
- **Rebalancing.** Monthly on k. Trades happen only if a weight moves > 2 pp (no-trade band, fixed).
- **Costs.**
  - Commission is 0.1% per side on the traded notional (Phase 1), plus a 0.05% half-spread per side.
  - ETF TER accrues daily. A placeholder 0.20% p.a. (0.30% hedged) applies until P2-D5 fills the real TERs;
    the sensitivity is ×2.
  - Exposure above 1 is costed at the EUR cash rate + 2.5% p.a. on the excess notional (the Phase-1 KO
    financing spread). The KO knock-out path is not simulated, because at a ≤ 1.5× gross basket the A-KO
    rule never bound in Phase 1 (#79/#80: 0 binds). This is declared as an approximation.
- **Simulation grain.** Daily index and FX series aggregated to the k-to-k monthly windows. No KO mechanics
  are needed, so `phase1_backtest.simulate_arm` is not reused. A new research module
  `src/pipeline/phase2_basket.py` handles this, with tests that include signal look-ahead perturbation
  (mutation-verified, as `test_vol_forecast.py`).

## 4. Segments

| Segment | Span | Why |
|---|---|---|
| **L_A** (primary for A) | 1991-01 → latest full month | 36-month weight warm-up from 1988-01, when all of U4 plus rates are present |
| ├ **H0** (holdout) | 1991-01 → 1998-12 (96 months) | **Not looked at.** It contains Japan's post-bubble bear market, a known stress case for diversifying away from DAX. |
| └ **H1** | 1999-01 → latest | Seen in #80 (local currency). Reported, but not confirmatory on its own. |
| **L_B** (primary for B) | 1995-01 → latest | VIX from 1990 and JP long rate from 1989, plus the 60-month percentile warm-up |
| **S** | 2020-11 → latest | Comparability with Phase 1 and G4 |

## 5. Gates (all must hold; paired circular block bootstrap, 6-month blocks, 20k, seed 0)

**Layer A**, scored on L_A, unhedged EUR, net of costs:
- **GA1 return to risk:** ΔSharpe(A_x − D1) has its CI lower bound > 0, **and** the point estimate is
  above the N = 6 noise hurdle.
- **GA2 tail:** ΔCVaR5 (monthly) vs **D1_vm** has a point estimate ≥ 0, and maxDD is not worse than D1's.
- **GA3 not seen-window-only:** the H0 point ΔSharpe is ≥ 0. It is low-power, so it is a consistency
  check, not a test. In S, ΔSharpe is not established negative (CI upper bound ≥ 0).
- **GA4 robustness (otherwise provisional):** the point estimate is ≥ 0 in the hedged variant and at
  synthetic TR y − 1.
- **Choice:** A_EW if it passes. A_ER only if A_EW fails, or if A_ER beats A_EW with CI > 0.

**Layer B**, scored on L_B, each arm vs A*:
- **GB1:** ΔSharpe(B_k − A*) has its CI lower bound > 0, and the point estimate is above the hurdle.
- **GB2:** ΔCVaR5 vs the **exposure-matched A\*** has a point estimate ≥ 0. The exposure-matched A* is A*
  scaled to B_k's realised mean gross exposure, with the rest in cash. Mean gross exposure outside
  [0.8, 1.2] is flagged to the validity auditor.
- **GB3:** the point estimate for 1995–1998 is ≥ 0 (weak, 48 months), and S is not established negative.
- **GB4 (B3 only):** ΔSharpe(B3 − C3) has a point estimate > 0. If C3 passes GB1, that contradicts
  #78/#80. It goes to experiment-validity-auditor and is not adopted.
- **Choice among passes, by data dependency:** B3 (prices) < B2 (official rates) < B1 (VIX plus a fitted
  RV model). A more complex arm wins only if it beats the simpler one with CI > 0.

**Power, stated before running:**
- **A:** #80's paired SE was ≈ 0.09 Sharpe, so the hurdle is ≈ 0.17. The #80 point estimate (+0.19) sits
  only just above it, so expect a marginal result either way.
- **B:** the active return is (m − 1)·r with sd(m − 1) ≈ 0.29. Detecting it needs an active IR ≳ 0.35 over
  ~31 years, i.e. a **monthly information coefficient ≳ 0.10** (OOS R² ≈ 1%). That is at or above the
  published OOS evidence for all three signals. A B fail therefore means **"not establishable with free
  data at monthly cadence"**, not "no effect".
- **Predictor diagnostics** (report-only, no gate): the IC and Campbell–Thompson OOS R² of each signal for
  next-month EUR excess returns.

## 6. Kill criteria (fixed now)

- **K-A:** no A arm passes → D1 stays (ADR-0016). Ledger: "the diversification gain is not confirmed in EUR
  net terms." No product-expansion work follows from Phase 2.
- **K-B:** no B arm passes → ledger: "VRP, rates and US lead add nothing establishable as monthly overlays."
  These three families are closed. No substitute signal is tried post hoc; any new signal needs a new
  pre-registration and ADR. The base runs unchanged (the DATA_STRATEGY E5 spirit).
- **K-data:** if the pre-1999 daily DEM/USD rate cannot be sourced, H0 is dropped and GA3 rests on S alone
  (stated in the result). If actual or validated TR cannot be had for ≥ 3 of the 4 indices, every A pass is
  provisional, and the chief flags a one-month EODHD purchase (~20 USD) to Paul with that stated need.
- **K-validity:** any look-ahead or config mismatch found by the auditor or reviewer voids the run, as with
  1fc7ffc. The fix and re-run go through an amendment.

## 7. Data sourcing (checked 2026-11-29 where marked ✓)

| Need | Candidate free source | History | Held in Postgres? |
|---|---|---|---|
| Index prices U4 + STOXX50E, NDX | yfinance → `index_daily` | ✓ GSPC 1927, FTSE 1984, N225 1965, NDX 1985, STOXX50E **2007** | **yes** (2026-11-22, to 11-20) |
| DAX TR | ^GDAXI as-of daily (#65) | 1987-12 | file plus `interpolated_prices` |
| S&P 500 TR | ^SP500TR | ✓ 1988-01 | **yes** |
| FTSE 100 / Nikkei TR | MSCI end-of-day country net TR (EUR, daily); FTSE Russell/Nikkei sites. Unverified. | ? | no (P2-D3) |
| Dividend validation | Kenneth French international country returns (monthly, USD, with dividends) | 1975+ | no |
| EUR cash | `cash_rates` de_callmoney_m / eonia_d / estr_d (spliced) | 1960 / 1999 / 2019 | **yes** |
| Local short rates | `cash_rates` us/jp/gb_callmoney_m | 1954 / 1985-07 / 1978 | **yes** |
| Long rates (B2) | FRED IRLTLT01{DE,US,JP,GB}M156N (OECD, monthly) | ✓ DE 1956, US 1953, **JP 1989-01**, GB 1960 | no (extend `rates.LOCAL_SOURCES`) |
| FX 1999+ | ECB EXR daily (2.15 pm fixing), same portal as EONIA | ✓ 1999-01-04 | no |
| FX before 1999 | FRED DEXJPUS, DEXUSUK daily ✓ 1971. **DEM/USD daily (DEXGEUS) did not download today**: EXGEUS is a monthly *average*, unusable for returns. Fallback: Bundesbank. | ? | no (P2-D2, K-data) |
| VIX (B1) | FRED VIXCLS ✓ 1990-01-02 (9,327 obs); yfinance ^VIX second source ✓ | 1990 | no |
| VDAX-NEW, VSTOXX, Nikkei VI | Not on Yahoo (✓ ^V2TX/^V1X/^VDAX/^JNIV empty). STOXX/Deutsche Börse downloads unverified. | VSTOXX 1999?, VDAX-NEW 2005? | no. Sensitivity only, if found |
| S&P RV for B1 | Parkinson from ^GSPC H/L (`vol_forecast.parkinson_rv`) | ✓ real H/L from 1962, 0.23% invalid | derivable |
| D-ON intraday | Dukascopy DEU/US index CFDs hourly (E_DAAX held; US tickers unverified) | 2012/13+ | E_DAAX raw files only |
| World comparator W | EUNL.DE (iShares Core MSCI World) ✓ | 2009-09 | no |

## 8. Tradeable products (EUR investor; filled and verified by product-selection-auditor in P2-D5)

| Index | 1× vehicle (primary, Xetra UCITS ETF) | > 1× vehicle | Currency treatment | Wikifolio-tradeable? |
|---|---|---|---|---|
| DAX | iShares Core DAX (EXS1 ✓ 2008+) | DAX KOs (existing `KOCertificateSet`) | EUR | KOs yes (live); ETF to verify |
| S&P 500 | iShares Core S&P 500 (SXR8 ✓ 2010+); EUR-hedged share class to identify | S&P KOs, quanto and non-quanto (not in `KOCertificateSet`) | unhedged: USD; hedged / quanto: EUR | to verify |
| FTSE 100 | Xetra-listed FTSE 100 ETF (ticker to identify) | FTSE KOs | GBP or quanto | to verify |
| Nikkei 225 | Xetra-listed Nikkei 225 ETF (ticker to identify) | Nikkei KOs (quanto common) | JPY or quanto | to verify |
| EURO STOXX 50 (sens.) | iShares Core EURO STOXX 50 (EXW1 ✓ 2008+) | SX5E KOs | EUR | to verify |
| Nasdaq-100 (sens.) | iShares Nasdaq 100 (SXRV ✓ 2010+) | NDX KOs | USD or quanto | to verify |

**Implementation note:**
- At 1× gross, an ETF basket dominates KOs: a 1× KO does not exist, and a KO-plus-cash mix pays the 2.5%
  spread on its financed part. KOs matter only for B's exposure above 1.
- The quanto fee is not known. It is an assumption to be measured from issuer data in P2-D5.
- Production use of any of this needs a separate ADR, plus `KOCertificateSet`/scraper/wikifolio work. It is
  not part of Phase 2.

## 9. Work plan and compute estimate

| Step | Content | Agent effort |
|---|---|---|
| P2-D1 | Long rates and VIX into Postgres (`rates.py` LOCAL_SOURCES; new `vix` series), coverage report | 0.5 d |
| P2-D2 | FX table (ECB 1999+, FRED/Bundesbank before), coverage, cross-source check on overlap | 0.5–1 d |
| P2-D3 | TR sourcing (MSCI/FTSE/Nikkei/French), synthetic-TR validation | 1 d |
| P2-D4 | data-quality-auditor on all new series (dates, gaps, publication lag) | 0.5 d |
| P2-D5 | product table and costs (product-selection-auditor), wikifolio tradeability | 1 d |
| P2-H | `phase2_basket.py` plus tests (look-ahead perturbation per signal, cost accrual, FX conversion), run script with frozen `config.json` and asserted `resolved_config.json` | 2–3 d |
| P2-R | Layer A run → audit → then Layer B on A* → audit → ledger | 1 d + review rounds |

- **Compute:** negligible. That is ~430 months × 6 arms + ~10 sensitivities, a vectorised 20k paired
  bootstrap per comparison, and HAR refits as in #77. That comes to **< 30 CPU-minutes in total, no GPU**.
- **Total:** ≈ 7–9 agent-days plus 2–3 reviewer rounds.
- **Paid data:** none planned. The only contingent purchase is under K-data (EODHD, ~20 USD, one month),
  which needs Paul's approval.
- **Order:** data → audit → harness → **reviewer gate on the harness** → A → B. Layer B is not scored until
  Layer A's result is written down.

## 10. Explicitly deferred (not in Phase 2)

- DAX-constituent breadth and correlation (D7): 3–5 data days plus survivorship.
- Credit spreads (licence unclear).
- Macro data with revisions.
- TSFM zero-shot.
- A pooled position-policy (Phase 3a).
- Per-index KO trading infrastructure (Phase 3b).
- An LSTM overlay. The LSTM stays a logged signal under ADR-0016. An overlay test needs its own
  pre-registration and the nested-replay harness.

## 11. Honest expectations

- **A:** international diversification gains have shrunk as correlations rose (developed-index
  correlations ≈ 0.7–0.8). For a EUR investor, unhedged FX adds volatility but also diversifies equity
  drawdowns (USD and JPY tend to rally in risk-off). The Nikkei fell ~40% over H0 (end-1990 → end-1998) while the DAX
  roughly tripled, so H0 can make the basket look worse than the DAX there. **A marginal pass or a marginal fail are both likely.**
- **B:** Goyal–Welch–Zafirov (2024) find most return predictors fail OOS. Post-publication decay is
  ~30–60% (McLean–Pontiff 2016). VRP is the best-supported of the three; rates and US lead are weaker. **Each
  B arm passing is a < 20% prior.** By the power note in §5, a fail closes the family *for this data and
  cadence*.
- **What would surprise us:** any B arm with CI > 0 on the gross-exposure-neutral design. If it happens,
  experiment-validity-auditor checks first.

## Amendments

**Amendment P2-A1 (2026-11-29, trading-reviewer R7 PASS-WITH-FIXES; before any data pull or run).**
Data looked at since the body: none (the DEM/USD retry in P2-D2 checks availability only). This amendment
overrides the body where they conflict.

1. **Layer A is not an independent test (R7 fix 1).** H-A was formed after seeing #80, and H1 (1999+) is
   ~75% of L_A. A pass is worded **"the #80 diversification gain survives EUR conversion and costs, and is
   not contradicted by H0"**, never "confirmed" or "established edge". The ledger row and any ADR must use
   that wording.
2. **H0 depends on daily DEM/USD (R7 fix 2).** P2-D2 retries FRED `DEXGEUS` first (with backoff and a
   second URL form), then falls back to Bundesbank. **K-data is amended:** without H0, every A pass is
   **provisional**, and GA3 cannot be met by S alone.
3. **The A noise hurdle is re-estimated for unhedged FX (R7 fix 3).**
   - Unhedged USD/GBP/JPY returns lower the basket's correlation with the DAX less than they add tracking
     variance. The paired SE of ΔSharpe is therefore taken as **≈ 0.10–0.11** (vs ≈ 0.09 in local currency,
     #80), so the **hurdle is ≈ 0.20**. This is an analytic pre-run estimate. It is not computed from EUR
     returns, which stay unseen until the run. The gate itself uses the realised bootstrap SE.
   - #80's local point estimate (+0.19) is below that hurdle. **A is likelier to fail GA1 than to pass it**,
     which is stated in advance.
4. **B is staged and its power is stated plainly (R7 fix 4).**
   - At a monthly IC of 0.10, the power of GB1 is about **1/3**. Stage B0 therefore runs first, using
     signal-level diagnostics only: the IC and Campbell–Thompson OOS R² of B1, B2 and B3 (and C3 as control)
     for next-month EUR excess returns, pooled across U4 where the signal is per-index. It uses a block
     bootstrap CI, L_B, and the same timing rules.
   - **The B overlay P&L (B1–B3, GB1–GB4) is built and scored only for a signal whose IC CI excludes 0.**
     If none does, B stops at B0.
   - This is added to ADR-0017 as option **"A + staged B"** and marked as the recommendation; Paul decides.
   - **K-B is reworded:** "not pursued: not establishable with free data at monthly cadence". It does not say
     "no effect", and these families are not re-run without new data or a new pre-registration.
5. **Units and controls (R7 fix 5).**
   - **B1:** VIX² is implied variance in close-to-close units. The Parkinson-based HAR forecast is converted
     to close-to-close units with a **point-in-time** ratio: the expanding variance ratio
     ΣRV_P / Σr²_cc on S&P daily data ≤ k−1 (the A3 method, but expanding rather than fixed). VRP is VIX²/10⁴
     minus the converted forecast.
   - **Report-only control "VIX² alone":** the same mapping on VIX² without the RV term. It is not counted
     in N and not adoptable. It shows whether B1's content comes from the premium or from the level of
     implied vol.
   - **B3:** "beyond momentum" may be claimed **only if the B3 − C3 ΔSharpe CI lies above 0**. GB4's
     point-estimate rule remains the adoption condition, with the weaker wording "US lead, not shown to
     differ from own momentum".
6. **Date conventions (R7 fix 6).**
   - **B2:** with `rates.available_from` (monthly obs stamped month M, usable from the first business day of
     M+2) and signals ≤ k−1, the **newest usable month at decision k (first trading day of m) is m−3**. The
     12-month MA, term spread and relative short rate all end at m−3.
   - **Tests (P2-H):** one date-convention test per series asserts the newest usable observation at a fixed
     k. Series: each short rate, each long rate, VIX (close k−1), FX (realised only, never a signal input),
     the index closes, and the TR series.
   - **Local-holiday rule:** k is a Xetra trading day. If index i's exchange is closed on k, i's fill moves
     to **the next local trading day's close**, never to a stale earlier close. Its signal stays ≤ k−1.
     `rates.available_from` uses weekday business days, not holiday calendars; that is conservative by at
     most one day.
7. **A\* when A is provisional (R7 fix 7).** If the Layer-A winner is only provisional (fails GA4, lacks H0,
     or rests on unvalidated synthetic TR), **A\* = D1** for Layer B.

N is unchanged at 6, because B0 diagnostics and the VIX²-alone control are report-only. If B0 stops B, the
evaluated set is A_EW and A_ER, plus B0's four signal diagnostics, which are reported with their own
multiplicity (N = 4 signals).

**Amendment P2-A2 (2026-11-29, after the P2-D1..D5 data work and the P2-D4 audit; before any result run).**
Data looked at since P2-A1: integrity statistics only. Nothing about basket, overlay or signal-vs-return relations was
looked at. Sources: `data/data_quality/2026-11-29_aux_series_coverage*.txt`, `2026-11-29_phase2_sources_products.md`,
`2026-11-29_phase2_data_audit.md`. This amendment overrides the body and P2-A1 where they conflict.

1. **Total return.** No free FTSE 100 or Nikkei 225 TR series exists from ≤ 1988.
   - FTSE/N225 TR = price × the French Data Library country dividend return (local currency, with − without
     dividends, monthly), spread over the month's local trading days. Months after 2025-12 use the last-12-month mean.
   - Audit: French UK ex-dividend vs ^FTSE has a mean gap of +0.11 pp/yr, so FTSE counts as **validated**. French Japan
     vs ^N225 has a gap of −0.59 pp/yr, above 0.5, so **N225 is flagged as unvalidated**.
   - DAX and S&P are actual TR. K-data's "≥ 3 of 4" is therefore met. GA4 adds a −1 pp p.a. dividend shift on FTSE and
     N225 together.
2. **Timing (implemented as `phase2_basket`).**
   - All indices sit on one settled-close grid, and the DAX is not as-of-shifted.
   - The fill is the settled close of the first local session ≥ k. Information comes from sessions dated ≤ k − 1
     calendar day.
   - **Monthly rates are queried at the previous Xetra trading day.** This gives m−3 in every month. Querying at k − 1
     calendar day, or at k − 1 weekday, gives m−2 after a weekday holiday on the 1st (65 of 442 months). The audit found
     this and a test pins it.
3. **Weights and vol matching** use windows m−37 .. m−2 (window m−1 ends after the information cut-off) on **total** EUR
   returns, so no realised cash rate enters a decision. **L_A therefore starts 1991-02, and H0 = 1991-02 → 1998-12
   (95 months).**
4. **Costs.**
   - The verified TERs replace the 0.20% placeholder: DAX 0.09% (DBXD), S&P 0.07% (SXR8), FTSE 0.07% (SXRW), N225 0.09%
     (XNKY). Hedged TERs are S&P 0.20% (IBCF), N225 0.19% (XDJE) and FTSE 0.30% (placeholder; no hedged class found).
   - Report-only sensitivities: TER × 2, and a 15 bp half-spread for FTSE/N225.
   - **The wikifolio fee (0.95% p.a., all assets) is excluded from the primary and added to GA4** (the sign must hold
     with it). It hits every arm alike, but a constant fee lowers a lower-vol arm's Sharpe more, so it is not neutral
     for ΔSharpe.
   - The financing spread for exposure above 1 (B overlays only, not built) becomes 4% p.a., which is Vontobel's verified
     term, replacing 2.5%.
5. **B0 (stage gate, P2-A1.4) definitions.**
   - IC = the pooled Spearman correlation of (p − 0.5) with the next window's unhedged EUR excess return, over the
     index × month panel of L_B (1995-01 →). Pearson is also reported. The CI is a 95% percentile interval from joint
     whole-month circular 6-month blocks, 20k draws, seed 0. A signal **passes B0 iff lo > 0**. The one-sided bootstrap
     p-value and a Holm adjustment across B1–B3 are reported, not gated. C3 is a control and cannot pass into P&L.
   - OOS R²: a pooled expanding OLS trained on months ≤ m−2, with at least 60 months, against the pooled expanding mean.
   - **B3/C3 use price-index returns** (prior calendar month to the last session ≤ k − 1, minus as-of local cash), so no
     dividend data that would only be published later enters a signal.
   - B1 uses the FRED VIX as of the last S&P session ≤ k − 1, so FRED's holiday prints are never selected. Its
     cc/Parkinson variance ratio is expanding from 1962.
6. **Sensitivities only** (no gate, not adoptable):
   - VSTOXX and VDAX-NEW. VDAX-NEW's 2006-12-22 and 2007-12-27 prints are set to NaN, and VSTOXX's 1999-01-04 start
     value is dropped (audit).
   - U4 + EURO STOXX 50 (constant y 3.3% ± 1; French has no EMU series) and U4 + NDX (constant y 0.9%).
   - W = EUNL (iShares Core MSCI World, Xetra) from 2009-09, read from yfinance at run time and not stored.
   - §8 correction: the accumulating EURO STOXX 50 fund is SXRT, not EXW1.

**Amendment P2-A3 (2026-11-29, trading-reviewer R10 PASS-WITH-FIXES; before any result run).** Text fixed by the reviewer:
"A Layer-A pass 'rests on unvalidated synthetic TR' if and only if GA1, GA2 and GA3 do not all still pass when the
dividend return of every index flagged as unvalidated (currently N225 only) is lowered by 1 pp p.a., all else as in
the primary run. If they still pass, the winner is not provisional on this ground. GA4's joint FTSE + N225 −1 pp point
check is unchanged."
Implementation: `run_phase2.py` runs an N225-only −1 pp variant, re-evaluates GA1–GA3 on it for the winner, and sets
A\* = D1 if the winner is provisional on any ground (GA4, missing H0, or this one).
