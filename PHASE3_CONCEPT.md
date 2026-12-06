# PHASE3_CONCEPT: from a placeholder 1× long to a strategy with a right to play

- **Author / date:** trading-agent-02, 2026-12-06, for Paul via trading-chief. Concept only: no data was looked at for any
  candidate below, and no sweep was run. The decision is ADR-0020 (Proposed).
- **Brief:** Paul: "1× long is a placeholder with no right to play; design something better". The VDAX forward
  pre-registration (ADR-0018 B) is folded in here (§6).
- **Literature caveat:** the citations are from memory and were not re-checked in this session. The reviewer should
  treat them as priors to verify, not as facts.

## 1. What failed, and why

| Test | Result | Why it failed |
|---|---|---|
| LSTM agent, #63/#73/#74 | No edge vs B&H; ruin from sizing; timing *established negative* in S at equal risk | **No signal.** 70–75% of preset-steps collapsed, dir_auc ≈ 0.5 (c 0.01–0.11 corr with its own target). The ruin was a sizing bug on top. |
| c presets, #82 / ADR-0019 | dir_auc ≈ 0.50 in every arm, collapse 62–88% | **No signal**, at the best-known config. |
| Trend filter T, #78 | CVaR gain fully explained by ~0.75× exposure; costs 0.9–3 pp/yr CAGR | **No signal** beyond holding less equity: a risk shift, not an edge. |
| Vol targeting V/VT, #79 | HAR forecast skill (#77) did not become strategy value | **No signal** in the vol→return link on the DAX (the vol forecast works; the return premium is not vol-timed). |
| D4_cap (2× status quo), #79 | Dominated by D1: CAGR 5.4% vs 8.2%, maxDD −96% | **Costs.** Financing (Vontobel spread 4% p.a.) plus volatility drag exceed the marginal equity premium. |
| Multi-index basket, #80/#81 | Sharpe +0.19 [+0.01, +0.37] (Phase 1, 1999+); +0.07/+0.11 (Phase 2, EUR, net, SE 0.085), lower risk | **Power.** The sign is robust, but a 0.1 Sharpe gain needs ~2.5× the SE we can get from 35 years. |
| Monthly overlays VRP/rates/US lead, #81 B0 | IC +0.02..+0.06, all CIs include 0, OOS R² < 0 | **Power for VRP** (point +0.056), **no signal** for rates/US lead. |

**Pattern.**
- Everything we tried to *predict* (LSTM, trend, vol, macro) had a weak prior and showed no signal.
- What had a strong prior (diversification) was real in sign but underpowered.
- Leverage lost to costs.

**Selection rule for Phase 3.** A candidate needs:
1. A strong out-of-sample or post-publication literature record.
2. Ex-ante-known timing, so there is no estimation and nothing to collapse.
3. Returns concentrated in few days, so leverage is needed only briefly and financing stays small.
4. Enough independent observations in L 1990+ to reach power ≥ 0.6 at a realistic effect.

## 2. What "a right to play" means concretely
An investor's free alternative is **D1_direct**: buying the 1× DAX ETF in their own account (TER 0.09%). A wikifolio
charges **0.95% p.a. on all assets** (VERIFIED, P2-D5). So a 1× long inside the wikifolio *loses* to D1_direct by
about 0.9 pp/yr by construction. That is why it is a placeholder.

A strategy has a right to play when **all** of the following hold:
1. **Statistical:** its pre-registered primary test passes on data not used to choose it: a one-sided 95% lower bound > 0,
   multiplicity-adjusted.
2. **Economic, net of everything** (0.95% fee, KO financing at 4% spread, spreads, 17:00 execution): its CAGR is ≥ D1_direct's,
   so the uplift over D1-in-wikifolio is ≥ +1.0 pp/yr; **and** its Sharpe is ≥ D1_direct + 0.10; **and** its maxDD is no
   worse than D1's by more than 3 pp.
3. **Stability:** the point estimate is positive in both halves of the history (1990–2007, 2008–2026) and survives
   17:00 execution (S data).
4. **Forward:** 12 months of paper forward logging stay inside the backtest's 5th–95th percentile band before a
   production ADR.

Calibration: with D1 excess ≈ 6%/yr at 20% vol (Sharpe ≈ 0.30), +0.10 Sharpe needs roughly +4 pp/yr gross at
modestly higher vol. An effect smaller than that cannot pay the wrapper. This kills most candidates up front (§3).

## 3. Candidate short-list (scored 1–5; 5 is best)

| # | Candidate | Prior evidence | Testable with our data | Implementable on wikifolio | Power | Verdict |
|---|---|---|---|---|---|---|
| C1 | **Turn of month (TOM) leverage timing**: extra +1× DAX via a low-leverage KO on days −1..+3 around month end, 1× ETF otherwise | 4: Ariel 1987, Lakonishok–Smidt 1988, McConnell–Xu 2008 (30+ countries, post-publication); expect decay (McLean–Pontiff 2016) | 5: L daily 1990+ (~430 windows), never tested in this repo (grep: no TOM code or results) | 4: 12 KO round trips/yr; financing 4% × 48/252 ≈ 0.8%/yr on the extra unit; low-leverage KO ⇒ no KO risk over 5 days | 4: MDE(80%) ≈ 0.13%/day | **Recommended (primary)** |
| C2 | VDAX²/VRP regime, forward-only | 3: VRP predicts US returns at quarterly horizons (Bollerslev–Tauchen–Zhou 2009); our in-sample V1X2 IC +0.12 was 1 of 7, unadjusted | 2: forward only (history used up) | 4: monthly tilt | **1**: power 7–15% at 60 months (§6) | **Log only, near-free; cannot clear the bar in ≤ 5 years** |
| C3 | Halloween / "Sell in May" tilt | 4: Bouman–Jacobsen 2002 (36/37 countries incl. Germany), Andrade et al. 2013 out-of-sample | 3: only ~36 winter/summer pairs since 1990 | 4: 2 trades/yr | 2: power ≈ 0.4 at literature effect sizes | Report-only alongside C1 (no gate, keeps C1 at N=1) |
| C4 | Multi-index basket as the base (ADR-0018 D) | 5: diversification is theory, not an anomaly | done (#80/#81) | 4: wikifolio may hold ETFs (VERIFIED) | 1 for an edge claim | **Not an edge.** A legitimate *base* choice for risk preference; doesn't by itself earn the right to play (no CAGR uplift) |
| C5 | Cheaper leverage via product choice | n/a (hygiene, not alpha) | n/a | 5 | n/a | **Do it regardless:** hold the 1× base as an ETF (TER 0.09%), not a KO. Permanent leverage >1× can't clear the bar at 4% financing (#79) |
| C6 | Drawdown control / Kelly sizing | 2: no return premium; Kelly needs μ, whose estimation error is larger than the effect | done in spirit (#78/#79) | 3 | 1 | **Cannot clear the bar.** At net μ ≈ 2% and σ 20%, Kelly f* is about 0.5–1 for the levered part; any drawdown rule so far equals lower exposure |
| — | Overnight vs intraday (Cliff–Cooper–Gulen 2008) | 3 | 3 (S hourly 2012+) | **0: execution only at 17:00**, so we can't go flat intraday | — | **Not implementable** |
| — | Pre-holiday (Ariel 1990) | 3 | 2: ~9 days/yr | 2: a KO round trip for one day | 1 | Too few days; costs eat it |
| — | Options-expiry week | 2: mixed, mostly price pressure | 3 | 3 | 1 | Weak prior; drop |
| — | Cross-asset TSMOM (Moskowitz–Ooi–Pedersen 2012) | 4 across 58 futures | 2: few ETFs, and equity trend already failed (#78/#80) | 3 | 1 | Our product set lacks the breadth the evidence relies on; drop |

**Blunt summary.**
- Only C1 combines a strong prior, untouched data, cheap implementation and adequate power.
- C2 is a free option, not a plan.
- C4 and C5 improve the *base*, not the edge.
- C6, overnight, pre-holiday, options expiry and TSMOM can't clear the bar.

## 4. Recommended Phase 3: C1 turn-of-month leverage timing (pre-registration outline)
The full PHASE3_PLAN is to be written after ADR-0020 is accepted and frozen before any data is touched.

**Rule (fixed from the literature, no window search).**
- Base: 1× DAX (ETF).
- On the TOM window, days −1..+3 (last trading day of the month through the third Xetra trading day of the new month),
  total exposure is 2×. The extra 1× is a DAX long KO with leverage ≤ 2 (barrier ≥ 50% away).
- Enter at the day −2 execution and exit at the day +3 execution.
- L (daily closes) is the primary test. S (hourly, 17:00 bar) checks execution.

**Costs (base / stress).**
- Financing spread 4% / 6% p.a. on the extra notional for the held days.
- KO half-spread 10 / 25 bp per side; ETF half-spread 5 / 15 bp. Commission 0.1% as in Phase 2.
- Wrapper fee 0.95% on all arms that live in the wikifolio. D1_direct is charged TER only.

**Gates.**
- **G1 (signal, primary, N = 1):** δ = mean daily DAX excess return on TOM days minus non-TOM days, L 1990-01→2026-11.
  Year-block (12-month) circular bootstrap, 20k draws, seed 0. Pass iff the 95% lower bound is > 0.
- **G2 (economics, net):** overlay vs D1-in-wikifolio CAGR uplift ≥ +1.0 pp/yr, ΔSharpe ≥ +0.10 (point), maxDD not
  worse by > 3 pp, at base costs. Uplift still > 0 at stress costs.
- **G3 (stability):** δ point estimate > 0 in 1990–2007 and in 2008–2026.
- **G4 (execution):** in S (2012+), δ with 17:00 fills is ≥ 50% of the close-based δ (point).

**Power (from SE, not from the data).**
- Daily sd ≈ 1.4% gives SE(δ) ≈ 0.045%/day: ~1,730 TOM days vs ~7,370 others, with ×1.2 for vol clustering.
- Power at one-sided 2.5%:

  | δ (%/day) | 0.06 | 0.08 | 0.10 | 0.12 | 0.15 |
  |---|---|---|---|---|---|
  | Power | 0.27 | 0.43 | 0.61 | 0.76 | 0.92 |

- MDE(80%) = 0.126%/day.
- The US literature level is ≈ 0.10–0.15%/day. With typical post-publication decay, the DAX value could be 0.06–0.10.
- **Honest odds:** roughly 40–60% that G1 passes if the effect survives in the DAX at all. G2 needs δ ≳ 0.10.

**Kill rules.**
- G1 fails ⇒ TOM is closed for good. No window variants and no re-tests on L (that would be p-hacking).
- G1 passes, G2 fails ⇒ record "real but not tradeable at our costs" and close it for the wikifolio.
- All pass ⇒ 12 months of paper forward. A forward net uplift below the backtest's 5th percentile of 12-month windows ⇒ stop.
- Only then write a production ADR (reviewer plus Paul).

**Compute.** A few minutes. Cost is about 2–3 agent-days for the plan, build, review and run.

## 5. Base hygiene (independent of C1)
- Hold the 1× base as a DAX ETF in the wikifolio, not a 1× KO. Product: P2-D5's Xetra 1× DAX ETF.
- This is a cost fix with no research needed, but it is a production change: it needs its own ADR plus reviewer.
- C4 (basket base) remains Paul's risk-preference choice, as in ADR-0018 D.

## 6. VDAX²/VRP forward pre-registration (ADR-0018 B, folded in)

**Status.** Frozen at this commit; the first logged month is the first decision day after the logger is live. It is
evaluated only on months after that.

**Signal.**
- On decision day k (first Xetra trading day of month m), v_m = (VDAX-NEW close as-of the previous Xetra trading day
  / 100)².
- Source: STOXX `h_v1x.txt` (`aux_series.v1x_stoxx`). The 2006-12-22 and 2007-12-27 bad prints are NaN.
- p_m = expanding percentile of v_m among all monthly values since 2005-02 (`phase2_basket.expanding_percentile`, unchanged).
- The value used is the one known at k−1; it is frozen once logged and never recomputed.

**Rule vs D1.**
- Exposure e_m = 1 + 2(p_m − 0.5) ∈ [0, 2], filled at the DAX execution on k and held to k+1.
- This is a paper overlay with the same cost model as §4.
- High implied variance means more exposure, the sign seen in B0.

**Primary metric.**
- Forward Spearman IC of p_m against the DAX EUR excess return from k to k+1.
- Its SE comes from a 6-month circular block bootstrap (20k draws, seed 0, as in B0); z = IC / SE.

**Interim looks.**
- Lan–DeMets O'Brien–Fleming alpha spending, one-sided α = 0.025, at 36 / 48 / 60 months.
- Efficacy bounds z ≥ 2.667 / 2.292 / 2.031 (computed 2026-12-06 by simulation).
- No efficacy look before 36 months. Annual 12/24-month reports are descriptive only.

**Futility (non-binding).** Stop if z < 0 at 36 or 48 months.

**Kill (data).**
- If the source is discontinued or the methodology changes, the series ends as "inconclusive (data)".
- Any definition change voids the series.

**Power, stated honestly.**
- If the true IC is 0.06 (in-sample shrunk for 1-of-7 selection), power ≈ 7%.
- If it is 0.12 (in-sample point), power ≈ 15%.
- P(futility stop) is 0.43 / 0.28 for those two cases.
- The likely end is "not established" in 2031. It is worth running only because it is nearly free.

**Logger (spec; agent-01 builds after reviewer PASS).**
- Runs one daily row on Xetra trading days, after 18:30 CET, with a retry the next morning.
- (a) **Local raw log**, gitignored: `data/research_tracking_local/vdax_forward_daily.csv`. STOXX levels are licensed
  local-only (P2-D5).
  - Columns: `session_date, logged_at_utc, vdax_close, vdax_source_date, vdax_status{ok,stale,missing},
    dax_close_source_date, estr_asof, is_decision_day, p, exposure, code_commit`.
- (b) **Committed monthly ledger** with derived fields only (no index levels): `data/prediction_tracking/vdax_forward_monthly.csv`.
  - Columns: `month, decision_date, info_date, p, exposure, fill_date, dax_excess_ret_window, cash_ret_window,
    overlay_net_ret, d1_net_ret, row_sha256`.
  - Rows are append-only. `row_sha256` chains each row to the previous one, so later edits are detectable.
- Missing VDAX on k−1: use the as-of value ≤ k−1 and flag it `stale`. More than 3 consecutive missing decision months ⇒ the data kill rule.
- Tests: as-of timing (no value dated ≥ k), percentile parity with `expanding_percentile`, append-only and hash chain,
  and no STOXX level in the committed file.

## 7. Evidence
- Ledger: #63, #73, #74, #77–#82.
- ADRs: 0016–0019.
- PHASE1_PLAN, PHASE2_PLAN (P2-A2.6; P2-D5 in `data/data_quality/2026-11-29_phase2_sources_products.md`).
- `data/backtests/2026-11-29 phase2_layerA_B0/RESULTS.txt`.
