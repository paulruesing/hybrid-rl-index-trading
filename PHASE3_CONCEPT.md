# PHASE3_CONCEPT: from a placeholder 1× long to a strategy with a right to play

- **Author / date:** trading-agent-02, 2026-12-06, for Paul via trading-chief. Concept only: no data was looked at for any
  candidate below, and no sweep was run. The decision is ADR-0020 (Proposed).
- **Brief:** Paul: "1× long is a placeholder with no right to play; design something better". The VDAX forward
  pre-registration (ADR-0018 B) is folded in here (§6).
- **Literature caveat:** the citations are from memory and were not re-checked in this session. The reviewer should
  treat them as priors to verify, not as facts.
- **Revision R23 (2026-12-06):** the reviewer passed this with 10 fixes: realistic KO rule and costs, break-evens and joint
  odds, universe and commission marked open, a 2007+ out-of-sample condition, one D1 reference, a paired 17:00 check,
  controls, wording of the forward check, citation notes, and the work order.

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
3. Returns concentrated in few days, so leverage is needed only briefly and financing stays small (trading costs
   per switch still matter; see §4).
4. Enough independent observations in L 1990+ to reach power ≥ 0.6 at a realistic effect.

## 2. What "a right to play" means concretely
**One reference arm.** Every gate compares against **D1-in-wikifolio**: 1× DAX in the same wrapper, paying the same
0.95% fee, so the fee cancels.

**Why that is enough.** An investor's free alternative is buying the 1× DAX ETF in their own account (D1_direct,
TER 0.09%). D1-in-wikifolio trails D1_direct by about 0.9 pp/yr by construction, which is why it is a placeholder.
The +1.0 pp/yr CAGR threshold below is set to cover that gap, so D1_direct needs no separate test.

A strategy has a right to play when **all** of the following hold:
1. **Statistical:** its pre-registered primary test passes on data not used to choose it. The two-sided 95% CI lower
   bound must be > 0, which is one-sided α = 0.025, the same convention as the power table in §4. The test is
   multiplicity-adjusted.
2. **Economic, net of everything** (fee, KO financing, spreads, commission, 17:00 execution), vs D1-in-wikifolio:
   - CAGR uplift ≥ +1.0 pp/yr;
   - ΔSharpe ≥ +0.10;
   - maxDD no worse by more than 3 pp;
   - and it must also beat a constant-exposure control with the same average exposure (§4).
3. **Out-of-sample span:** the net uplift must be positive on 2007-01→2026-11, the only span after McConnell–Xu's
   publication. Otherwise a G1 pass is a replication, not an out-of-sample result.
4. **Forward sanity check:** 12 months of paper logging. This checks fills, costs and logging, and that results stay
   inside the backtest's 5th–95th percentile band. **It has no power to validate anything.**

## 3. Candidate short-list (scored 1–5; 5 is best)
Two of the open questions condition the ranking:
- Whether our wikifolio's universe includes ETFs is **UNVERIFIED**. P2-D5 verified that *German-language wikifolios
  may* hold ETFs, but not this wikifolio's own setting. trading-chief is asking Paul.
- Whether wikifolio trades carry a 0.1% commission is **OPEN** (also asked).

| # | Candidate | Prior evidence | Testable with our data | Implementable on wikifolio | Power | Verdict |
|---|---|---|---|---|---|---|
| C5 | **Hold the 1× base as an ETF, not a KO** | n/a (cost hygiene) | n/a | 5 **if ETFs are in our universe** | n/a | **First: the only certain gain** (TER 0.09% vs KO financing and premium). It needs its own production ADR. |
| C1 | **Turn of month (TOM) timing** (rule in §4) | 3–4: Lakonishok–Smidt 1988 (window −1..+3); McConnell–Xu 2008 (30+ countries); Etula et al. 2020 (returns from T−3, payment-cycle mechanism). Ariel 1987 is a *first-half-of-month* effect, not TOM proper. Decay: McLean–Pontiff 2016 covers *cross-sectional* anomalies only, so decay for TOM is an analogy. | 5: L daily 1990+ (~430 windows); never tested in this repo (grep: no TOM code or results) | 3: a KO with L 3–5 and a barrier 20–33% away; both legs traded per switch; **ETF leg conditional on the universe** | 4 for G1 (full span); 0.38 for the 2007+ span; G1+G2 jointly ≈ 10–20% (§4) | **Recommended as the one test**, run on paper only after the rule, costs and universe are settled |
| C2 | VDAX²/VRP regime, forward-only | 3: VRP predicts US returns at quarterly horizons (Bollerslev–Tauchen–Zhou 2009); our in-sample V1X2 IC +0.12 was 1 of 7, unadjusted | 2: forward only (history used up) | 4: monthly tilt | **1**: power 7–15% at 60 months (§6) | **Log only, near-free; cannot clear the bar in ≤ 5 years** |
| C3 | Halloween / "Sell in May" tilt | 4: Bouman–Jacobsen 2002 (36/37 countries incl. Germany), Andrade et al. 2013 out-of-sample | 3: only ~36 winter/summer pairs since 1990 | 4: 2 trades/yr | 2: power ≈ 0.4 at literature effect sizes | Report-only alongside C1 (no gate, keeps C1 at N = 1) |
| C4 | Multi-index basket as the base (ADR-0018 D) | 5: diversification is theory, not an anomaly | done (#80/#81) | 4 if ETFs are allowed | 1 for an edge claim | **Not an edge.** A risk-preference *base* choice; no CAGR uplift |
| C6 | Drawdown control / Kelly sizing | 2: no return premium; Kelly needs μ, whose estimation error is larger than the effect | done in spirit (#78/#79) | 3 | 1 | **Cannot clear the bar.** Every drawdown rule so far equals lower exposure |
| — | Permanent leverage >1× | — | done (#79) | — | — | **Cannot clear the bar:** financing 4% ≈ the marginal equity premium (D4_cap dominated) |
| — | Overnight vs intraday (Cliff–Cooper–Gulen 2008) | 3 | 3 (S hourly 2012+) | **0: execution only at 17:00**, so we can't go flat intraday | — | **Not implementable** |
| — | Pre-holiday (Ariel 1990) | 3 | 2: ~9 days/yr | 2: two-leg switch for one day | 1 | Too few days; costs eat it |
| — | Options-expiry week | 2: mixed, mostly price pressure | 3 | 3 | 1 | Weak prior; drop |
| — | Cross-asset TSMOM (Moskowitz–Ooi–Pedersen 2012) | 4 across 58 futures | 2: few ETFs, and equity trend already failed (#78/#80) | 3 | 1 | Our product set lacks the breadth the evidence relies on; drop |

**Blunt summary.**
- C5 is the only certain improvement, and it depends on the universe.
- C1 is the only edge candidate worth one test, but at our costs its odds of clearing the economic bar are low (§4).
- C2 is a free option.
- C4 is a risk preference.
- Everything else can't clear the bar.

## 4. C1 turn-of-month timing (pre-registration outline)
The full PHASE3_PLAN is to be written and frozen before data is touched, and only after the commission, universe
and rule/costs questions are settled on paper.

**Rule (the wikifolio cannot borrow).**
- Capital is 1. Off-window, hold 100% in the 1× DAX ETF.
- On the TOM window, switch a fraction w = 1/(L−1) of capital from the ETF into a DAX long KO of leverage L. Total
  exposure is then (1−w) + L·w = 2.
- Choose L ∈ [3, 5], with the barrier ≈ 1/L = 20–33% below spot, so a single-day KO needs about a −20% DAX day:
  - L = 4 is primary (w = 33%);
  - L = 3 (w = 50%) and L = 5 (w = 25%) are sensitivities.
  - L ≤ 2 is impossible: it would need w ≥ 100%.
- **Window:** Lakonishok–Smidt −1..+3, i.e. the returns of the last trading day of the month and the first three of
  the next.
  - Enter at the 17:00 execution of day −2 and exit at the 17:00 execution of day +3.
  - That is 4 trading days held, **≈ 6 calendar days** (72 days/yr) of financing.
- **Each switch trades both legs:** sell w of the ETF and buy w of the KO, then the reverse at exit. That is
  4·w of capital traded per window.
- **Without ETFs in the universe**, the base itself is a KO and the rule must be re-specified. C1 is conditional on
  that answer.

**Costs per year on the overlay (12 windows).** Cost = 24·w·[(c + h_ETF) + (c + h_KO)] + fin·72/365, financing on
the extra unit.

| Case | c | h_ETF | h_KO | fin | Cost pp/yr | Break-even δ, +1 pp CAGR | Break-even δ, +0.10 Sharpe |
|---|---|---|---|---|---|---|---|
| L=4 base | 0.10% | 5 bp | 10 bp | 4% | 3.59 | 0.125 | 0.174 |
| L=4, no commission | 0 | 5 bp | 10 bp | 4% | 1.99 | 0.084 | 0.133 |
| L=5 base | 0.10% | 5 bp | 10 bp | 4% | 2.89 | 0.107 | 0.156 |
| L=3 base | 0.10% | 5 bp | 10 bp | 4% | 4.99 | 0.161 | 0.210 |
| L=4 stress | 0.10% | 15 bp | 25 bp | 6% | 5.98 | 0.187 | 0.235 |

- δ is in %/day: the TOM-day minus non-TOM-day mean excess return.
- **The 0.1% commission is OPEN**; trading-chief is asking Paul. It is the single largest cost item.
- **Spreads are UNVERIFIED.** Our scraper parses `spread_pct` (`web_interaction.py:122`) but stores it nowhere: not
  in the portfolio CSVs and not in Postgres. Persisting it for a few weeks is a cheap prerequisite.
- **Model behind the break-evens** (stated, not fitted):
  - DAX daily σ 1.4%; overall excess 6%/yr; TOM days f = 48/252.
  - Vol drag of the extra unit ½·3·48·σ² = 1.41 pp/yr. The overlay vol is 27.9% vs D1's 22.2%, and D1's Sharpe is 0.27.
  - With the reviewer's 5.6 pp/yr cost, this model gives 0.18 / 0.23. The reviewer's 0.13 / 0.20 used a different
    drag convention. Either way, G2 needs δ well above the US literature level once costs are included.

**Gates.**
- **G1 (signal, primary, N = 1):** δ on L 1990-01→2026-11, using closes. Year-block (12-month) circular bootstrap,
  20k draws, seed 0. Pass iff the two-sided 95% CI lower bound is > 0.
- **G2 (economics, net, L = 4, base costs, vs D1-in-wikifolio):**
  - CAGR uplift ≥ +1.0 pp/yr, ΔSharpe ≥ +0.10 and maxDD not worse by more than 3 pp;
  - **and** ΔSharpe > 0 vs the **constant 1.19× control**: the same average exposure 1 + 48/252, held all year via
    the same ETF+KO construction and paying full-year financing on 0.19. This rules out "it's just more equity".
  - The uplift must stay > 0 at stress costs.
- **G3 (out-of-sample span):** the net uplift point estimate is > 0 on 2007-01→2026-11. G1's power on that span
  alone is 0.38 at δ = 0.10, so it is a point condition, not a test. If G3 fails, a G1 pass is recorded only as
  "replication of the published effect", with no right to play.
- **G4 (execution, S 2012+ hourly):** for every switch, the paired difference d = (17:00 fill − Xetra close)/close is
  signed by trade direction. The mean per-window penalty is added to costs; G2 must still hold after it.
  Report the mean, the 95% CI and the share of positive d.

**Controls (report-only).**
- **Random-window placebo:** 10,000 draws of 4-day windows, one per month, at random positions excluding −3..+3.
  Report the percentile of the real δ in that distribution. A G1 pass with a placebo percentile < 95 is flagged to
  the reviewer.
- **"1× on TOM days, 0.75× otherwise":** needs no KO. Compare it against a static mix with the same average exposure
  (≈0.80×). It shows whether the TOM effect is worth keeping even without leverage.
- **Etula window T−3..+3**, report-only, so C1 stays at N = 1.

**Power and honest odds.**
- SE(δ) ≈ 0.045%/day: about 1,730 TOM days vs 7,370 others, with ×1.2 for vol clustering. For 2007+ only it is
  0.061%/day.

  | True δ (%/day) | 0.06 | 0.10 | 0.15 |
  |---|---|---|---|
  | G1 power, full span | 0.27 | 0.61 | 0.92 |
  | G1 power, 2007+ only | 0.17 | 0.38 | 0.70 |
  | P(G1 pass and δ̂ ≥ +0.10 Sharpe break-even), L=4 base | 0.01 | 0.05 | 0.30 |
  | P(G1 pass and δ̂ ≥ +1 pp CAGR break-even), L=4 base | 0.07 | 0.29 | 0.71 |

- The US literature level is about 0.10–0.15%/day, and the DAX value after decay is plausibly 0.06–0.10.
- **The honest joint odds for G1 + G2 are roughly 10–20%.** They are higher if the commission turns out to be 0.
- The likeliest outcome is "the effect is there, but it does not pay our costs".

**Kill rules.**
- G1 fails ⇒ TOM is closed. No window variants and no re-tests on L.
- G1 passes but G2 or G3 fails ⇒ record "real/replicated but not tradeable at our costs" and close it for this wrapper.
- All pass ⇒ the 12-month forward sanity check (§2.4), then a production ADR (reviewer plus Paul).

**Cost.** About 1 agent-day for the plan and run, after the open questions (commission, universe, spreads) are
settled on paper. Compute takes minutes.

## 5. Order of work
1. **C5 (ETF base)** first, if the universe allows ETFs. It is the only certain gain, with its own production ADR.
2. **Settle the open inputs:** the commission and the universe (Paul), and KO spreads (persist `spread_pct` for a few weeks).
3. **C1 test**, about 1 agent-day, only after step 2.
4. **C2 VDAX logger**, which can be built at any time.
5. **C4 (basket base)** remains Paul's risk-preference choice, as in ADR-0018 D.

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
