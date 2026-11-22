# Phase 1 Plan — risk-sized long base, trend filter, honest gates (pre-registration)

**Status:** PRE-REGISTRATION, written 2026-11-22 by trading-agent-02 before any Phase 1 code or result.
Plan only. Implements ADR-0013 (accepted and amended: long-overweight base, vol-targeted leverage,
**leverage 0 allowed**, approaches beyond the LSTM in scope). Extends `DATA_STRATEGY_PROPOSAL.md` §6.2 and
does not replace it. Any change after the first result must go into a dated **Amendment** section below
with a reason, following the #73 convention. **Amendment 1 (below) overrides the body where they conflict.**

## 1. Candidates (fixed; no parameter search)

Every arm trades the same synthetic DAX KO set, steps at the 16:00 session decision, and rebalances
**weekly** (Friday decision). It changes the leverage bucket only if the target bucket changes, which is
the no-trade band. Leverage buckets are {0 (cash), 1, 2, 3, 4, 5}. The target L* is rounded to the nearest
bucket, **L* < 0.5 → 0**, cap 5. σ̂ = HAR-RV forecast of 5-day realised vol, annualised
(Corsi 2009; `vol_forecast.py`, gate 0.4 of DATA_STRATEGY §6.1). **σ\* = 20% p.a.**, fixed in advance as
≈ the DAX's long-run realised vol, so the average leverage is ≈ 1 and comparable to D1.

| Arm | Rule | Flat (L=0) when |
|---|---|---|
| **V** vol-targeted long | L* = σ\*/σ̂ | σ̂ > 2σ\* (= 40%; crisis regimes only, by the rounding rule) |
| **T** trend long/flat, 1× | L* = 1 if trend vote s ≥ 0.5, else 0 | the majority of lookbacks are negative |
| **VT** combined (**primary**) | L* = (σ\*/σ̂) · s | all lookbacks negative (s = 0), or the product < 0.5 |
| **TLS** trend long/short (contrast) | L* = (σ\*/σ̂) · (2s − 1), short if negative | s = 0.5 |
| **A_cap** current LSTM agent, cap 2 (contrast) | production config, nested replays (#73/#74) | never (no flat state) |

**Trend vote s** = the fraction of lookbacks {1, 3, 6, 12 months} with a positive excess total return
(DAX is a performance index; excess over the cash rate). The lookbacks follow Moskowitz–Ooi–Pedersen 2012
and Hurst–Ooi–Pedersen 2017. Equal-weighting them avoids picking a single lookback in-sample.

**The flat rule, and why VT's:** flat comes from the *trend* (unanimous negative vote) and from rounding,
not from a separate vol threshold. Vol-targeting already shrinks exposure smoothly as σ̂ rises, so a hard
vol cut would be a second, unvalidated parameter. The trend vote is the literature-backed reason to sit in
cash: trend filters cut equity drawdowns mainly by being out during sustained bear markets such as 2000–03
and 2008 (Faber 2007; Hurst et al. 2017).

**Baselines** (ADR-0010): D1 1× B&H; D4_cap always-long top tier at cap 2; D5 EWMA-60 vol-targeted B&H
at σ\*. D5 isolates "HAR vs naive vol". V vs D5 shows whether HAR adds anything.

**n_configs_evaluated = 5 arms**, plus 1 declared secondary: VT at **σ\* = 30%**, the "aim high" levered
variant, reported separately. The noise hurdle uses N = 6.

## 2. Data needs (and is paid data worth it?)

| Need | Arms | Source | Status |
|---|---|---|---|
| Daily DAX close 1987+ | all | ^GDAXI (yfinance), #65 | on disk |
| RV for HAR, 1996+ | V, VT, TLS | 2012+: Dukascopy hourly RV. 1993-12 to 2012: Parkinson range RV from daily H/L (the file has O=H=L=C before ~1993, as #73 notes). Close-to-close before that (training only). | to build. **Gate:** on the 2012+ overlap, the range-RV HAR forecast must reach ≥ 0.9 of the hourly-RV forecast's OOS R²; otherwise L uses close-to-close RV and says so. |
| Cash / financing rate 1987+ | all (the flat leg, KO financing) | Bundesbank FIBOR/EONIA → €STR (free) | missing. **Without it, "flat" is mis-priced: required.** |
| KO cost model | all | `derive_premium_curve` (#29) + financing spread | exists |
| 5 other indices (^GSPC, ^NDX, ^STOXX50E, ^N225, ^FTSE) daily | diagnostic only (§4) | yfinance | missing (Phase 0.5) |

**Paid data: not worth it for Phase 1.** Every input above is free. The candidates need closes, ranges
and a rate, not ticks or implied vol. Paid data becomes worth considering only in §4's multi-market step,
where long, clean, roll-adjusted futures histories for ~10–20 markets (e.g. Norgate, CSI, ~30–100 $/month)
carry the diversification that makes trend work. That decision follows the §4 diagnostic, not this phase.

## 3. Evaluation protocol and success gates (set now)

- **Segments as #73:** **L** = daily env 1996-01 → latest full month; **S** = 2020-11 → latest full
  month (hourly env), for comparability. The rule arms have no fitted parameters except HAR's
  coefficients, which are refit on an **expanding window, monthly, using only data ≤ t**. A_cap reuses
  the nested-selection replays (#72, ADR-0005). No arm sees its scoring window.
- **Statistics:** monthly returns; paired **block bootstrap** (6-month blocks, 20k) vs each baseline.
  Rule arms are deterministic (1 run); A_cap uses its 2 seeds. Report CAGR (geometric), annualised Sharpe,
  maxDD (peak → trough dates), monthly CVaR 5%, Ulcer index, KO events, time in market, turnover/costs,
  and the noise hurdle SE·√(2 ln 6).
- **Primary gates (all in L; an arm "passes" only if all hold):**
  - **G1 risk:** maxDD better than **−50%** and ≥ 25% relative improvement vs D1; CVaR 5% better than D1
    (CI lower bound > 0); 0 ruins.
  - **G2 return:** ΔCAGR vs D1 ≥ −1 pp/yr (CI lower bound).
  - **G3 value of the extra machinery:** VT must beat **V** on CVaR or Ulcer index (CI), and V must beat
    D5 on Sharpe *or* CVaR (point estimate ≥ 0). Otherwise the simpler arm is the recommendation.
  - **G4 not-broken-recently:** in S, ΔSharpe vs D1 is not *established negative* (CI upper bound ≥ 0).
- **Choice rule (fixed):** of the arms that pass, pick the simplest in the order V < T < VT < TLS. A more
  complex arm wins only if it passes and beats the simpler one on G3. If none passes: report it, and the
  standing recommendation becomes D5 (DATA_STRATEGY E5). If a winner exists, it is proposed as an ADR to
  replace production sizing, superseding ADR-0014, via trading-reviewer.
- **Validity:** `experiment-validity-auditor` reviews before any ledger row is written.

## 4. Product universe — do we need more than DAX KOs?

- **For V/T/VT: no.** They need long KOs at 1–5× plus cash. That is covered, except for re-issuance at
  extreme vol. The short ~1× gap (#75d) matters only for TLS. Add the A-KO rule from DATA_STRATEGY §6.2:
  choose a KO with P(knock-out within the holding period | σ̂) < 5%.
- **For "aim high": likely yes, later.** Trend's documented edge comes from *diversification across many
  markets* (MOP 2012: 58 futures; Hurst et al. 2017: 67 markets). On a single equity index it is a
  drawdown tool, not a return engine. **Diagnostic in this phase (no trading decision):** run T and VT
  unchanged on the 5 other indices in local currency, and report the equal-risk portfolio vs DAX-only. If
  the portfolio Sharpe improvement exceeds the noise hurdle, Phase 3b gets a concrete case: KOs on other
  indices (quanto/FX cost), and possibly bonds and gold. That needs a business decision and a new ADR.

## 5. Honest expectations (literature anchors)

- **Vol-targeting a single equity index** mostly cuts the left tail. The Sharpe gain is small and
  contested: positive in Moreira–Muir 2017 and Harvey et al. 2018 (equities), not robust OOS in Cederburg
  et al. 2020. Our own §2.2 quick calculation was negative for Sharpe and positive for drawdown. **Expect G1
  to be the arm's real case.**
- **Trend long/flat on one index:** expect CAGR ≈ B&H ±1–2 pp, with materially smaller bear-market
  drawdowns and whipsaw costs in sideways years (Faber 2007). Per-asset TSMOM evidence is weaker than the
  pooled evidence (Huang et al. 2020). Part of TSMOM's performance is the vol scaling itself (Kim–Tse–Wald
  2016), which is why G3 tests VT against V.
- **Long/short on DAX:** expect it to underperform long/flat, since shorting a positive-premium asset costs
  carry. It is kept as a contrast arm, not as a candidate.
- **Power, stated plainly:** with ~30 years, the SE of an annualised Sharpe is ≈ 0.18. Sharpe gaps below
  ~0.3 between unpaired strategies are not establishable. MaxDD hinges on 2–3 episodes (2000–03, 2008,
  2020), so it is a story, not a statistic. That is why G1 adds CVaR and why the gates are risk-first.
  A pass means "materially less risk at about the same return", not "an edge".
- **What would surprise us:** VT beating D1 on Sharpe with CI > 0 in L. If that happens, the
  validity auditor checks first, before anyone celebrates.

## Amendments

**Amendment 1 (pre-data, 2026-11-22).** Source: trading-reviewer PASS-WITH-FIXES, 10 points; options
chosen by trading-chief. No Phase 1 arm, backtest or HAR forecast had been run when this was written.
Data looked at so far: the 1988–1995 close-to-close vol (A1.9, before any scoring window), and the
2012+ hourly-data calculations in `DATA_STRATEGY_PROPOSAL.md` §2.2 (HAR OOS R² ≈ 0.50; vol-sizing
negative for Sharpe, positive for DD). **§2.2 overlaps segment S and part of L, so S is not a clean holdout
for the vol-sizing question.**

1. **G2 is non-inferiority:** ΔCAGR vs D1 point estimate ≥ −1 pp/yr **and** CI upper bound ≥ 0. (The
   original "CI lower bound ≥ −1 pp" could not be passed by construction at this power.)
2. **D5 becomes a gated candidate.** Choice order is now **D5 < T < V < VT**: the simplest passing arm wins.
   **If no arm passes, the recommendation is D4_cap, i.e. the status quo under ADR-0014**, stated explicitly
   in the result. This replaces the "→ D5" fallback.
3. **G3 rewritten:** VT is eligible only if it beats **both V and T** on CVaR 5% (paired block-bootstrap CI
   > 0). The "V beats D5 on Sharpe or CVaR, point ≥ 0" clause is deleted; the ordering in A1.2 covers it.
   G1's tail metric is CVaR only (the Ulcer index is reported, not gated). Failures are decoupled: each
   arm is judged on G1/G2/G4 on its own, so V failing does not disqualify VT, and VT failing G3 does not
   disqualify V.
4. **TLS and VT@σ\*=30% are contrasts only, not selectable.** Selectable set {D5, T, V, VT}. N for the
   noise hurdle stays 6 (+ A_cap as a reported contrast = 7 configs evaluated; the hurdle uses 7).
5. **HAR refit drops the last 5 rows** of each expanding window, because their 5-day-ahead RV targets are
   not yet realised at the refit date. Pinned by a unit test in `tests/test_vol_forecast.py`.
6. **L uses Parkinson range-RV as the single estimator throughout**, from 1993-12-14 (the first ^GDAXI row
   with H ≠ L). No scale fitted on the hourly overlap, and no close-to-close rows before 1993-12: the HAR
   training window starts at 1993-12-14, so the first usable forecast is ~1994-01 after the monthly lag
   (still before L's 1996-01 start). **Range-sanity floor:** a day with (H−L)/C < 1e-4, H < max(O,C) or
   L > min(O,C) is flagged invalid and excluded from RV (not imputed). `data-quality-auditor` reviews
   ^GDAXI H/L for 1993-12 to 2000 before any arm runs. Hourly RV (2012+) is a **diagnostic only**: the
   Parkinson-vs-hourly overlap comparison is reported, but it is no longer a gate, and nothing is calibrated
   on it. This supersedes the §2 overlap gate.
7. **Timing:** every feature (σ̂, trend vote, rates) uses data with close ≤ t−1, and execution is at t's
   16:00 decision. The trend vote uses the same as-of daily close (#65). **Cash rate publication lag:**
   monthly-average series are usable from the 1st business day of the month *after* the next one (≥ 1 month
   lag); daily EONIA/€STR from t+1 business day.
8. **Primary cost model:** `lowhigh` KO detection, i.e. KO checked on **daily lows (long) inside the week**,
   not only at weekly rebalance closes. Financing is the **actual cash rate + 2.5% p.a. spread** (the #73
   `f0.025` convention). `close` KO detection and f ∈ {0.020, 0.040} are sensitivities only.
9. **Reporting:** mean leverage and realised vol for every arm, plus a **vol-matched D1 diagnostic** (1× B&H
   scaled statically to each arm's realised vol; reported, not gated). **σ\* is anchored on 1988–1995**
   (before L's scoring window): the close-to-close annualised vol of ^GDAXI 1987-12-30 → 1995-12-31 is
   **18.4%** (2,003 days, file `data/daily_price_downloads_dax/2026-10-24 18_10_02 …1987-12-30 to
   2026-10-23.csv`). **σ\* = 18.4%** replaces 20%. The secondary contrast is 1.5 × σ\* = 27.6% (replaces 30%).
10. **Overlay rule for later work:** any later direction or edge work (LSTM, Phase 2 features, RL) is
    evaluated as an **overlay on the Phase 1 winner** (or on D4_cap if none passes), not against D1 alone.

**Amendment 2 (pre-data, 2026-11-22).** Source: block E2 build and the `data-quality-auditor` review that
Amendment 1 item 6 required (`data/data_quality/2026-11-22_gdaxi_hl_audit_1993_2000.md`, numbers re-checked
by agent-02). Still no arm, backtest or HAR OOS evaluation run.

1. **Erratum to A1.6:** with `min_train = 250` HAR rows, the first refit with enough data is ~1995-01,
   not ~1994-01. That is still a year before L's 1996-01 start.
2. **^GDAXI H/L verdict:** PASS 1993-12-14 → 1998-12-31; **WARN 1999-01-01 → 2003-12-31**. In that window
   the annual Parkinson / close-to-close variance ratio is 0.81–0.92, against 0.56–0.68 in 1994–98 and
   0.60–0.70 from 2004. The overnight-gap share collapses, which suggests an Open/gap convention change in
   the source; this is not confirmed. The single flat row 1997-05-29 is already masked by the range floor.
3. **Pre-registered sensitivity (no imputation, no scaling, per A1.6):** every L result is also reported
   with the scoring months **1999-01 → 2004-01 excluded for all arms and baselines alike**. 2004-01 lets
   the 22-day HAR regressor re-warm on clean data. An L gate pass whose point estimates fall on the other
   side of the threshold in this sensitivity is reported as **"provisional"**, not as a pass, and the choice
   rule (A1.2) uses only non-provisional passes. This adds 0 configs; N is unchanged.

**Amendment 3 (2026-11-22, before any arm run; written AFTER the gate-0.4 result).** Source: trading-reviewer
R3 PASS-WITH-FIXES, options chosen by trading-chief. **Honest ordering:** the gate-0.4 evaluation
(`data/backtests/2026-11-22 har_gate_0_4/`, pre-registered in e1972b5, scored in 95bc462) had already been
run and read when this amendment was written. A3 does **not** change the HAR specification or its target
(horizon 5, log-HAR, monthly expanding refit, drop-last-h, `min_train` 250 stay as committed in 2775c0e/e1972b5).
The gate threshold and its consequence stay as in DATA_STRATEGY §6.1.

**Data looked at so far (cumulative):** the 1988–1995 close-to-close vol (A1.9); DATA_STRATEGY §2.2's 2012+
hourly calculations (A1); the ^GDAXI H/L audit 1993–2003 and the Parkinson/hourly overlap 2012–2026 (A2);
**the gate-0.4 run**: HAR vs EWMA forecast accuracy for Parkinson RV on decision days 1996-01-02 → 2026-10-19
(plus the 1999–2004-excluded window) and for hourly RV on 2013-08-01 → 2026-10-19. Result: PASS on both
(Ledger #77). No arm P&L, leverage path or drawdown of any candidate has been computed.

1. **σ\* in Parkinson units.** Parkinson RV is an intraday-range measure and reads below close-to-close
   variance, so σ\* = 18.4% (close-to-close, A1.9) is converted. The vol ratio is √(ΣRV_P / Σr²_cc), fitted
   **only on 1993-12-14 → 1995-12-31 (515 days)** = √0.5872 = **0.766**. That gives **σ\*_P = 18.4% × 0.766 =
   14.09%**, and the secondary contrast is 1.5 × σ\*_P = **21.14%** (replacing 27.6%). **D5 = EWMA (span 60)
   of the same Parkinson RV, targeting σ\*_P.** Diagnostic (reported, not gated): every arm's realised
   close-to-close vol and mean leverage.
2. **Estimator sensitivity replaces A2.3 as the gate sensitivity.** The Parkinson-dependent arms
   (V, VT, TLS, D5) are re-run with a HAR on **close-to-close RV** (`close_to_close_rv`, identical HAR spec)
   over the full L segment, with σ\* = 18.4% (close-to-close units, no conversion). A gate outcome that flips
   under the same CI rule makes the primary pass **provisional**. The choice rule (A1.2) uses only
   non-provisional passes. T and A_cap do not use RV and are not re-run. A2.3's 1999-01 → 2004-01 exclusion
   becomes a **reported extra only** and no longer decides provisional status.
3. **Consistency:** A1.4 now reads **N = 7** throughout (5 arms + VT secondary + A_cap), and the noise hurdle
   uses N = 7. A1.7: in L the **fill price at t is t's as-of daily close** (#65, `build_asof_daily_series`),
   and features use closes ≤ t−1.
4. **NaN σ̂** (an invalid range day in the t−1 features, a zero close-to-close return under log-HAR, or a
   missing refit) **carries forward the last valid σ̂**. A leading NaN before the first valid forecast is
   impossible in L (first refit ~1995-01). If one occurs anyway, the arm is flat.
5. **Two rate accessors, fixed roles.** Signals and sizing (excess-return trend vote, anything decided at t)
   use `rates.cash_rate_asof` (publication-lagged). **P&L accrual** (interest on the flat leg, KO financing
   = realised rate + 2.5% p.a.) uses `rates.cash_rate_realised` (the rate in effect on the accrual day).
   Rate series are today's vintage (OECD history may have been revised).
6. **Fallback if HAR fails a future gate re-check:** stated here for completeness, although it is moot for
   this run (HAR passed before this rule was written). V/VT/TLS would use EWMA (span 60) of the same RV
   series as σ̂, with everything else unchanged, and the arm would be renamed V_EWMA etc.

**Amendment 4 (2026-11-22, no data; before any arm run).** Source: trading-reviewer R3b PASS-WITH-FIXES via
trading-chief, plus freezes of choices that the harness (`src/pipeline/phase1_backtest.py`, dfab58b/37c60c9,
toy-tested only) had to make. Data looked at since A3: none.

1. **(a) Estimator sensitivity HAR runs in levels** (`har_forecast(..., log=False)`) on close-to-close RV,
   with σ\* = 18.4%. Non-positive level forecasts carry the last valid σ̂ forward (A3.4).
2. **(b) The A-KO rule is active in every arm** (Paul: leverage weighted against knock-outs). At each
   decision, if the target bucket b has P(KO within 5 trading days | σ̂) ≥ 5% (zero-drift Brownian barrier;
   σ̂ = the run's HAR forecast of the same RV series), step down to the next lower |b| that satisfies it,
   down to 0 if none does. The direction is kept. The number of binding decisions is logged per arm. D1 (1×,
   no barrier) can never bind.
3. **(c) Frozen mechanics** (recorded per arm in each run's `resolved_config.json`, asserted at run start):
   - trend lookbacks **21/63/126/252 trading days**;
   - decision day = **last trading day of each ISO week** (Friday, or the previous trading day if Friday
     is a holiday). Decision and fill at that close, KO checks from the next day (the as-of convention, #65);
   - bucket rounding: nearest integer with **exact .5 rounding down**, |L\*| ≤ 0.5 → 0, cap 5;
   - **KO selection:** one fresh certificate at exactly the bucket leverage at the fill
     (long B = S(1 − 1/b), short B = S(1 + 1/b)), with the whole equity invested;
   - **roll rule:** roll iff round-half-down(current leverage) ≠ target bucket after A-KO, or the direction
     differs, or the position was knocked out;
   - **ruin** = equity < 1% of start (#73). The arm liquidates and holds cash for the rest of the run.
4. **Further freezes the harness needed:**
   - **Segments:** L scored 1996-01 → **2026-09**, S scored **2020-11 → 2026-09** (the data end 2026-10-23,
     so 2026-09 is the last full month). Both run on the same daily harness with Parkinson RV (weekly
     rules need no hourly env). Each segment is its own run, in cash until its first decision.
   - **Costs:** commission **0.1% of traded value on each side** of a roll (the #73/#74 env
     `commission_rate`), plus an entry issuer premium = the #29 median by bucket: 1×–2× 0.062%, 3× 0.067%,
     4× 0.170%, 5× 0.130% (`premium_curve.csv`, by (b−1, b]). Financing = realised rate + 2.5%.
   - **Bootstrap:** 20,000 resamples, circular 6-month blocks, seed 0.
   - **Reported-only sensitivities:** `close` barrier; spread 2.0% / 4.0%; the 1999-01 → 2004-01 month
     exclusion. **Gate-relevant sensitivity:** the A4.1 close-to-close estimator (A3.2, provisional rule).
   - **A_cap contrast:** #74 `results_cap2/monthly_{L,S}_seed{0,1}_lowhigh_f0.025.csv`, column
     `A_prod_equal`, reported only. Its cost model differs (constant 2.5% base drift, no cash interest
     assumed). It is not comparable on level, only on shape.
   - Noise hurdle N = 7 (A3.3).

**Amendment 5 (2026-11-22, §4 multi-market diagnostic; before any §4 run).** Source: trading-chief's ruling on
the two data flags in c1081cb. Data looked at for it: the ^SP500TR − ^GSPC log spread only (no strategy run).

1. **Price vs total return.** All five §4 indices are price indices, while ^GDAXI is total-return. Price-only
   biases the comparison **in favour of T**: B&H misses the whole dividend, T misses it only while in cash.
   T vs B&H is therefore reported twice: (i) price-only; (ii) both legs on a synthetic TR series,
   close × exp(y·t), applied to O/H/L/C alike, so the trend vote also sees dividends. **A T advantage that
   disappears under (ii) counts as none.** Dividend yields y (constant):
   - ^GSPC: **1.81% p.a.**, the measured ^SP500TR − ^GSPC annualised log spread 1996-01 → 2026-09
     (1.44% for 2020-11 → 2026-09). This is also the empirical check on the size of the bias: T is also run
     on ^SP500TR itself and compared with (ii) for ^GSPC.
   - ^NDX 0.9%, ^STOXX50E 3.3%, ^N225 1.7%, ^FTSE 3.6%. **Source: approximate long-run averages from the
     author's recollection of published index factsheets, NOT verified.** Every §4 statement must hold at
     y ± 1 pp. Buying TR data is flagged to Paul only if §4 looks promising.
2. **^STOXX50E** (Yahoo from 2007-03-30) is **S-window only**. It is reported but never pooled into L-type
   statements.
3. **σ̂ for VT:** Parkinson HAR (the DAX L estimator class) on every index, since real H/L covers each
   index's training start (GSPC 1962, NDX 1985, FTSE 1984, N225 1988-04, STOXX50E 2007 for S). ^SP500TR has
   H/L only from 2009, so its runs use ^GSPC's Parkinson RV. σ\* is unchanged (14.09%) per §4's "unchanged".
   The per-index Parkinson/close-to-close ratio is not re-fitted (a known limitation).
4. **Cash rates:** the excess-return vote and the flat leg use the **local** short rate (OECD 3-month interbank
   via FRED: US, JP, GB; EUR rates as for the DAX), with the same as-of / realised split (A3.5). Not yet
   fetched. P&L is in local currency (no FX, no quanto cost), which is a stated limitation.
5. **Equal-risk portfolio** (§4's statistic): monthly T (and VT) returns per index, weighted by the inverse
   trailing-36-month volatility of each index's arm returns known at the end of the previous month,
   rebalanced monthly. In L: DAX + GSPC/NDX/N225/FTSE; in S: also STOXX50E. Reported vs DAX-only against
   the N = 7 noise hurdle. No trading decision is made from it (§4).
6. All later timing/lag amendments (A6+) apply to §4 unchanged.

**Amendment 6: conformity fix (R4), 2026-11-22.** Source: trading-reviewer R4 **BLOCK** via trading-chief.
The first run (1fc7ffc) did **not** implement A1.7 (features ≤ t−1, execution at t). Its harness decided at
close k with features through close k (`sigma_har` shift(−1), `trend_vote`, `sigma_ewma` as of close k) and
filled at that same close k: zero lag between information and fill. I had written that convention into A4.3
as "the as-of convention", which was wrong: A3.3 put the fill at t's as-of close with features ≤ t−1. The
reviewer's independent check: T fails G1 at lag 1 (maxDD −55.4%). **The 1fc7ffc results are void as a test
of the plan** (kept in git history only).

**The only changes:**
1. **`signal_lag_days = 1`** is an explicit config field, recorded in every arm's resolved config and
   asserted. The target and the A-KO σ̂ used at decision row t are those computed one row earlier.
2. **Fills use `preprocessing.build_asof_daily_series`** (per A3.3) instead of the raw yfinance Close.
   Applied to the settled daily O/H/L/C, each row t holds the settled values of session t−1. KO checks,
   Parkinson RV and the trend vote all run on this grid. Rates stay indexed by the row date.

Everything else (arms, σ\*, gates, bootstrap, choice rule, costs, sensitivities) is unchanged. All arms are
re-run with the full bootstrap and the same gates, and the choice rule is applied literally (A1.2: no pass →
D4_cap / status quo). **Report-only extras**, labelled as such and never gate-relevant: (a) T and D1 with
0% cash interest (wikifolio cash earns none); (b) decision weekday shifted Mon..Fri (0–4) at lag 1.
**Standing caveats (reviewer):** maxDD is a single-path statistic, dominated by 2–3 episodes, and fragile;
G2 (non-inferiority) has weak power; and T at 1× is index/cash switching, not a knock-out strategy.

**Amendment 7 (2026-11-22, §4 implementation; before any §4 run).** Data looked at since A6: the coverage spans
of the FRED rate series below (no prices, no strategy run).
1. **Local rates (deviation from A5.4):** OECD MEI **call money** (immediate rates) via FRED is used for US
   (`IRSTCI01USM156N`), JP (`IRSTCI01JPM156N`) and GB (`IRSTCI01GBM156N`) instead of 3-month interbank. The JP
   3-month series starts only in 2002-04 and the GB one ends 2026-01, while call money covers 1985+ / 1978+ / 1954+
   through 2026-10. It is also the same family as the DE pre-1999 leg. Stored in `cash_rates` (`us_/jp_/gb_callmoney_m`).
   ^STOXX50E uses the EUR splice (as the DAX).
2. **Mechanics are identical to the DAX A6 run:** as-of grid, signal lag 1, Friday decision, A-KO, costs and
   premium, spread 2.5% over the local realised rate, σ\*_P 14.09%, Parkinson log-HAR. ^SP500TR uses
   ^GSPC's O/H/L/C scaled by the daily TR/PR close ratio, so its σ̂ is ^GSPC's Parkinson RV.
3. **Variants:** (i) price-only; (ii) synthetic TR at y − 1, y, y + 1 pp (A5.1 yields; floored at 0).
   "Holds under (ii)" means it holds at all three.
4. **Windows:** L 1996-01 → 2026-09 for GSPC/SP500TR/NDX/N225/FTSE; S 2020-11 → 2026-09 for all, including
   STOXX50E. STOXX50E is simulated from 2009-01 (its first month with HAR and 252-day trend history), but only
   its S-window statistics are reported (A5.2). Its earlier months are used only as trailing-vol history for
   the portfolio weights.
5. **Statistics per index × variant × segment** (paired 6-month block bootstrap, 20k, seed 0):
   T − D1 and VT − D1 on monthly CVaR5, CAGR and Sharpe; maxDD; and T vs the static exposure-matched D1 +
   cash mix (as #78). **Equal-risk portfolio** (A5.5): inverse trailing-36-month vol weights of each index's
   arm monthly returns (DAX taken from the A6 run, e263150), first portfolio month = 36 months after the first
   arm return. Portfolio Sharpe minus DAX-only Sharpe, for T and VT, with its CI and the N = 7 hurdle.
6. **"Promising" (A5.1's trigger to flag a TR-data purchase to Paul), fixed now:** the equal-risk T or VT
   portfolio beats DAX-only on Sharpe by more than the N = 7 noise hurdle (L), and that holds under (ii) at
   all three yields. Otherwise §4 is reported as "no diversification case" and nothing is flagged.

