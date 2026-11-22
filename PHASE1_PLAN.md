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

