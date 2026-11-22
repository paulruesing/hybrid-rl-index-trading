# Phase 1 Plan — risk-sized long base, trend filter, honest gates (pre-registration)

**Status:** PRE-REGISTRATION, written 2026-11-22 by trading-agent-02 before any Phase 1 code or result.
Plan only. Implements ADR-0013 (accepted and amended: long-overweight base, vol-targeted leverage,
**leverage 0 allowed**, approaches beyond the LSTM in scope). Extends `DATA_STRATEGY_PROPOSAL.md` §6.2 and
does not replace it. Any change after the first result must go into a dated **Amendment** section below
with a reason, following the #73 convention.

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
*(none yet)*
