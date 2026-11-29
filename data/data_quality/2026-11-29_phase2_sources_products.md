# Phase 2 data sources (P2-D3) and products (P2-D5), 2026-11-29

Source: two research subagents of trading-agent-02 (free web sources only, no logins). VERIFIED means a primary page or
file was fetched. Raw downloads stayed in the session scratchpad and were not committed.

## P2-D3: total return and implied vol

**No free daily FTSE 100 TR or Nikkei 225 TR exists from ≤ 1988.**
- FTSE Russell needs a subscription.
- Nikkei's TR CSV endpoints only reach back to 2016 (monthly) and 2023 (daily). Their terms forbid circulating the data.
- MSCI NETR/GRTR via the app2.msci.com JSON API only starts 2000-12-29, and the ToU forbid "populating a database", so
  it is **not stored**.
- Stooq serves a proof-of-work challenge, which was not circumvented.

**Adopted TR method for FTSE/N225 (to be confirmed by trading-reviewer):**
- TR = price index + the country's monthly dividend return.
- The dividend return is French Data Library (value-weight, local currency, "Not Reqd") with-dividend minus
  without-dividend, 1975-01 → 2025-12, stored as `aux_daily` `fr_{uk,japan,germany}_{wdiv,xdiv}_m`.
- It is broad-market, not index-specific. Months after 2025-12 use the trailing-12-month mean (declared).

Implied dividend return in % p.a. by decade, compared with PHASE1_PLAN A5.1's assumed constant y:

| Country | 1980s | 1990s | 2000s | 2010s | 2020s | A5.1 y |
|---|---|---|---|---|---|---|
| UK | 4.96 | 3.84 | 3.34 | 3.94 | 3.64 | FTSE 3.6 |
| Japan | 1.14 | **0.84** | **1.18** | 2.16 | 2.40 | N225 1.7 |
| Germany | 4.08 | 2.76 | 2.50 | 2.79 | 2.91 | (DAX is a TR index) |

The assumed Nikkei 1.7% overstates 1990–2009 dividends by ~0.5–0.9 pp/yr. It stays inside #80's y ± 1 sensitivity, but
it was optimistic for Japan in H0/H1.

Implied-vol series, stored for sensitivity use only:
- **VSTOXX** (STOXX `h_v2tx.txt`, 1999-01-04+) and **VDAX-NEW** (`h_v1x.txt`, 2005-02-01+) are VERIFIED and stored as
  `v2tx_stoxx` and `v1x_stoxx` (STOXX copyright, local Postgres only).
- The old VDAX from 1992 was not found.
- Nikkei VI is only available from 2016 (monthly).

## P2-D5: products (VERIFIED on justETF and in wikifolio's Investment_Universe.de.xlsx unless marked)

| Index | 1× ETF (Xetra, Acc) | ISIN / ticker | TER | EUR-hedged class |
|---|---|---|---|---|
| DAX | Xtrackers DAX 1C | LU0274211480 / DBXD | 0.09% | n/a |
| S&P 500 | iShares Core S&P 500 | IE00B5BMR087 / SXR8 | 0.07% | IE00B3ZW0K18 / IBCF 0.20% |
| FTSE 100 | iShares Core FTSE 100 | IE00B53HP851 / SXRW | 0.07% | none found (UNVERIFIED) |
| Nikkei 225 | Xtrackers Nikkei 225 1C | LU2196470426 / XNKY | 0.09% | LU1875395870 / XDJE 0.19% (Dist) |
| EURO STOXX 50 (sens.) | iShares Core EURO STOXX 50 | IE00B53L3W79 / **SXRT** | 0.10% | n/a |
| Nasdaq-100 (sens.) | Xtrackers Nasdaq 100 1C | IE00BMFKG444 / XNAS | 0.20% | IE00BYVQ9F29 / NQSE 0.33% |
| MSCI World (W) | iShares Core MSCI World | IE00B4L5Y983 / EUNL | 0.20% | IE00BKBF6H24 / IWLE 0.30% |

Correction to PHASE2_PLAN §8: EXW1 is the *distributing* DE-domiciled EURO STOXX 50 fund; the accumulating one is SXRT.

**Spreads:** no per-ETF figure was VERIFIED. The Xetra-wide average is ~3.9 bp (secondary source, UNVERIFIED). The plan's
5 bp half-spread placeholder is conservative for S&P/DAX/World, and possibly low for FTSE/Nikkei (10–20 bp, unverified).

**KOs:**
- The wikifolio universe holds index KOs from SG, Vontobel and HSBC on DAX, NDX, S&P, SX5E, Nikkei (SG, Vontobel) and
  FTSE (SG, Vontobel).
- Every Vontobel turbo checked has **`financingSpread` 0.04 (4% p.a.)** and **`isQuanto` false**. Checked: S&P
  DE000VH4GWW2, Nikkei DE000VD0BJ52 / DE000VG68874, FTSE DE000BD5VCL1, DAX DE000VV7LHH9.
- **No live quanto index turbo was found.** SG and HSBC financing terms are UNVERIFIED.
- Implication: the plan's 2.5% financing spread for exposure above 1 is **optimistic vs Vontobel's 4%**. Foreign KOs
  carry FX risk, as an unhedged ETF does.

**wikifolio (VERIFIED, help.wikifolio.com articles 102 and 27):**
- German-language wikifolios may hold ETFs, funds and leverage products, including foreign-index KOs.
- **The investment universe is fixed at certificate issuance and cannot be changed later.**
- The certificate fee is **0.95% p.a.** on all assets, cash included. The performance fee is 5–30% above a
  calendar-year high-watermark.
- The fee hits D1 and every basket arm alike, so it does not change any paired comparison. Absolute CAGRs must state
  whether it is included.
