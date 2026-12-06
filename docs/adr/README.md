# Architectural Decision Records (ADRs)

**Introduced 2026-11-22.** Before this, decisions lived in `RESEARCH_ROADMAP.md` ("Decisions Made",
"Decision Issues"), in `DATA_STRATEGY_PROPOSAL.md` §10, in agenda docs and in the Status column of
`FINDINGS_LEDGER.md`. ADR-0001 to ADR-0011 backfill the most load-bearing of those decisions, each with
its source. ADR-0012 to ADR-0015 were the decisions open with Paul on 2026-11-22. 0012–0014 were accepted the same day; 0016 was accepted and 0015 deferred on 2026-11-29.

## ADRs vs the findings ledger

| | `FINDINGS_LEDGER.md` | `docs/adr/` |
|---|---|---|
| holds | **empirical findings**: what was measured, with numbers | **decisions**: what we chose to do, and why |
| unit | one row per experiment or incident | one file per decision |
| changes | append-only; verdicts get corrected by new rows | status moves Proposed → Accepted → Superseded |
| cites | source data / writeups | ledger rows as evidence |

A finding does not become a decision until an ADR says so. An ADR without a ledger or doc citation in
*Evidence* is an opinion, not a decision. When a later finding undermines an accepted ADR, write a new
ADR that supersedes it rather than editing the old one silently.

## Convention

- **File name:** `NNNN-kebab-title.md`, numbered sequentially (`0001`, `0002`, …). Numbers are never reused.
- **Status:** `Proposed` (awaiting Paul) · `Accepted` · `Rejected` · `Superseded by ADR-NNNN`.
  Only Paul accepts or rejects a Proposed ADR. Sessions record his decision with date and channel
  (e.g. "Accepted 2026-11-23 by Paul via trading-chief").
- **Implementation state** (mandatory line, because of CLAUDE.md's "validated ≠ shipped" rule): one of
  `in production` · `in code, not production` · `research harness only` · `not implemented`, with the
  `grep`/`ls` check that proves it and the date checked.
- **Backfilled ADRs** carry the original decision date, not the backfill date.

## Template

```markdown
# ADR-NNNN: <decision in a few words>

- **Status:** Proposed | Accepted (YYYY-MM-DD, by whom) | Superseded by ADR-NNNN
- **Date:** YYYY-MM-DD (date of the decision)
- **Implementation state:** <state> — checked YYYY-MM-DD via `<command>`

## Context
What forced the decision; constraints.

## Decision
What we do. For Proposed ADRs: the options (A/B/C), then the recommendation.

## Consequences
What becomes easier or harder, what this rules out, and what would make us revisit.

## Evidence
Ledger rows (#NN) and doc sections this rests on.
```

## Index

| ADR | Title | Status | Implementation state |
|---|---|---|---|
| [0001](0001-manual-agent-before-rl.md) | Manual threshold agent before RL; RL training gated | Accepted | in production (no RL) |
| [0002](0002-pure-dax-index-target.md) | Train and trade on the pure DAX index, not the ETF proxy | Accepted | in production |
| [0003](0003-dukascopy-primary-hourly-feed.md) | Dukascopy as the primary hourly feed, yfinance as fallback | Accepted | in code; loaded in production, not yet exercised |
| [0004](0004-asof-daily-close-cd-from-1987.md) | c/d on an as-of daily-close series from 1987 | Accepted (research) | in code, not production |
| [0005](0005-nested-checkpoint-selection.md) | Nested checkpoint selection in walk-forward evaluation | Accepted | research harness only (by design) |
| [0006](0006-returns-dropout0-predictor-config.md) | Predictor config `returns` / `dropout=0` | Accepted | in production |
| [0007](0007-local-postgres-price-store.md) | Local Postgres price store over a cloud DB | Accepted | in production |
| [0008](0008-repo-stays-in-icloud.md) | Repo stays in iCloud Drive, with the "keep downloaded" mitigation | Accepted (0015 deferred) | in production, mitigation failing |
| [0009](0009-drop-synthetic-a-presets.md) | Drop the synthetic 15-min a-presets | Accepted | in production |
| [0010](0010-equal-risk-preregistered-evaluation.md) | Pre-registered evaluation against equal-risk baselines | Accepted (in practice) | research harness only |
| [0011](0011-no-backbone-growth.md) | No backbone growth or new architecture family for direction | Accepted | n/a (a "don't") |
| [0012](0012-pause-or-disclaim-live-recommendations.md) | Pause or disclaim live recommendations | Accepted (B: DEVELOPMENT flag) | not implemented (agent-01) |
| [0013](0013-approve-data-strategy-phase-0-1.md) | Approve DATA_STRATEGY Phase 0 remainder + Phase 1 (vol-targeted long base) | Accepted (amended: leverage 0 allowed, momentum in scope) | not implemented |
| [0014](0014-exposure-cap-in-production.md) | Per-direction exposure cap 2.0 in production | Accepted (cap 2.0) | in code (opt-in, off) |
| [0015](0015-move-repo-out-of-icloud.md) | Move the repo out of iCloud Drive | Deferred (2026-11-29) | not implemented; forced local sync instead |
| [0016](0016-production-sizing-after-phase1.md) | Production sizing after Phase 1 (D4_cap dominated by 1× B&H) | Accepted (2026-11-29): 1× long + LSTM as research signal | in progress |
| [0017](0017-phase2-scope.md) | Phase 2 scope: multi-index 1× base (A) + new-information overlays (B) | Accepted (A + staged B) | run done: A not confirmed, B stopped at B0; production unchanged |
| [0018](0018-research-direction-after-phase2.md) | Research direction after Phase 2 | Superseded by 0020 (2026-12-06) | n/a (folded into 0020) |
| [0019](0019-c-presets-skill.md) | Do the c presets carry skill; what to do with them | Accepted (2026-12-06): B, drop c at a dated cutover | merged to main 2026-12-06 (R24 PASS); live after the next production restart |
| [0020](0020-phase3-strategy-concept.md) | Phase 3 strategy concept: right-to-play bar, ETF base first, one TOM timing test (odds ≈10–20%), VDAX forward log | Proposed | not implemented |

## CLAUDE.md pointer (applied by trading-chief 2026-11-22)

Applied by trading-chief in `ed05008`, at the end of `CLAUDE.md`'s "Research & decision documentation
discipline" section. The session that created this directory drafted it but did not edit `CLAUDE.md`. Text:

> - **Decisions are recorded as ADRs in `docs/adr/`** (convention and index in `docs/adr/README.md`). The
>   ledger holds *findings*, ADRs hold *decisions*. Before re-opening a design question, check the ADR
>   index. A question answered by an `Accepted` ADR is closed unless new evidence justifies a superseding
>   ADR. When a session surfaces a decision for Paul, write it as a `Proposed` ADR with options and a
>   recommendation, so he can accept or reject it by number. Every ADR carries an *Implementation state*
>   line verified by `grep`/`ls`, never copied from another doc.
