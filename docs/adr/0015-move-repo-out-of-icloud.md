# ADR-0015: Move the repo (or at least the production checkout) out of iCloud Drive

- **Status:** Deferred (Paul, 2026-11-29). Stay in iCloud for now. Paul forces local sync of the whole folder
  (`find . -flags +dataless` = 0 on 2026-11-29). Revisit if eviction recurs.
- **Date:** 2026-11-22
- **Implementation state:** not implemented. The repo, LaunchAgents' working directory and `.git` are all
  under `~/Library/Mobile Documents/com~apple~CloudDocs/…`. Checked 2026-11-22.

## Context
The "keep downloaded" mitigation (ADR-0008) does not hold. 2,181 files are dataless despite root
pinning, including `input/`, source files and 592 `.git/objects` (#75b). Eviction was the cause of the
#62 crash loop (~34k restarts) and of the `OSError(11)` failures in #75. TCC also blocks launchd from
iCloud paths (CLAUDE.md). CLAUDE.md has named the durable fix since 2026-10-11 without a decision.

## Options
- **A. Move the whole repo** to a non-synced path (e.g. `~/dev/hybrid-rl-index-trading`). Sync across
  devices via GitHub (push regularly). Update the LaunchAgent paths and CLAUDE.md.
- **B. Keep the iCloud working copy for editing; run production from a separate non-iCloud clone**
  that pulls from GitHub or a local bare remote. Production only sees committed code.
- **C. Keep as is**, with stronger pinning (`brctl download` in a pre-run hook). This treats the symptom.
  Eviction of `.git/objects` stays possible.

## Recommendation
**B**, or A if Paul does not edit on other devices. B also gives a clean deploy boundary: production runs
a known commit, which is what trading-reviewer gates. Prerequisite either way: push the 90 unpushed
commits first (PROJECT_STATUS block 1), and keep `input/` secrets out of git (copy them manually). Add a
`pg_dump` backup, since Postgres is already outside iCloud (ADR-0007).

## Consequences
- Removes the eviction failure class and the TCC/launchd problem in one step.
- One-time cost of ~1–2 h. LaunchAgent plists and CLAUDE.md "Running" need path updates.
- Data directories (`data/`, ~GBs) must be copied or re-pointed. Under B, `data/` should live with the
  production clone, not in iCloud.

## Evidence
#10, #62, #75; ADR-0008; CLAUDE.md "Process supervision"; RESEARCH_ROADMAP.md infra track (2026-07-22).
