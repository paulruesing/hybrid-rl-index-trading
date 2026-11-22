# ADR-0008: Repo stays in iCloud Drive, with the "keep downloaded" mitigation

- **Status:** Accepted (backfilled 2026-11-22). **Proposed to be superseded by ADR-0015.**
- **Date:** 2026-07-28 (launchd/TCC problem found) to 2026-10-11 (eviction crash loop, #62); mitigation by pinning
- **Implementation state:** in production, and the **mitigation is failing**. The root carries
  `com.apple.fileprovider.pinned`, but 2,181 children are still `dataless`, including most of `input/`,
  28 `src/pipeline/*.py` files and 592 `.git/objects` (#75b). `ls -lO input/` on 2026-11-22 shows
  `compressed,dataless` for the API key, `chatbot.env` and `chromedriver`. Checked 2026-11-22.

## Context
The repo lives under `~/Library/Mobile Documents/com~apple~CloudDocs/…` so it syncs across Paul's
devices. Two consequences have been documented. First, TCC blocks launchd agents from iCloud paths unless
access is granted (CLAUDE.md, 2026-07-28). Second, "Optimize Storage" evicts files, and a launchd process
cannot re-materialise them: `OSError(11, 'Resource deadlock avoided')`. That caused about 34k restarts
(#62) and the failed runs in #75. iCloud resync once also re-populated 95 deleted contaminated checkpoints
(RESEARCH_ROADMAP infra section, 2026-07-22).

## Decision (as it stood)
Keep the repo in iCloud. Mitigate by pinning ("keep downloaded"), and by guarding against resync
contamination in code (`IMPLAUSIBLE_VAL_HR_THRESHOLD`, #10) rather than through directory hygiene.

## Consequences
- Two production outages (6 weeks, #62; 4 weeks, #75) trace at least partly to this.
- `.git` objects being evicted puts the only copy of 90 unpushed commits at risk.
- CLAUDE.md already names the durable fix ("move the repo out of iCloud Drive"). ADR-0015 proposes it.

## Evidence
#10, #62, #75; CLAUDE.md "Process supervision"; RESEARCH_ROADMAP.md infra track (2026-07-22 entries).
