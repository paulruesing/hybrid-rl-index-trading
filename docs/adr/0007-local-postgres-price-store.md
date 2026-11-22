# ADR-0007: Local Postgres price store instead of a cloud database

- **Status:** Accepted (backfilled 2026-11-22; Paul asked for SQL "for scalability", originally suggesting Supabase, #36)
- **Date:** 2026-07-28 (write path), 2026-08-04 (read path, #45), 2026-08-06 (all 7 series, #48)
- **Implementation state:** in production. `use_sql_price_store=True` in `src/workflow.py`, and
  `price_db.read_series` in `preprocessing.py:818`. The CSV snapshot remains as an automatic fallback.
  Checked 2026-11-22.

## Context
Each `update_interpolated_data()` wrote a complete new CSV snapshot with no de-duplication (~300 MB and
growing). The largest resolution is ~160k rows, which does not need a hosted DB.

## Decision
Local PostgreSQL 16 (Homebrew service), database `hybrid_rl_trading`, with idempotent upserts for
4 price + 3 volume series. Reads come from Postgres, with CSV fallback if the DB is unreachable or empty.
Connection via `input/postgres.env`.

## Consequences
- No cloud cost, latency or credentials. Price data stays on the machine.
- Supabase stays a straightforward later swap (it is managed Postgres).
- One more local service that must be running. The DB lives outside iCloud, so it is not affected by
  eviction, but it is also not backed up by iCloud. Add a `pg_dump` to any backup plan.

## Evidence
#36, #45, #48; RESEARCH_ROADMAP.md "Local Postgres price store" (2026-07-28); CLAUDE.md "Data Pipeline".
