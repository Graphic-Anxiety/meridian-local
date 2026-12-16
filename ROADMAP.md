# Meridian Local roadmap

## Full-suite checklist (plan/FULL_SUITE.md in meridian-os)
- [x] 1 End to end (CSV/JSON/SQLite sources, inference, object graph, agent answers, governance)
- [x] 2 Easy start (`meridian demo` with no keys, `meridian init`)
- [x] 3 Screen (meridian/web/index.html via `meridian serve`); TODO: check mobile layout and XSS safety
- [x] 4 Self-improving (learns from approvals/rejections)
- [x] 5 Self-healing (model chain; clear errors)
- [ ] 6 Free AI chain uses current free ids and sets aside retired models (OPENAI_COMPAT list may be stale)
- [x] 7 Private by default (samples withheld from hosted free tiers)
- [ ] 8 Scheduled runs: add a cron recipe / `meridian watch` to re-scan sources and report changes
- [x] 9 Docs

## Done
- Discovery, ontology inference (types, cross-system merges, links, actions) with confidence and rationale.
- Learns from reviews: decisions persist across re-scans, confidence recalibrates from past approvals/rejections.
- Table roles (entity/history/junction/lookup), small-integer key guard, soft-delete detection, composite keys and
  composite foreign keys, self-healing model chain (next provider on failure, offline heuristic last).
- Vendor fingerprints (meridian/vendors.py): Salesforce, QuickBooks, NetSuite exports recognized from marker columns; tables named from the vendor's vocabulary at 0.95 confidence; vendor-different tables (QuickBooks Bill vs Invoice) never merged.
- Governance: roles, approvals before write-back, hash-chained audit log. Agent answers with citations.

## Next
1. Write-back for composite-keyed tables (connectors update by one key column today).
2. Probabilistic entity resolution: fuzzy name + address matching with a review queue for borderline pairs.
3. More fingerprints (HubSpot, Xero, Dynamics, ServiceTitan-style field-service exports); map vendor column names to property semantics too.
4. Cross-system merges for composite-keyed tables (today they rest on names and labels only).
5. Optional Switchboard backend for the agent (free-first routing, shared learning).

## Notes for next run
- Tests: `python -m pytest -q` (39 pass). Demo must stay at 7 types and 6 cross-system links: `python -m meridian demo`.
- Inference lives in meridian/ontology/inference.py; materialization in meridian/store.py; learning in meridian/learning.py.
- Public repo with GitHub CI on 3.11-3.13: check the run after pushing.
