# Meridian Local roadmap

## Full-suite checklist (plan/FULL_SUITE.md in meridian-os)
- [x] 1 End to end (CSV/JSON/SQLite sources, inference, object graph, agent answers, governance)
- [x] 2 Easy start (`meridian demo` with no keys, `meridian init`)
- [x] 3 Screen (meridian/web/index.html via `meridian serve`); TODO: check mobile layout and XSS safety
- [x] 4 Self-improving (learns from approvals/rejections)
- [x] 5 Self-healing (model chain; clear errors)
- [x] 6 Free AI chain with current free ids (two models per provider, each a fallback link)
- [x] 7 Private by default (samples withheld from hosted free tiers)
- [x] 8 Scheduled runs: `meridian watch` re-scans, reports drift, re-infers only on shape change, cron recipe in README (9/9)
- [x] 9 Docs

## Done
- `meridian watch`: nightly drift report (tables/columns/types/row swings), conditional re-inference that preserves reviews, `--fail-on-change`.
- Discovery, ontology inference (types, cross-system merges, links, actions) with confidence and rationale.
- Learns from reviews: decisions persist across re-scans, confidence recalibrates from past approvals/rejections.
- Table roles (entity/history/junction/lookup), small-integer key guard, soft-delete detection, composite keys and
  composite foreign keys, self-healing model chain (next provider on failure, offline heuristic last).
- Vendor fingerprints (meridian/vendors.py): Salesforce, QuickBooks, NetSuite exports recognized from marker columns; tables named from the vendor's vocabulary at 0.95 confidence; vendor-different tables (QuickBooks Bill vs Invoice) never merged.
- HubSpot and Xero fingerprints added (vendors.py, tested).
- `meridian dedupe`: fuzzy duplicate review queue (name + email/phone/postal/address evidence), decisions persist in resolve.json, thresholds adapt.
- Governance: roles, approvals before write-back, hash-chained audit log. Agent answers with citations.

## Next
0. Full suite is 9/9. Keep improving with the items below; also `watch` could post a summary to a webhook the user configures (opt-in).
1. Write-back for composite-keyed tables (connectors update by one key column today).
2. DONE (`meridian dedupe`, resolve.py): fuzzy name + evidence scoring, review queue, adaptive band. Next: let an approved `same` become an alias in the store on the next build (merge needs a person's approval, never automatic) and show the queue in the web UI.
3. More fingerprints (Dynamics, ServiceTitan-style field-service exports; HubSpot and Xero DONE); map vendor column names to property semantics too.
4. Cross-system merges for composite-keyed tables (today they rest on names and labels only).
5. DONE for naming (MERIDIAN_SWITCHBOARD_URL). Next: tool calling through Switchboard so the agent can use it too.

## Notes for next run
- Tests: `python -m pytest -q` (52 pass). Demo must stay at 7 types and 6 cross-system links: `python -m meridian demo`.
- Inference lives in meridian/ontology/inference.py; materialization in meridian/store.py; learning in meridian/learning.py.
- Public repo with GitHub CI on 3.11-3.13: check the run after pushing.
