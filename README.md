# Meridian Local

Point it at your company's messy systems (SQLite, CSV exports, JSON/REST). Meridian works out the business data
model on its own: object types, keys, which tables in different systems are the same thing, and how they link.
Each finding comes with a confidence score and a plain-English reason. You approve it in minutes, then ask questions
and get answers that cite the exact records. Any change it suggests waits for a person to approve it, and every step
is in a tamper-evident audit log.

It runs **entirely on your machine**. Pick any model:

| Setting | Model | Your data |
| --- | --- | --- |
| nothing set | built-in offline mode | never leaves your machine |
| `MERIDIAN_LLM_BASE_URL=http://localhost:11434/v1` | a local Ollama model | never leaves your machine |
| `MERIDIAN_SWITCHBOARD_URL=http://127.0.0.1:8787/v1` | Switchboard's free-first routing (`switchboard serve`) | row values withheld; naming only, the agent falls through |
| `OPENROUTER_API_KEY` | free DeepSeek via OpenRouter | column names only; row values are withheld because free tiers may log prompts (`MERIDIAN_ALLOW_SAMPLES=1` to allow) |
| `GROQ_API_KEY` or `GEMINI_API_KEY` | free tiers | same as above |
| `ANTHROPIC_API_KEY` | Claude | sent under your Anthropic account terms |

```sh
pip install -e .
meridian demo        # end to end on "Northwind Field Services": 3 systems, 7 types, 6 cross-system links
meridian serve       # web UI at http://127.0.0.1:8000
```

## What it does today

- **Discovery:** profiles every column (types, keys, uniqueness, emails, money, dates, status enums).
- **Inference:** merges the same entity across systems (CRM accounts + ERP customers, even with different key
  formats), infers links by value containment and naming, and generates typed actions from writable sources.
- **Agent:** answers questions like "which customers are at risk of churning?" with citations, and proposes
  actions without executing them.
- **Governance:** roles, approval before any write-back, preconditions re-checked at approval, hash-chained audit log.
- **Learns from your reviews:** each approve or reject is remembered. Your decisions survive re-scans, and rejected
  findings are not proposed again. After a handful of reviews, confidence for new findings is recalibrated to
  match your judgment. This runs locally; see `meridian/learning.py`.
- **Table roles:** history, junction and lookup tables are recognized and never merged as if they were business
  objects. Links to small 1..N integer keys need a name match too, because value overlap alone proves little there.
- **Soft deletes:** rows a system only *marks* deleted (`is_deleted`, `deleted_at`, a "Void" status) are left out
  of the object graph, and the build report says how many. "Inactive" or "Cancelled" count as real states, not
  deletions.
- **Composite keys:** when no single column is a key, Meridian finds the smallest unique column combination
  (`order_id + line_no`, `company + invoice_no`), with confidence and a reason, and builds collision-free object
  keys from it. Links whose foreign key is a column pair (shipments to order lines) are inferred by matching
  whole tuples, not each column on its own. Composite-keyed tables are read-only for now.
- **Self-healing models:** with several keys set, a model that fails (rate limit, outage, bad key) hands over to
  the next one instead of dropping the session to offline mode.

## Keep it current (scheduled runs)
`python -m meridian dedupe` finds near-duplicate records the build did not merge ("Acme Industrial" / "Acme Industries",
"Jon" / "John") using name similarity plus corroborating email, phone, postal code and address. Likely pairs and
borderline pairs are listed for review; answer with `--same PAIR_ID` or `--different PAIR_ID`. Nothing is merged or
written back automatically, answers are remembered in `resolve.json`, and the review band tightens or loosens as you
answer. Only name-like types are checked (not invoices or tickets). No model calls.

`python -m meridian watch` re-scans every source and prints what changed since last time (new or missing tables
and columns, type changes, big row-count swings). It re-infers the ontology only when the shape changed, keeps every
review decision you already made, and never builds or writes back by itself: new elements wait as "proposed" for
`meridian approve`. Add `--fail-on-change` (exit code 2) to make cron or CI flag a drifted source, `--json` for
machines. Each scan is appended to `watch_log.jsonl` in the workspace.

    # every night at 02:10
    10 2 * * *  cd /path/to/project && python -m meridian watch --fail-on-change

## Known limits (from the design review in the Meridian plan)

History, junction and lookup tables, small integer IDs, soft deletes and composite keys are now handled.
Composite keys are searched up to 3 columns and only when no single column is unique, so a key that is unique in
today's sample but not by design can be picked (shown with its confidence for review). A composite-keyed table
shares no key overlap with a single-keyed one in another system, so such merges rest on names and labels alone.
Composite-keyed tables get no write-back actions.
Next on the roadmap: probabilistic entity resolution and vendor fingerprints for common ERP and project-management
products. Write-back is single-record and single-system by design.

## Editions

Community (this repo) is free and open source. Pro adds vendor-fingerprint packs, entity resolution, a metrics
layer and scheduled briefs (license key).

Part of the Meridian studio; built and maintained by Meridian's agent team, with every change reviewed.
