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
- **Self-healing models:** with several keys set, a model that fails (rate limit, outage, bad key) hands over to
  the next one instead of dropping the session to offline mode.

## Known limits (from the design review in the Meridian plan)

Real ERPs bring composite keys that can still make link inference over-confident. History,
junction and lookup tables and small integer IDs are now handled. Soft deletes are detected. Next on the roadmap: composite keys, probabilistic entity resolution, and vendor fingerprints for common ERP and project-management products. Write-back is single-record
and single-system by design.

## Editions

Community (this repo) is free and open source. Pro adds vendor-fingerprint packs, entity resolution, a metrics
layer and scheduled briefs (license key).

Part of the Meridian studio; built and maintained by Meridian's agent team, with every change reviewed.
