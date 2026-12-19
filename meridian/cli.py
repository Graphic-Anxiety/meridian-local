"""Command-line interface: python -m meridian <command>."""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from typing import Any, Sequence

from .governance import GovernanceError
from .pipeline import DEFAULT_APPROVE_THRESHOLD, Meridian

WIDTH = 100


# ------------------------------------------------------------------ printing
def table(rows: list[dict[str, Any]], cols: list[str], widths: dict[str, int] | None = None) -> str:
    widths = widths or {}
    w = {c: min(widths.get(c, 60), max(len(c), *(len(_fmt(r.get(c))) for r in rows))) if rows else len(c) for c in cols}
    line = "+".join("-" * (w[c] + 2) for c in cols)
    out = ["+" + line + "+", "| " + " | ".join(c.upper().ljust(w[c]) for c in cols) + " |", "+" + line + "+"]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c))[: w[c]].ljust(w[c]) for c in cols) + " |")
    out.append("+" + line + "+")
    return "\n".join(out)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    return "" if v is None else str(v)


def banner(title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(f"  {title}")
    print("=" * WIDTH)


def wrap(text: str, indent: str = "  ") -> str:
    out = []
    for line in text.splitlines():
        sub = indent + ("  " if line.startswith("  ") else "")
        out.append(textwrap.fill(line, WIDTH, initial_indent=indent, subsequent_indent=sub + "  ") if line.strip() else "")
    return "\n".join(out)


def print_answer(ans: Any) -> None:
    print(wrap(ans.answer))
    print(f"\n  [{ans.planner} planner | intent={ans.intent} | {len(ans.citations)} cited objects | "
          f"{len(ans.proposed_actions)} proposed action(s) | tools: {', '.join(dict.fromkeys(s['tool'] for s in ans.steps))}]")


def print_summary(m: Meridian) -> None:
    rows = m.ontology.summary_rows()
    print(table(rows, ["kind", "element", "detail", "confidence", "status"], {"detail": 52, "element": 34}))


# ------------------------------------------------------------------ commands
def cmd_init(m: Meridian, a: argparse.Namespace) -> None:
    counts = m.init(seed=a.seed)
    print(f"Generated Northwind Field Services in {m.ws.home}")
    print(table([{"table": k, "rows": v} for k, v in counts.items()], ["table", "rows"]))


def cmd_discover(m: Meridian, a: argparse.Namespace) -> None:
    p = m.discover()
    rows = []
    for t in p.tables():
        rows.append({"source": t.source, "table": t.table, "rows": t.row_count,
                     "columns": ", ".join(f"{c.name}:{c.semantic_type}" for c in t.columns)})
    print(table(rows, ["source", "table", "rows", "columns"], {"columns": 70}))
    print(f"Profile written to {m.ws.profile_file}")


def cmd_infer(m: Meridian, a: argparse.Namespace) -> None:
    m.infer()
    print_summary(m)
    l = m.last_learning
    if any(l.values()):
        print(f"Learned from your reviews: kept {l['kept_approved']} approved and {l['kept_rejected']} rejected "
              f"decision(s), recalibrated {l['recalibrated']} new finding(s)")
    print(f"Ontology written to {m.ws.ontology_file} (generator: {m.ontology.generator})")


def cmd_approve(m: Meridian, a: argparse.Namespace) -> None:
    if a.element:
        for e in a.element:
            m.set_status(e, "rejected" if a.reject else "approved")
            print(f"{e} -> {'rejected' if a.reject else 'approved'}")
    else:
        n = m.approve_above(a.threshold)
        print(f"Approved {n} element(s) with confidence >= {a.threshold}")
    print_summary(m)


def cmd_build(m: Meridian, a: argparse.Namespace) -> None:
    r = m.build()
    print(table([{"type": k, "objects": v} for k, v in r["types"].items()], ["type", "objects"]))
    print(table([{"link": k, **v} for k, v in r["links"].items()], ["link", "edges", "dangling"]))
    for t, res in r["resolution"].items():
        print(f"Entity resolution {t}: {json.dumps(res)}")
    print(f"Built {r['objects']} objects / {r['edges']} links into {m.ws.db_file}")


def cmd_ask(m: Meridian, a: argparse.Namespace) -> None:
    if not m.is_built():
        m.bootstrap()
    ans = m.ask(" ".join(a.question))
    if a.json:
        print(ans.model_dump_json(indent=2))
    else:
        print_answer(ans)


def cmd_actions(m: Meridian, a: argparse.Namespace) -> None:
    gov = m.governance()
    try:
        if a.op == "list":
            rows = [{"id": x["id"], "action": x["action_type"], "status": x["status"],
                     "params": ", ".join(f"{k}={v}" for k, v in x["params"].items()), "by": x["proposed_by"]}
                    for x in gov.list(a.status)]
            print(table(rows, ["id", "action", "status", "params", "by"], {"params": 60}))
        elif a.op == "approve":
            x = gov.approve(a.id, a.actor, a.role)
            if not a.no_execute:
                x = gov.execute(a.id, a.actor, a.role)
            print(json.dumps(x, indent=2, default=str))
        elif a.op == "reject":
            print(json.dumps(gov.reject(a.id, a.actor, a.role, a.note), indent=2, default=str))
    except GovernanceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)


def cmd_audit(m: Meridian, a: argparse.Namespace) -> None:
    gov = m.governance()
    rows = [{"seq": r["seq"], "ts": r["ts"], "actor": r["actor"], "role": r["role"], "event": r["event"],
             "entity": r["entity"]} for r in reversed(gov.audit_log(a.limit))]
    print(table(rows, ["seq", "ts", "actor", "role", "event", "entity"]))
    print(f"hash chain intact: {gov.verify_audit_chain()}")


def cmd_serve(m: Meridian, a: argparse.Namespace) -> None:
    import uvicorn

    from .api import create_app

    m.bootstrap()
    print(f"Meridian UI on http://{a.host}:{a.port}  (workspace {m.ws.home})")
    uvicorn.run(create_app(m), host=a.host, port=a.port, log_level="warning")


DEMO_QUESTIONS = [
    "Which customers are at risk of churning?",
    "Which high priority tickets are unassigned?",
    "What parts do we need to reorder?",
    "Show overdue invoices over $10k",
    "Summarize account Granite Manufacturing",
]


def cmd_demo(m: Meridian, a: argparse.Namespace) -> None:
    banner("MERIDIAN  |  automated ontology + governed AI agent  |  end-to-end demo")
    print(f"  workspace: {m.ws.home}\n  LLM backend: {m.llm.name}"
          + ("" if m.llm.name != "heuristic" else " (offline deterministic fallback; set ANTHROPIC_API_KEY to use Claude)"))

    banner("1. INIT - generate 'Northwind Field Services' across 3 messy systems")
    counts = m.init(seed=a.seed)
    print(table([{"system": s, "table": t, "rows": counts[t]} for s, t in
                 [("crm (sqlite)", "accounts"), ("crm (sqlite)", "contacts"), ("crm (sqlite)", "opportunities"),
                  ("erp (csv)", "customers"), ("erp (csv)", "invoices"), ("erp (csv)", "inventory"),
                  ("ticketing (json api, writable)", "tickets"), ("ticketing (json api, writable)", "technicians")]],
                ["system", "table", "rows"]))

    banner("2. DISCOVER - profile every column")
    p = m.discover()
    print(table([{"table": f"{t.source}.{t.table}", "columns": ", ".join(f"{c.name}:{c.semantic_type}" for c in t.columns)}
                 for t in p.tables()], ["table", "columns"], {"columns": 80}))

    banner("3. INFER - ontology (object types, links, actions) with confidence")
    onto = m.infer()
    print_summary(m)
    cust = onto.type("Customer")
    if cust and cust.merge_evidence:
        print(wrap("Why Customer is one type: " + cust.merge_evidence[0]["rationale"]))
    tl = next((l for l in onto.link_types if l.via.column == "account_ref"), None)
    if tl:
        print(wrap(f"Why {tl.source_type}.{tl.name} -> {tl.target_type}: {tl.rationale}"))

    banner(f"4. REVIEW - auto-approve elements with confidence >= {a.threshold}")
    n = m.approve_above(a.threshold)
    left = [e for e in m.ontology.elements() if e.status.value == "proposed"]
    print(f"  approved {n} element(s); {len(left)} left for human review:")
    for e in left[:8]:
        print(f"    - {e.id} ({e.confidence:.2f}): {e.rationale[:110]}")

    banner("5. BUILD - materialize the unified object graph with entity resolution")
    r = m.build()
    print(table([{"type": k, "objects": v} for k, v in r["types"].items()], ["type", "objects"]))
    print(table([{"link": k, **v} for k, v in r["links"].items()], ["link", "edges", "dangling"]))
    for t, res in r["resolution"].items():
        print(f"  {t}: {res['objects']} objects, {res['multi_source']} carry CRM+ERP data "
              f"({res['matched_by_key']} by key, {res['matched_by_name']} by name, {res['unmatched_new']} ERP-only)")
        for nm in res["name_matches"]:
            print(f"    name match: {nm}")

    banner("6. ASK - the agent answers with cited objects and proposes actions")
    proposals: list[dict[str, Any]] = []
    for q in DEMO_QUESTIONS:
        print(f"\n>>> {q}\n")
        ans = m.ask(q)
        print_answer(ans)
        proposals += ans.proposed_actions

    banner("7. GOVERN - human approval, write-back, re-sync")
    gov = m.governance()
    queue = gov.list("proposed")
    print(f"  {len(queue)} action(s) waiting in the approval queue (nothing has been written to any source yet)")
    if queue:
        first = proposals[0]["id"] if proposals else None
        target = next((x for x in queue if x["id"] == first), queue[0])
        print(f"\n  Selected {target['id']}: {target['action_type']} {target['params']}")
        for ch in target["prechecks"]:
            print(f"    precheck [{'ok' if ch['ok'] else 'FAIL'}{'' if ch['blocking'] else ', advisory'}] {ch['description']} - {ch['detail']}")
        try:
            gov.approve(target["id"], "pat.viewer", "viewer")
        except GovernanceError as exc:
            print(f"\n  viewer 'pat.viewer' tries to approve -> DENIED: {exc}")
        gov.approve(target["id"], "dana.ops", "operator", note="Approved in demo")
        print("  operator 'dana.ops' approves -> approved")
        done = gov.execute(target["id"], "dana.ops", "operator")
        res = done["result"]
        w = res["write"]
        print(f"  executed -> {w['operation']} {w['system']}.{w['table']} where {w['key_column']}={w['key']!r} set {w['values']}")
        before, after = res["before"] or {}, res["after"] or {}
        changed = {k: f"{before.get(k)!r} -> {after.get(k)!r}" for k in after if before.get(k) != after.get(k)}
        print(f"  source row diff: {changed}")
        obj = m.store().traverse(res["object_id"], "technician")
        print(f"  re-synced object graph: {res['object_id']} --technician--> "
              + (f"{obj[0]['id']} ({obj[0]['title']})" if obj else "(none)"))
        other = next((x for x in gov.list("proposed")), None)
        if other:
            print(f"  {other['id']} is still 'proposed' -> it has NOT been executed (no approval, no write)")

    banner("8. AUDIT - append-only, hash-chained log")
    rows = [{"seq": r["seq"], "actor": r["actor"], "role": r["role"], "event": r["event"], "entity": r["entity"]}
            for r in reversed(gov.audit_log(400))]
    shown = [x for x in rows if x["event"] != "action.proposed"]
    print(f"  {len(rows)} audit entries ({len(rows) - len(shown)} proposals); non-proposal events:")
    print(table(shown, ["seq", "actor", "role", "event", "entity"]))
    print(f"  hash chain intact: {gov.verify_audit_chain()}")
    banner("DONE  -  run `python -m meridian serve` and open http://127.0.0.1:8000")


def cmd_watch(m: Meridian, a: argparse.Namespace) -> None:
    from . import watch
    report = watch.run(m, force=a.reinfer)
    print(json.dumps(report, indent=2) if a.json else watch.render(report))
    if a.fail_on_change and report["shape_changed"]:
        sys.exit(2)                                  # lets cron / CI flag a drifted source


def cmd_dedupe(m: Meridian, a: argparse.Namespace) -> None:
    from . import resolve
    dec = resolve.Decisions(m.ws.home / "resolve.json")
    for flag, label in ((a.same, "same"), (a.different, "different")):
        if flag:
            rows = {r["pair"]: r for r in resolve.find(m.store(), dec)}
            if flag not in rows:
                sys.exit(f"dedupe: pair {flag!r} is not in the queue (already answered, or no longer a candidate)")
            dec.set(flag, label, rows[flag]["score"])
            print(f"dedupe: recorded {label}: {flag} (nothing is merged or written back)")
            return
    rows = resolve.find(m.store(), dec, a.type)
    print(json.dumps(rows, indent=2) if a.json else resolve.render(rows, a.limit))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="meridian", description="Meridian - automated ontology + governed AI agent")
    ap.add_argument("--home", default=None, help="workspace directory (default: $MERIDIAN_HOME or ./workspace)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init", help="generate mock source systems")
    s.add_argument("--seed", type=int, default=42)
    sub.add_parser("discover", help="profile all sources")
    sub.add_parser("infer", help="infer ontology -> ontology.yaml")
    s = sub.add_parser("approve", help="review ontology elements")
    s.add_argument("--threshold", type=float, default=DEFAULT_APPROVE_THRESHOLD)
    s.add_argument("--element", nargs="*", help="element ids, e.g. link:Ticket.part")
    s.add_argument("--reject", action="store_true")
    sub.add_parser("build", help="materialize the object graph")
    s = sub.add_parser("ask", help="ask the agent a question")
    s.add_argument("question", nargs="+")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("actions", help="approval queue")
    s.add_argument("op", choices=["list", "approve", "reject"])
    s.add_argument("id", nargs="?")
    s.add_argument("--status")
    s.add_argument("--actor", default="cli.user")
    s.add_argument("--role", default="operator", choices=["viewer", "operator", "admin"])
    s.add_argument("--note", default="")
    s.add_argument("--no-execute", action="store_true")
    s = sub.add_parser("audit", help="show audit log")
    s.add_argument("--limit", type=int, default=50)
    s = sub.add_parser("serve", help="run the API + web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s = sub.add_parser("watch", help="re-scan sources, report what changed, re-infer only if the shape changed")
    s.add_argument("--json", action="store_true")
    s.add_argument("--reinfer", action="store_true", help="re-infer even when nothing changed")
    s.add_argument("--fail-on-change", action="store_true", help="exit 2 if tables/columns changed (for cron/CI)")
    s = sub.add_parser("dedupe", help="find near-duplicate records and review them (nothing is merged automatically)")
    s.add_argument("--type")
    s.add_argument("--same", metavar="PAIR_ID")
    s.add_argument("--different", metavar="PAIR_ID")
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("demo", help="run the whole pipeline end to end")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--threshold", type=float, default=DEFAULT_APPROVE_THRESHOLD)
    return ap


COMMANDS = {"init": cmd_init, "discover": cmd_discover, "infer": cmd_infer, "approve": cmd_approve, "build": cmd_build,
            "ask": cmd_ask, "actions": cmd_actions, "audit": cmd_audit, "serve": cmd_serve, "watch": cmd_watch, "dedupe": cmd_dedupe, "demo": cmd_demo}


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    m = Meridian(args.home)
    COMMANDS[args.cmd](m, args)


if __name__ == "__main__":
    main()
