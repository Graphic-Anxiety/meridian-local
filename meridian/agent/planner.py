"""The agent planner.

* With an LLM backend: the model plans tool calls (tool use) over the ontology.
* Offline: an intent router picks a deterministic plan of tool calls.

Either way the answer is grounded: every object mentioned is cited by id and
verified to exist, and write-back is only ever *proposed* to the approval queue.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from ..llm import LLMBackend, get_llm
from ..utils import fmt_money
from .tools import TOOL_SPECS, AgentTools

ID_RE = re.compile(r"\b([A-Z][A-Za-z]+):([A-Za-z0-9_.\-]+)")


class Citation(BaseModel):
    id: str
    type: str
    title: str


class AgentAnswer(BaseModel):
    question: str
    intent: str
    planner: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    proposed_actions: list[dict[str, Any]] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)


INTENTS: list[tuple[str, list[str]]] = [
    ("unassigned_high_priority", [r"unassigned", r"no technician", r"not assigned", r"assign"]),
    ("churn_risk", [r"churn", r"at[- ]risk", r"risk of (leaving|losing)"]),
    ("reorder_parts", [r"reorder", r"restock", r"low stock", r"stock ?out", r"parts? .*need"]),
    ("overdue_invoices", [r"overdue", r"past due", r"late invoices?", r"unpaid"]),
    ("summarize_account", [r"summari[sz]e", r"tell me about", r"overview of", r"profile of", r"what do we know about"]),
]


def detect_intent(question: str) -> str:
    q = question.lower()
    for intent, pats in INTENTS:
        if any(re.search(p, q) for p in pats):
            return intent
    return "search"


def parse_amount(question: str) -> float:
    m = re.search(r"\$?\s*([\d,.]+)\s*(k|m|thousand|million)?\b", question.lower().replace("over ", " ").replace("above ", " "))
    if not m:
        return 0.0
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return 0.0
    mult = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}.get(m.group(2) or "", 1)
    return v * mult


SYSTEM_PROMPT = """You are Meridian, an operations analyst agent working over a unified business object graph.
Ontology:
{ontology}
Action types you may propose (they go to a human approval queue; you can never execute):
{actions}
Rules: ground every claim in tool results; cite objects by their id exactly as returned (e.g. Customer:12, Ticket:TCK-1001);
be concise; use bullet points; when work should be done in a source system, call propose_action with object ids.
Today is {as_of}."""


class Agent:
    def __init__(self, tools: AgentTools, llm: LLMBackend | None = None) -> None:
        self.tools = tools
        self.llm = llm or get_llm()

    # ---------------------------------------------------------------- entry
    def ask(self, question: str) -> AgentAnswer:
        self.tools.trace = []
        if self.llm.name != "heuristic" and self.llm.available:
            ans = self._ask_llm(question)
            if ans is not None:
                return ans
            self.tools.trace = []
        return self._ask_rules(question)

    # -------------------------------------------------------------- helpers
    def _finish(self, question: str, intent: str, planner: str, text: str, cite_ids: list[str],
                proposed: list[dict[str, Any]]) -> AgentAnswer:
        ids = list(dict.fromkeys(cite_ids + [f"{a}:{b}" for a, b in ID_RE.findall(text)]))
        cites = []
        for i in ids:
            o = self.tools.store.get_object(i)
            if o:  # only real objects are citable
                cites.append(Citation(id=o["id"], type=o["type"], title=o["title"]))
        return AgentAnswer(question=question, intent=intent, planner=planner, answer=text.strip(),
                           citations=cites, proposed_actions=proposed, steps=list(self.tools.trace))

    def _ask_llm(self, question: str) -> AgentAnswer | None:
        onto = self.tools.ontology
        desc = "\n".join(
            f"- {t.name}: props [{', '.join(p.name for p in t.properties)}]; links: "
            + ", ".join(f"{l.name}->{l.target_type}" for l in onto.links_from(t.name))
            + "; reverse: " + ", ".join(f"{l.reverse_name}<-{l.source_type}" for l in onto.links_to(t.name))
            for t in onto.active_types())
        acts = "\n".join(f"- {a.name}({', '.join(p.name + ':' + (p.object_type or p.kind) for p in a.parameters)})"
                         for a in onto.active_actions())
        system = SYSTEM_PROMPT.format(ontology=desc, actions=acts, as_of=self.tools.as_of.isoformat())
        dispatch = {s["name"]: getattr(self.tools, s["name"]) for s in TOOL_SPECS}
        run = self.llm.run_agent(question, system, TOOL_SPECS, lambda n, a: dispatch[n](**a))
        if run is None:
            return None
        # Citations come from ids the model wrote in its answer (verified in _finish) plus
        # the objects named in any action it proposed.
        cite_ids: list[str] = []
        proposed = []
        for call in run.tool_calls:
            out = call["output"]
            if call["tool"] == "propose_action" and isinstance(out, dict) and "id" in out:
                proposed.append(out)
                cite_ids += [v for v in out.get("params", {}).values() if isinstance(v, str) and ":" in v]
        return self._finish(question, "llm", f"llm:{getattr(self.llm, 'model', 'llm')}", run.answer, cite_ids, proposed)

    # ---------------------------------------------------------------- rules
    def _ask_rules(self, question: str) -> AgentAnswer:
        intent = detect_intent(question)
        handler = getattr(self, f"_rule_{intent}")
        text, cites, proposed = handler(question)
        return self._finish(question, intent, "rules", text, cites, proposed)

    def _rule_churn_risk(self, q: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        rows = self.tools.find_anomalies("churn_risk")
        if not rows:
            return "No customers currently combine a large open pipeline with a heavy open-ticket load.", [], []
        lines = [f"**{len(rows)} customer(s) are at risk of churning** - each has a large open opportunity *and* a "
                 f"pile-up of open service tickets (score = 45% open tickets, 35% open pipeline, 20% overdue AR):", ""]
        cites: list[str] = []
        for r in rows:
            opp = r["largest_opportunity"]
            lines.append(f"- **{r['title']}** ({r['id']}) - risk {r['risk_score']:.2f}: {r['open_tickets']} open tickets "
                         f"({r['high_priority_open']} high/urgent), {fmt_money(r['open_pipeline'])} open pipeline"
                         + (f" incl. {opp['id']}" if opp else "")
                         + (f", {fmt_money(r['overdue_amount'])} overdue" if r["overdue_amount"] else ""))
            ev = ", ".join(e["id"] for e in r["evidence"])
            lines.append(f"  - evidence: {ev}")
            cites += [r["id"]] + ([opp["id"]] if opp else []) + [e["id"] for e in r["evidence"]]
        lines += ["", "Suggested next step: have the account owner run a service recovery review before the open deals close; "
                  "ask me which of their tickets are unassigned."]
        return "\n".join(lines), cites, []

    def _rule_unassigned_high_priority(self, q: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        rows = self.tools.find_anomalies("unassigned_high_priority")
        if not rows:
            return "All high-priority open tickets have a technician assigned.", [], []
        action = next((a for a in self.tools.ontology.active_actions() if a.name.startswith("assign_")), None)
        lines = [f"**{len(rows)} high-priority open ticket(s) have no technician.** Proposed assignments "
                 f"(region must match the customer's region when known; skills matched against the ticket summary; "
                 f"load balanced):", ""]
        cites: list[str] = []
        proposed: list[dict[str, Any]] = []
        for r in rows:
            rec = r["recommendation"]
            cust = rec["customer"] if rec else None
            line = f"- **{r['id']}** [{r['priority']}] {r['title']}" + (f" - {cust['title']} ({cust['id']})" if cust else "")
            cites += [r["id"]] + ([cust["id"]] if cust else [])
            if rec and action:
                tech = rec["technician"]
                params = {p.name: (r["id"] if p.object_type == r["type"] else tech["id"]) for p in action.parameters}
                a = self.tools.propose_action(action.name, params, rationale="; ".join(rec["reasons"]))
                proposed.append(a)
                cites.append(tech["id"])
                line += f"\n  - proposed **{action.name}** -> {tech['title']} ({tech['id']}): {'; '.join(rec['reasons'])} " \
                        f"[queued as `{a['id']}`, awaiting approval]"
            elif not rec:
                line += "\n  - no eligible technician found (region/skill constraints)"
            lines.append(line)
        lines += ["", "Nothing has been written yet - approve the proposals in the Approvals queue to update the ticketing system."]
        return "\n".join(lines), cites, proposed

    def _rule_reorder_parts(self, q: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        rows = self.tools.find_anomalies("reorder_parts")
        if not rows:
            return "No parts are below their reorder point.", [], []
        urgent = [r for r in rows if r["open_tickets_waiting"]]
        lines = [f"**{len(rows)} part(s) are below their reorder point; {len(urgent)} are blocking open tickets.**", ""]
        cites: list[str] = []
        for r in rows:
            waiting = r["open_tickets_waiting"]
            lines.append(f"- **{r['title']}** ({r['id']}): {r['qty_on_hand']} on hand vs reorder point {r['reorder_point']} "
                         f"-> order {r['suggested_order_qty']}"
                         + (f"; needed by {len(waiting)} open ticket(s): {', '.join(w['id'] for w in waiting)}" if waiting else "; no open demand"))
            cites += [r["id"]] + [w["id"] for w in waiting]
        lines += ["", "Inventory lives in the ERP, which is connected read-only, so purchase orders are not proposed as write-back actions."]
        return "\n".join(lines), cites, []

    def _rule_overdue_invoices(self, q: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        threshold = parse_amount(q)
        rows = self.tools.find_anomalies("overdue_invoices", min_amount=threshold)
        label = f" over {fmt_money(threshold)}" if threshold else ""
        if not rows:
            return f"No overdue invoices{label}.", [], []
        total = sum(r["amount"] or 0 for r in rows)
        lines = [f"**{len(rows)} overdue invoice(s){label}, totaling {fmt_money(total)}** (as of {self.tools.as_of.isoformat()}):", ""]
        cites: list[str] = []
        for r in rows:
            c = r["customer"]
            lines.append(f"- **{r['id']}** {fmt_money(r['amount'])} due {r['due_date']} ({r['days_overdue']} days overdue)"
                         + (f" - {c['title']} ({c['id']})" if c else " - customer unresolved"))
            cites += [r["id"]] + ([c["id"]] if c else [])
        by_c: dict[str, float] = {}
        for r in rows:
            if r["customer"]:
                by_c[r["customer"]["title"]] = by_c.get(r["customer"]["title"], 0) + (r["amount"] or 0)
        top = sorted(by_c.items(), key=lambda x: -x[1])[:3]
        lines += ["", "Largest exposure: " + ", ".join(f"{n} ({fmt_money(v)})" for n, v in top)]
        return "\n".join(lines), cites, []

    def _extract_name(self, q: str) -> str:
        m = re.search(r"(?:account|customer|about|of|summari[sz]e)\s+(.+?)[?.!]*$", q, re.I)
        name = m.group(1) if m else q
        return re.sub(r"^(account|customer|the)\s+", "", name.strip(), flags=re.I)

    def _rule_summarize_account(self, q: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        name = self._extract_name(q)
        matches = self.tools.find_customer(name)
        self.tools._record("search_objects", {"query": name, "type": "Customer"}, None, f"{len(matches)} candidate(s)")
        if not matches:
            return f"I couldn't find a customer matching '{name}'.", [], []
        c = self.tools.get_object(matches[0][1]["id"])
        assert c is not None
        h = self.tools.customer_health(c["id"])
        p = c["properties"]
        sources = ", ".join(sorted({f"{s['system']}.{s['table']} ({s['raw_key']})" for s in c["sources"]}))
        contacts = [n for n in c["neighbors"] if n["type"].lower() == "contact"]
        cites = [c["id"]]
        lines = [f"**{c['title']}** ({c['id']}) - unified from {sources}", ""]
        props = ", ".join(f"{k}: {v}" for k, v in p.items() if v is not None and k not in ("company_name",))
        lines.append(f"- Profile: {props}")
        if c["resolution"] and any(r["method"] == "name" for r in c["resolution"]):
            lines.append("- Entity resolution: ERP record matched by name (different customer number) - see lineage")
        lines.append(f"- Contacts: {len(contacts)}" + (" - " + ", ".join(f"{x['title']} ({x['id']})" for x in contacts[:3]) if contacts else ""))
        cites += [x["id"] for x in contacts[:3]]
        opps = h["open_opportunities"]
        lines.append(f"- Open pipeline: {fmt_money(h['open_pipeline'])} across {len(opps)} opportunit{'y' if len(opps) == 1 else 'ies'}"
                     + (" - " + ", ".join(o["id"] for o in opps[:4]) if opps else ""))
        cites += [o["id"] for o in opps[:4]]
        lines.append(f"- Service: {len(h['open_tickets'])} open of {h['all_tickets']} tickets, {len(h['high_priority_open'])} high/urgent"
                     + (" - " + ", ".join(t["id"] for t in h["open_tickets"][:5]) if h["open_tickets"] else ""))
        cites += [t["id"] for t in h["open_tickets"][:5]]
        lines.append(f"- Receivables: {len(h['overdue_invoices'])} overdue invoice(s) totaling {fmt_money(h['overdue_amount'])}"
                     + (" - " + ", ".join(i["id"] for i in h["overdue_invoices"][:4]) if h["overdue_invoices"] else ""))
        cites += [i["id"] for i in h["overdue_invoices"][:4]]
        verdict = "HIGH" if h["risk_score"] >= 0.6 else "MEDIUM" if h["risk_score"] >= 0.35 else "LOW"
        lines.append(f"- Churn risk: {verdict} ({h['risk_score']:.2f})")
        if len(matches) > 1 and matches[1][0] > 0.8:
            lines.append(f"\n(Other close matches: {', '.join(m[1]['title'] for m in matches[1:3])})")
        return "\n".join(lines), cites, []

    def _rule_search(self, q: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        stop = {"what", "which", "show", "me", "the", "a", "an", "is", "are", "do", "we", "of", "for", "with", "list", "find", "all", "our", "any",
                "about", "in", "on", "at", "to", "how", "many", "who", "there", "have", "has", "what's", "tell"}
        terms = [t for t in re.findall(r"[a-z0-9\-]+", q.lower()) if t not in stop]
        type_names = {t.name.lower(): t.name for t in self.tools.ontology.active_types()}
        type_filter = next((type_names[t.rstrip("s")] for t in terms if t.rstrip("s") in type_names), None)
        terms = [t for t in terms if t.rstrip("s") not in type_names]
        res = self.tools.search_objects(" ".join(terms[:3]), type_filter, 10) if terms or type_filter else []
        if not res and len(terms) > 1:
            seen: dict[str, dict[str, Any]] = {}
            for t in terms:
                for r in self.tools.search_objects(t, type_filter, 5):
                    seen.setdefault(r["id"], r)
            res = list(seen.values())
        if not res:
            return ("I couldn't map that to a known question or find matching objects. Try: churn risk, unassigned "
                    "high-priority tickets, parts to reorder, overdue invoices over $10k, or 'summarize account <name>'."), [], []
        lines = [f"Found {len(res)} matching object(s):", ""]
        lines += [f"- {r['title']} ({r['id']})" for r in res[:10]]
        return "\n".join(lines), [r["id"] for r in res[:10]], []
