"""Agent tools over the object graph. Every tool is read-only except
``propose_action``, which only enqueues into governance - it never executes.

Tools resolve concepts through the ontology (``_type``/``_prop``) rather than
raw table names, so they keep working when sources or names change."""
from __future__ import annotations

from datetime import date
from typing import Any, Callable

from ..governance import AGENT_ACTOR, Governance
from ..ontology.models import LinkType, ObjectType, Ontology, PropertyDef
from ..store import Store
from ..utils import normalize_org_name, parse_date, parse_number, similarity, singular, tokens

CLOSED = {"closed", "resolved", "done", "cancelled", "canceled", "completed", "paid", "closed won", "closed lost"}
HIGH_PRIORITY = {"high", "urgent", "critical", "p1", "p0", "1"}


class AgentTools:
    def __init__(self, store: Store, ontology: Ontology, governance: Governance, as_of: date) -> None:
        self.store = store
        self.ontology = ontology
        self.gov = governance
        self.as_of = as_of
        self.trace: list[dict[str, Any]] = []

    # ------------------------------------------------------------ resolvers
    def _type(self, *hints: str) -> ObjectType | None:
        hs = {h.lower() for h in hints}
        for t in self.ontology.active_types():
            if t.name.lower() in hs or any(singular(b.table) in hs for b in t.bindings):
                return t
        return None

    @staticmethod
    def _prop(ot: ObjectType | None, *hints: str, semantic: str | None = None) -> PropertyDef | None:
        if ot is None:
            return None
        cands = [p for p in ot.properties if semantic is None or p.semantic_type == semantic]
        for h in hints:
            for p in cands:
                if h in tokens(p.name) or p.name == h:
                    return p
        return cands[0] if (semantic and cands and not hints) else None

    def _link(self, src: ObjectType | None, dst: ObjectType | None) -> LinkType | None:
        if not src or not dst:
            return None
        return next((l for l in self.ontology.active_links() if l.source_type == src.name and l.target_type == dst.name), None)

    def _children(self, child: ObjectType | None, parent: ObjectType | None, parent_id: str) -> list[dict[str, Any]]:
        l = self._link(child, parent)
        return self.store.traverse(parent_id, l.reverse_name) if l else []

    def _parent(self, child_id: str, child: ObjectType | None, parent: ObjectType | None) -> dict[str, Any] | None:
        l = self._link(child, parent)
        if not l:
            return None
        res = self.store.traverse(child_id, l.name)
        return res[0] if res else None

    @staticmethod
    def _is_open(obj: dict[str, Any], status_prop: PropertyDef | None) -> bool:
        if not status_prop:
            return True
        return str(obj["properties"].get(status_prop.name) or "").lower() not in CLOSED

    @staticmethod
    def _brief(o: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if o is None else {"id": o["id"], "type": o["type"], "title": o["title"]}

    def _record(self, tool: str, inp: dict[str, Any], out: Any, summary: str) -> Any:
        self.trace.append({"tool": tool, "input": inp, "summary": summary})
        return out

    # ------------------------------------------------------------ core tools
    def search_objects(self, query: str = "", type: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        res = self.store.search(query, type, limit)
        out = [{**self._brief(o), "properties": o["properties"]} for o in res]  # type: ignore[dict-item]
        return self._record("search_objects", {"query": query, "type": type}, out, f"{len(out)} match(es)")

    def get_object(self, id: str) -> dict[str, Any] | None:
        o = self.store.get_object(id)
        if o:
            o["neighbors"] = self.store.neighbors(id)[:50]
        return self._record("get_object", {"id": id}, o, "found" if o else "not found")

    def traverse(self, id: str, rel: str) -> list[dict[str, Any]]:
        res = self.store.traverse(id, rel)
        return self._record("traverse", {"id": id, "rel": rel}, res, f"{len(res)} {rel}")

    def aggregate(self, type: str, metric: str = "count", property: str | None = None,
                  group_by: str | None = None, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        objs = self.store.objects(type)
        if where:
            objs = [o for o in objs if all(str(o["properties"].get(k)).lower() == str(v).lower() for k, v in where.items())]
        groups: dict[str, list[dict[str, Any]]] = {}
        for o in objs:
            groups.setdefault(str(o["properties"].get(group_by)) if group_by else "all", []).append(o)
        rows = []
        for g, members in sorted(groups.items()):
            vals = [parse_number(m["properties"].get(property)) for m in members] if property else []
            nums = [v for v in vals if v is not None]
            value: float | int | None
            if metric == "count":
                value = len(members)
            elif metric == "sum":
                value = round(sum(nums), 2)
            elif metric == "avg":
                value = round(sum(nums) / len(nums), 2) if nums else None
            elif metric == "max":
                value = max(nums) if nums else None
            elif metric == "min":
                value = min(nums) if nums else None
            else:
                raise ValueError(f"unknown metric {metric}")
            rows.append({"group": g, "value": value, "count": len(members)})
        return self._record("aggregate", {"type": type, "metric": metric, "property": property, "group_by": group_by},
                            rows, f"{len(rows)} group(s)")

    def propose_action(self, action_type: str, params: dict[str, Any], rationale: str = "") -> dict[str, Any]:
        a = self.gov.propose(action_type, params, actor=AGENT_ACTOR, role="operator", rationale=rationale)
        return self._record("propose_action", {"action_type": action_type, "params": params}, a,
                            f"queued {a['id']} ({a['status']})")

    # ------------------------------------------------------------ analytics
    def find_anomalies(self, kind: str, **opts: Any) -> list[dict[str, Any]]:
        fn: dict[str, Callable[..., list[dict[str, Any]]]] = {
            "overdue_invoices": self._overdue_invoices, "reorder_parts": self._reorder_parts,
            "unassigned_high_priority": self._unassigned_high_priority, "churn_risk": self._churn_risk,
        }
        if kind not in fn:
            raise ValueError(f"unknown anomaly kind '{kind}'. Known: {sorted(fn)}")
        out = fn[kind](**opts)
        return self._record("find_anomalies", {"kind": kind, **opts}, out, f"{len(out)} finding(s)")

    def _overdue_invoices(self, min_amount: float = 0.0) -> list[dict[str, Any]]:
        inv, cust = self._type("invoice", "bill"), self._type("customer", "account")
        if not inv:
            return []
        due = self._prop(inv, "due", semantic="date") or self._prop(inv, semantic="date")
        amount = self._prop(inv, "amount", "total", semantic="money") or self._prop(inv, semantic="money")
        status = self._prop(inv, "status", "state")
        out = []
        for o in self.store.objects(inv.name):
            p = o["properties"]
            d = parse_date(p.get(due.name)) if due else None
            amt = parse_number(p.get(amount.name)) if amount else None
            if d is None or d >= self.as_of or not self._is_open(o, status) or (amt or 0) < min_amount:
                continue
            c = self._parent(o["id"], inv, cust)
            out.append({**self._brief(o), "amount": amt, "due_date": d.isoformat(), "days_overdue": (self.as_of - d).days,
                        "status": p.get(status.name) if status else None, "customer": self._brief(c)})
        return sorted(out, key=lambda x: -(x["amount"] or 0))

    def _reorder_parts(self) -> list[dict[str, Any]]:
        part, ticket = self._type("part", "inventory", "item", "product"), self._type("ticket", "case")
        if not part:
            return []
        qty = self._prop(part, "qty", "quantity", "hand", "stock")
        reorder = self._prop(part, "reorder", "minimum", "min")
        tstatus = self._prop(ticket, "status", "state") if ticket else None
        if not qty or not reorder:
            return []
        out = []
        for o in self.store.objects(part.name):
            q, r = parse_number(o["properties"].get(qty.name)), parse_number(o["properties"].get(reorder.name))
            if q is None or r is None or q >= r:
                continue
            open_t = [t for t in self._children(ticket, part, o["id"]) if self._is_open(t, tstatus)]
            out.append({**self._brief(o), "qty_on_hand": int(q), "reorder_point": int(r),
                        "suggested_order_qty": int(max(r * 2 - q, r)),
                        "open_tickets_waiting": [self._brief(t) for t in open_t]})
        return sorted(out, key=lambda x: (-len(x["open_tickets_waiting"]), x["qty_on_hand"] - x["reorder_point"]))

    def _workload(self, tech: ObjectType, ticket: ObjectType, tstatus: PropertyDef | None) -> dict[str, int]:
        l = self._link(ticket, tech)
        counts: dict[str, int] = {}
        if not l:
            return counts
        for t in self.store.objects(tech.name):
            counts[t["id"]] = sum(1 for x in self.store.traverse(t["id"], l.reverse_name) if self._is_open(x, tstatus))
        return counts

    def recommend_assignee(self, ticket_id: str, workload: dict[str, int] | None = None) -> dict[str, Any] | None:
        ticket, tech, cust = self._type("ticket", "case"), self._type("technician", "tech", "engineer"), self._type("customer", "account")
        if not ticket or not tech:
            return None
        t = self.store.get_object(ticket_id)
        if not t:
            return None
        tstatus = self._prop(ticket, "status", "state")
        workload = workload if workload is not None else self._workload(tech, ticket, tstatus)
        c = self._parent(ticket_id, ticket, cust)
        region_prop = self._prop(cust, "region", "territory")
        cust_region = c["properties"].get(region_prop.name) if (c and region_prop) else None
        text_prop = self._prop(ticket, semantic="free_text")
        text = str(t["properties"].get(text_prop.name) if text_prop else t["title"]).lower()
        skills_prop = next((p for p in tech.properties if p.data_type == "list"), None)
        tregion = self._prop(tech, "region", "territory")
        best = None
        for tc in self.store.objects(tech.name):
            tr = tc["properties"].get(tregion.name) if tregion else None
            if cust_region and tr and str(tr).lower() != str(cust_region).lower():
                continue  # blocking precondition: region must match when known
            skills = tc["properties"].get(skills_prop.name) or [] if skills_prop else []
            hits = [s for s in skills if singular(str(s).lower()) in text]
            load = workload.get(tc["id"], 0)
            score = (2.0 if hits else 0) + (1.0 if cust_region and tr else 0) - 0.15 * load
            if best is None or score > best[0]:
                reasons = []
                reasons.append(f"region {tr} matches customer" if cust_region else "customer region unknown - any region allowed")
                reasons.append(f"skill match: {', '.join(hits)}" if hits else "no skill keyword match")
                reasons.append(f"{load} open ticket(s) assigned")
                best = (score, tc, reasons)
        if not best:
            return None
        return {"technician": self._brief(best[1]), "score": round(best[0], 2), "reasons": best[2],
                "customer": self._brief(c), "customer_region": cust_region}

    def _unassigned_high_priority(self) -> list[dict[str, Any]]:
        ticket, tech = self._type("ticket", "case"), self._type("technician", "tech", "engineer")
        if not ticket:
            return []
        prio = self._prop(ticket, "priority", "severity")
        status = self._prop(ticket, "status", "state")
        l = self._link(ticket, tech)
        workload = self._workload(tech, ticket, status) if tech else {}
        out = []
        for o in self.store.objects(ticket.name):
            p = o["properties"]
            if not prio or str(p.get(prio.name) or "").lower() not in HIGH_PRIORITY or not self._is_open(o, status):
                continue
            if l and self.store.traverse(o["id"], l.name):
                continue
            rec = self.recommend_assignee(o["id"], workload)
            if rec:
                workload[rec["technician"]["id"]] = workload.get(rec["technician"]["id"], 0) + 1  # spread the load
            out.append({**self._brief(o), "priority": p.get(prio.name), "status": p.get(status.name) if status else None,
                        "recommendation": rec})
        order = {"p0": 0, "critical": 0, "urgent": 1, "p1": 1, "high": 2}
        return sorted(out, key=lambda x: (order.get(str(x["priority"]).lower(), 3), x["id"]))

    def customer_health(self, customer_id: str, overdue_all: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        cust = self._type("customer", "account")
        ticket, opp, inv = self._type("ticket", "case"), self._type("opportunity", "deal"), self._type("invoice", "bill")
        tstatus, prio = self._prop(ticket, "status", "state"), self._prop(ticket, "priority", "severity")
        stage, oamt = self._prop(opp, "stage", "status"), self._prop(opp, "amount", semantic="money")
        tickets = self._children(ticket, cust, customer_id)
        open_t = [t for t in tickets if self._is_open(t, tstatus)]
        hp = [t for t in open_t if prio and str(t["properties"].get(prio.name) or "").lower() in HIGH_PRIORITY]
        opps = [o for o in self._children(opp, cust, customer_id) if self._is_open(o, stage)]
        pipeline = sum(parse_number(o["properties"].get(oamt.name)) or 0 for o in opps) if oamt else 0.0
        overdue_all = overdue_all if overdue_all is not None else self._overdue_invoices()
        overdue = [i for i in overdue_all if i["customer"] and i["customer"]["id"] == customer_id]
        overdue_amt = sum(i["amount"] or 0 for i in overdue)
        score = 0.45 * min(len(open_t) / 6, 1) + 0.35 * min(pipeline / 250_000, 1) + 0.2 * min(overdue_amt / 40_000, 1)
        return {"open_tickets": open_t, "high_priority_open": hp, "open_opportunities": opps, "open_pipeline": pipeline,
                "overdue_invoices": overdue, "overdue_amount": overdue_amt, "all_tickets": len(tickets),
                "risk_score": round(score, 2)}

    def _churn_risk(self, min_open_tickets: int = 4, min_pipeline: float = 100_000) -> list[dict[str, Any]]:
        cust = self._type("customer", "account")
        if not cust:
            return []
        out = []
        overdue_all = self._overdue_invoices()
        for c in self.store.objects(cust.name):
            h = self.customer_health(c["id"], overdue_all)
            if len(h["open_tickets"]) >= min_open_tickets and h["open_pipeline"] >= min_pipeline:
                out.append({**self._brief(c), "risk_score": h["risk_score"], "open_tickets": len(h["open_tickets"]),
                            "high_priority_open": len(h["high_priority_open"]), "open_pipeline": h["open_pipeline"],
                            "overdue_amount": h["overdue_amount"],
                            "largest_opportunity": self._brief(max(h["open_opportunities"], key=lambda o: parse_number(
                                next((v for k, v in o["properties"].items() if "amount" in k), 0)) or 0, default=None)),
                            "evidence": [self._brief(t) for t in h["open_tickets"][:4]]})
        return sorted(out, key=lambda x: -x["risk_score"])

    def find_customer(self, text: str) -> list[tuple[float, dict[str, Any]]]:
        cust = self._type("customer", "account")
        if not cust:
            return []
        q = normalize_org_name(text)
        scored = []
        for c in self.store.objects(cust.name):
            n = normalize_org_name(c["title"])
            s = 1.0 if q and (q == n) else (0.9 if q and q in n else similarity(q, n))
            scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [x for x in scored if x[0] >= 0.5][:5]


TOOL_SPECS: list[dict[str, Any]] = [
    {"name": "search_objects", "description": "Full-text search over unified business objects. Returns ids like 'Customer:12'.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "type": {"type": "string"},
                                                        "limit": {"type": "integer"}}, "required": ["query"]}},
    {"name": "get_object", "description": "Fetch one object with properties, source records and neighbors.",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "traverse", "description": "Follow a link from an object, e.g. (Ticket:TCK-1001, 'customer') or (Customer:12, 'tickets').",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}, "rel": {"type": "string"}}, "required": ["id", "rel"]}},
    {"name": "aggregate", "description": "Count/sum/avg/min/max a property of an object type, optionally grouped and filtered.",
     "input_schema": {"type": "object", "properties": {"type": {"type": "string"}, "metric": {"type": "string", "enum": ["count", "sum", "avg", "min", "max"]},
                                                        "property": {"type": "string"}, "group_by": {"type": "string"},
                                                        "where": {"type": "object"}}, "required": ["type"]}},
    {"name": "find_anomalies", "description": "Run a built-in detector: overdue_invoices (min_amount), reorder_parts, unassigned_high_priority (includes technician recommendations), churn_risk.",
     "input_schema": {"type": "object", "properties": {"kind": {"type": "string", "enum": ["overdue_invoices", "reorder_parts", "unassigned_high_priority", "churn_risk"]},
                                                        "min_amount": {"type": "number"}}, "required": ["kind"]}},
    {"name": "propose_action", "description": "Queue a governed write-back action for human approval (never executes). params use object ids.",
     "input_schema": {"type": "object", "properties": {"action_type": {"type": "string"}, "params": {"type": "object"},
                                                        "rationale": {"type": "string"}}, "required": ["action_type", "params"]}},
]
