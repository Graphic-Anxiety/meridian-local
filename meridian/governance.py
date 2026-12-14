r"""Governance: roles, the action approval queue, write-back execution and an
append-only, hash-chained audit log.

Lifecycle:  proposed --approve--> approved --execute--> executed
                     \--reject--> rejected            \-> failed
Nothing executes unless it is in state 'approved'. Agents can only propose.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from .connectors import Connector
from .ontology.actions import evaluate_preconditions
from .ontology.models import ActionType, Ontology
from .store import Materializer, Store
from .utils import format_key, normalize_key

ROLES = {"viewer": 0, "operator": 1, "admin": 2}
AGENT_ACTOR = "meridian-agent"

GOV_SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (id TEXT PRIMARY KEY, action_type TEXT NOT NULL, params_json TEXT NOT NULL,
    status TEXT NOT NULL, proposed_by TEXT, proposed_role TEXT, proposed_at TEXT, rationale TEXT, prechecks_json TEXT,
    decided_by TEXT, decided_at TEXT, decision_note TEXT, executed_at TEXT, result_json TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, actor TEXT NOT NULL,
    role TEXT, event TEXT NOT NULL, entity TEXT, details_json TEXT, prev_hash TEXT, hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""


class GovernanceError(RuntimeError):
    pass


class PermissionDenied(GovernanceError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_role(role: str, required: str) -> None:
    if role not in ROLES:
        raise PermissionDenied(f"unknown role '{role}'")
    if ROLES[role] < ROLES[required]:
        raise PermissionDenied(f"role '{role}' cannot perform this; requires '{required}'")


class Governance:
    def __init__(self, store: Store, ontology: Ontology, connectors: dict[str, Connector]) -> None:
        self.store = store
        self.ontology = ontology
        self.connectors = connectors
        self.materializer = Materializer(store, ontology, connectors)
        with store.conn() as c:
            c.executescript(GOV_SCHEMA)

    # ---------------------------------------------------------------- audit
    def audit(self, actor: str, role: str | None, event: str, entity: str | None, details: dict[str, Any]) -> int:
        with self.store.conn() as c:
            prev = c.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            prev_hash = prev["hash"] if prev else "genesis"
            ts = _now()
            body = json.dumps({"ts": ts, "actor": actor, "role": role, "event": event, "entity": entity,
                               "details": details, "prev": prev_hash}, sort_keys=True, default=str)
            h = hashlib.sha256(body.encode()).hexdigest()
            cur = c.execute("INSERT INTO audit (ts, actor, role, event, entity, details_json, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?)",
                            (ts, actor, role, event, entity, json.dumps(details, default=str), prev_hash, h))
            return int(cur.lastrowid or 0)

    def audit_log(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.store.conn() as c:
            rows = c.execute("SELECT * FROM audit ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "details": json.loads(r["details_json"] or "{}")} for r in rows]

    def verify_audit_chain(self) -> bool:
        with self.store.conn() as c:
            rows = c.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        prev = "genesis"
        for r in rows:
            body = json.dumps({"ts": r["ts"], "actor": r["actor"], "role": r["role"], "event": r["event"],
                               "entity": r["entity"], "details": json.loads(r["details_json"] or "{}"), "prev": prev},
                              sort_keys=True, default=str)
            if r["prev_hash"] != prev or hashlib.sha256(body.encode()).hexdigest() != r["hash"]:
                return False
            prev = r["hash"]
        return True

    # ---------------------------------------------------------------- queue
    def _action_type(self, name: str) -> ActionType:
        at = self.ontology.action(name)
        if at is None or at not in self.ontology.active_actions():
            raise GovernanceError(f"action type '{name}' is not defined or not approved in the ontology")
        return at

    def _validate_params(self, at: ActionType, params: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for p in at.parameters:
            v = params.get(p.name)
            if v in (None, "") and p.required:
                raise GovernanceError(f"missing parameter '{p.name}'")
            if p.kind == "object" and v is not None:
                v = str(v)
                if ":" not in v and p.object_type:
                    v = f"{p.object_type}:{v}"
                if p.object_type and not v.startswith(p.object_type + ":"):
                    raise GovernanceError(f"parameter '{p.name}' must be a {p.object_type}, got {v}")
            if p.kind == "enum" and v is not None and v not in p.enum_values:
                raise GovernanceError(f"parameter '{p.name}' must be one of {p.enum_values}")
            clean[p.name] = v
        unknown = set(params) - {p.name for p in at.parameters}
        if unknown:
            raise GovernanceError(f"unknown parameters {sorted(unknown)}")
        return clean

    def _row(self, r: Any) -> dict[str, Any]:
        d = dict(r)
        d["params"] = json.loads(d.pop("params_json"))
        d["prechecks"] = json.loads(d.pop("prechecks_json") or "[]")
        d["result"] = json.loads(d.pop("result_json") or "null")
        at = self.ontology.action(d["action_type"])
        d["required_role"] = at.required_role if at else "admin"
        d["display_name"] = at.display_name if at else d["action_type"]
        titles = {}
        for k, v in d["params"].items():
            if isinstance(v, str) and ":" in v:
                o = self.store.get_object(v)
                if o:
                    titles[k] = o["title"]
        d["param_titles"] = titles
        return d

    def get(self, action_id: str) -> dict[str, Any]:
        with self.store.conn() as c:
            r = c.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone()
        if not r:
            raise GovernanceError(f"no action '{action_id}'")
        return self._row(r)

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.store.conn() as c:
            if status:
                rows = c.execute("SELECT * FROM actions WHERE status=? ORDER BY proposed_at DESC, rowid DESC", (status,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM actions ORDER BY proposed_at DESC, rowid DESC").fetchall()
        return [self._row(r) for r in rows]

    def propose(self, action_type: str, params: dict[str, Any], actor: str, role: str, rationale: str = "") -> dict[str, Any]:
        """Queue an action. Never executes. Identical pending proposals are de-duplicated."""
        if actor != AGENT_ACTOR:
            check_role(role, "operator")
        at = self._action_type(action_type)
        clean = self._validate_params(at, params)
        checks = evaluate_preconditions(at, clean, self.store, self.ontology)
        pj = json.dumps(clean, sort_keys=True)
        with self.store.conn() as c:
            dup = c.execute("SELECT id FROM actions WHERE action_type=? AND params_json=? AND status='proposed'",
                            (action_type, pj)).fetchone()
            if dup:
                return self.get(dup["id"])
            aid = f"act_{uuid.uuid4().hex[:10]}"
            c.execute("INSERT INTO actions (id, action_type, params_json, status, proposed_by, proposed_role, proposed_at, rationale, prechecks_json) "
                      "VALUES (?,?,?,?,?,?,?,?,?)",
                      (aid, action_type, pj, "proposed", actor, role, _now(), rationale, json.dumps(checks)))
        self.audit(actor, role, "action.proposed", aid, {"action_type": action_type, "params": clean,
                                                          "rationale": rationale, "prechecks": checks})
        return self.get(aid)

    def approve(self, action_id: str, actor: str, role: str, note: str = "") -> dict[str, Any]:
        a = self.get(action_id)
        if actor == AGENT_ACTOR:
            raise PermissionDenied("agents cannot approve actions")
        try:
            check_role(role, "operator")
            check_role(role, a["required_role"])
        except PermissionDenied as exc:
            self.audit(actor, role, "action.approve_denied", action_id, {"reason": str(exc)})
            raise
        if a["status"] != "proposed":
            raise GovernanceError(f"action {action_id} is '{a['status']}', not 'proposed'")
        at = self._action_type(a["action_type"])
        checks = evaluate_preconditions(at, a["params"], self.store, self.ontology)
        failed = [ch for ch in checks if ch["blocking"] and not ch["ok"]]
        if failed:
            raise GovernanceError("precondition failed: " + "; ".join(f"{f['description']} ({f['detail']})" for f in failed))
        with self.store.conn() as c:
            c.execute("UPDATE actions SET status='approved', decided_by=?, decided_at=?, decision_note=?, prechecks_json=? WHERE id=?",
                      (actor, _now(), note, json.dumps(checks), action_id))
        self.audit(actor, role, "action.approved", action_id, {"note": note, "prechecks": checks})
        return self.get(action_id)

    def reject(self, action_id: str, actor: str, role: str, note: str = "") -> dict[str, Any]:
        a = self.get(action_id)
        check_role(role, "operator")
        if a["status"] != "proposed":
            raise GovernanceError(f"action {action_id} is '{a['status']}', not 'proposed'")
        with self.store.conn() as c:
            c.execute("UPDATE actions SET status='rejected', decided_by=?, decided_at=?, decision_note=? WHERE id=?",
                      (actor, _now(), note, action_id))
        self.audit(actor, role, "action.rejected", action_id, {"note": note})
        return self.get(action_id)

    # -------------------------------------------------------------- execute
    def plan_write(self, at: ActionType, params: dict[str, Any]) -> dict[str, Any]:
        """Translate typed params into a concrete source write in the source's own key formats."""
        w = at.write
        conn = self.connectors[w.system]
        values: dict[str, Any] = {}
        for col, spec in w.column_map.items():
            if spec.startswith("param:"):
                pname = spec[6:]
                v = params.get(pname)
                pdef = at.param(pname)
                if pdef and pdef.kind == "object" and v:
                    v = self._object_to_column_value(v, w.link_formats.get(col))
                values[col] = v
            elif spec.startswith("const:"):
                values[col] = spec[6:] or None
            elif spec == "now":
                values[col] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
            elif spec == "nextkey":
                values[col] = self._next_key(conn, w.table, col)
        plan: dict[str, Any] = {"system": w.system, "table": w.table, "operation": w.operation, "values": values}
        if w.operation == "update":
            assert w.key_param and w.key_column
            sk = self.store.source_key(params[w.key_param], w.system, w.table)
            if not sk:
                raise GovernanceError(f"{params[w.key_param]} has no row in {w.system}.{w.table}")
            plan["key_column"], plan["key"] = w.key_column, sk["raw_key"]
        else:
            plan["key_column"], plan["key"] = w.key_column, values.get(w.key_column or "")
        return plan

    def _object_to_column_value(self, object_id: str, fmt: dict[str, Any] | None) -> Any:
        obj = self.store.get_object(object_id)
        if obj is None:
            raise GovernanceError(f"unknown object {object_id}")
        ot = self.ontology.type(obj["type"])
        if fmt and fmt.get("kind") == "pattern" and ot:
            # Prefer an existing raw key already in that format (same system), else synthesize.
            for s in obj["sources"]:
                if str(s["raw_key"]).startswith(fmt.get("prefix", "")) and len(str(s["raw_key"])) == len(fmt.get("prefix", "")) + (fmt.get("width") or len(str(s["raw_key"]))):
                    return s["raw_key"]
            return format_key(normalize_key(obj["key"]) or obj["key"], fmt)
        if obj["sources"]:
            raw = obj["sources"][0]["raw_key"]
            return int(raw) if fmt and fmt.get("kind") == "int" and str(raw).isdigit() else raw
        return obj["key"]

    def _next_key(self, conn: Connector, table: str, col: str) -> Any:
        from .utils import key_format
        vals = [r.get(col) for r in conn.read_rows(table)]
        fmt = key_format(vals)
        nums = [int(n) for n in (normalize_key(v) for v in vals) if n and n.isdigit()]
        return format_key(str(max(nums, default=0) + 1), fmt)

    def execute(self, action_id: str, actor: str, role: str) -> dict[str, Any]:
        a = self.get(action_id)
        if actor == AGENT_ACTOR:
            raise PermissionDenied("agents cannot execute actions")
        check_role(role, a["required_role"])
        if a["status"] != "approved":
            raise GovernanceError(f"action {action_id} is '{a['status']}'; only approved actions can execute")
        at = self._action_type(a["action_type"])
        conn = self.connectors[at.write.system]
        try:
            if not conn.writable:
                raise GovernanceError(f"source '{conn.name}' is read-only")
            plan = self.plan_write(at, a["params"])
            before = conn.find_row(plan["table"], plan["key_column"], plan["key"]) if plan["operation"] == "update" else None
            if plan["operation"] == "update":
                after = conn.update_row(plan["table"], plan["key_column"], plan["key"], plan["values"])
            else:
                after = conn.write_row(plan["table"], plan["values"])
            object_id = self.materializer.sync_row(plan["system"], plan["table"], plan["key"])
            result = {"write": plan, "before": before, "after": after, "object_id": object_id}
            with self.store.conn() as c:
                c.execute("UPDATE actions SET status='executed', executed_at=?, result_json=? WHERE id=?",
                          (_now(), json.dumps(result, default=str), action_id))
            self.audit(actor, role, "action.executed", action_id, result)
        except Exception as exc:
            with self.store.conn() as c:
                c.execute("UPDATE actions SET status='failed', error=? WHERE id=?", (str(exc), action_id))
            self.audit(actor, role, "action.failed", action_id, {"error": str(exc)})
            raise GovernanceError(f"execution failed: {exc}") from exc
        return self.get(action_id)

    def approve_and_execute(self, action_id: str, actor: str, role: str, note: str = "") -> dict[str, Any]:
        self.approve(action_id, actor, role, note)
        return self.execute(action_id, actor, role)

    # -------------------------------------------------------------- lineage
    def lineage(self, object_id: str, prop: str | None = None) -> dict[str, Any]:
        obj = self.store.get_object(object_id)
        if obj is None:
            raise GovernanceError(f"unknown object {object_id}")
        return {"object": object_id, "type": obj["type"], "sources": obj["sources"], "resolution": obj["resolution"],
                "properties": self.store.lineage(object_id, prop)}
