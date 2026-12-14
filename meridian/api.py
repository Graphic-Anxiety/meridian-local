"""FastAPI app: REST API + the single-page UI at '/'.

Identity for this prototype comes from headers: ``X-Meridian-User`` and
``X-Meridian-Role`` (viewer | operator | admin). Missing role => viewer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .governance import ROLES, GovernanceError, PermissionDenied, check_role
from .pipeline import DEFAULT_APPROVE_THRESHOLD, Meridian

WEB_DIR = Path(__file__).parent / "web"


class Identity(BaseModel):
    user: str
    role: str


def identity(x_meridian_user: str | None = Header(default=None),
             x_meridian_role: str | None = Header(default=None)) -> Identity:
    role = (x_meridian_role or "viewer").lower()
    if role not in ROLES:
        raise HTTPException(400, f"unknown role '{role}'")
    return Identity(user=x_meridian_user or "anonymous", role=role)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ProposeBody(BaseModel):
    action_type: str
    params: dict[str, Any]
    rationale: str = ""


class DecisionBody(BaseModel):
    note: str = ""
    execute: bool = True


class ThresholdBody(BaseModel):
    threshold: float = DEFAULT_APPROVE_THRESHOLD


def create_app(meridian: Meridian | str | Path | None = None) -> FastAPI:
    m = meridian if isinstance(meridian, Meridian) else Meridian(meridian)
    app = FastAPI(title="Meridian", version="0.1.0", description="Automated ontology + governed AI agent")
    app.state.meridian = m

    @app.exception_handler(PermissionDenied)
    async def _denied(_: Request, exc: PermissionDenied) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=403)

    @app.exception_handler(GovernanceError)
    async def _gov(_: Request, exc: GovernanceError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # ------------------------------------------------------------- UI + meta
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "workspace": str(m.ws.home), "built": m.is_built(), "llm": m.llm.name}

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        st = m.store()
        gov = m.governance()
        return {"company": m.ws.company, "as_of": m.ws.as_of.isoformat(), "objects": st.counts(), "links": st.link_count(),
                "pending_actions": len(gov.list("proposed")), "llm": m.llm.name,
                "build_report": st.get_meta("build_report", {})}

    # ---------------------------------------------------------------- sources
    @app.get("/api/sources")
    def sources() -> list[dict[str, Any]]:
        specs = {s["name"]: s for s in m.ws.source_specs()}
        return [{**c.describe(), "description": specs[n].get("description", "")} for n, c in m.ws.connectors().items()]

    @app.get("/api/sources/{source}/tables/{table}")
    def source_rows(source: str, table: str, limit: int = 25) -> dict[str, Any]:
        conns = m.ws.connectors()
        if source not in conns or table not in conns[source].list_tables():
            raise HTTPException(404, "unknown source/table")
        c = conns[source]
        return {"columns": [s.name for s in c.schema(table)], "rows": c.read_rows(table, limit=limit)}

    # -------------------------------------------------------------- discovery
    @app.get("/api/discovery")
    def discovery() -> dict[str, Any]:
        return m.profile().model_dump(mode="json")

    @app.post("/api/discovery/run")
    def run_discovery(who: Identity = Depends(identity)) -> dict[str, Any]:
        check_role(who.role, "admin")
        return m.discover().model_dump(mode="json")

    # --------------------------------------------------------------- ontology
    @app.get("/api/ontology")
    def ontology() -> dict[str, Any]:
        return m.ontology.model_dump(mode="json")

    @app.get("/api/ontology.yaml", response_class=PlainTextResponse)
    def ontology_yaml() -> str:
        return m.ontology.to_yaml()

    @app.get("/api/ontology/graph")
    def ontology_graph() -> dict[str, Any]:
        counts = m.store().counts()
        o = m.ontology
        nodes = [{"id": t.name, "label": t.display_name, "confidence": t.confidence, "status": t.status.value,
                  "element_id": t.id, "count": counts.get(t.name, 0),
                  "sources": [f"{b.system}.{b.table}" for b in t.bindings], "rationale": t.rationale,
                  "properties": [{"name": p.name, "semantic_type": p.semantic_type, "confidence": p.confidence,
                                  "status": p.status.value, "id": p.id, "sources": [str(s) for s in p.sources]}
                                 for p in t.properties]} for t in o.object_types]
        edges = [{"id": l.id, "source": l.source_type, "target": l.target_type, "label": l.name, "confidence": l.confidence,
                  "status": l.status.value, "via": str(l.via), "rationale": l.rationale} for l in o.link_types]
        actions = [{"id": a.id, "name": a.name, "object_type": a.object_type, "confidence": a.confidence,
                    "status": a.status.value, "required_role": a.required_role, "rationale": a.rationale,
                    "parameters": [p.model_dump() for p in a.parameters],
                    "preconditions": [p.description for p in a.preconditions],
                    "write": a.write.model_dump()} for a in o.action_types]
        return {"nodes": nodes, "edges": edges, "actions": actions, "generator": o.generator}

    @app.post("/api/ontology/elements/{element_id}/{decision}")
    def decide_element(element_id: str, decision: str, who: Identity = Depends(identity)) -> dict[str, Any]:
        check_role(who.role, "admin")
        if decision not in ("approve", "reject", "reset"):
            raise HTTPException(400, "decision must be approve|reject|reset")
        status = {"approve": "approved", "reject": "rejected", "reset": "proposed"}[decision]
        try:
            m.set_status(element_id, status)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        m.governance().audit(who.user, who.role, f"ontology.{status}", element_id, {})
        el = m.ontology.element(element_id)
        return {"id": element_id, "status": el.status.value if el else status}

    @app.post("/api/ontology/approve-above")
    def approve_above(body: ThresholdBody, who: Identity = Depends(identity)) -> dict[str, Any]:
        check_role(who.role, "admin")
        n = m.approve_above(body.threshold)
        m.governance().audit(who.user, who.role, "ontology.approve_above", None, {"threshold": body.threshold, "approved": n})
        return {"approved": n}

    @app.post("/api/ontology/infer")
    def reinfer(who: Identity = Depends(identity)) -> dict[str, Any]:
        check_role(who.role, "admin")
        o = m.infer()
        return {"object_types": len(o.object_types), "links": len(o.link_types), "actions": len(o.action_types)}

    @app.post("/api/build")
    def build(who: Identity = Depends(identity)) -> dict[str, Any]:
        check_role(who.role, "admin")
        r = m.build()
        m.governance().audit(who.user, who.role, "graph.built", None, {"objects": r["objects"], "edges": r["edges"]})
        return r

    # ---------------------------------------------------------------- objects
    @app.get("/api/objects")
    def objects(q: str = "", type: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return m.store().search(q, type or None, min(limit, 500))

    @app.get("/api/objects/{object_id}/neighbors")
    def neighbors(object_id: str) -> list[dict[str, Any]]:
        if not m.store().get_object(object_id):
            raise HTTPException(404, "unknown object")
        return m.store().neighbors(object_id)

    @app.get("/api/objects/{object_id}/lineage")
    def object_lineage(object_id: str, property: str | None = None) -> dict[str, Any]:
        try:
            return m.governance().lineage(object_id, property)
        except GovernanceError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/objects/{object_id}")
    def get_object(object_id: str) -> dict[str, Any]:
        o = m.store().get_object(object_id)
        if not o:
            raise HTTPException(404, "unknown object")
        return o

    @app.get("/api/lineage/{object_id}")
    def lineage(object_id: str, property: str | None = None) -> dict[str, Any]:
        return object_lineage(object_id, property)

    # ------------------------------------------------------------------ agent
    @app.post("/api/agent/ask")
    def ask(body: AskBody, who: Identity = Depends(identity)) -> dict[str, Any]:
        ans = m.ask(body.question)
        m.governance().audit(who.user, who.role, "agent.asked", None,
                             {"question": body.question, "intent": ans.intent, "citations": len(ans.citations),
                              "proposed": [a["id"] for a in ans.proposed_actions]})
        return ans.model_dump(mode="json")

    # ---------------------------------------------------------------- actions
    @app.get("/api/action-types")
    def action_types() -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in m.ontology.active_actions()]

    @app.get("/api/actions")
    def list_actions(status: str | None = None) -> list[dict[str, Any]]:
        return m.governance().list(status)

    @app.get("/api/actions/{action_id}")
    def get_action(action_id: str) -> dict[str, Any]:
        try:
            return m.governance().get(action_id)
        except GovernanceError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/actions")
    def propose(body: ProposeBody, who: Identity = Depends(identity)) -> dict[str, Any]:
        return m.governance().propose(body.action_type, body.params, who.user, who.role, body.rationale)

    @app.post("/api/actions/{action_id}/approve")
    def approve(action_id: str, body: DecisionBody | None = None, who: Identity = Depends(identity)) -> dict[str, Any]:
        body = body or DecisionBody()
        gov = m.governance()
        a = gov.approve(action_id, who.user, who.role, body.note)
        if body.execute:
            a = gov.execute(action_id, who.user, who.role)
        return a

    @app.post("/api/actions/{action_id}/reject")
    def reject(action_id: str, body: DecisionBody | None = None, who: Identity = Depends(identity)) -> dict[str, Any]:
        return m.governance().reject(action_id, who.user, who.role, (body or DecisionBody()).note)

    @app.post("/api/actions/{action_id}/execute")
    def execute(action_id: str, who: Identity = Depends(identity)) -> dict[str, Any]:
        return m.governance().execute(action_id, who.user, who.role)

    # ------------------------------------------------------------------ audit
    @app.get("/api/audit")
    def audit(limit: int = 200) -> dict[str, Any]:
        gov = m.governance()
        return {"entries": gov.audit_log(min(limit, 2000)), "chain_intact": gov.verify_audit_chain()}

    return app


def app_factory() -> FastAPI:
    """For `uvicorn meridian.api:app_factory --factory`."""
    m = Meridian()
    m.bootstrap()
    return create_app(m)
