"""Auto-generates typed, governed Actions from writable sources + semantics,
and evaluates their preconditions against the object graph.

Generation rules (only tables in writable systems produce actions):
* nullable link to a person-like type   -> assign_<target>(obj, target)
* nullable link to anything else        -> set_<obj>_<target>(obj, target)   (lower confidence)
* enum property named status/state/stage/priority -> set_<obj>_<prop>(obj, value in enum)
* table with a required link + free-text + enum   -> create_<obj>(target, text, enums...)
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..discovery import TableProfile
from ..utils import singular, tokens
from .models import ActionParam, ActionType, LinkType, ObjectType, Ontology, Precondition, WriteSpec

if TYPE_CHECKING:
    from ..store import Store

PERSON_TYPES = {"Technician", "Employee", "Contact", "User", "Agent", "Owner"}
STATE_WORDS = {"status", "state", "stage", "priority"}
CLOSED_WORDS = {"closed", "resolved", "done", "cancelled", "canceled", "completed", "paid", "closed won", "closed lost"}
OPEN_WORDS = ("open", "new", "pending")


def _snake(name: str) -> str:
    return "_".join(tokens(name))


def _status_prop(ot: ObjectType) -> str | None:
    p = next((p for p in ot.properties if p.semantic_type == "enum" and set(tokens(p.name)) & {"status", "state"}), None)
    return p.name if p else None


def _shared_match_property(onto: Ontology, src: ObjectType, target: ObjectType) -> tuple[str, str] | None:
    """Find an enum property on the target that also exists on the source object or one hop away
    (e.g. technician.region vs ticket.customer.region). Returns (target_path, source_path)."""
    for tp in target.properties:
        if tp.semantic_type != "enum" or tp.is_key:
            continue
        if src.prop(tp.name):
            return tp.name, tp.name
        for link in onto.link_types:
            if link.source_type == src.name and link.target_type != target.name:
                hop = onto.type(link.target_type)
                if hop and hop.prop(tp.name):
                    return tp.name, f"{link.name}.{tp.name}"
    return None


def generate_actions(onto: Ontology, profiles: dict[tuple[str, str], TableProfile],
                     rows: dict[tuple[str, str], list[dict[str, Any]]]) -> list[ActionType]:
    actions: list[ActionType] = []
    for ot in onto.object_types:
        for b in ot.bindings:
            if not b.writable or b.is_composite:
                continue  # write-back addresses one row by one key column; composite-keyed tables stay read-only
            tp = profiles[(b.system, b.table)]
            obj = _snake(ot.name)
            status_prop = _status_prop(ot)
            closed_vals: list[str] = []
            if status_prop:
                closed_vals = [v for v in ot.prop(status_prop).enum_values if v.lower() in CLOSED_WORDS]  # type: ignore[union-attr]
            base_pre = []
            if status_prop and closed_vals:
                base_pre.append(Precondition(kind="status_not_in", description=f"{ot.name} must not be {'/'.join(closed_vals)}",
                                             args={"param": obj, "property": status_prop, "values": closed_vals}))
            links = [l for l in onto.link_types if l.source_type == ot.name and l.via.table == b.table
                     and l.via.system == b.system and not l.is_composite]

            # ---- assign / set link ------------------------------------------------------
            for l in links:
                if not l.nullable:
                    continue
                target = onto.type(l.target_type)
                assert target is not None
                tgt = _snake(target.name)
                person = target.name in PERSON_TYPES
                name = f"assign_{tgt}" if person else f"set_{obj}_{tgt}"
                pre = list(base_pre)
                pre.append(Precondition(kind="object_exists", description=f"{target.name} must exist",
                                        args={"param": tgt}))
                match = _shared_match_property(onto, ot, target)
                if match:
                    pre.append(Precondition(
                        kind="property_match",
                        description=f"{target.name} {match[0]} must match {ot.name} {match[1].replace('.', ' ')} (when known)",
                        args={"left": f"{tgt}.{match[0]}", "right": f"{obj}.{match[1]}", "allow_missing": True}))
                list_prop = next((p for p in target.properties if p.data_type == "list"), None)
                text_prop = next((p for p in ot.properties if p.semantic_type == "free_text"), None)
                if list_prop and text_prop:
                    pre.append(Precondition(
                        kind="enum_member", blocking=False,
                        description=f"{target.name} {list_prop.name} should cover the work described in {ot.name} {text_prop.name}",
                        args={"mode": "keyword_overlap", "list": f"{tgt}.{list_prop.name}", "text": f"{obj}.{text_prop.name}"}))
                actions.append(ActionType(
                    id=f"action:{name}", name=name,
                    display_name=f"Assign {target.display_name}" if person else f"Set {ot.display_name} {target.display_name}",
                    description=f"Set the {target.name} responsible for a {ot.name} (writes {b.system}.{b.table}.{l.via.column}).",
                    object_type=ot.name,
                    parameters=[ActionParam(name=obj, kind="object", object_type=ot.name),
                                ActionParam(name=tgt, kind="object", object_type=target.name)],
                    preconditions=pre, required_role="operator",
                    write=WriteSpec(system=b.system, table=b.table, operation="update", key_param=obj,
                                    key_column=b.primary_key, column_map={l.via.column: f"param:{tgt}"},
                                    link_formats={l.via.column: l.value_format}),
                    confidence=round(min(l.confidence, ot.confidence) * (0.95 if person else 0.72), 2),
                    rationale=(f"{b.system} is writable and {b.table}.{l.via.column} is a nullable link to {target.name} "
                               f"({l.confidence:.2f}); {'person-like target -> assignment' if person else 'non-person target -> generic setter (review)'}"),
                ))

            # ---- enum setters --------------------------------------------------------------
            for p in ot.properties:
                if p.semantic_type != "enum" or not (set(tokens(p.name)) & STATE_WORDS):
                    continue
                if not any(s.system == b.system and s.table == b.table for s in p.sources):
                    continue
                col = next(s.column for s in p.sources if s.table == b.table)
                name = f"set_{obj}_{p.name}"
                pre = [Precondition(kind="enum_member", description=f"{p.name} must be one of {p.enum_values}",
                                    args={"param": p.name, "values": p.enum_values})]
                actions.append(ActionType(
                    id=f"action:{name}", name=name, display_name=f"Set {ot.display_name} {p.display_name}",
                    description=f"Change a {ot.name}'s {p.name} (writes {b.system}.{b.table}.{col}).",
                    object_type=ot.name,
                    parameters=[ActionParam(name=obj, kind="object", object_type=ot.name),
                                ActionParam(name=p.name, kind="enum", enum_values=p.enum_values)],
                    preconditions=pre, required_role="operator",
                    write=WriteSpec(system=b.system, table=b.table, operation="update", key_param=obj,
                                    key_column=b.primary_key, column_map={col or p.name: f"param:{p.name}"}),
                    confidence=round(min(p.confidence, ot.confidence) * 0.95, 2),
                    rationale=f"{b.table}.{col} is an enum ({len(p.enum_values)} values) in writable source {b.system}",
                ))

            # ---- create -----------------------------------------------------------------
            required_links = [l for l in links if not l.nullable]
            text_col = next((c for c in tp.columns if c.semantic_type == "free_text"), None)
            if required_links and text_col:
                l = required_links[0]
                target = onto.type(l.target_type)
                assert target is not None
                tgt = _snake(target.name)
                params = [ActionParam(name=tgt, kind="object", object_type=target.name),
                          ActionParam(name=text_col.name, kind="string", description="free text")]
                cmap: dict[str, str] = {b.primary_key: "nextkey", l.via.column: f"param:{tgt}", text_col.name: f"param:{text_col.name}"}
                for c in tp.columns:
                    if c.name in cmap:
                        continue
                    if c.semantic_type == "enum" and set(tokens(c.name)) & {"status", "state"}:
                        vals = [v for v, _ in c.top_values]
                        default = next((v for w in OPEN_WORDS for v in vals if v.lower() == w), vals[0] if vals else "open")
                        cmap[c.name] = f"const:{default}"
                    elif c.semantic_type == "enum":
                        params.append(ActionParam(name=c.name, kind="enum", enum_values=[v for v, _ in c.top_values]))
                        cmap[c.name] = f"param:{c.name}"
                    elif c.semantic_type in ("datetime", "date") and set(tokens(c.name)) & {"opened", "created", "at"}:
                        cmap[c.name] = "now"
                    else:
                        cmap[c.name] = "const:"
                name = f"create_{obj}"
                actions.append(ActionType(
                    id=f"action:{name}", name=name, display_name=f"Create {ot.display_name}",
                    description=f"Open a new {ot.name} for a {target.name} (inserts into {b.system}.{b.table}).",
                    object_type=ot.name, parameters=params,
                    preconditions=[Precondition(kind="object_exists", description=f"{target.name} must exist", args={"param": tgt})]
                    + [Precondition(kind="enum_member", description=f"{p.name} must be one of {p.enum_values}",
                                    args={"param": p.name, "values": p.enum_values}) for p in params if p.kind == "enum"],
                    required_role="operator",
                    write=WriteSpec(system=b.system, table=b.table, operation="insert", key_column=b.primary_key,
                                    column_map=cmap, link_formats={l.via.column: l.value_format}),
                    confidence=round(min(l.confidence, ot.confidence) * 0.9, 2),
                    rationale=(f"{b.table} has a required link to {target.name} ({l.via.column}) and free-text "
                               f"'{text_col.name}'; new keys follow pattern {b.key_format}"),
                ))
    return actions


# ------------------------------------------------------------------- evaluation
def _resolve_path(path: str, params: dict[str, Any], store: "Store", onto: Ontology) -> Any:
    """Resolve 'ticket.customer.region' given params {'ticket': 'Ticket:TCK-1001'}."""
    head, *rest = path.split(".")
    current: Any = params.get(head)
    for i, part in enumerate(rest):
        if current is None:
            return None
        obj = store.get_object(current) if isinstance(current, str) else None
        if obj is None:
            return None
        if i == len(rest) - 1 and part in obj["properties"]:
            return obj["properties"][part]
        nxt = store.traverse(obj["id"], part)
        current = nxt[0]["id"] if nxt else None
    return current


def evaluate_preconditions(action: ActionType, params: dict[str, Any], store: "Store", onto: Ontology) -> list[dict[str, Any]]:
    """Return a list of {description, ok, blocking, detail}."""
    results = []
    for pc in action.preconditions:
        ok, detail = True, ""
        a = pc.args
        if pc.kind == "object_exists":
            oid = params.get(a["param"])
            ok = bool(oid) and store.get_object(oid) is not None
            detail = f"{oid} {'found' if ok else 'not found'}"
        elif pc.kind == "status_not_in":
            val = _resolve_path(f"{a['param']}.{a['property']}", params, store, onto)
            ok = val not in a["values"]
            detail = f"current {a['property']} = {val!r}"
        elif pc.kind == "property_match":
            left = _resolve_path(a["left"], params, store, onto)
            right = _resolve_path(a["right"], params, store, onto)
            if left is None or right is None:
                ok, detail = bool(a.get("allow_missing")), f"{a['left']}={left!r}, {a['right']}={right!r} (unknown - allowed)"
            else:
                ok, detail = str(left).lower() == str(right).lower(), f"{a['left']}={left!r}, {a['right']}={right!r}"
        elif pc.kind == "enum_member" and a.get("mode") == "keyword_overlap":
            lst = _resolve_path(a["list"], params, store, onto) or []
            text = str(_resolve_path(a["text"], params, store, onto) or "").lower()
            hits = [s for s in lst if singular(str(s).lower()) in text]
            ok, detail = bool(hits), f"skills {lst} vs text -> {'match: ' + ', '.join(hits) if hits else 'no match'}"
        elif pc.kind == "enum_member":
            val = params.get(a["param"])
            ok, detail = val in a["values"], f"{a['param']}={val!r}"
        results.append({"description": pc.description, "ok": ok, "blocking": pc.blocking, "detail": detail})
    return results


__all__ = ["generate_actions", "evaluate_preconditions", "LinkType"]
