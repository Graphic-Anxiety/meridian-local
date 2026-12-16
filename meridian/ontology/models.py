"""Pydantic models for the business ontology. Every element carries a
confidence score, a human-readable rationale and a review status."""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Literal

import yaml
from pydantic import BaseModel, Field


class Status(str, Enum):
    proposed = "proposed"
    approved = "approved"
    rejected = "rejected"


class Element(BaseModel):
    id: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    status: Status = Status.proposed

    @property
    def kind(self) -> str:
        return self.id.split(":", 1)[0]


class SourceRef(BaseModel):
    system: str
    table: str
    column: str | None = None

    def __str__(self) -> str:
        return f"{self.system}.{self.table}" + (f".{self.column}" if self.column else "")


class TableBinding(BaseModel):
    """One physical table backing an object type.

    ``primary_key`` names the key column. When no single column is a key, ``key_columns`` lists the columns
    whose combination is (e.g. ``["order_id", "line_no"]``) and ``primary_key`` holds them joined with '+'
    as a display label only; use ``columns_of_key`` / ``is_composite`` rather than reading it as a column.
    """
    system: str
    table: str
    primary_key: str
    key_columns: list[str] = Field(default_factory=list)  # set only for composite keys (2+ columns)
    key_confidence: float = 0.0
    key_rationale: str = ""
    key_format: dict[str, Any] = Field(default_factory=dict)
    role: Literal["primary", "merged"] = "primary"
    row_count: int = 0
    writable: bool = False
    table_role: Literal["entity", "history", "junction", "lookup"] = "entity"
    soft_delete: dict[str, Any] = Field(default_factory=dict)  # {"column", "kind": flag|timestamp|status, "values"}

    @property
    def is_composite(self) -> bool:
        return len(self.key_columns) > 1

    @property
    def columns_of_key(self) -> list[str]:
        return list(self.key_columns) if self.is_composite else [self.primary_key]


class PropertyDef(Element):
    name: str
    display_name: str
    data_type: str
    semantic_type: str
    sources: list[SourceRef]
    is_key: bool = False
    is_title: bool = False
    is_foreign_key: bool = False
    enum_values: list[str] = Field(default_factory=list)


class ObjectType(Element):
    name: str
    plural: str
    display_name: str
    description: str = ""
    bindings: list[TableBinding]
    key_property: str
    title_property: str
    properties: list[PropertyDef] = Field(default_factory=list)
    merge_evidence: list[dict[str, Any]] = Field(default_factory=list)

    def prop(self, name: str) -> PropertyDef | None:
        return next((p for p in self.properties if p.name == name), None)

    def binding(self, system: str, table: str) -> TableBinding | None:
        return next((b for b in self.bindings if b.system == system and b.table == table), None)

    @property
    def primary_binding(self) -> TableBinding:
        return next(b for b in self.bindings if b.role == "primary")


class LinkType(Element):
    name: str  # forward relation name, e.g. "customer"
    reverse_name: str  # e.g. "tickets"
    source_type: str
    target_type: str
    via: SourceRef  # FK column (for a composite link: its first column)
    via_columns: list[str] = Field(default_factory=list)  # composite links only: FK columns, in target key order
    target_columns: list[str] = Field(default_factory=list)  # composite links only: the target's key columns
    cardinality: Literal["many_to_one", "one_to_one"] = "many_to_one"
    containment: float
    name_similarity: float
    value_format: dict[str, Any] = Field(default_factory=dict)
    nullable: bool = False

    @property
    def is_composite(self) -> bool:
        return len(self.via_columns) > 1

    @property
    def via_label(self) -> str:
        """'erp.shipments.order_id+line_no' for composite links, else str(via)."""
        if self.is_composite:
            return f"{self.via.system}.{self.via.table}.{'+'.join(self.via_columns)}"
        return str(self.via)


class ActionParam(BaseModel):
    name: str
    kind: Literal["object", "enum", "string"]
    object_type: str | None = None
    enum_values: list[str] = Field(default_factory=list)
    required: bool = True
    description: str = ""


class Precondition(BaseModel):
    kind: Literal["property_match", "status_not_in", "enum_member", "object_exists"]
    description: str
    args: dict[str, Any] = Field(default_factory=dict)
    blocking: bool = True


class WriteSpec(BaseModel):
    system: str
    table: str
    operation: Literal["update", "insert"]
    key_param: str | None = None  # for update: which object param identifies the row
    key_column: str | None = None
    column_map: dict[str, str] = Field(default_factory=dict)  # column -> "param:<name>" | "const:<v>" | "now" | "nextkey"
    link_formats: dict[str, dict[str, Any]] = Field(default_factory=dict)  # column -> key format for object params


class ActionType(Element):
    name: str
    display_name: str
    description: str
    object_type: str
    parameters: list[ActionParam]
    preconditions: list[Precondition] = Field(default_factory=list)
    required_role: Literal["viewer", "operator", "admin"] = "operator"
    write: WriteSpec

    def param(self, name: str) -> ActionParam | None:
        return next((p for p in self.parameters if p.name == name), None)


class Ontology(BaseModel):
    version: int = 1
    company: str = ""
    generated_at: str = ""
    generator: str = "heuristic"
    object_types: list[ObjectType] = Field(default_factory=list)
    link_types: list[LinkType] = Field(default_factory=list)
    action_types: list[ActionType] = Field(default_factory=list)
    entity_resolution: dict[str, Any] = Field(default_factory=dict)

    # ---- lookup -----------------------------------------------------------------
    def type(self, name: str) -> ObjectType | None:
        return next((t for t in self.object_types if t.name == name), None)

    def action(self, name: str) -> ActionType | None:
        return next((a for a in self.action_types if a.name == name), None)

    def elements(self) -> Iterator[Element]:
        for t in self.object_types:
            yield t
            yield from t.properties
        yield from self.link_types
        yield from self.action_types

    def element(self, element_id: str) -> Element | None:
        return next((e for e in self.elements() if e.id == element_id), None)

    def type_for_table(self, system: str, table: str) -> ObjectType | None:
        return next((t for t in self.object_types if t.binding(system, table)), None)

    # ---- review workflow ----------------------------------------------------------
    def set_status(self, element_id: str, status: Status | str) -> Element:
        el = self.element(element_id)
        if el is None:
            raise KeyError(f"no ontology element '{element_id}'")
        el.status = Status(status)
        return el

    def approve_all_above(self, threshold: float) -> int:
        """Approve every still-proposed element with confidence >= threshold.
        Low-confidence elements stay 'proposed' for a human to review."""
        n = 0
        for el in self.elements():
            if el.status == Status.proposed and el.confidence >= threshold:
                el.status = Status.approved
                n += 1
        return n

    def is_reviewed(self) -> bool:
        return any(e.status != Status.proposed for e in self.elements())

    # ---- active view (what the build/agent use) -------------------------------------
    def active_types(self) -> list[ObjectType]:
        return [t for t in self.object_types if t.status == Status.approved]

    def active_links(self) -> list[LinkType]:
        names = {t.name for t in self.active_types()}
        return [l for l in self.link_types if l.status == Status.approved
                and l.source_type in names and l.target_type in names]

    def active_actions(self) -> list[ActionType]:
        names = {t.name for t in self.active_types()}
        return [a for a in self.action_types if a.status == Status.approved and a.object_type in names]

    def links_from(self, type_name: str) -> list[LinkType]:
        return [l for l in self.active_links() if l.source_type == type_name]

    def links_to(self, type_name: str) -> list[LinkType]:
        return [l for l in self.active_links() if l.target_type == type_name]

    # ---- persistence ------------------------------------------------------------
    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=120)

    def save(self, path: Path) -> None:
        path.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Ontology":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python -m meridian infer` first")
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def summary_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for t in self.object_types:
            src = " + ".join(f"{b.system}.{b.table}" for b in t.bindings)
            rows.append({"kind": "object", "element": t.name, "detail": f"{src} (key {t.primary_binding.primary_key if t.primary_binding.is_composite else t.key_property}, "
                                                                f"{len(t.properties)} props)",
                         "confidence": t.confidence, "status": t.status.value})
        for l in self.link_types:
            rows.append({"kind": "link", "element": f"{l.source_type}.{l.name} -> {l.target_type}",
                         "detail": f"via {l.via_label} (containment {l.containment:.2f})",
                         "confidence": l.confidence, "status": l.status.value})
        for a in self.action_types:
            rows.append({"kind": "action", "element": a.name,
                         "detail": f"{a.write.operation} {a.write.system}.{a.write.table} (role {a.required_role})",
                         "confidence": a.confidence, "status": a.status.value})
        return rows
