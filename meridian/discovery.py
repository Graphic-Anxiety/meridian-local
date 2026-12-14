"""Discovery: profile every column of every table in every connected source.

The profile is the evidence base for ontology inference: inferred data type,
null rate, uniqueness, cardinality, samples, the dominant value "shape", and a
semantic type (email, phone, money, date, id, enum, free_text, ...)."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from .connectors import Connector
from .utils import ID_TOKENS, is_blank, parse_date, parse_datetime, parse_number, tokens, value_pattern

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
PHONE_RE = re.compile(r"^\+?[\d\s().-]{7,20}$")
INT_RE = re.compile(r"^-?\d+$")
MONEY_HINTS = {"amount", "price", "cost", "usd", "revenue", "limit", "balance", "total", "fee", "value"}
QTY_HINTS = {"qty", "quantity", "count", "point", "level", "stock", "units"}
NAME_HINTS = {"name", "title"}
DATE_HINTS = {"date", "at", "on", "time", "opened", "closed", "created", "updated", "due"}


class ColumnProfile(BaseModel):
    name: str
    native_type: str = "unknown"
    data_type: str  # integer | float | boolean | date | datetime | string | list | empty
    semantic_type: str  # id | email | phone | money | date | datetime | enum | name | free_text | quantity | number | text | list
    semantic_confidence: float
    null_rate: float
    uniqueness: float  # distinct / non-null
    cardinality: int
    sample_values: list[Any] = Field(default_factory=list)
    top_values: list[tuple[str, int]] = Field(default_factory=list)
    dominant_pattern: str | None = None
    pattern_consistency: float = 0.0
    avg_length: float = 0.0
    min: Any = None
    max: Any = None


class TableProfile(BaseModel):
    source: str
    table: str
    row_count: int
    columns: list[ColumnProfile]

    def column(self, name: str) -> ColumnProfile:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)


class SourceProfile(BaseModel):
    name: str
    kind: str
    writable: bool
    tables: list[TableProfile]


class DiscoveryProfile(BaseModel):
    generated_at: str
    sources: list[SourceProfile]

    def tables(self) -> list[TableProfile]:
        return [t for s in self.sources for t in s.tables]

    def table(self, source: str, table: str) -> TableProfile:
        for t in self.tables():
            if t.source == source and t.table == table:
                return t
        raise KeyError(f"{source}.{table}")

    def source(self, name: str) -> SourceProfile:
        for s in self.sources:
            if s.name == name:
                return s
        raise KeyError(name)


def _infer_data_type(values: list[Any]) -> str:
    if not values:
        return "empty"
    if all(isinstance(v, bool) for v in values):
        return "boolean"
    if all(isinstance(v, list) for v in values):
        return "list"
    strs = [v for v in values if isinstance(v, str)]
    if strs and all(s.strip().lower() in {"true", "false", "yes", "no"} for s in strs) and len(strs) == len(values):
        return "boolean"
    if all(isinstance(v, int) or (isinstance(v, str) and INT_RE.match(v.strip()) and not (len(v.strip()) > 1 and v.strip().startswith("0"))) for v in values):
        return "integer"
    if all(parse_number(v) is not None for v in values):
        return "float"
    if all(isinstance(v, str) for v in values):
        if all(parse_datetime(v) for v in values) and any("T" in v or ":" in v for v in values):
            return "datetime"
        if all(parse_date(v) for v in values):
            return "date"
    return "string"


def _semantic(name: str, data_type: str, values: list[Any], uniqueness: float, cardinality: int,
              pattern_consistency: float, avg_len: float) -> tuple[str, float]:
    toks = set(tokens(name))
    n = len(values) or 1
    if data_type == "list":
        return "list", 0.9
    strs = [str(v) for v in values]
    email_ratio = sum(1 for s in strs if EMAIL_RE.match(s)) / n
    if email_ratio >= 0.9:
        return "email", round(email_ratio, 2)
    if data_type in ("date",):
        return "date", 0.95
    if data_type == "datetime":
        return "datetime", 0.95
    has_dollar = sum(1 for s in strs if "$" in s) / n
    if data_type == "float" and (has_dollar > 0.5 or toks & MONEY_HINTS):
        return "money", 0.95 if has_dollar > 0.5 else 0.85
    if data_type == "string":
        phone_ratio = sum(1 for s in strs if PHONE_RE.match(s) and sum(ch.isdigit() for ch in s) >= 10) / n
        if phone_ratio >= 0.9:
            return "phone", round(phone_ratio, 2)
    id_named = bool(toks & ID_TOKENS) or name.lower() in {"id", "sku", "key"} or "sku" in toks
    if id_named and (uniqueness > 0.95 or data_type in ("integer", "string")) and avg_len < 24:
        code_like = data_type == "integer" or pattern_consistency >= 0.8
        return "id", 0.95 if code_like else 0.7
    if data_type == "string" and uniqueness > 0.98 and pattern_consistency >= 0.95 and avg_len < 16 and any(ch.isdigit() for ch in strs[0]):
        return "id", 0.75
    if data_type in ("integer", "float") and toks & QTY_HINTS:
        return "quantity", 0.85
    if data_type in ("integer", "float"):
        return "number", 0.7
    if data_type == "string":
        if toks & NAME_HINTS:
            return "name", 0.85
        if cardinality <= 12 and (cardinality / n <= 0.5):
            return "enum", 0.9
        if avg_len >= 18 and sum(1 for s in strs if " " in s) / n > 0.8:
            return "free_text", 0.8
    return "text", 0.5


def profile_column(name: str, native_type: str, raw: list[Any]) -> ColumnProfile:
    total = len(raw) or 1
    values = [v for v in raw if not is_blank(v)]
    hashable = [tuple(v) if isinstance(v, list) else v for v in values]
    distinct = set(map(str, hashable))
    cardinality = len(distinct)
    uniqueness = cardinality / len(values) if values else 0.0
    patterns = Counter(value_pattern(v) for v in values if not isinstance(v, list))
    dom, dom_n = (patterns.most_common(1)[0] if patterns else (None, 0))
    consistency = dom_n / len(values) if values else 0.0
    avg_len = sum(len(str(v)) for v in values) / len(values) if values else 0.0
    data_type = _infer_data_type(values)
    sem, conf = _semantic(name, data_type, values, uniqueness, cardinality, consistency, avg_len) if values else ("text", 0.0)
    lo = hi = None
    if data_type in ("integer", "float"):
        nums = [parse_number(v) for v in values]
        nums = [x for x in nums if x is not None]
        lo, hi = (min(nums), max(nums)) if nums else (None, None)
    elif data_type in ("date", "datetime"):
        ds = sorted(d for d in (parse_date(v) for v in values) if d)
        lo, hi = (ds[0].isoformat(), ds[-1].isoformat()) if ds else (None, None)
    top = Counter(map(str, hashable)).most_common(8) if sem in ("enum",) or cardinality <= 12 else []
    samples: list[Any] = []
    for v in values:
        if v not in samples:
            samples.append(v)
        if len(samples) >= 5:
            break
    return ColumnProfile(
        name=name, native_type=native_type, data_type=data_type, semantic_type=sem, semantic_confidence=conf,
        null_rate=round(1 - len(values) / total, 3), uniqueness=round(uniqueness, 3), cardinality=cardinality,
        sample_values=samples, top_values=top, dominant_pattern=dom, pattern_consistency=round(consistency, 3),
        avg_length=round(avg_len, 1), min=lo, max=hi,
    )


def profile_table(conn: Connector, table: str) -> TableProfile:
    rows = conn.read_rows(table)
    schema = conn.schema(table)
    cols = [c.name for c in schema]
    for r in rows:  # JSON sources can have keys missing from some records
        for k in r:
            if k not in cols:
                cols.append(k)
    native = {c.name: c.native_type for c in schema}
    return TableProfile(
        source=conn.name, table=table, row_count=len(rows),
        columns=[profile_column(c, native.get(c, "unknown"), [r.get(c) for r in rows]) for c in cols],
    )


def discover(connectors: dict[str, Connector]) -> DiscoveryProfile:
    sources = []
    for name, conn in connectors.items():
        sources.append(SourceProfile(name=name, kind=conn.kind, writable=conn.writable,
                                     tables=[profile_table(conn, t) for t in conn.list_tables()]))
    return DiscoveryProfile(generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), sources=sources)
