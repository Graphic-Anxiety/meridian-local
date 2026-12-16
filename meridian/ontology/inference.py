"""Ontology inference - the heart of Meridian.

Input: a discovery profile + live connectors. Output: an ``Ontology`` of object
types, properties, links and actions, each with a confidence and rationale.

Pipeline
1. primary keys      uniqueness + completeness + naming + position
2. object types      one candidate per table, then cross-system merge using
                     concept/name similarity + normalized key overlap + label overlap
3. properties        semantic types from discovery; equivalent columns in merged
                     tables are unified when their values agree on matched entities
4. links             value containment (raw, then normalized) x column-name similarity
5. actions           generated from writable sources (see actions.py)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations, product
from typing import Any

from ..connectors import Connector
from ..discovery import ColumnProfile, DiscoveryProfile, TableProfile
from ..llm import CONCEPTS, LLMBackend, TypeNaming, TypeNamingRequest, concept_for, get_llm
from ..vendors import detect_vendor, table_concept
from ..utils import (ID_TOKENS, composite_key, detect_soft_delete, is_blank, key_format, normalize_composite_key, normalize_key,
                     normalize_org_name, plural, similarity, singular, title_case, tokens)
from .actions import generate_actions
from .models import LinkType, ObjectType, Ontology, PropertyDef, SourceRef, TableBinding

MERGE_THRESHOLD = 0.6
LINK_THRESHOLD = 0.55
COMPOSITE_MAX_COLUMNS = 3
COMPOSITE_MAX_CANDIDATES = 10     # columns considered for a composite key (best id-like first)
SEQUENCE_TOKENS = {"line", "seq", "sequence", "pos", "position", "item", "lineno", "ln", "row", "idx", "index", "sub"}
SCOPE_TOKENS = {"company", "comp", "co", "entity", "org", "organization", "site", "division", "branch", "plant", "tenant",
                "ledger", "book", "region", "store", "warehouse", "fiscal", "year", "period"}
HISTORY_TOKENS = {"valid", "effective", "history", "hist", "snapshot", "version", "changed", "audit", "as_of", "asof",
                  "superseded", "revision"}


@dataclass
class TableInfo:
    profile: TableProfile
    rows: list[dict[str, Any]]
    writable: bool
    pk: str = ""
    pk_confidence: float = 0.0
    pk_rationale: str = ""
    norm_keys: set[str] = field(default_factory=set)
    raw_keys: set[str] = field(default_factory=set)
    role: str = "entity"
    role_rationale: str = ""
    key_columns: list[str] = field(default_factory=list)  # set only for composite keys
    vendor: str = ""       # recognized source system (Salesforce, QuickBooks, ...), "" if none
    vendor_concept: str = ""  # concept that vendor uses for this table

    @property
    def composite(self) -> bool:
        return len(self.key_columns) > 1

    @property
    def key_cols(self) -> list[str]:
        return list(self.key_columns) if self.composite else [self.pk]

    def key_of(self, row: dict[str, Any]) -> Any:
        """Raw key of a row: the column value, or the joined values of a composite key."""
        return composite_key(row.get(c) for c in self.key_columns) if self.composite else row.get(self.pk)

    def norm_key_of(self, row: dict[str, Any]) -> str | None:
        if self.composite:
            return normalize_composite_key(row.get(c) for c in self.key_columns)
        return normalize_key(row.get(self.pk))

    def key_values(self) -> list[Any]:
        """Non-blank raw keys of all rows."""
        if not self.composite:
            return self.values(self.pk)
        return [self.key_of(r) for r in self.rows if not any(is_blank(r.get(c)) for c in self.key_columns)]

    @property
    def ref(self) -> tuple[str, str]:
        return (self.profile.source, self.profile.table)

    @property
    def label(self) -> str:
        return f"{self.profile.source}.{self.profile.table}"

    def values(self, col: str) -> list[Any]:
        return [r.get(col) for r in self.rows if not is_blank(r.get(col)) and not isinstance(r.get(col), list)]

    def title_column(self) -> str | None:
        cols = self.profile.columns
        for sem in ("name",):
            c = next((c for c in cols if c.semantic_type == sem), None)
            if c:
                return c.name
        c = next((c for c in cols if c.semantic_type == "free_text"), None)
        return c.name if c else None


# ----------------------------------------------------------------------------- keys
def detect_primary_key(tp: TableProfile) -> tuple[str, float, str]:
    single = singular(tp.table)
    best: tuple[float, str, str] = (0.0, tp.columns[0].name, "fallback: first column")
    for i, c in enumerate(tp.columns):
        if c.null_rate > 0 or c.uniqueness < 1.0 or c.data_type in ("list", "float", "empty"):
            continue
        toks = set(tokens(c.name))
        score, why = 0.5, ["100% unique, no nulls"]
        if c.semantic_type == "id":
            score += 0.25
            why.append("identifier-shaped values")
        if c.name.lower() == "id" or (toks & ID_TOKENS and (single in toks or any(similarity(t, single) > 0.8 for t in toks))) \
                or c.name.lower() in ("sku", "key"):
            score += 0.15
            why.append(f"name '{c.name}' reads as this table's key")
        elif toks & ID_TOKENS:
            score += 0.07
            why.append("id-like name")
        if i == 0:
            score += 0.1
            why.append("first column")
        if score > best[0]:
            best = (min(score, 0.99), c.name, ", ".join(why))
    return best[1], round(best[0], 2), best[2]


def _key_column_score(c: ColumnProfile, position: int) -> tuple[float, list[str]]:
    """How much a column looks like part of a key: id-like naming/values, sequence or scope naming, position."""
    toks = set(tokens(c.name))
    score, why = 0.0, []
    if c.semantic_type == "id" or toks & ID_TOKENS or "sku" in toks:
        score += 0.5
        why.append(f"{c.name} is id-like")
    if toks & SEQUENCE_TOKENS:
        score += 0.3
        why.append(f"{c.name} reads as a line/sequence number")
    elif toks & SCOPE_TOKENS:
        score += 0.3
        why.append(f"{c.name} reads as a scope (company/site/...) that key numbers repeat across")
    if c.semantic_type in ("free_text", "money", "quantity", "email", "phone", "datetime"):
        score -= 0.4
    elif c.semantic_type in ("date", "name"):
        score -= 0.15
    score += max(0.0, 0.1 - 0.02 * position)  # keys tend to come first
    return score, why


def detect_composite_key(tp: TableProfile, rows: list[dict[str, Any]]) -> tuple[list[str], float, str] | None:
    """Smallest column combination (2, else 3 columns) that is unique and complete across all rows.

    Only used when no single column is a key. Among unique combinations of the same size, prefer id-like,
    sequence (line_no) and scope (company) columns near the front of the table. Returns None if nothing fits;
    combinations with no id-like column at all are rejected, since two descriptive columns being unique
    together is usually an accident of the sample.
    """
    if len(rows) < 2:
        return None
    cands = []
    for i, c in enumerate(tp.columns):
        if c.null_rate > 0 or c.data_type in ("list", "float", "empty") or c.cardinality < 2:
            continue
        sc, why = _key_column_score(c, i)
        cands.append((sc, i, c, why))
    cands.sort(key=lambda x: (-x[0], x[1]))
    cands = cands[:COMPOSITE_MAX_CANDIDATES]
    single = singular(tp.table)
    table_toks = set(tokens(tp.table)) | {singular(t) for t in tokens(tp.table)}
    for size in range(2, COMPOSITE_MAX_COLUMNS + 1):
        found: list[tuple[float, list[str], str]] = []
        for combo in combinations(cands, size):
            if not any(sc >= 0.5 for sc, _, _, _ in combo):  # needs at least one id-like column
                continue
            cols = [c.name for _, _, c, _ in sorted(combo, key=lambda x: x[1])]  # table order
            seen = set()
            for r in rows:
                k = tuple(str(r.get(n)) for n in cols)
                if k in seen:
                    break
                seen.add(k)
            else:
                avg = sum(sc for sc, _, _, _ in combo) / size
                why = [w for _, _, _, ws in sorted(combo, key=lambda x: x[1]) for w in ws]
                score = 0.55 + 0.35 * max(0.0, min(avg, 1.0))
                for n in cols:
                    toks = set(tokens(n))
                    rest = toks - ID_TOKENS
                    if not (toks & ID_TOKENS and rest & table_toks):
                        continue
                    if rest == {single}:
                        score += 0.05
                        why.append(f"{n} names this table's own number")
                    else:
                        score += 0.05
                        why.append(f"{n} names the parent this table details")
                    break
                score -= 0.08 * (size - 2)
                if len(rows) < 20:
                    score = min(score, 0.6)
                    why.append(f"only {len(rows)} rows, so uniqueness is weak evidence")
                found.append((score, cols, ", ".join(why)))
        if found:
            found.sort(key=lambda x: -x[0])
            score, cols, why = found[0]
            alt = f"; {len(found) - 1} other unique combination(s) scored lower" if len(found) > 1 else ""
            rationale = (f"no single column is unique and complete; ({', '.join(cols)}) together are unique across "
                         f"all {len(rows)} rows with no nulls" + (f": {why}" if why else "") + alt)
            return cols, round(min(score, 0.9), 2), rationale
    return None


# -------------------------------------------------------------------- table roles
def _id_like(c: ColumnProfile) -> bool:
    return c.semantic_type == "id" or bool(set(tokens(c.name)) & ID_TOKENS)


def classify_table_role(t: "TableInfo") -> tuple[str, str]:
    """entity (a real business object), history (versions of one), junction (pairs two objects) or lookup (codes).

    Only entity tables are merged across systems; treating a history or junction table as an entity is the
    most common way naive inference goes wrong on real ERPs.
    """
    tp, cols = t.profile, t.profile.columns
    name_toks = set(tokens(tp.table))
    hist_cols = [c.name for c in cols if set(tokens(c.name)) & HISTORY_TOKENS]
    if name_toks & {"history", "hist", "audit", "log", "snapshot", "versions", "changes"} or len(hist_cols) >= 2:
        return "history", (f"table name or columns ({', '.join(hist_cols[:3]) or tp.table}) mark it as a history of "
                           "another object, not an object itself")
    key = set(t.key_cols)
    if t.composite and any(set(tokens(n)) & SEQUENCE_TOKENS for n in key):
        return "entity", ""  # parent + line number (order_id, line_no): a line item, not a pairing of two objects
    # line/sequence numbers (line_no) qualify a reference rather than point at another object
    fk_cols = [c for c in cols if _id_like(c) and c.name not in (key if not t.composite else set())
               and not set(tokens(c.name)) & SEQUENCE_TOKENS]
    other = [c for c in cols if not _id_like(c)]
    if len(fk_cols) >= 2 and len(other) <= 2 and len(cols) <= 5:
        return "junction", (f"mostly references ({', '.join(c.name for c in fk_cols[:3])}) with few other columns: "
                            "it pairs other objects")
    if 0 < tp.row_count <= 50 and len(cols) <= 4 and any(set(tokens(c.name)) & {"code", "type", "status", "category"}
                                                         for c in cols) and len(name_toks & {"types", "codes", "statuses",
                                                         "categories", "lookup", "type", "code", "status"}) > 0:
        return "lookup", "small code table (few rows and columns, code/type naming)"
    return "entity", ""


def dense_small_ints(keys: set[str]) -> bool:
    """Keys 1..N (or close): containment against them proves almost nothing, since any small int column fits."""
    try:
        nums = [int(k) for k in keys]
    except (TypeError, ValueError):
        return False
    if not nums:
        return False
    return min(nums) <= 5 and max(nums) <= 3 * len(nums) + 10


# ------------------------------------------------------------------------ merging
class _UnionFind:
    def __init__(self, items: list[tuple[str, str]]) -> None:
        self.p = {i: i for i in items}

    def find(self, x: tuple[str, str]) -> tuple[str, str]:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: tuple[str, str], b: tuple[str, str]) -> None:
        self.p[self.find(a)] = self.find(b)


def _name_similarity(a: str, b: str) -> tuple[float, str]:
    sa, sb = singular(a), singular(b)
    ca, cb = concept_for(sa), concept_for(sb)
    if ca and ca == cb:
        return (1.0 if sa == sb else 0.9), f"'{a}' and '{b}' are the same business concept ({ca})"
    return similarity(sa, sb), f"name similarity '{sa}'~'{sb}'"


def _label_overlap(a: TableInfo, b: TableInfo) -> float:
    ca, cb = a.title_column(), b.title_column()
    if not ca or not cb:
        return 0.0
    na = {normalize_org_name(v) for v in a.values(ca)} - {""}
    nb = {normalize_org_name(v) for v in b.values(cb)} - {""}
    if not na or not nb:
        return 0.0
    return len(na & nb) / min(len(na), len(nb))


def merge_score(a: TableInfo, b: TableInfo) -> dict[str, Any]:
    name_sim, name_why = _name_similarity(a.profile.table, b.profile.table)
    if a.vendor_concept and b.vendor_concept:   # both tables recognized from a vendor's own vocabulary
        if a.vendor_concept == b.vendor_concept:
            name_sim, name_why = 1.0, (f"{a.vendor} '{a.profile.table}' and {b.vendor} '{b.profile.table}' are both "
                                       f"{a.vendor_concept}")
        else:
            name_sim, name_why = 0.0, f"vendors call these different things ({a.vendor_concept} vs {b.vendor_concept})"
    overlap = len(a.norm_keys & b.norm_keys) / max(1, min(len(a.norm_keys), len(b.norm_keys)))
    label = _label_overlap(a, b)
    gated = name_sim >= 0.6 or label >= 0.5
    conf = 0.4 * name_sim + 0.35 * overlap + 0.25 * label if gated else 0.0
    return {
        "tables": [a.label, b.label], "name_similarity": round(name_sim, 3), "key_overlap": round(overlap, 3),
        "label_overlap": round(label, 3), "confidence": round(conf, 3),
        "rationale": f"{name_why}; {overlap:.0%} of keys overlap after normalization "
                     f"(e.g. {next(iter(sorted(a.raw_keys)), '?')} ~ {next(iter(sorted(b.raw_keys)), '?')}); "
                     f"{label:.0%} of display names match after stripping punctuation/suffixes",
    }


# --------------------------------------------------------------------- properties
def _agreement(primary: TableInfo, other: TableInfo, pcol: str, ocol: str, sem: str) -> float:
    pm = {primary.norm_key_of(r): r.get(pcol) for r in primary.rows}
    om = {other.norm_key_of(r): r.get(ocol) for r in other.rows}
    common = [k for k in pm if k in om and not is_blank(pm[k]) and not is_blank(om[k])]
    if len(common) < 3:
        return 0.0
    norm = normalize_org_name if sem in ("name", "text") else (lambda v: str(v).strip().lower())
    return sum(1 for k in common if norm(pm[k]) == norm(om[k])) / len(common)


def _prop_from_column(type_name: str, t: TableInfo, c: ColumnProfile, name: str) -> PropertyDef:
    is_key = c.name in t.key_cols
    rationale = (f"{c.semantic_type} (confidence {c.semantic_confidence:.2f}) from {t.label}.{c.name}: "
                 f"type {c.data_type}, {c.null_rate:.0%} null, {c.uniqueness:.0%} unique, {c.cardinality} distinct")
    if c.dominant_pattern and c.semantic_type == "id":
        rationale += f", pattern {c.dominant_pattern}"
    data_type = "float" if c.semantic_type == "money" else c.data_type
    return PropertyDef(
        id=f"prop:{type_name}.{name}", name=name, display_name=title_case(name), data_type=data_type,
        semantic_type=c.semantic_type, sources=[SourceRef(system=t.profile.source, table=t.profile.table, column=c.name)],
        is_key=is_key, confidence=round(max(c.semantic_confidence, 0.99 if is_key else 0), 2), rationale=rationale,
        enum_values=[v for v, _ in c.top_values] if c.semantic_type == "enum" else [],
    )


def build_properties(type_name: str, group: list[TableInfo]) -> tuple[list[PropertyDef], str]:
    primary, others = group[0], group[1:]
    props: list[PropertyDef] = []
    by_name: dict[str, PropertyDef] = {}
    for c in primary.profile.columns:
        p = _prop_from_column(type_name, primary, c, c.name)
        props.append(p)
        by_name[p.name] = p
    for t in others:
        for c in t.profile.columns:
            if c.name not in t.key_cols:
                best, best_score = None, 0.0
                for pc in primary.profile.columns:
                    if pc.name in primary.key_cols:
                        continue
                    compatible = pc.semantic_type == c.semantic_type or {pc.semantic_type, c.semantic_type} <= {"name", "text"}
                    if not compatible:
                        continue
                    score = _agreement(primary, t, pc.name, c.name, c.semantic_type)
                    if score > best_score:
                        best, best_score = pc, score
                if best is not None and best_score >= 0.6:
                    p = by_name[best.name]
                    p.sources.append(SourceRef(system=t.profile.source, table=t.profile.table, column=c.name))
                    p.rationale += (f"; unified with {t.label}.{c.name} - values agree on {best_score:.0%} of "
                                    f"matched {type_name} records (survivorship: {primary.label} wins conflicts)")
                    continue
            name = c.name if c.name not in by_name else f"{singular(t.profile.table)}_{c.name}"
            p = _prop_from_column(type_name, t, c, name)
            props.append(p)
            by_name[name] = p
    title_col = primary.title_column()
    title = next((p.name for p in props if title_col and p.sources[0].column == title_col and p.sources[0].table == primary.profile.table), None)
    if title is None:
        title = next(p.name for p in props if p.is_key)
    for p in props:
        p.is_title = p.name == title
    return props, title


# -------------------------------------------------------------------------- links
def _type_vocabulary(ot: ObjectType, infos: dict[tuple[str, str], TableInfo]) -> set[str]:
    vocab = {ot.name.lower()} | CONCEPTS.get(ot.name, set())
    for b in ot.bindings:
        vocab.add(singular(b.table))
        for k in b.columns_of_key:
            vocab |= set(tokens(k)) - ID_TOKENS
    return vocab


def _column_name_similarity(col: str, ot: ObjectType, vocab: set[str]) -> tuple[float, str]:
    toks = [t for t in tokens(col) if t not in ID_TOKENS]
    best, why = 0.0, ""
    for t in toks:
        if concept_for(t) == ot.name:
            return 1.0, f"'{t}' is a synonym of {ot.name}"
        for v in vocab:
            s = similarity(singular(t), v)
            if s > best:
                best, why = s, f"'{t}'~'{v}'"
    return best, why


def infer_links(types: list[ObjectType], infos: dict[tuple[str, str], TableInfo]) -> list[LinkType]:
    links: list[LinkType] = []
    type_keys: dict[str, tuple[set[str], set[str]]] = {}
    for ot in types:
        raw, norm = set(), set()
        for b in ot.bindings:
            raw |= infos[(b.system, b.table)].raw_keys
            norm |= infos[(b.system, b.table)].norm_keys
        type_keys[ot.name] = (raw, norm)
    vocabs = {ot.name: _type_vocabulary(ot, infos) for ot in types}

    for ot in types:
        for b in ot.bindings:
            info = infos[(b.system, b.table)]
            for c in info.profile.columns:
                toks = set(tokens(c.name))
                id_like = c.semantic_type == "id" or bool(toks & ID_TOKENS) or "sku" in toks
                if c.name == b.primary_key or not id_like or c.data_type in ("list", "float"):
                    continue
                vals = info.values(c.name)
                if not vals:
                    continue
                raw_vals = {str(v) for v in vals}
                norm_vals = {normalize_key(v) for v in vals} - {None}
                candidates = []
                for target in types:
                    traw, tnorm = type_keys[target.name]
                    raw_c = len(raw_vals & traw) / len(raw_vals)
                    norm_c = len(norm_vals & tnorm) / max(1, len(norm_vals))
                    containment = max(raw_c, 0.95 * norm_c)
                    name_sim, why = _column_name_similarity(c.name, target, vocabs[target.name])
                    weak = dense_small_ints(traw) and name_sim < 0.8
                    if weak:  # small integer keys: containment alone is near-meaningless
                        containment *= 0.5
                        why += "; target keys are small integers 1..N, so value overlap counts for half"
                    if target.name == ot.name and name_sim < 0.9:
                        continue
                    if containment < 0.5 or (name_sim < 0.5 and raw_c < 0.98):
                        continue
                    score = 0.55 * containment + 0.45 * name_sim
                    candidates.append((score, target, containment, raw_c, norm_c, name_sim, why))
                if not candidates:
                    continue
                candidates.sort(key=lambda x: -x[0])
                score, target, containment, raw_c, norm_c, name_sim, why = candidates[0]
                if score < LINK_THRESHOLD:
                    continue
                runner = (f"; next best target {candidates[1][1].name} scored {candidates[1][0]:.2f}"
                          if len(candidates) > 1 else "")
                dangling = len(norm_vals - type_keys[target.name][1])
                sample = sorted(raw_vals)[0]
                how = (f"{raw_c:.0%} of distinct values match {target.name} keys exactly" if raw_c >= 0.5 else
                       f"{norm_c:.0%} of distinct values match {target.name} keys after normalization "
                       f"('{sample}' -> '{normalize_key(sample)}')")
                fwd = target.name.lower()
                if any(l.source_type == ot.name and l.name == fwd for l in links):
                    fwd = "_".join(t for t in tokens(c.name) if t not in ID_TOKENS) or c.name
                links.append(LinkType(
                    id=f"link:{ot.name}.{fwd}", name=fwd, reverse_name=plural(ot.name.lower()),
                    source_type=ot.name, target_type=target.name,
                    via=SourceRef(system=b.system, table=b.table, column=c.name),
                    cardinality="one_to_one" if c.uniqueness >= 0.999 else "many_to_one",
                    containment=round(containment, 3), name_similarity=round(name_sim, 3),
                    value_format=key_format(vals), nullable=c.null_rate > 0,
                    confidence=round(min(score, 0.99), 2),
                    rationale=f"{how}; column name match {why} ({name_sim:.2f})"
                              + (f"; {dangling} dangling value(s)" if dangling else "") + runner,
                ))
                for p in ot.properties:
                    if any(s.system == b.system and s.table == b.table and s.column == c.name for s in p.sources):
                        p.is_foreign_key = True
    return links


def _key_column_similarity(col: str, key_col: str) -> float:
    if col.lower() == key_col.lower():
        return 1.0
    a = "_".join(singular(t) for t in tokens(col) if t not in ID_TOKENS)
    b = "_".join(singular(t) for t in tokens(key_col) if t not in ID_TOKENS)
    return max(similarity(col, key_col), similarity(a, b) if a and b else 0.0)


def _containment(vals: list[Any], keys: list[Any]) -> tuple[float, float, float]:
    raw = {str(v) for v in vals}
    traw = {str(v) for v in keys}
    norm = {normalize_key(v) for v in vals} - {None}
    tnorm = {normalize_key(v) for v in keys} - {None}
    raw_c = len(raw & traw) / max(1, len(raw))
    norm_c = len(norm & tnorm) / max(1, len(norm))
    return max(raw_c, 0.95 * norm_c), raw_c, norm_c


def infer_composite_links(types: list[ObjectType], infos: dict[tuple[str, str], TableInfo],
                          links: list[LinkType]) -> list[LinkType]:
    """Links whose foreign key is a pair (or triple) of columns matching a target's composite key.

    Each target key column is paired with a source column by name similarity and value containment, then the
    whole tuple is checked: e.g. shipments (order_id, line_no) -> order_lines (order_id, line_no) holds only
    if the *pairs* exist, not just each value on its own. Scored like single-column links:
    0.55 x tuple containment + 0.45 x mean column-name similarity.
    """
    out: list[LinkType] = []
    for target in types:
        for tb in target.bindings:
            tinfo = infos[(tb.system, tb.table)]
            if not tinfo.composite:
                continue
            tcols = tinfo.key_cols
            traw = {composite_key(r.get(k) for k in tcols) for r in tinfo.rows
                    if not any(is_blank(r.get(k)) for k in tcols)}
            tnorm = {normalize_composite_key(r.get(k) for k in tcols) for r in tinfo.rows
                     if not any(is_blank(r.get(k)) for k in tcols)}
            for ot in types:
                if ot.name == target.name:
                    continue
                for b in ot.bindings:
                    info = infos[(b.system, b.table)]
                    per: list[list[tuple[float, float, str]]] = []
                    for k in tcols:
                        kvals = tinfo.values(k)
                        opts = []
                        for c in info.profile.columns:
                            if c.data_type in ("list", "float", "empty"):
                                continue
                            vals = info.values(c.name)
                            if not vals:
                                continue
                            ns = _key_column_similarity(c.name, k)
                            cont, raw_c, _ = _containment(vals, kvals)
                            if cont < 0.5 or (ns < 0.6 and raw_c < 0.98):
                                continue
                            opts.append((ns, cont, c.name))
                        opts.sort(key=lambda o: -(o[0] + o[1]))
                        per.append(opts[:3])
                    if not all(per):
                        continue
                    best = None
                    for combo in product(*per):
                        cols = [o[2] for o in combo]
                        if len(set(cols)) < len(cols):
                            continue
                        full = [r for r in info.rows if not any(is_blank(r.get(c)) for c in cols)]
                        if not full:
                            continue
                        sraw = {composite_key(r.get(c) for c in cols) for r in full}
                        snorm = {normalize_composite_key(r.get(c) for c in cols) for r in full}
                        raw_c = len(sraw & traw) / len(sraw)
                        norm_c = len(snorm & tnorm) / len(snorm)
                        containment = max(raw_c, 0.95 * norm_c)
                        name_sim = sum(o[0] for o in combo) / len(combo)
                        if containment < 0.5 or (name_sim < 0.5 and raw_c < 0.98):
                            continue
                        score = 0.55 * containment + 0.45 * name_sim
                        if best is None or score > best[0]:
                            best = (score, cols, combo, containment, raw_c, norm_c, name_sim, sraw, snorm, full)
                    if best is None or best[0] < LINK_THRESHOLD:
                        continue
                    score, cols, combo, containment, raw_c, norm_c, name_sim, sraw, snorm, full = best
                    # what each column alone would claim: shows why the pair is needed
                    singles = ", ".join(f"{c} alone matches {o[1]:.0%} of {k} values" for c, o, k in zip(cols, combo, tcols))
                    pairs = ", ".join(f"{c}~{k} ({o[0]:.2f})" for c, o, k in zip(cols, combo, tcols))
                    dangling = len(snorm - tnorm)
                    sample = min(sraw)
                    how = (f"{raw_c:.0%} of distinct ({', '.join(cols)}) tuples match {target.name} keys "
                           f"({', '.join(tcols)}) exactly" if raw_c >= 0.5 else
                           f"{norm_c:.0%} of distinct ({', '.join(cols)}) tuples match {target.name} keys "
                           f"({', '.join(tcols)}) after normalizing each part")
                    fwd = "_".join(tokens(target.name)) or target.name.lower()
                    if any(l.source_type == ot.name and l.name == fwd for l in [*links, *out]):
                        fwd = "_".join(t for c in cols for t in tokens(c) if t not in ID_TOKENS) or "_".join(cols)
                    unique = len(sraw) == len(full)
                    nullable = any(info.profile.column(c).null_rate > 0 for c in cols)
                    out.append(LinkType(
                        id=f"link:{ot.name}.{fwd}", name=fwd, reverse_name=plural(ot.name.lower()),
                        source_type=ot.name, target_type=target.name,
                        via=SourceRef(system=b.system, table=b.table, column=cols[0]),
                        via_columns=cols, target_columns=list(tcols),
                        cardinality="one_to_one" if unique else "many_to_one",
                        containment=round(containment, 3), name_similarity=round(name_sim, 3),
                        value_format={"kind": "composite", "parts": [key_format(info.values(c)) for c in cols]},
                        nullable=nullable, confidence=round(min(score, 0.99), 2),
                        rationale=(f"COMPOSITE foreign key: {how} (e.g. {sample!r}); columns pair up by name {pairs}; "
                                   f"{singles}, but only the combination identifies one {target.name}"
                                   + (f"; {dangling} dangling tuple(s)" if dangling else "")),
                    ))
                    for p in ot.properties:
                        if any(s.system == b.system and s.table == b.table and s.column in cols for s in p.sources):
                            p.is_foreign_key = True
    return out


# --------------------------------------------------------------------------- main
def infer_ontology(profile: DiscoveryProfile, connectors: dict[str, Connector], llm: LLMBackend | None = None,
                   company: str = "") -> Ontology:
    llm = llm or get_llm()
    infos: dict[tuple[str, str], TableInfo] = {}
    for sp in profile.sources:
        found = detect_vendor([c.name for tp in sp.tables for c in tp.columns])
        for tp in sp.tables:
            info = TableInfo(profile=tp, rows=connectors[sp.name].read_rows(tp.table), writable=sp.writable)
            if found:
                info.vendor, info.vendor_concept = found[0].name, table_concept(found[0], tp.table) or ""
            info.pk, info.pk_confidence, info.pk_rationale = detect_primary_key(tp)
            if info.pk_confidence == 0.0:  # no single column is a key: look for a column combination
                comp = detect_composite_key(tp, info.rows)
                if comp:
                    info.key_columns, info.pk_confidence, info.pk_rationale = comp
                    info.pk = "+".join(info.key_columns)
            info.raw_keys = {str(v) for v in info.key_values()}
            info.norm_keys = ({info.norm_key_of(r) for r in info.rows if not any(is_blank(r.get(c)) for c in info.key_cols)}
                              if info.composite else {normalize_key(v) for v in info.values(info.pk)}) - {None}
            info.role, info.role_rationale = classify_table_role(info)
            infos[info.ref] = info

    # cross-system merge candidates
    refs = list(infos)
    uf = _UnionFind(refs)
    evidence: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for i, a in enumerate(refs):
        for b in refs[i + 1:]:
            if a[0] == b[0]:
                continue  # tables in the same system are distinct entities by construction
            if infos[a].role != "entity" or infos[b].role != "entity":
                continue  # history, junction and lookup tables are never merged
            m = merge_score(infos[a], infos[b])
            if m["confidence"] >= MERGE_THRESHOLD:
                uf.union(a, b)
                evidence.setdefault(a, []).append(m)
    groups: dict[tuple[str, str], list[TableInfo]] = {}
    for r in refs:
        groups.setdefault(uf.find(r), []).append(infos[r])

    types: list[ObjectType] = []
    for members in groups.values():
        members.sort(key=lambda t: (-len(t.profile.columns), -t.profile.row_count))
        merged = len(members) > 1
        primary = members[0]
        req = TypeNamingRequest(tables=[m.ref for m in members],
                                columns=[c.name for m in members for c in m.profile.columns],
                                samples={c.name: c.sample_values[:3] for c in primary.profile.columns},
                                primary_key=primary.pk)
        naming = llm.name_object_type(req)
        if primary.vendor_concept:   # the vendor's own table vocabulary beats a guess
            naming = TypeNaming(name=primary.vendor_concept, description=naming.description, confidence=0.95,
                                rationale=f"recognized {primary.vendor} table '{primary.profile.table}'")
        name = naming.name
        if any(t.name == name for t in types):
            name = f"{name}{title_case(primary.profile.source).replace(' ', '')}"
        props, title = build_properties(name, members)
        ev = [e for m in members for e in evidence.get(m.ref, [])]
        pk_conf = sum(m.pk_confidence for m in members) / len(members)
        if merged:
            merge_conf = max(e["confidence"] for e in ev) if ev else MERGE_THRESHOLD
            conf = 0.45 * pk_conf + 0.25 * naming.confidence + 0.3 * merge_conf
            why = (f"MERGED {len(members)} tables across systems: {ev[0]['rationale'] if ev else ''}. "
                   f"Named '{name}': {naming.rationale}. Key {primary.pk}: {primary.pk_rationale}")
        else:
            conf = 0.6 * pk_conf + 0.4 * naming.confidence
            why = f"Named '{name}': {naming.rationale}. Key {primary.pk}: {primary.pk_rationale}"
            if primary.role != "entity":
                conf *= 0.7
                why = f"{primary.role.upper()} table: {primary.role_rationale}. " + why
        bindings = [TableBinding(system=m.profile.source, table=m.profile.table, primary_key=m.pk,
                                 key_columns=list(m.key_columns), key_confidence=m.pk_confidence,
                                 key_rationale=m.pk_rationale,
                                 key_format=({"kind": "composite", "parts": [key_format(m.values(k)) for k in m.key_cols]}
                                             if m.composite else key_format(m.values(m.pk))),
                                 role="primary" if m is primary else "merged",
                                 row_count=m.profile.row_count, writable=m.writable, table_role=m.role,
                                 soft_delete=detect_soft_delete([c.name for c in m.profile.columns], m.rows))
                    for m in members]
        key_prop = next(p.name for p in props if p.is_key and p.sources[0].table == primary.profile.table)
        types.append(ObjectType(
            id=f"type:{name}", name=name, plural=plural(name), display_name=title_case(name),
            description=naming.description, bindings=bindings, key_property=key_prop, title_property=title,
            properties=props, merge_evidence=ev, confidence=round(min(conf, 0.99), 2), rationale=why,
        ))

    links = infer_links(types, infos)
    links += infer_composite_links(types, infos, links)
    onto = Ontology(company=company, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    generator=llm.name, object_types=types, link_types=links)
    onto.action_types = generate_actions(onto, {k: v.profile for k, v in infos.items()},
                                         {k: v.rows for k, v in infos.items()})
    return onto
