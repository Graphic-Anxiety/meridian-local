"""The unified object graph (meridian.db) and the materializer that builds it.

Tables
    objects(id, type, key, title, properties_json)       one row per resolved business object
    links(src, rel, dst)                                 typed edges (rel = forward link name)
    lineage(object_id, property, source_system, source_table, source_column, source_key, survivor)
    source_keys(object_id, system, tbl, key_column, raw_key)   which source rows back an object
    aliases(type, norm_key, object_id, method, score)    entity-resolution decisions
    meta(k, v)                                           build report etc.

Entity resolution: rows of the primary table define objects. Rows from merged
tables attach by normalized key ('ACC-0012' -> '12'); if the key is unknown,
by normalized display name ('CASCADE FOODS INC.' == 'Cascade Foods Inc');
otherwise they become new objects. Every decision is recorded in ``aliases``.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .connectors import Connector
from .ontology.models import LinkType, ObjectType, Ontology, PropertyDef, Status, TableBinding
from .utils import (composite_key, is_blank, is_soft_deleted, normalize_composite_key, normalize_key, normalize_org_name,
                    parse_date, parse_datetime, parse_number, similarity, split_composite_key)

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (id TEXT PRIMARY KEY, type TEXT NOT NULL, key TEXT NOT NULL, title TEXT,
    properties_json TEXT NOT NULL, updated_at TEXT);
CREATE INDEX IF NOT EXISTS ix_objects_type ON objects(type);
CREATE TABLE IF NOT EXISTS links (src TEXT NOT NULL, rel TEXT NOT NULL, dst TEXT NOT NULL, PRIMARY KEY (src, rel, dst));
CREATE INDEX IF NOT EXISTS ix_links_dst ON links(dst, rel);
CREATE TABLE IF NOT EXISTS lineage (object_id TEXT NOT NULL, property TEXT NOT NULL, source_system TEXT, source_table TEXT,
    source_column TEXT, source_key TEXT, survivor INTEGER DEFAULT 1,
    PRIMARY KEY (object_id, property, source_system, source_table));
CREATE TABLE IF NOT EXISTS source_keys (object_id TEXT NOT NULL, system TEXT NOT NULL, tbl TEXT NOT NULL,
    key_column TEXT NOT NULL, raw_key TEXT NOT NULL, PRIMARY KEY (system, tbl, raw_key));
CREATE INDEX IF NOT EXISTS ix_source_keys_obj ON source_keys(object_id);
CREATE TABLE IF NOT EXISTS aliases (type TEXT NOT NULL, norm_key TEXT NOT NULL, object_id TEXT NOT NULL,
    method TEXT NOT NULL, score REAL, PRIMARY KEY (type, norm_key));
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def coerce(value: Any, prop: PropertyDef) -> Any:
    """Unify representations: money strings -> float, US dates -> ISO, '15' -> 15."""
    if is_blank(value):
        return None
    try:
        if prop.data_type == "list":
            return list(value) if isinstance(value, (list, tuple)) else [value]
        if prop.semantic_type == "money" or prop.data_type == "float":
            return parse_number(value)
        if prop.data_type == "integer" and prop.semantic_type != "id":
            n = parse_number(value)
            return int(n) if n is not None else value
        if prop.data_type == "date":
            d = parse_date(value)
            return d.isoformat() if d else value
        if prop.data_type == "datetime":
            dt = parse_datetime(value)
            return dt.isoformat() if dt else value
    except (TypeError, ValueError):
        return value
    if prop.semantic_type == "id" and isinstance(value, int):
        return value
    return value.strip() if isinstance(value, str) else value


class Store:
    def __init__(self, db_path: Path, ontology: Ontology | None = None) -> None:
        self.db_path = Path(db_path)
        self.ontology = ontology
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ------------------------------------------------------------------ writes
    def reset_graph(self) -> None:
        with self.conn() as c:
            for t in ("objects", "links", "lineage", "source_keys", "aliases"):
                c.execute(f"DELETE FROM {t}")

    def set_meta(self, k: str, v: Any) -> None:
        with self.conn() as c:
            c.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, json.dumps(v, default=str)))

    def get_meta(self, k: str, default: Any = None) -> Any:
        with self.conn() as c:
            r = c.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return json.loads(r["v"]) if r else default

    # ------------------------------------------------------------------- reads
    @staticmethod
    def _row(r: sqlite3.Row) -> dict[str, Any]:
        return {"id": r["id"], "type": r["type"], "key": r["key"], "title": r["title"],
                "properties": json.loads(r["properties_json"])}

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM objects WHERE id=?", (object_id,)).fetchone()
            if not r:
                return None
            obj = self._row(r)
            obj["sources"] = [dict(s) for s in c.execute(
                "SELECT system, tbl AS \"table\", key_column, raw_key FROM source_keys WHERE object_id=? ORDER BY system",
                (object_id,))]
            obj["resolution"] = [dict(a) for a in c.execute(
                "SELECT norm_key, method, score FROM aliases WHERE object_id=?", (object_id,))]
        return obj

    def objects(self, type_name: str | None = None) -> list[dict[str, Any]]:
        with self.conn() as c:
            if type_name:
                rows = c.execute("SELECT * FROM objects WHERE type=? ORDER BY id", (type_name,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM objects ORDER BY type, id").fetchall()
        return [self._row(r) for r in rows]

    def search(self, query: str = "", type_name: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        terms = [t for t in query.lower().split() if t]
        sql, args = "SELECT * FROM objects WHERE 1=1", []
        if type_name:
            sql += " AND type=?"
            args.append(type_name)
        for t in terms:
            sql += " AND (lower(title) LIKE ? OR lower(properties_json) LIKE ? OR lower(id) LIKE ?)"
            args += [f"%{t}%"] * 3
        with self.conn() as c:
            rows = [self._row(r) for r in c.execute(sql, args).fetchall()]
        rows.sort(key=lambda o: (0 if all(t in (o["title"] or "").lower() for t in terms) else 1, o["type"], o["id"]))
        return rows[:limit]

    def counts(self) -> dict[str, int]:
        with self.conn() as c:
            return {r["type"]: r["n"] for r in c.execute("SELECT type, COUNT(*) n FROM objects GROUP BY type ORDER BY type")}

    def link_count(self) -> int:
        with self.conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM links").fetchone()[0])

    def _type_of(self, object_id: str) -> str:
        return object_id.split(":", 1)[0]

    def traverse(self, object_id: str, rel: str) -> list[dict[str, Any]]:
        """Follow a forward link name (ticket -> 'customer') or a reverse name (customer -> 'tickets')."""
        otype = self._type_of(object_id)
        ids: list[str] = []
        links = self.ontology.active_links() if self.ontology else []
        with self.conn() as c:
            for l in links:
                if l.source_type == otype and l.name == rel:
                    ids += [r["dst"] for r in c.execute("SELECT dst FROM links WHERE src=? AND rel=?", (object_id, l.name))]
                if l.target_type == otype and l.reverse_name == rel:
                    ids += [r["src"] for r in c.execute(
                        "SELECT src FROM links WHERE dst=? AND rel=? AND src LIKE ?", (object_id, l.name, f"{l.source_type}:%"))]
        out = []
        for i in dict.fromkeys(ids):
            o = self.get_object(i)
            if o:
                o.pop("sources", None)
                o.pop("resolution", None)
                out.append(o)
        return out

    def neighbors(self, object_id: str) -> list[dict[str, Any]]:
        otype = self._type_of(object_id)
        out = []
        with self.conn() as c:
            fwd = c.execute("SELECT rel, dst AS other FROM links WHERE src=?", (object_id,)).fetchall()
            back = c.execute("SELECT rel, src AS other FROM links WHERE dst=?", (object_id,)).fetchall()
            titles = {r["id"]: (r["type"], r["title"]) for r in c.execute(
                f"SELECT id, type, title FROM objects WHERE id IN ({','.join('?' * (len(fwd) + len(back))) or 'NULL'})",
                [r["other"] for r in [*fwd, *back]])}
        rev_names = {(l.name, l.source_type): l.reverse_name for l in (self.ontology.link_types if self.ontology else [])
                     if l.target_type == otype}
        for r in fwd:
            t, title = titles.get(r["other"], ("?", r["other"]))
            out.append({"direction": "out", "rel": r["rel"], "id": r["other"], "type": t, "title": title})
        for r in back:
            t, title = titles.get(r["other"], ("?", r["other"]))
            out.append({"direction": "in", "rel": rev_names.get((r["rel"], t), f"{r['rel']}_of"), "id": r["other"],
                        "type": t, "title": title})
        return out

    def lineage(self, object_id: str, prop: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM lineage WHERE object_id=?"
        args: list[Any] = [object_id]
        if prop:
            sql += " AND property=?"
            args.append(prop)
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql + " ORDER BY property, survivor DESC", args)]

    def source_key(self, object_id: str, system: str, table: str) -> dict[str, Any] | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM source_keys WHERE object_id=? AND system=? AND tbl=?", (object_id, system, table)).fetchone()
        return dict(r) if r else None


class Materializer:
    """Builds and incrementally re-syncs the object graph from source connectors."""

    def __init__(self, store: Store, ontology: Ontology, connectors: dict[str, Connector]) -> None:
        self.store = store
        self.ontology = ontology
        self.connectors = connectors
        store.ontology = ontology

    # ---------------------------------------------------------------- helpers
    def _props_for(self, ot: ObjectType) -> list[PropertyDef]:
        return [p for p in ot.properties if p.status != Status.rejected]

    @staticmethod
    def _raw_key(row: dict[str, Any], b: TableBinding) -> str:
        """Stable key of a source row. Composite keys join their columns with an escaped '|' (see composite_key)."""
        if b.is_composite:
            return composite_key(row.get(k) for k in b.key_columns)
        return str(row.get(b.primary_key))

    @staticmethod
    def _norm_key(row: dict[str, Any], b: TableBinding) -> str:
        if b.is_composite:
            return normalize_composite_key(row.get(k) for k in b.key_columns)
        raw = row.get(b.primary_key)
        return normalize_key(raw) or str(raw)

    def _resolve_entity(self, c: sqlite3.Connection, ot: ObjectType, b: TableBinding, row: dict[str, Any]) -> tuple[str, str, float]:
        raw = self._raw_key(row, b) if b.is_composite else row.get(b.primary_key)
        norm = self._norm_key(row, b)
        merged = len(ot.bindings) > 1
        hit = c.execute("SELECT object_id FROM source_keys WHERE system=? AND tbl=? AND raw_key=?",
                        (b.system, b.table, str(raw))).fetchone()
        if hit:
            return hit["object_id"], "existing", 1.0
        if b.role == "primary" or not merged:
            return f"{ot.name}:{norm if merged else raw}", "key", 1.0
        # merged binding: 1) normalized key
        a = c.execute("SELECT object_id FROM aliases WHERE type=? AND norm_key=?", (ot.name, norm)).fetchone()
        if a and not c.execute("SELECT 1 FROM source_keys WHERE object_id=? AND system=? AND tbl=?",
                               (a["object_id"], b.system, b.table)).fetchone():
            return a["object_id"], "key", 1.0
        # 2) normalized display name against objects not yet backed by this table
        title_prop = ot.prop(ot.title_property)
        col = next((s.column for s in (title_prop.sources if title_prop else []) if s.system == b.system and s.table == b.table), None)
        if col and not is_blank(row.get(col)):
            target = normalize_org_name(row.get(col))
            best, best_s = None, 0.0
            for r in c.execute("""SELECT id, title FROM objects o WHERE type=? AND NOT EXISTS
                       (SELECT 1 FROM source_keys s WHERE s.object_id=o.id AND s.system=? AND s.tbl=?)""",
                               (ot.name, b.system, b.table)):
                s = similarity(normalize_org_name(r["title"]), target)
                if s > best_s:
                    best, best_s = r["id"], s
            if best and best_s >= 0.92:
                return best, "name", round(best_s, 3)
        return f"{ot.name}:{norm}", "new", 1.0

    def _ingest_row(self, c: sqlite3.Connection, ot: ObjectType, b: TableBinding, row: dict[str, Any]) -> tuple[str, str]:
        obj_id, method, score = self._resolve_entity(c, ot, b, row)
        raw = self._raw_key(row, b)
        existing = c.execute("SELECT properties_json FROM objects WHERE id=?", (obj_id,)).fetchone()
        props: dict[str, Any] = json.loads(existing["properties_json"]) if existing else {}
        for p in self._props_for(ot):
            for s in p.sources:
                if s.system != b.system or s.table != b.table or s.column is None:
                    continue
                v = coerce(row.get(s.column), p)
                wins = b.role == "primary" or props.get(p.name) is None
                if wins:
                    props[p.name] = v
                elif b.role != "primary":
                    props.setdefault(p.name, None)
                c.execute("INSERT OR REPLACE INTO lineage VALUES (?,?,?,?,?,?,?)",
                          (obj_id, p.name, b.system, b.table, s.column, raw, 1 if wins else 0))
        key = obj_id.split(":", 1)[1]
        title_prop = ot.prop(ot.title_property)
        if b.is_composite and (title_prop is None or title_prop.is_key):
            title = key  # one column of a composite key is not a name; show the whole key
        else:
            title = props.get(ot.title_property) or key
        c.execute("INSERT OR REPLACE INTO objects VALUES (?,?,?,?,?,?)",
                  (obj_id, ot.name, key, str(title), json.dumps(props, default=str), _now()))
        c.execute("INSERT OR REPLACE INTO source_keys VALUES (?,?,?,?,?)", (obj_id, b.system, b.table, b.primary_key, raw))
        norm = self._norm_key(row, b) if b.is_composite else (normalize_key(row.get(b.primary_key)) or raw)
        c.execute("INSERT OR IGNORE INTO aliases VALUES (?,?,?,?,?)",
                  (ot.name, norm, obj_id, method if method != "existing" else "key", score))
        return obj_id, method

    def _resolve_target(self, c: sqlite3.Connection, link: LinkType, value: Any) -> str | None:
        target = self.ontology.type(link.target_type)
        assert target is not None
        for b in target.bindings:
            r = c.execute("SELECT object_id FROM source_keys WHERE system=? AND tbl=? AND raw_key=?",
                          (b.system, b.table, str(value))).fetchone()
            if r:
                return r["object_id"]
        norm = normalize_key(value)
        r = c.execute("SELECT object_id FROM aliases WHERE type=? AND norm_key=?", (link.target_type, norm)).fetchone()
        return r["object_id"] if r else None

    def _resolve_composite_target(self, c: sqlite3.Connection, link: LinkType, parts: list[Any]) -> str | None:
        target = self.ontology.type(link.target_type)
        assert target is not None
        raw = composite_key(parts)
        for b in target.bindings:
            if b.is_composite and b.key_columns == link.target_columns:
                r = c.execute("SELECT object_id FROM source_keys WHERE system=? AND tbl=? AND raw_key=?",
                              (b.system, b.table, raw)).fetchone()
                if r:
                    return r["object_id"]
        r = c.execute("SELECT object_id FROM aliases WHERE type=? AND norm_key=?",
                      (link.target_type, normalize_composite_key(parts))).fetchone()
        return r["object_id"] if r else None

    @staticmethod
    def _link_blank(link: LinkType, row: dict[str, Any]) -> bool:
        if link.is_composite:  # a partial composite reference points nowhere
            return any(is_blank(row.get(col)) for col in link.via_columns)
        return is_blank(row.get(link.via.column or ""))

    def _link_row(self, c: sqlite3.Connection, link: LinkType, src_id: str, row: dict[str, Any]) -> bool:
        c.execute("DELETE FROM links WHERE src=? AND rel=?", (src_id, link.name))
        if self._link_blank(link, row):
            return True
        if link.is_composite:
            dst = self._resolve_composite_target(c, link, [row.get(col) for col in link.via_columns])
        else:
            dst = self._resolve_target(c, link, row.get(link.via.column or ""))
        if dst:
            c.execute("INSERT OR IGNORE INTO links VALUES (?,?,?)", (src_id, link.name, dst))
            return True
        return False

    # ------------------------------------------------------------------ build
    def build(self) -> dict[str, Any]:
        self.store.reset_graph()
        report: dict[str, Any] = {"types": {}, "links": {}, "resolution": {}}
        rows_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

        rules = {(b.system, b.table): b.soft_delete for ot in self.ontology.active_types() for b in ot.bindings}
        report["soft_deleted"] = {}

        def rows(system: str, table: str) -> list[dict[str, Any]]:
            if (system, table) not in rows_cache:
                raw = self.connectors[system].read_rows(table)
                rule = rules.get((system, table)) or {}
                live = [r for r in raw if not is_soft_deleted(r, rule)]
                if len(live) < len(raw):
                    report["soft_deleted"][f"{system}.{table}"] = {"skipped": len(raw) - len(live),
                                                                   "marked_by": rule["column"]}
                rows_cache[(system, table)] = live
            return rows_cache[(system, table)]

        with self.store.conn() as c:
            for ot in self.ontology.active_types():
                stats: dict[str, Any] = {"key": 0, "name": 0, "new": 0, "existing": 0, "name_matches": []}
                for b in sorted(ot.bindings, key=lambda b: b.role != "primary"):
                    for row in rows(b.system, b.table):
                        oid, method = self._ingest_row(c, ot, b, row)
                        if b.role == "merged":
                            stats[method] += 1
                            if method == "name":
                                stats["name_matches"].append(f"{b.system}.{b.table}:{self._raw_key(row, b)} -> {oid}")
                n = c.execute("SELECT COUNT(*) FROM objects WHERE type=?", (ot.name,)).fetchone()[0]
                report["types"][ot.name] = n
                if len(ot.bindings) > 1:
                    both = c.execute("""SELECT COUNT(*) FROM objects o WHERE type=? AND
                        (SELECT COUNT(DISTINCT system) FROM source_keys s WHERE s.object_id=o.id) > 1""", (ot.name,)).fetchone()[0]
                    report["resolution"][ot.name] = {
                        "objects": n, "multi_source": both, "matched_by_key": stats["key"],
                        "matched_by_name": stats["name"], "unmatched_new": stats["new"], "name_matches": stats["name_matches"],
                    }
            for link in self.ontology.active_links():
                src_type = self.ontology.type(link.source_type)
                assert src_type is not None
                b = src_type.binding(link.via.system, link.via.table)
                assert b is not None
                ok = dangling = 0
                for row in rows(b.system, b.table):
                    sk = c.execute("SELECT object_id FROM source_keys WHERE system=? AND tbl=? AND raw_key=?",
                                   (b.system, b.table, self._raw_key(row, b))).fetchone()
                    if not sk:
                        continue
                    if self._link_row(c, link, sk["object_id"], row):
                        ok += 1 if not self._link_blank(link, row) else 0
                    else:
                        dangling += 1
                report["links"][f"{link.source_type}.{link.name}->{link.target_type}"] = {"edges": ok, "dangling": dangling}
        report["built_at"] = _now()
        report["objects"] = sum(report["types"].values())
        report["edges"] = self.store.link_count()
        self.store.set_meta("build_report", report)
        return report

    # ------------------------------------------------------------------- sync
    def sync_row(self, system: str, table: str, raw_key: Any) -> str | None:
        """Re-read one source row after a write and refresh its object + outgoing links."""
        ot = self.ontology.type_for_table(system, table)
        if ot is None:
            return None
        b = ot.binding(system, table)
        assert b is not None
        if b.is_composite:
            want = split_composite_key(str(raw_key))
            row = next((r for r in self.connectors[system].read_rows(table)
                        if split_composite_key(self._raw_key(r, b)) == want), None)
        else:
            row = self.connectors[system].find_row(table, b.primary_key, raw_key)
        if row is None:
            return None
        with self.store.conn() as c:
            oid, _ = self._ingest_row(c, ot, b, row)
            for link in self.ontology.active_links():
                if link.via.system == system and link.via.table == table:
                    self._link_row(c, link, oid, row)
        return oid
