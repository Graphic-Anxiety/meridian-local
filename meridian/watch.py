"""`meridian watch`: re-scan every source and report what changed since the last scan.

Built for cron (or Task Scheduler / a GitHub Action): it only re-infers the ontology when the *shape* of the data
changed (a table or column appeared, disappeared or changed type), keeps every review decision already made (the
learner re-applies them), and never builds or writes back on its own. New or changed elements come back as
"proposed" so a person approves them. Row counts moving a lot are reported but don't trigger re-inference.
No model calls are made unless inference runs, and then the normal free-first chain applies.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

BIG_SWING = 0.25          # row count change worth a line in the report
MIN_SWING_ROWS = 20       # ...but only when at least this many rows moved (tiny tables jump around)


def snapshot(profile) -> dict[str, dict[str, Any]]:
    return {f"{t.source}.{t.table}": {"rows": t.row_count, "cols": {c.name: c.data_type for c in t.columns}}
            for t in profile.tables()}


def diff_snapshots(old: dict, new: dict) -> dict[str, list[str]]:
    d: dict[str, list[str]] = {"new_tables": [], "gone_tables": [], "new_columns": [], "gone_columns": [],
                               "type_changes": [], "row_swings": []}
    for k in sorted(new.keys() - old.keys()):
        d["new_tables"].append(k)
    for k in sorted(old.keys() - new.keys()):
        d["gone_tables"].append(k)
    for k in sorted(new.keys() & old.keys()):
        o, n = old[k], new[k]
        d["new_columns"] += [f"{k}.{c}" for c in sorted(n["cols"].keys() - o["cols"].keys())]
        d["gone_columns"] += [f"{k}.{c}" for c in sorted(o["cols"].keys() - n["cols"].keys())]
        d["type_changes"] += [f"{k}.{c}: {o['cols'][c]} -> {n['cols'][c]}"
                              for c in sorted(o["cols"].keys() & n["cols"].keys()) if o["cols"][c] != n["cols"][c]]
        a, b = o["rows"], n["rows"]
        if abs(b - a) >= MIN_SWING_ROWS and abs(b - a) >= BIG_SWING * max(a, 1):
            d["row_swings"].append(f"{k}: {a} -> {b} rows")
    return d


SHAPE_KEYS = ("new_tables", "gone_tables", "new_columns", "gone_columns", "type_changes")


def _elements(onto) -> dict[str, tuple[str, float]]:
    return {f"{r['kind']}:{r['element']}": (r["status"], round(float(r["confidence"] or 0), 2))
            for r in onto.summary_rows()}


def run(m, force: bool = False) -> dict[str, Any]:
    """Scan, compare, re-infer if the shape changed, write the report. Returns the report dict."""
    ws = m.ws
    snap_file = ws.home / "watch_snapshot.json"
    first = not snap_file.exists()
    if first and ws.profile_file.exists():          # first watch after a normal discover: compare to that profile
        from .discovery import DiscoveryProfile
        old = snapshot(DiscoveryProfile.model_validate_json(ws.profile_file.read_text(encoding="utf-8")))
        first = False
    else:
        old = {} if first else json.loads(snap_file.read_text(encoding="utf-8"))
    profile = m.discover()
    new = snapshot(profile)
    changes = diff_snapshots(old, new) if not first else {k: [] for k in
                                                         ("new_tables", "gone_tables", "new_columns", "gone_columns",
                                                          "type_changes", "row_swings")}
    shape_changed = any(changes[k] for k in SHAPE_KEYS)
    report: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "first_scan": first, "tables": len(new), "changes": changes,
                              "shape_changed": shape_changed, "reinferred": False, "elements": {}}
    if (shape_changed or force) and ws.ontology_file.exists():
        prior = {e.id: e.status.value for e in m.ontology.elements()}
        before = _elements(m.ontology)
        m._ontology = None
        onto = m.infer()
        restored = 0
        for e in list(onto.elements()):              # a re-scan never undoes a review: keep earlier decisions
            was = prior.get(e.id)
            if was in ("approved", "rejected") and e.status.value == "proposed":
                e.status = type(e.status)(was)
                restored += 1
        if restored:
            m.save_ontology(onto)
        after = _elements(onto)
        report["reinferred"] = True
        report["elements"] = {
            "added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "needs_review": sorted(k for k, (st, _) in after.items() if st != "approved" and
                                   (k not in before or before[k][0] != st or before[k][1] != after[k][1])),
        }
    snap_file.write_text(json.dumps(new, indent=2, sort_keys=True), encoding="utf-8")
    with (ws.home / "watch_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(report) + "\n")
    return report


def render(report: dict[str, Any]) -> str:
    c = report["changes"]
    if report["first_scan"]:
        return f"watch: first scan, {report['tables']} tables recorded. Run it again later to see what changes."
    lines = []
    labels = {"new_tables": "new tables", "gone_tables": "tables gone", "new_columns": "new columns",
              "gone_columns": "columns gone", "type_changes": "type changes", "row_swings": "big row-count swings"}
    for k, label in labels.items():
        if c[k]:
            lines.append(f"  {label}: " + "; ".join(c[k][:10]) + (f" (+{len(c[k]) - 10} more)" if len(c[k]) > 10 else ""))
    if not lines:
        return f"watch: no changes across {report['tables']} tables."
    head = f"watch: changes found across {report['tables']} tables"
    e = report["elements"]
    if report["reinferred"]:
        head += f"; ontology re-inferred ({len(e['added'])} new, {len(e['removed'])} gone, " \
                f"{len(e['needs_review'])} to review: `meridian approve`)"
    return "\n".join([head + ":"] + lines)
