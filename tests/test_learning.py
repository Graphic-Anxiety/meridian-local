from meridian.learning import Learner, signature
from meridian.ontology.inference import dense_small_ints
from meridian.pipeline import Meridian


def _m(tmp_path):
    m = Meridian(tmp_path / "ws")
    m.init(seed=7)
    m.discover()
    m.infer()
    return m


def test_decisions_survive_reinference(tmp_path):
    m = _m(tmp_path)
    links = m.ontology.link_types
    keep, drop = links[0].id, links[1].id
    m.set_status(keep, "approved")
    m.set_status(drop, "rejected")
    m.infer()
    o = m.ontology
    assert o.element(keep).status.value == "approved"
    rej = o.element(drop)
    assert rej.status.value == "rejected" and rej.confidence <= 0.3 and "rejected this before" in rej.rationale
    assert m.last_learning["kept_rejected"] == 1


def test_bulk_auto_approve_does_not_teach(tmp_path):
    m = _m(tmp_path)
    m.approve_above(0.5)
    assert Learner(m.ws.home / "feedback.json").items == []


def test_reset_withdraws_decision(tmp_path):
    m = _m(tmp_path)
    lid = m.ontology.link_types[0].id
    m.set_status(lid, "rejected")
    m.set_status(lid, "proposed")
    m.infer()
    assert m.ontology.element(lid).status.value == "proposed"


def test_recalibration_from_reviews(tmp_path):
    m = _m(tmp_path)
    learner = m.learner()
    # teach it: links with weak name similarity are bad, strong ones good
    for i in range(6):
        learner.items.append({"signature": f"link:x.t.c{i}->A", "kind": "link", "verdict": 0,
                              "features": [1.0, 0.2, 0.0, 0.0, 0.75, 1.0], "ts": ""})
        learner.items.append({"signature": f"link:x.t.d{i}->A", "kind": "link", "verdict": 1,
                              "features": [1.0, 1.0, 0.0, 0.0, 0.99, 1.0], "ts": ""})
    learner.save()
    m.infer()
    adjusted = [l for l in m.ontology.link_types if "past reviews" in l.rationale]
    assert m.last_learning["recalibrated"] == len(adjusted) and all(l.name_similarity >= 0.9 for l in adjusted
                                                                   if l.confidence >= 0.9)


def test_small_int_keys_are_weak_evidence():
    assert dense_small_ints({str(i) for i in range(1, 40)})
    assert not dense_small_ints({"CUST-001", "CUST-002"})
    assert not dense_small_ints({"100245", "100877", "203311"})


def test_signature_is_stable(tmp_path):
    m = _m(tmp_path)
    sigs = [signature(l) for l in m.ontology.link_types]
    m.infer()
    assert sigs == [signature(l) for l in m.ontology.link_types]


def _table(name, cols, rows=100, pk=None):
    from meridian.discovery import ColumnProfile, TableProfile
    from meridian.ontology.inference import TableInfo
    cps = [ColumnProfile(name=c, data_type="string", semantic_type=s, semantic_confidence=0.9, null_rate=0.0,
                         uniqueness=1.0, cardinality=rows) for c, s in cols]
    return TableInfo(profile=TableProfile(source="erp", table=name, row_count=rows, columns=cps), rows=[],
                     writable=False, pk=pk or cols[0][0])


def test_table_roles():
    from meridian.ontology.inference import classify_table_role
    assert classify_table_role(_table("customers", [("customer_id", "id"), ("name", "name"), ("email", "email")]))[0] == "entity"
    assert classify_table_role(_table("customer_history", [("hist_id", "id"), ("customer_id", "id"),
                                                           ("name", "name")]))[0] == "history"
    assert classify_table_role(_table("price_versions", [("row_id", "id"), ("sku", "id"), ("valid_from", "date"),
                                                         ("valid_to", "date"), ("price", "money")]))[0] == "history"
    assert classify_table_role(_table("project_members", [("row_id", "id"), ("project_id", "id"),
                                                          ("employee_id", "id"), ("role", "text")]))[0] == "junction"
    assert classify_table_role(_table("status_codes", [("status_code", "id"), ("label", "text")], rows=6))[0] == "lookup"


def test_soft_delete_detection():
    from meridian.utils import detect_soft_delete, is_soft_deleted
    rows = [{"id": 1, "is_deleted": "0"}, {"id": 2, "is_deleted": "1"}]
    rule = detect_soft_delete(["id", "is_deleted"], rows)
    assert rule["kind"] == "flag" and [is_soft_deleted(r, rule) for r in rows] == [False, True]
    rule = detect_soft_delete(["id", "deleted_at"], [{"id": 1, "deleted_at": None}])
    assert rule["kind"] == "timestamp" and is_soft_deleted({"deleted_at": "2026-01-01"}, rule)
    rows = [{"status": "Open"}, {"status": "Void"}, {"status": "Closed"}]
    rule = detect_soft_delete(["status"], rows)
    assert rule["kind"] == "status" and is_soft_deleted(rows[1], rule) and not is_soft_deleted(rows[2], rule)
    # inactive and cancelled are business states, not deletions
    assert detect_soft_delete(["status"], [{"status": "Active"}, {"status": "Inactive"}, {"status": "Cancelled"}]) == {}


def test_build_skips_soft_deleted_rows(tmp_path):
    import sqlite3
    m = _m(tmp_path)
    src = next(s for s in m.ws.source_specs() if s.get("kind") == "sqlite")
    db = m.ws.home / src["path"]
    con = sqlite3.connect(db)
    table = con.execute("select name from sqlite_master where type='table' order by name").fetchone()[0]
    con.execute(f"alter table {table} add column deleted_at text")
    con.execute(f"update {table} set deleted_at='2026-01-01' where rowid in (select rowid from {table} limit 2)")
    con.commit(); con.close()
    m.discover(); m.infer()
    b = next(b for t in m.ontology.object_types for b in t.bindings if b.table == table)
    assert b.soft_delete["column"] == "deleted_at"
    report = m.build()
    assert report["soft_deleted"][f"{b.system}.{table}"]["skipped"] == 2
