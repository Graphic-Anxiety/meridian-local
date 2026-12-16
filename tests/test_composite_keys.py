"""Composite keys: tables keyed by a column combination, and foreign keys that reference one.

Fixture: a sales system with order_lines keyed by (order_id, line_no) and shipments that point at a line by
(order_id, line_no); an ERP export whose invoices are keyed by (company, invoice_no), where two companies reuse
the same invoice numbers, and payments that point at an invoice by (company, invoice_no).
"""
import csv
import random
import sqlite3

import pytest
import yaml

from meridian.learning import Learner, signature
from meridian.pipeline import Meridian
from meridian.store import Materializer
from meridian.utils import composite_key, split_composite_key

SKUS = [f"PRT-{i:03d}" for i in range(1, 9)]
CARRIERS = ["UPS", "FedEx", "DHL"]
CUSTOMERS = ["Cascade Foods", "Blue Ridge Dairy", "Summit Logistics", "Harbor Clinic", "Pine Street Bakery"]


def _write_fixture(home):
    rnd = random.Random(11)
    src = home / "sources"
    (src / "erp").mkdir(parents=True)

    db = sqlite3.connect(src / "sales.db")
    db.execute("create table orders (order_id text, customer_name text, order_date text, status text)")
    db.execute("create table order_lines (order_id text, line_no integer, sku text, qty integer, is_deleted integer)")
    db.execute("create table shipments (shipment_id text, order_id text, line_no integer, shipped_on text, carrier text)")
    lines = []
    for o in range(1, 31):
        oid = f"SO-{1000 + o}"
        db.execute("insert into orders values (?,?,?,?)",
                   (oid, rnd.choice(CUSTOMERS), f"2026-10-{(o % 28) + 1:02d}", rnd.choice(["open", "closed", "shipped"])))
        for ln in range(1, rnd.randint(2, 4) + 1):
            deleted = 1 if (o, ln) in {(3, 1), (7, 2)} else 0
            lines.append((oid, ln, rnd.choice(SKUS), rnd.randint(1, 9), deleted))
    db.executemany("insert into order_lines values (?,?,?,?,?)", lines)
    live = [l for l in lines if not l[4]]
    shipped = rnd.sample(live, 40)
    db.executemany("insert into shipments values (?,?,?,?,?)",
                   [(f"SH-{5000 + i}", l[0], l[1], f"2026-11-{(i % 28) + 1:02d}", rnd.choice(CARRIERS))
                    for i, l in enumerate(shipped, 1)])
    db.commit()
    db.close()

    invoices = []
    for company in ("NW-US", "NW-CA"):      # both companies number invoices INV-1001, INV-1002, ...
        for n in range(1, 26):
            invoices.append({"company": company, "invoice_no": f"INV-{1000 + n}", "customer": rnd.choice(CUSTOMERS),
                             "amount": f"{rnd.randint(100, 9000)}.00", "status": rnd.choice(["open", "paid", "overdue"]),
                             "issued_on": f"2026-09-{(n % 28) + 1:02d}"})
    paid = rnd.sample(invoices, 30)
    payments = [{"payment_id": f"PAY-{i:04d}", "company": inv["company"], "invoice_no": inv["invoice_no"],
                 "paid_amount": inv["amount"], "paid_on": f"2026-11-{(i % 28) + 1:02d}"} for i, inv in enumerate(paid, 1)]
    for name, rows in (("invoices", invoices), ("payments", payments)):
        with open(src / "erp" / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    (home / "sources.yaml").write_text(yaml.safe_dump({
        "company": "Composite Co", "as_of": "2026-12-01",
        "sources": [{"name": "sales", "kind": "sqlite", "path": "sources/sales.db", "writable": True},
                    {"name": "erp", "kind": "csv_dir", "path": "sources/erp", "writable": False}]}))
    return {"lines": lines, "live_lines": live, "shipments": shipped, "invoices": invoices, "payments": payments}


@pytest.fixture(scope="module")
def cm(tmp_path_factory):
    home = tmp_path_factory.mktemp("composite")
    data = _write_fixture(home)
    m = Meridian(home)
    m.discover()
    m.infer()
    report = m.build()
    return m, data, report


def _binding(m, table):
    return next(b for t in m.ontology.object_types for b in t.bindings if b.table == table)


def test_order_lines_get_composite_key(cm):
    m, _, _ = cm
    b = _binding(m, "order_lines")
    assert b.key_columns == ["order_id", "line_no"]
    assert b.is_composite and b.primary_key == "order_id+line_no"
    assert 0.6 <= b.key_confidence <= 0.9
    assert "no single column is unique" in b.key_rationale and "line/sequence" in b.key_rationale
    assert b.table_role == "entity"           # parent + line number is a line item, not a junction table


def test_erp_invoices_keyed_by_company_and_number(cm):
    m, data, report = cm
    b = _binding(m, "invoices")
    assert b.key_columns == ["company", "invoice_no"]
    assert "scope" in b.key_rationale
    inv = m.ontology.type_for_table("erp", "invoices")
    # both companies' INV-1001 survive as separate objects
    assert report["types"][inv.name] == len(data["invoices"]) == 50
    store = m.store()
    us, ca = store.get_object(f"{inv.name}:NW-US|INV-1001"), store.get_object(f"{inv.name}:NW-CA|INV-1001")
    assert us and ca and us["id"] != ca["id"]
    assert us["title"] == "NW-US|INV-1001"


def test_no_false_composite_key_when_a_single_key_exists(cm):
    m, _, _ = cm
    for table, pk in (("orders", "order_id"), ("shipments", "shipment_id"), ("payments", "payment_id")):
        b = _binding(m, table)
        assert b.key_columns == [] and not b.is_composite and b.primary_key == pk


def test_no_false_composite_keys_on_demo(tmp_path):
    m = Meridian(tmp_path / "ws")
    m.init(seed=42)
    m.discover()
    m.infer()
    assert all(not b.key_columns for t in m.ontology.object_types for b in t.bindings)
    assert all(not l.via_columns for l in m.ontology.link_types)


def test_composite_foreign_keys_are_inferred(cm):
    m, _, _ = cm
    onto = m.ontology
    ship = next(l for l in onto.link_types if l.via.table == "shipments" and l.is_composite)
    assert ship.target_type == onto.type_for_table("sales", "order_lines").name
    assert ship.via_columns == ["order_id", "line_no"] and ship.target_columns == ["order_id", "line_no"]
    assert ship.containment == 1.0 and ship.confidence >= 0.9
    assert ship.cardinality == "one_to_one"
    assert "COMPOSITE" in ship.rationale and "only the combination" in ship.rationale

    pay = next(l for l in onto.link_types if l.via.table == "payments" and l.is_composite)
    assert pay.target_type == onto.type_for_table("erp", "invoices").name
    assert pay.via_columns == ["company", "invoice_no"] and pay.containment == 1.0
    # the single-column halves never link on their own to a composite-keyed type
    assert not any(l.via.table == "payments" and l.via.column == "invoice_no" and not l.is_composite
                   for l in onto.link_types)
    # single-column links still work next to composite ones
    assert any(l.via.table == "shipments" and l.via.column == "order_id" and not l.is_composite
               and l.target_type == "Order" for l in onto.link_types)


def test_composite_links_materialize(cm):
    m, data, report = cm
    onto = m.ontology
    ship = next(l for l in onto.link_types if l.via.table == "shipments" and l.is_composite)
    key = f"{ship.source_type}.{ship.name}->{ship.target_type}"
    assert report["links"][key] == {"edges": len(data["shipments"]), "dangling": 0}
    pay = next(l for l in onto.link_types if l.via.table == "payments" and l.is_composite)
    assert report["links"][f"{pay.source_type}.{pay.name}->{pay.target_type}"]["edges"] == len(data["payments"])
    store = m.store()
    p1 = data["payments"][0]
    dst = store.traverse("Payment:PAY-0001", pay.name)
    assert [d["id"] for d in dst] == [f"{pay.target_type}:{p1['company']}|{p1['invoice_no']}"]


def test_soft_deleted_lines_skipped_with_composite_key(cm):
    m, data, report = cm
    assert report["soft_deleted"]["sales.order_lines"]["skipped"] == 2
    ol = m.ontology.type_for_table("sales", "order_lines")
    assert report["types"][ol.name] == len(data["live_lines"])
    assert m.store().get_object(f"{ol.name}:SO-1003|1") is None


def test_sync_row_with_composite_key(cm):
    m, _, _ = cm
    mat = Materializer(m.store(), m.ontology, m.ws.connectors())
    ol = m.ontology.type_for_table("sales", "order_lines")
    assert mat.sync_row("sales", "order_lines", "SO-1001|1") == f"{ol.name}:SO-1001|1"


def test_no_write_actions_on_composite_tables(cm):
    m, _, _ = cm
    assert not any(a.write.table == "order_lines" for a in m.ontology.action_types)


def test_composite_link_signature_and_learning(cm, tmp_path):
    m, _, _ = cm
    pay = next(l for l in m.ontology.link_types if l.via.table == "payments" and l.is_composite)
    assert signature(pay) == f"link:erp.payments.company+invoice_no->{pay.target_type}"
    learner = Learner(tmp_path / "feedback.json")
    assert learner.record(pay, "rejected")
    onto = m.ontology.model_copy(deep=True)
    learner.apply(onto)
    assert onto.element(pay.id).status.value == "rejected"


def test_composite_key_cannot_collide():
    pairs = [("a|b", "c"), ("a", "b|c"), ("a\\", "|c"), ("a\\|", "c"), ("", "a|"), ("|", "")]
    keys = [composite_key(p) for p in pairs]
    assert len(set(keys)) == len(keys)
    for p, k in zip(pairs, keys):
        assert split_composite_key(k) == list(p)
    assert composite_key(["SO-1", 2]) == composite_key(["SO-1", "2"]) == composite_key(["SO-1", 2.0]) == "SO-1|2"


def test_composite_detection_needs_an_id_like_column():
    from meridian.discovery import profile_column, TableProfile
    from meridian.ontology.inference import detect_composite_key
    rows = [{"city": c, "color": k, "note": "x"} for c in ("Pasco", "Yakima", "Spokane") for k in ("red", "blue")]
    tp = TableProfile(source="s", table="things", row_count=len(rows),
                      columns=[profile_column(n, "text", [r[n] for r in rows]) for n in ("city", "color", "note")])
    assert detect_composite_key(tp, rows) is None


def test_composite_junction_stays_junction():
    from meridian.discovery import profile_column, TableProfile
    from meridian.ontology.inference import TableInfo, classify_table_role, detect_composite_key
    rows = [{"project_id": f"PRJ-{p}", "employee_id": f"EMP-{e}", "role": r}
            for p in range(1, 6) for e, r in ((1, "lead"), (2, "tech"), (3, "tech")) if (p + e) % 4]
    tp = TableProfile(source="s", table="project_members", row_count=len(rows),
                      columns=[profile_column(n, "text", [r[n] for r in rows]) for n in ("project_id", "employee_id", "role")])
    cols, _, _ = detect_composite_key(tp, rows)
    assert cols == ["project_id", "employee_id"]
    t = TableInfo(profile=tp, rows=rows, writable=False, pk="+".join(cols), key_columns=cols)
    assert classify_table_role(t)[0] == "junction"
