"""Vendor fingerprints: a QuickBooks CSV export and a Salesforce SQLite export are recognized by their columns."""
import csv
import sqlite3

import yaml

from meridian.pipeline import Meridian
from meridian.vendors import detect_vendor, table_concept, VENDORS


def test_detect_vendor_needs_several_markers():
    assert detect_vendor(["Id", "Name", "CreatedDate"]) is None
    v, hits = detect_vendor(["Id", "OwnerId", "IsDeleted", "SystemModstamp", "Region__c"])
    assert v.name == "Salesforce" and len(hits) >= 3
    v, _ = detect_vendor(["Id", "SyncToken", "DisplayName", "TotalAmt", "TxnDate"])
    assert v.name == "QuickBooks"
    assert detect_vendor([]) is None


def test_table_concepts_use_vendor_vocabulary():
    qb = next(v for v in VENDORS if v.name == "QuickBooks")
    assert table_concept(qb, "Bill") == "Bill" and table_concept(qb, "Invoice") == "Invoice"
    assert table_concept(qb, "nonsense") is None


def _write(tmp):
    src = tmp / "sources"
    (src / "qb").mkdir(parents=True)
    db = sqlite3.connect(src / "sf.db")
    db.execute("create table Account (Id text, Name text, OwnerId text, IsDeleted integer, CreatedDate text, "
               "SystemModstamp text, LastModifiedDate text)")
    for i in range(1, 9):
        db.execute("insert into Account values (?,?,?,?,?,?,?)",
                   (f"001A{i:04d}", f"Acme {i} Inc", "005X", 0, "2026-01-01", "2026-02-01", "2026-02-01"))
    db.commit()
    db.close()
    def w(name, rows):
        with open(src / "qb" / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    w("Customer", [{"Id": str(i), "DisplayName": f"Acme {i} Inc", "SyncToken": "0", "FullyQualifiedName": f"Acme {i} Inc",
                    "Balance": str(i * 10)} for i in range(1, 9)])
    w("Invoice", [{"Id": str(100 + i), "DocNumber": f"INV-{i}", "TxnDate": "2026-03-01", "TotalAmt": str(i * 50),
                   "CustomerRef": str(i), "SyncToken": "0"} for i in range(1, 9)])
    w("Bill", [{"Id": str(200 + i), "DocNumber": f"BILL-{i}", "TxnDate": "2026-03-02", "TotalAmt": str(i * 30),
                "VendorRef": str(i), "SyncToken": "0"} for i in range(1, 9)])
    (tmp / "sources.yaml").write_text(yaml.safe_dump({
        "company": "Vendor Co", "as_of": "2026-12-01",
        "sources": [{"name": "sf", "kind": "sqlite", "path": "sources/sf.db", "writable": False},
                    {"name": "qb", "kind": "csv_dir", "path": "sources/qb", "writable": False}]}))


def test_vendor_tables_named_and_never_merged_wrongly(tmp_path):
    _write(tmp_path)
    m = Meridian(tmp_path)
    m.discover()
    m.infer()
    onto = m.ontology
    acct = onto.type_for_table("sf", "Account")
    assert acct.name == "Customer" and "recognized Salesforce" in acct.rationale
    # QuickBooks Customer is the same concept (keys differ, so it stays a separate, suffixed type)
    assert onto.type_for_table("qb", "Customer").name.startswith("Customer")
    # a QuickBooks Bill is money owed: never an Invoice
    assert onto.type_for_table("qb", "Bill").name == "Bill"
    assert onto.type_for_table("qb", "Invoice").name == "Invoice"
    assert onto.type_for_table("qb", "Bill") is not onto.type_for_table("qb", "Invoice")


def test_hubspot_and_xero_fingerprints():
    v, hits = detect_vendor(["id", "hs_object_id", "lifecyclestage", "createdate", "email"])
    assert v.name == "HubSpot" and len(hits) >= 3
    v, _ = detect_vendor(["InvoiceID", "InvoiceNumber", "AmountDue", "AmountPaid", "Total"])
    assert v.name == "Xero"
    xero = next(x for x in VENDORS if x.name == "Xero")
    assert table_concept(xero, "Contacts") == "Customer" and table_concept(xero, "Bills") == "Bill"
    # existing vendors must not be stolen by the new markers
    v, _ = detect_vendor(["Id", "OwnerId", "IsDeleted", "SystemModstamp", "CreatedDate"])
    assert v.name == "Salesforce"
