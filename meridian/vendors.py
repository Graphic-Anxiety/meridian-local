"""Vendor fingerprints: recognize exports of well-known systems (Salesforce, QuickBooks, NetSuite, HubSpot, Xero) from their
column names, then name their tables from the vendor's own vocabulary. Offline, deterministic, no model calls.

A source is matched when at least ``MIN_HITS`` of a vendor's marker columns appear in it. A table of a matched
source whose name is in the vendor's table map gets that concept at high confidence, and two tables are never
merged when the vendor says they are different things (a QuickBooks Bill is money owed, not an Invoice).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MIN_HITS = 3


@dataclass(frozen=True)
class Vendor:
    name: str
    markers: frozenset[str]
    tables: dict[str, str]          # normalized table name -> concept
    suffixes: tuple[str, ...] = ()  # column suffixes that also count as a marker (Salesforce custom fields)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


VENDORS = [
    Vendor("Salesforce",
           frozenset(norm(x) for x in ("SystemModstamp", "IsDeleted", "OwnerId", "CreatedById", "LastModifiedById",
                                       "CreatedDate", "LastModifiedDate", "RecordTypeId", "LastActivityDate")),
           {"account": "Customer", "contact": "Contact", "lead": "Contact", "opportunity": "Opportunity",
            "case": "Ticket", "product2": "Part", "user": "Employee", "order": "Order"},
           suffixes=("__c",)),
    Vendor("QuickBooks",
           frozenset(norm(x) for x in ("SyncToken", "FullyQualifiedName", "DisplayName", "TxnDate", "DocNumber",
                                       "TotalAmt", "CustomerRef", "VendorRef", "MetaData", "PrivateNote")),
           {"customer": "Customer", "invoice": "Invoice", "item": "Part", "employee": "Employee",
            "vendor": "Vendor", "bill": "Bill", "estimate": "Quote", "payment": "Payment",
            "salesreceipt": "Sale", "purchaseorder": "PurchaseOrder"}),
    Vendor("NetSuite",
           frozenset(norm(x) for x in ("InternalId", "ExternalId", "EntityId", "CompanyName", "TranId", "TranDate",
                                       "Subsidiary", "IsInactive", "DateCreated", "LastModifiedDate")),
           {"customer": "Customer", "vendor": "Vendor", "salesorder": "Order", "invoice": "Invoice",
            "vendorbill": "Bill", "item": "Part", "employee": "Employee", "supportcase": "Ticket",
            "opportunity": "Opportunity", "contact": "Contact", "purchaseorder": "PurchaseOrder"}),
    Vendor("HubSpot",
           frozenset(norm(x) for x in ("hs_object_id", "hs_lastmodifieddate", "hubspot_owner_id", "lifecyclestage",
                                       "hs_lead_status", "createdate", "dealstage", "dealname", "hs_pipeline")),
           {"companies": "Customer", "company": "Customer", "contacts": "Contact", "contact": "Contact",
            "deals": "Opportunity", "deal": "Opportunity", "tickets": "Ticket", "ticket": "Ticket",
            "products": "Part", "product": "Part", "quotes": "Quote"}),
    Vendor("Xero",
           frozenset(norm(x) for x in ("ContactID", "InvoiceID", "InvoiceNumber", "AmountDue", "AmountPaid",
                                       "UpdatedDateUTC", "CurrencyCode", "BankAccountNumber", "AccountCode", "Reference")),
           {"contacts": "Customer", "invoices": "Invoice", "bills": "Bill", "items": "Part",
            "payments": "Payment", "purchaseorders": "PurchaseOrder", "quotes": "Quote",
            "employees": "Employee"}),
]


def detect_vendor(columns: list[str]) -> tuple[Vendor, list[str]] | None:
    """Best vendor for the columns of one source, with the marker columns that matched."""
    cols = {norm(c) for c in columns}
    best: tuple[Vendor, list[str]] | None = None
    for v in VENDORS:
        hits = sorted(v.markers & cols)
        hits += sorted(c for c in cols if any(c.endswith(norm(s)) for s in v.suffixes))
        if len(hits) >= MIN_HITS and (best is None or len(hits) > len(best[1])):
            best = (v, hits)
    return best


def table_concept(vendor: Vendor, table: str) -> str | None:
    return vendor.tables.get(norm(table))
