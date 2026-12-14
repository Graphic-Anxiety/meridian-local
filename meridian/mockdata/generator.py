"""Generates "Northwind Field Services": a mid-size field-service company whose
data is spread across three deliberately messy systems.

* CRM (SQLite)          accounts, contacts, opportunities   integer ids, ISO dates
* ERP (CSV export)      customers, invoices, inventory      'ACC-0012' ids, US dates, '$' money
* Ticketing (JSON API)  tickets, technicians                'acct-012' refs, 'tech_03' ids

Planted signal (so the agent has real things to find):
* churn-risk accounts with large open opportunities AND many open tickets
* overdue invoices (some over $10k)
* parts below reorder point that open tickets are waiting on
* high/urgent open tickets with no technician
* entity-resolution traps: ERP names differ ('Inc' vs 'Inc.'), one ERP customer
  carries a legacy number (ACC-0907 is CRM account 7), two ERP-only customers,
  two tickets referencing an account that does not exist.
"""
from __future__ import annotations

import csv
import json
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

AS_OF = date(2026, 12, 1)
SEED = 42

REGIONS = ["North", "South", "East", "West"]
INDUSTRIES = ["Logistics", "Food & Beverage", "Healthcare", "Hospitality", "Retail", "Manufacturing", "Education", "Data Centers"]
PREFIXES = ["Cascade", "Summit", "Pioneer", "Harbor", "Ridgeline", "Evergreen", "Columbia", "Granite", "Blue Mesa",
            "Ironwood", "Silverline", "Northstar", "Redwood", "Lakeshore", "Prairie", "Coastal", "Highland",
            "Riverbend", "Sunrise", "Timberline", "Juniper", "Basalt", "Sagebrush", "Orchard", "Canyon"]
NOUNS = ["Logistics", "Foods", "Manufacturing", "Health", "Hotels", "Markets", "Cold Storage", "Properties",
         "Schools", "Data Centers", "Brewing", "Clinics"]
SUFFIXES = ["Inc", "LLC", "Corp", "Co"]
ERP_SUFFIX = {"Inc": "Inc.", "LLC": "L.L.C.", "Corp": "Corporation", "Co": "Company"}
CITIES = {"North": ["Spokane", "Coeur d'Alene", "Wenatchee"], "South": ["Boise", "Twin Falls", "Pendleton"],
          "East": ["Missoula", "Lewiston", "Walla Walla"], "West": ["Seattle", "Tacoma", "Portland"]}
FIRST = ["Ava", "Liam", "Maya", "Noah", "Zoe", "Ethan", "Isla", "Lucas", "Nora", "Owen", "Ruby", "Eli", "Chloe",
         "Mateo", "Ivy", "Leo", "Hana", "Caleb", "Sofia", "Jonah", "Priya", "Diego", "Grace", "Omar"]
LAST = ["Nguyen", "Patel", "Garcia", "Kim", "Okafor", "Larsen", "Silva", "Brooks", "Haddad", "Moreau", "Chen",
        "Reyes", "Novak", "Ibrahim", "Walsh", "Tanaka", "Murphy", "Costa", "Fischer", "Rivera"]
REPS = ["jlee", "mpatel", "sgarcia", "tbrooks", "anovak", "rchen"]
SKILLS = ["hvac", "electrical", "plumbing", "refrigeration", "generators"]
ISSUES = {
    "hvac": ["HVAC rooftop unit not cooling", "Furnace short-cycling in HVAC zone 2", "HVAC blower motor noise"],
    "electrical": ["Electrical panel breaker tripping", "Lighting circuit failure in warehouse", "Electrical outlet scorching"],
    "plumbing": ["Plumbing leak under mezzanine", "Backflow preventer failed plumbing test", "Water heater plumbing fault"],
    "refrigeration": ["Walk-in refrigeration freezer above temp", "Refrigeration compressor alarm", "Ice machine refrigeration leak"],
    "generators": ["Standby generators failed weekly test", "Generator transfer switch fault", "Generator fuel sensor error"],
}
PARTS = {
    "hvac": ["Blower Motor 1/2HP", "Capacitor 45/5 MFD", "Thermostat T6 Pro", "Air Filter MERV13 Pack", "Condenser Fan Blade", "Gas Valve 24V"],
    "electrical": ["Breaker 20A Single Pole", "LED Driver 50W", "GFCI Outlet 20A", "Contactor 40A 3-Pole", "Surge Protector Type 2", "Wire 12AWG 500ft"],
    "plumbing": ["Backflow Kit 1in", "PEX Fitting Assortment", "Water Heater Element 4500W", "Ball Valve 3/4in", "Drain Pump 1/3HP", "Pressure Regulator"],
    "refrigeration": ["Compressor 2-Ton Scroll", "Evaporator Fan Motor", "Expansion Valve R404A", "Defrost Timer", "Door Gasket Walk-in", "Refrigerant R448A 25lb"],
    "generators": ["Transfer Switch Relay", "Fuel Level Sensor", "Battery Charger 12V", "Spark Plug Set", "Oil Filter Gen", "Voltage Regulator AVR"],
}


def _company_names(rng: random.Random, n: int) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    while len(out) < n:
        base = f"{rng.choice(PREFIXES)} {rng.choice(NOUNS)}"
        if base in seen:
            continue
        seen.add(base)
        out.append((base, rng.choice(SUFFIXES)))
    return out


def _phone(rng: random.Random) -> str:
    a, b = rng.choice(["509", "208", "206", "503", "406"]), rng.randint(100, 999)
    c = rng.randint(1000, 9999)
    return rng.choice([f"({a}) {b}-{c}", f"{a}.{b}.{c}", f"+1 {a} {b} {c}", f"{a}-{b}-{c}"])


def generate(home: Path, seed: int = SEED) -> dict[str, Any]:
    """Write all three source systems plus sources.yaml under ``home``."""
    rng = random.Random(seed)
    src = home / "sources"
    (src / "erp").mkdir(parents=True, exist_ok=True)
    (src / "ticketing").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ CRM
    names = _company_names(rng, 42)
    accounts = []
    for i in range(1, 41):
        base, suffix = names[i - 1]
        region = None if i in (14, 33) else REGIONS[(i * 7) % 4]
        accounts.append({
            "account_id": i, "company_name": f"{base} {suffix}",
            "industry": None if rng.random() < 0.06 else rng.choice(INDUSTRIES),
            "region": region, "owner_email": f"{rng.choice(REPS)}@northwindfs.com",
        })
    churn_ids = [3, 11, 19, 27]

    contacts = []
    for i in range(1, 121):
        acc = accounts[(i - 1) % 40] if i <= 40 else rng.choice(accounts)
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        domain = accounts[acc["account_id"] - 1]["company_name"].split()[0].lower() + ".com"
        contacts.append({
            "contact_id": i, "account_id": acc["account_id"], "full_name": f"{fn} {ln}",
            "email": None if rng.random() < 0.04 else f"{fn.lower()}.{ln.lower()}{i}@{domain}",
            "phone": None if rng.random() < 0.08 else _phone(rng),
        })

    open_stages = ["Prospecting", "Qualification", "Proposal", "Negotiation"]
    opps = []
    for i in range(1, 81):
        if i <= 4:
            acc_id, amount, stage = churn_ids[i - 1], rng.randint(160, 420) * 1000.0, rng.choice(["Proposal", "Negotiation"])
        else:
            acc_id = rng.randint(1, 40)
            amount = round(rng.uniform(4_000, 85_000), 2)
            stage = rng.choice(open_stages + ["Closed Won", "Closed Lost", "Closed Won"])
        opps.append({"opp_id": i, "account_id": acc_id, "amount_usd": amount, "stage": stage,
                     "close_date": (AS_OF + timedelta(days=rng.randint(-120, 150))).isoformat()})

    crm = src / "crm.db"
    if crm.exists():
        crm.unlink()
    with sqlite3.connect(crm) as c:
        c.execute("CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, company_name TEXT, industry TEXT, region TEXT, owner_email TEXT)")
        c.execute("CREATE TABLE contacts (contact_id INTEGER PRIMARY KEY, account_id INTEGER, full_name TEXT, email TEXT, phone TEXT)")
        c.execute("CREATE TABLE opportunities (opp_id INTEGER PRIMARY KEY, account_id INTEGER, amount_usd REAL, stage TEXT, close_date TEXT)")
        c.executemany("INSERT INTO accounts VALUES (:account_id,:company_name,:industry,:region,:owner_email)", accounts)
        c.executemany("INSERT INTO contacts VALUES (:contact_id,:account_id,:full_name,:email,:phone)", contacts)
        c.executemany("INSERT INTO opportunities VALUES (:opp_id,:account_id,:amount_usd,:stage,:close_date)", opps)

    # ------------------------------------------------------------------ ERP
    customers = []
    for a in accounts:
        base, suffix = names[a["account_id"] - 1]
        erp_name = f"{base} {ERP_SUFFIX[suffix]}"
        if rng.random() < 0.2:
            erp_name = erp_name.upper()
        number = 907 if a["account_id"] == 7 else a["account_id"]  # legacy ERP number
        region = a["region"] or rng.choice(REGIONS)
        customers.append({"customer_number": f"ACC-{number:04d}", "name": erp_name,
                          "billing_city": rng.choice(CITIES[region]),
                          "credit_limit": f"${rng.choice([25, 50, 75, 100, 150]) * 1000:,.2f}"})
    for extra in (41, 42):  # ERP-only customers (billing-only, never in CRM)
        base, suffix = names[extra - 1]
        customers.append({"customer_number": f"ACC-{extra:04d}", "name": f"{base} {ERP_SUFFIX[suffix]}",
                          "billing_city": rng.choice(CITIES["West"]), "credit_limit": "$10,000.00"})
    cust_numbers = [c["customer_number"] for c in customers]
    churn_numbers = [f"ACC-{n:04d}" for n in churn_ids]

    invoices = []
    for i in range(150):
        if i < 26:  # planted overdue
            cn = churn_numbers[i % 4] if i < 8 else rng.choice(cust_numbers)
            amount = rng.uniform(10_500, 48_000) if i % 3 == 0 or i < 8 else rng.uniform(800, 9_500)
            due, status = AS_OF - timedelta(days=rng.randint(5, 120)), "OPEN"
        else:
            cn = rng.choice(cust_numbers)
            amount = rng.uniform(600, 22_000)
            if rng.random() < 0.3:
                due, status = AS_OF + timedelta(days=rng.randint(1, 60)), "OPEN"
            else:
                due, status = AS_OF - timedelta(days=rng.randint(1, 300)), "PAID"
        invoices.append({"invoice_no": f"INV-{10001 + i}", "customer_number": cn, "amount": f"{amount:.2f}",
                         "due_date": due.strftime("%m/%d/%Y"), "status": status})
    rng.shuffle(invoices)

    inventory = []
    n = 0
    for skill in SKILLS:
        for pname in PARTS[skill]:
            for variant in ("", " (Kit)"):
                n += 1
                if n > 60:
                    break
                reorder = rng.choice([5, 8, 10, 12, 20])
                inventory.append({"sku": f"PRT-{n:04d}", "part_name": pname + variant,
                                  "qty_on_hand": str(reorder + rng.randint(3, 40)), "reorder_point": str(reorder),
                                  "_skill": skill})
    low_skus = ["PRT-0003", "PRT-0014", "PRT-0021", "PRT-0035", "PRT-0042", "PRT-0050", "PRT-0058"]
    for p in inventory:
        if p["sku"] in low_skus:
            p["qty_on_hand"] = str(rng.randint(0, int(p["reorder_point"]) - 2))
    needed_low = low_skus[:5]  # these are needed by open tickets; the last two are not

    def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
        cols = [k for k in rows[0] if not k.startswith("_")]
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    _csv(src / "erp" / "customers.csv", customers)
    _csv(src / "erp" / "invoices.csv", invoices)
    _csv(src / "erp" / "inventory.csv", inventory)

    # ------------------------------------------------------------ Ticketing
    technicians = []
    tech_names: set[str] = set()
    for i in range(1, 13):
        tname = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        while tname in tech_names:
            tname = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        tech_names.add(tname)
        technicians.append({"id": f"tech_{i:02d}", "name": tname,
                            "region": REGIONS[(i - 1) % 4], "skills": sorted(rng.sample(SKILLS, 2))})
    # Guarantee every region covers every skill at least once across its 3 techs where possible.
    for r_i, region in enumerate(REGIONS):
        techs = [t for t in technicians if t["region"] == region]
        covered = {s for t in techs for s in t["skills"]}
        for s in SKILLS:
            if s not in covered:
                victim = techs[len(covered) % len(techs)]
                victim["skills"] = sorted(set(victim["skills"]) | {s})
                covered.add(s)

    def tech_for(region: str | None, skill: str) -> str:
        pool = [t for t in technicians if (region is None or t["region"] == region) and skill in t["skills"]]
        return rng.choice(pool or technicians)["id"]

    parts_by_skill = {s: [p["sku"] for p in inventory if p["_skill"] == s] for s in SKILLS}
    sku_skill = {p["sku"]: p["_skill"] for p in inventory}
    tickets = []

    def add_ticket(acc_id: int, skill: str, priority: str, status: str, assigned: bool,
                   part: str | None = None, ref: str | None = None) -> None:
        tid = f"TCK-{1001 + len(tickets)}"
        acc = accounts[acc_id - 1] if 1 <= acc_id <= 40 else None
        opened = datetime.combine(AS_OF, datetime.min.time()) - timedelta(days=rng.randint(0, 90), hours=rng.randint(0, 23))
        if part is None and rng.random() < 0.5:
            part = rng.choice(parts_by_skill[skill])
        tickets.append({
            "id": tid, "account_ref": ref or f"acct-{acc_id:03d}",
            "technician_id": tech_for(acc["region"] if acc else None, skill) if assigned else None,
            "priority": priority, "status": status, "opened_at": opened.strftime("%Y-%m-%dT%H:%M:%S"),
            "summary": rng.choice(ISSUES[skill]) + f" at site {rng.randint(1, 9)}", "part_sku": part,
        })

    # planted: unassigned high/urgent open tickets (one at a region-unknown account)
    for k, acc_id in enumerate([5, 9, 14, 22, 30, 36, 12, 25]):
        add_ticket(acc_id, SKILLS[k % 5], "urgent" if k % 3 == 0 else "high", "open", assigned=False)
    # planted: churn-risk accounts get many open tickets
    for acc_id in churn_ids:
        for k in range(rng.randint(6, 8)):
            add_ticket(acc_id, rng.choice(SKILLS), rng.choice(["medium", "high", "urgent"]),
                       rng.choice(["open", "in_progress"]), assigned=True)
    # planted: open tickets waiting on low-stock parts
    for sku in needed_low:
        for _ in range(2):
            add_ticket(rng.choice([a for a in range(1, 41) if a not in churn_ids]), sku_skill[sku],
                       rng.choice(["medium", "high"]), "open", assigned=True, part=sku)
    # planted: dangling references (account that doesn't exist anywhere)
    add_ticket(99, "hvac", "low", "closed", assigned=True, ref="acct-099")
    add_ticket(99, "plumbing", "low", "resolved", assigned=True, ref="acct-099")
    # background noise
    non_churn = [a for a in range(1, 41) if a not in churn_ids]
    while len(tickets) < 200:
        status = rng.choices(["open", "in_progress", "resolved", "closed"], [1, 1, 3, 4])[0]
        priority = rng.choices(["low", "medium", "high", "urgent"], [4, 4, 2, 1])[0]
        acc_id = rng.choice(non_churn)
        skill = rng.choice(SKILLS)
        part = rng.choice([s for s in parts_by_skill[skill] if s not in low_skus]) if rng.random() < 0.5 else None
        if status in ("open", "in_progress"):  # at most 1 open ticket per background account
            if sum(1 for t in tickets if t["account_ref"] == f"acct-{acc_id:03d}" and t["status"] in ("open", "in_progress")) >= 2:
                status = "closed"
        add_ticket(acc_id, skill, priority, status, assigned=True, part=part or "")
        if tickets[-1]["part_sku"] == "":
            tickets[-1]["part_sku"] = None
    rng.shuffle(tickets)

    def _json(path: Path, resource: str, rows: list[dict[str, Any]]) -> None:
        path.write_text(json.dumps({"data": rows, "meta": {"resource": resource, "count": len(rows), "next": None}},
                                   indent=2), encoding="utf-8")

    _json(src / "ticketing" / "tickets.json", "tickets", tickets)
    _json(src / "ticketing" / "technicians.json", "technicians", technicians)

    sources = {
        "company": "Northwind Field Services",
        "as_of": AS_OF.isoformat(),
        "sources": [
            {"name": "crm", "kind": "sqlite", "path": "sources/crm.db", "writable": False,
             "description": "Sales CRM (system of record for accounts and pipeline)"},
            {"name": "erp", "kind": "csv_dir", "path": "sources/erp", "writable": False,
             "description": "ERP nightly CSV export (billing, invoices, inventory)"},
            {"name": "ticketing", "kind": "json_api", "path": "sources/ticketing", "writable": True,
             "description": "Field-service ticketing REST API (writable)"},
        ],
    }
    (home / "sources.yaml").write_text(yaml.safe_dump(sources, sort_keys=False), encoding="utf-8")
    return {
        "accounts": len(accounts), "contacts": len(contacts), "opportunities": len(opps),
        "customers": len(customers), "invoices": len(invoices), "inventory": len(inventory),
        "tickets": len(tickets), "technicians": len(technicians),
    }
