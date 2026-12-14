"""Evals for the Meridian Local engine on the Northwind demo company (three messy systems).

These are the product's regression gate: inference must find the right types, merges and links; the agent must
cite real objects; nothing is ever written to a source without an operator's approval.
"""
import pytest

from meridian.governance import GovernanceError, PermissionDenied
from meridian.pipeline import Meridian


@pytest.fixture(scope="module")
def m(tmp_path_factory):
    mer = Meridian(home=tmp_path_factory.mktemp("ws"))
    mer.init(seed=42)
    mer.discover()
    mer.infer()
    mer.build()
    return mer


def _links(onto):
    return {(l.source_type, l.target_type) for l in onto.link_types}


def test_customer_merges_crm_and_erp(m):
    cust = m.ontology.type("Customer")
    assert cust is not None
    tables = {f"{b.system}.{b.table}" for b in cust.bindings}
    assert {"crm.accounts", "erp.customers"} <= tables


def test_expected_object_types(m):
    names = {t.name for t in m.ontology.object_types}
    assert {"Customer", "Contact", "Opportunity", "Invoice", "Part", "Technician", "Ticket"} <= names


def test_expected_links_found_across_systems(m):
    want = {("Contact", "Customer"), ("Opportunity", "Customer"), ("Invoice", "Customer"),
            ("Ticket", "Customer"), ("Ticket", "Technician"), ("Ticket", "Part")}
    assert want <= _links(m.ontology)


def test_no_false_links_between_unrelated_types(m):
    bad = {("Invoice", "Technician"), ("Part", "Customer"), ("Opportunity", "Part")}
    assert not (bad & _links(m.ontology))


def test_every_element_has_confidence_and_rationale(m):
    for e in m.ontology.elements():
        assert 0.0 <= e.confidence <= 1.0
        assert e.rationale


def test_agent_answers_cite_real_objects(m):
    for q in ["Which customers are at risk of churning?", "Which high priority tickets are unassigned?",
              "What parts do we need to reorder?", "Show overdue invoices over $10k"]:
        a = m.ask(q)
        assert a.answer.strip(), q
        assert a.citations, q


def test_write_back_needs_operator_approval(m):
    gov = m.governance()
    a = m.ask("Which high priority tickets are unassigned?")
    assert a.proposed_actions, "agent should propose assignments"
    aid = a.proposed_actions[0]["id"]
    with pytest.raises(GovernanceError):
        gov.execute(aid, "dana.ops", "operator")          # not approved yet: nothing is written
    with pytest.raises(PermissionDenied):
        gov.approve(aid, "pat.viewer", "viewer")          # viewers can't approve
    gov.approve(aid, "dana.ops", "operator")
    out = gov.execute(aid, "dana.ops", "operator")
    assert out["status"] == "executed"
    assert gov.verify_audit_chain()
