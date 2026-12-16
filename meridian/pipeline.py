"""High-level facade tying the pipeline together:
init -> discover -> infer -> review -> build -> ask -> approve -> execute."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .agent import Agent, AgentAnswer, AgentTools
from .discovery import DiscoveryProfile, discover
from .governance import Governance
from .learning import Learner
from .llm import LLMBackend, get_llm
from .mockdata import generate
from .ontology import Ontology, infer_ontology
from .store import Materializer, Store
from .workspace import Workspace

DEFAULT_APPROVE_THRESHOLD = 0.75


class Meridian:
    def __init__(self, home: str | Path | None = None, llm: LLMBackend | None = None) -> None:
        self.ws = Workspace(home)
        self.llm = llm or get_llm()
        self._ontology: Ontology | None = None
        self.last_learning: dict[str, int] = {}

    # ------------------------------------------------------------ stages
    def init(self, seed: int = 42) -> dict[str, Any]:
        """Generate the Northwind mock systems (wipes previous workspace state)."""
        if self.ws.home.exists():
            for name in ("sources", "profile.json", "ontology.yaml", "meridian.db", "feedback.json"):
                p = self.ws.home / name
                if p.is_dir():
                    shutil.rmtree(p)
                elif p.exists():
                    p.unlink()
        self.ws.home.mkdir(parents=True, exist_ok=True)
        self._ontology = None
        return generate(self.ws.home, seed)

    def discover(self) -> DiscoveryProfile:
        profile = discover(self.ws.connectors())
        self.ws.profile_file.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        return profile

    def profile(self) -> DiscoveryProfile:
        if not self.ws.profile_file.exists():
            return self.discover()
        return DiscoveryProfile.model_validate_json(self.ws.profile_file.read_text(encoding="utf-8"))

    def infer(self) -> Ontology:
        onto = infer_ontology(self.profile(), self.ws.connectors(), self.llm, company=self.ws.company)
        self.last_learning = self.learner().apply(onto)
        self.save_ontology(onto)
        return onto

    def learner(self) -> Learner:
        return Learner(self.ws.home / "feedback.json")

    @property
    def ontology(self) -> Ontology:
        if self._ontology is None:
            if not self.ws.ontology_file.exists():
                return self.infer()
            self._ontology = Ontology.load(self.ws.ontology_file)
        return self._ontology

    def save_ontology(self, onto: Ontology) -> None:
        onto.save(self.ws.ontology_file)
        self._ontology = onto

    def approve_above(self, threshold: float = DEFAULT_APPROVE_THRESHOLD) -> int:
        onto = self.ontology
        n = onto.approve_all_above(threshold)
        self.save_ontology(onto)
        return n

    def set_status(self, element_id: str, status: str) -> None:
        onto = self.ontology
        onto.set_status(element_id, status)
        self.save_ontology(onto)
        el = onto.element(element_id)
        learner = self.learner()
        if status == "proposed":                 # a reset withdraws the earlier decision
            from .learning import signature
            sig = signature(el)
            learner.items = [i for i in learner.items if i["signature"] != sig]
            learner.save()
        else:
            learner.record(el, status)           # only explicit human decisions teach it, never bulk auto-approve

    def build(self, auto_approve: float | None = DEFAULT_APPROVE_THRESHOLD) -> dict[str, Any]:
        onto = self.ontology
        if not onto.is_reviewed() and auto_approve is not None:
            onto.approve_all_above(auto_approve)
            self.save_ontology(onto)
        if not onto.active_types():
            raise RuntimeError("no approved object types - approve ontology elements first")
        return Materializer(self.store(), onto, self.ws.connectors()).build()

    # ------------------------------------------------------------ runtime
    def store(self) -> Store:
        return Store(self.ws.db_file, self.ontology)

    def governance(self) -> Governance:
        return Governance(self.store(), self.ontology, self.ws.connectors())

    def tools(self) -> AgentTools:
        gov = self.governance()
        return AgentTools(gov.store, self.ontology, gov, self.ws.as_of)

    def agent(self) -> Agent:
        return Agent(self.tools(), self.llm)

    def ask(self, question: str) -> AgentAnswer:
        return self.agent().ask(question)

    def is_built(self) -> bool:
        return self.ws.db_file.exists() and self.ws.ontology_file.exists() and bool(self.store().counts())

    def bootstrap(self, force: bool = False) -> None:
        """Make sure a usable workspace exists (used by `serve` and tests)."""
        if force or not self.ws.exists():
            self.init()
        if force or not self.ws.profile_file.exists():
            self.discover()
        if force or not self.ws.ontology_file.exists():
            self.infer()
        if force or not self.is_built():
            self.build()
