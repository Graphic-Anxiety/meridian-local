"""The single place Meridian talks to a language model.

Two backends implement the same small interface:

* ``HeuristicBackend`` - deterministic, offline. Names types from a business
  lexicon and returns ``None`` from ``run_agent`` so the rule-based planner runs.
* ``AnthropicBackend`` - used when ANTHROPIC_API_KEY is set and the ``anthropic``
  SDK is installed. Any API failure falls back to the heuristic result, so the
  product never hard-depends on network access.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .utils import pascal, singular, tokens

log = logging.getLogger("meridian.llm")
DEFAULT_MODEL = "claude-sonnet-5-5"

# Canonical business concepts and the words source systems use for them.
CONCEPTS: dict[str, set[str]] = {
    "Customer": {"account", "customer", "client", "company", "organization", "org", "buyer"},
    "Contact": {"contact", "person", "people", "lead"},
    "Opportunity": {"opportunity", "opp", "deal", "pipeline"},
    "Invoice": {"invoice", "bill", "receivable"},
    "Part": {"part", "inventory", "sku", "item", "product", "stock", "material"},
    "Ticket": {"ticket", "case", "issue", "workorder", "incident", "request"},
    "Technician": {"technician", "tech", "engineer", "fieldworker"},
    "Employee": {"employee", "staff", "user"},
    "Order": {"order", "purchase"},
    "Site": {"site", "location", "facility"},
}


def concept_for(word: str) -> str | None:
    w = singular(word.replace("_", ""))
    for concept, words in CONCEPTS.items():
        if w in words or w == concept.lower():
            return concept
    return None


@dataclass
class TypeNamingRequest:
    tables: list[tuple[str, str]]  # (system, table)
    columns: list[str]
    samples: dict[str, list[Any]] = field(default_factory=dict)
    primary_key: str = ""


@dataclass
class TypeNaming:
    name: str
    description: str
    confidence: float
    rationale: str
    backend: str = "heuristic"


@dataclass
class AgentRun:
    answer: str
    tool_calls: list[dict[str, Any]]


ToolExecutor = Callable[[str, dict[str, Any]], Any]


class LLMBackend(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def name_object_type(self, req: TypeNamingRequest) -> TypeNaming: ...

    def run_agent(self, question: str, system: str, tools: list[dict[str, Any]],
                  execute: ToolExecutor, max_steps: int = 8) -> AgentRun | None: ...


class HeuristicBackend:
    name = "heuristic"

    @property
    def available(self) -> bool:
        return True

    def name_object_type(self, req: TypeNamingRequest) -> TypeNaming:
        table_words = [singular(t) for _, t in req.tables]
        hits = [c for c in (concept_for(w) for w in table_words) if c]
        tables_txt = " + ".join(f"{s}.{t}" for s, t in req.tables)
        if hits:
            name = max(set(hits), key=hits.count)
            agree = hits.count(name) / len(req.tables)
            conf = 0.9 if agree == 1 else 0.75
            if len(req.tables) > 1 and agree == 1:
                conf = 0.95
            words = ", ".join(sorted(set(table_words)))
            rationale = f"table name(s) [{words}] map to business concept '{name}'"
            if name.lower() not in table_words:
                rationale += f" via the lexicon ('{table_words[0]}' is a synonym of {name.lower()})"
        else:
            # Mass-noun tables (e.g. 'inventory') are often named by their label column: part_name -> Part
            label = next((c for c in req.columns if c.endswith("_name")), None)
            label_concept = concept_for(label[:-5]) if label else None
            if label_concept:
                name, conf = label_concept, 0.8
                rationale = f"table '{req.tables[0][1]}' is named by its label column '{label}'"
            else:
                name, conf = pascal(singular(req.tables[0][1])), 0.7
                rationale = f"no lexicon match; singularized table name '{req.tables[0][1]}'"
        description = f"{name} records from {tables_txt}, identified by {req.primary_key or 'a unique key'}."
        return TypeNaming(name=name, description=description, confidence=conf, rationale=rationale)

    def run_agent(self, question: str, system: str, tools: list[dict[str, Any]],
                  execute: ToolExecutor, max_steps: int = 8) -> AgentRun | None:
        return None


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL) -> None:
        import anthropic  # imported lazily: optional dependency

        self.client = anthropic.Anthropic(api_key=api_key, timeout=30.0, max_retries=1)
        self.model = model
        self.fallback = HeuristicBackend()
        self._broken = False

    @property
    def available(self) -> bool:
        return not self._broken

    def _text(self, prompt: str, max_tokens: int = 400) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens,
                                          messages=[{"role": "user", "content": prompt}])
        return "".join(getattr(b, "text", "") for b in msg.content)

    def name_object_type(self, req: TypeNamingRequest) -> TypeNaming:
        base = self.fallback.name_object_type(req)
        if self._broken:
            return base
        prompt = (
            "You are naming entities in a business ontology. These source tables represent ONE entity:\n"
            f"tables: {req.tables}\ncolumns: {req.columns}\nsamples: {json.dumps(req.samples, default=str)[:1500]}\n"
            f"A heuristic suggested the name '{base.name}'.\n"
            'Reply with JSON only: {"name": "<PascalCase singular business noun>", "description": "<one sentence>"}'
        )
        try:
            raw = self._text(prompt)
            data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            name = pascal(str(data["name"])) or base.name
            return TypeNaming(name=name, description=str(data.get("description", base.description)),
                              confidence=max(base.confidence, 0.85),
                              rationale=f"LLM-named ({self.model}); heuristic agreed: {name == base.name}. {base.rationale}",
                              backend=f"llm:{self.model}")
        except Exception as exc:  # network down, bad JSON, quota...
            log.warning("LLM naming failed, using heuristic: %s", exc)
            self._broken = True
            return base

    def run_agent(self, question: str, system: str, tools: list[dict[str, Any]],
                  execute: ToolExecutor, max_steps: int = 8) -> AgentRun | None:
        if self._broken:
            return None
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        calls: list[dict[str, Any]] = []
        try:
            for _ in range(max_steps):
                resp = self.client.messages.create(model=self.model, max_tokens=1500, system=system,
                                                   tools=tools, messages=messages)
                messages.append({"role": "assistant", "content": resp.content})
                uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
                if not uses:
                    text = "".join(getattr(b, "text", "") for b in resp.content)
                    return AgentRun(answer=text.strip(), tool_calls=calls)
                results = []
                for u in uses:
                    try:
                        out = execute(u.name, dict(u.input))
                    except Exception as exc:  # surface tool errors to the model
                        out = {"error": str(exc)}
                    calls.append({"tool": u.name, "input": dict(u.input), "output": out})
                    results.append({"type": "tool_result", "tool_use_id": u.id,
                                    "content": json.dumps(out, default=str)[:12000]})
                messages.append({"role": "user", "content": results})
            return AgentRun(answer="(stopped after max tool steps)", tool_calls=calls)
        except Exception as exc:
            log.warning("LLM agent failed, falling back to rule planner: %s", exc)
            self._broken = True
            return None


_backend: LLMBackend | None = None


def get_llm(force_heuristic: bool | None = None) -> LLMBackend:
    """Return the process-wide backend. Set MERIDIAN_OFFLINE=1 to force the heuristic."""
    global _backend
    offline = force_heuristic if force_heuristic is not None else os.environ.get("MERIDIAN_OFFLINE") == "1"
    if offline:
        return HeuristicBackend()
    if _backend is None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if key:
            try:
                _backend = AnthropicBackend(key, os.environ.get("MERIDIAN_MODEL", DEFAULT_MODEL))
            except ImportError:
                log.warning("ANTHROPIC_API_KEY set but `anthropic` not installed; using heuristic backend")
                _backend = HeuristicBackend()
        else:
            _backend = HeuristicBackend()
    return _backend


__all__ = ["get_llm", "LLMBackend", "HeuristicBackend", "AnthropicBackend", "TypeNamingRequest",
           "TypeNaming", "AgentRun", "CONCEPTS", "concept_for", "tokens"]
