"""The single place Meridian talks to a language model.

Two backends implement the same small interface:

* ``HeuristicBackend`` - deterministic, offline. Names types from a business
  lexicon and returns ``None`` from ``run_agent`` so the rule-based planner runs.
* ``AnthropicBackend`` - used when ANTHROPIC_API_KEY is set and the ``anthropic``
  SDK is installed.
* ``OpenAICompatBackend`` - any OpenAI-compatible chat endpoint, stdlib only: a local Ollama model
  (fully offline, nothing leaves the machine), OpenRouter free models (DeepSeek first), Groq or Gemini.
Any API failure falls back to the heuristic result, so the product never hard-depends on network access.

Privacy: hosted free tiers may log or train on prompts, so for those providers Meridian sends column names
but NOT sample values from your data unless you set MERIDIAN_ALLOW_SAMPLES=1. Local models get everything.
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


class OpenAICompatBackend(AnthropicBackend):
    """OpenAI-compatible /chat/completions with tool calling, via urllib (no SDK needed)."""
    name = "openai_compat"

    def __init__(self, base_url: str, api_key: str | None, model: str, label: str, may_train: bool) -> None:
        self.base_url, self.api_key, self.model, self.label = base_url.rstrip("/"), api_key, model, label
        self.may_train = may_train and os.environ.get("MERIDIAN_ALLOW_SAMPLES") != "1"
        self.fallback = HeuristicBackend()
        self._broken = False

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        import urllib.request
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def _text(self, prompt: str, max_tokens: int = 400) -> str:
        out = self._post({"model": self.model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]})
        return out["choices"][0]["message"].get("content") or ""

    def name_object_type(self, req: TypeNamingRequest) -> TypeNaming:
        if self.may_train:                       # hosted free tier: never send row values
            req = TypeNamingRequest(tables=req.tables, columns=req.columns, samples={}, primary_key=req.primary_key)
        t = super().name_object_type(req)
        return TypeNaming(t.name, t.description, t.confidence, t.rationale.replace(f"({self.model})", f"({self.label}:{self.model})"),
                          t.backend.replace("llm:", f"llm:{self.label}:"))

    def run_agent(self, question: str, system: str, tools: list[dict[str, Any]],
                  execute: ToolExecutor, max_steps: int = 8) -> AgentRun | None:
        if self._broken:
            return None
        fns = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                 "parameters": t.get("input_schema", {"type": "object"})}} for t in tools]
        msgs: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        calls: list[dict[str, Any]] = []
        try:
            for _ in range(max_steps):
                m = self._post({"model": self.model, "max_tokens": 1500, "messages": msgs, "tools": fns})["choices"][0]["message"]
                msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
                tcs = m.get("tool_calls") or []
                if not tcs:
                    return AgentRun(answer=(m.get("content") or "").strip(), tool_calls=calls)
                for tc in tcs:
                    fn = tc["function"]
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        out = execute(fn["name"], args)
                    except Exception as exc:
                        args, out = {}, {"error": str(exc)}
                    if self.may_train and isinstance(out, (dict, list)):
                        out = {"note": "row values withheld from a hosted free model; set MERIDIAN_ALLOW_SAMPLES=1 to allow",
                               "shape": type(out).__name__, "size": len(out)}
                    calls.append({"tool": fn["name"], "input": args, "output": out})
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", fn["name"]),
                                 "content": json.dumps(out, default=str)[:12000]})
            return AgentRun(answer="(stopped after max tool steps)", tool_calls=calls)
        except Exception as exc:
            log.warning("LLM agent failed, falling back to rule planner: %s", exc)
            self._broken = True
            return None


class SwitchboardBackend(OpenAICompatBackend):
    """Switchboard's local OpenAI-compatible endpoint (`switchboard serve`): one routing brain, free models first,
    shared learning. Row values are still withheld (it may route to a hosted free tier). It does naming only: its
    endpoint doesn't do tool calls, so the agent falls through to the next backend or the rule planner."""
    name = "switchboard"

    def __init__(self, base_url: str) -> None:
        super().__init__(base_url, None, "auto", "switchboard", may_train=True)

    def run_agent(self, *a: Any, **k: Any) -> AgentRun | None:
        return None


# (env var for key, base url, default model, label, may train on inputs) in preference order after Anthropic
# Free models, best first (ids checked 2026-12-16). Each is its own link in the chain, so a retired or busy model
# hands over to the next one instead of ending AI help for the session.
OPENAI_COMPAT = [
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "z-ai/glm-5.3:free", "openrouter", True),
    ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "groq", True),
    ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.6-flash", "gemini", True),
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "google/gemma-4-31b-it:free", "openrouter", True),
    ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "qwen/qwen3.8-27b", "groq", True),
    ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.5-flash-lite", "gemini", True),
]


class ChainBackend:
    """Several backends in preference order. When one fails (rate limit, outage, bad key) the next takes over,
    so one hiccup no longer drops the whole session to the offline planner. The heuristic is always last."""

    def __init__(self, backends: list[LLMBackend]) -> None:
        self.backends = [b for b in backends if not isinstance(b, HeuristicBackend)] + [HeuristicBackend()]

    @property
    def name(self) -> str:
        return self._live().name

    @property
    def model(self) -> str:
        return getattr(self._live(), "model", "heuristic")

    @property
    def available(self) -> bool:
        return True

    def _live(self) -> LLMBackend:
        return next(b for b in self.backends if b.available)

    def name_object_type(self, req: TypeNamingRequest) -> TypeNaming:
        for b in self.backends:
            if not b.available:
                continue
            out = b.name_object_type(req)
            if b.available or isinstance(b, HeuristicBackend):   # a backend that broke returned its fallback
                return out
        return HeuristicBackend().name_object_type(req)

    def run_agent(self, question: str, system: str, tools: list[dict[str, Any]],
                  execute: ToolExecutor, max_steps: int = 8) -> AgentRun | None:
        for b in self.backends:
            if not b.available or isinstance(b, HeuristicBackend):
                continue
            run = b.run_agent(question, system, tools, execute, max_steps)
            if run is not None:
                return run
        return None


def _candidates() -> list[LLMBackend]:
    model = os.environ.get("MERIDIAN_MODEL")
    out: list[LLMBackend] = []
    base = os.environ.get("MERIDIAN_LLM_BASE_URL")          # e.g. http://localhost:11434/v1 for Ollama
    if base:
        local = "localhost" in base or "127.0.0.1" in base
        out.append(OpenAICompatBackend(base, os.environ.get("MERIDIAN_LLM_API_KEY"), model or "llama3.1",
                                       "local" if local else "custom", may_train=not local))
    sw = os.environ.get("MERIDIAN_SWITCHBOARD_URL")           # e.g. http://127.0.0.1:8787/v1
    if sw:
        out.append(SwitchboardBackend(sw))
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        try:
            out.append(AnthropicBackend(key, model or DEFAULT_MODEL))
        except ImportError:
            log.warning("ANTHROPIC_API_KEY set but `anthropic` not installed; trying other providers")
    for env, url, default, label, train in OPENAI_COMPAT:
        if os.environ.get(env):
            out.append(OpenAICompatBackend(url, os.environ[env], (model if not out else None) or default, label,
                                           may_train=train))
    return out


def _select_backend() -> LLMBackend:
    c = _candidates()
    if not c:
        return HeuristicBackend()
    return c[0] if len(c) == 1 else ChainBackend(c)


_backend: LLMBackend | None = None


def get_llm(force_heuristic: bool | None = None) -> LLMBackend:
    """Return the process-wide backend. Set MERIDIAN_OFFLINE=1 to force the heuristic."""
    global _backend
    offline = force_heuristic if force_heuristic is not None else os.environ.get("MERIDIAN_OFFLINE") == "1"
    if offline:
        return HeuristicBackend()
    if _backend is None:
        _backend = _select_backend()
    return _backend


__all__ = ["get_llm", "LLMBackend", "HeuristicBackend", "AnthropicBackend", "OpenAICompatBackend", "ChainBackend", "TypeNamingRequest",
           "TypeNaming", "AgentRun", "CONCEPTS", "concept_for", "tokens"]
