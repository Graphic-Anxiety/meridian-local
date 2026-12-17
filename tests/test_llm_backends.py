import json

import pytest

from meridian import llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "MERIDIAN_LLM_BASE_URL", "MERIDIAN_SWITCHBOARD_URL",
              "MERIDIAN_MODEL", "MERIDIAN_OFFLINE", "MERIDIAN_ALLOW_SAMPLES"):
        monkeypatch.delenv(k, raising=False)
    llm._backend = None
    yield
    llm._backend = None


def test_no_keys_means_heuristic():
    assert isinstance(llm.get_llm(), llm.HeuristicBackend)


def test_openrouter_key_gives_a_chain_of_current_free_models(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    b = llm.get_llm()
    assert isinstance(b, llm.ChainBackend)
    models = [x.model for x in b.backends if isinstance(x, llm.OpenAICompatBackend)]
    assert models == ["z-ai/glm-5.3:free", "google/gemma-4-31b-it:free"] and all(
        x.may_train for x in b.backends if isinstance(x, llm.OpenAICompatBackend))


def test_local_ollama_gets_samples(monkeypatch):
    monkeypatch.setenv("MERIDIAN_LLM_BASE_URL", "http://localhost:11434/v1")
    b = llm.get_llm()
    assert b.label == "local" and not b.may_train


def _fake(responses, sent):
    def post(self, payload):
        sent.append(payload)
        return responses.pop(0)
    return post


def test_hosted_free_model_never_sees_sample_values(monkeypatch):
    sent = []
    monkeypatch.setattr(llm.OpenAICompatBackend, "_post", _fake(
        [{"choices": [{"message": {"content": '{"name": "Customer", "description": "A buyer."}'}}]}], sent))
    b = llm.OpenAICompatBackend("https://x/v1", "k", "m", "openrouter", may_train=True)
    t = b.name_object_type(llm.TypeNamingRequest(tables=[("crm", "accounts")], columns=["id", "email"],
                                                 samples={"email": ["secret@corp.com"]}))
    assert t.name == "Customer"
    assert "secret@corp.com" not in json.dumps(sent)


def test_tool_loop_and_withholding(monkeypatch):
    sent = []
    responses = [
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "acme"}'}}]}}]},
        {"choices": [{"message": {"role": "assistant", "content": "Acme is at risk."}}]},
    ]
    monkeypatch.setattr(llm.OpenAICompatBackend, "_post", _fake(responses, sent))
    b = llm.OpenAICompatBackend("https://x/v1", "k", "m", "openrouter", may_train=True)
    run = b.run_agent("who is at risk?", "sys", [{"name": "search", "description": "d", "input_schema": {"type": "object"}}],
                      lambda name, args: [{"name": "Acme", "revenue": 123}])
    assert run.answer == "Acme is at risk." and run.tool_calls[0]["tool"] == "search"
    tool_msgs = [m for m in sent[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and "Acme" not in json.dumps(tool_msgs)       # row values withheld from the hosted model


def test_failure_falls_back(monkeypatch):
    def boom(self, payload): raise OSError("down")
    monkeypatch.setattr(llm.OpenAICompatBackend, "_post", boom)
    b = llm.OpenAICompatBackend("https://x/v1", "k", "m", "groq", may_train=True)
    assert b.run_agent("q", "s", [], lambda *a: None) is None
    assert b.name_object_type(llm.TypeNamingRequest(tables=[("crm", "accounts")], columns=["id"])).name == "Customer"


def test_chain_moves_to_next_backend_when_one_breaks():
    from meridian.llm import ChainBackend, HeuristicBackend, TypeNamingRequest

    class Flaky:
        name, model = "flaky", "f"

        def __init__(self, fail):
            self.fail, self._broken, self.used = fail, False, 0

        @property
        def available(self):
            return not self._broken

        def name_object_type(self, req):
            self.used += 1
            if self.fail:
                self._broken = True
            return HeuristicBackend().name_object_type(req)

        def run_agent(self, *a, **k):
            self.used += 1
            if self.fail:
                self._broken = True
                return None
            return "ran"

    a, b = Flaky(True), Flaky(False)
    chain = ChainBackend([a, b])
    req = TypeNamingRequest(tables=[("crm", "accounts")], columns=["account_id", "name"], samples={}, primary_key="account_id")
    chain.name_object_type(req)
    assert a.used == 1 and b.used == 1 and chain.name == "flaky"
    assert chain.run_agent("q", "s", [], lambda n, i: {}) == "ran" and a.used == 1   # broken one is skipped


def test_switchboard_backend_names_types_but_withholds_rows_and_skips_agent(monkeypatch):
    monkeypatch.setenv("MERIDIAN_SWITCHBOARD_URL", "http://127.0.0.1:8787/v1")
    b = llm.get_llm()
    assert isinstance(b, llm.SwitchboardBackend) and b.may_train and b.model == "auto"
    assert b.run_agent("q", "s", [], lambda n, a: {}) is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    llm._backend = None
    chain = llm.get_llm()
    assert isinstance(chain.backends[0], llm.SwitchboardBackend)       # tried first, free models behind it as backup
