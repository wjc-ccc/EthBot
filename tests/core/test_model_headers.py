from types import SimpleNamespace

from agent.core.model import claude as claude_module
from agent.core.model import deepseek as deepseek_module
from agent.core.model.request_context import USER_AGENT, model_session, provider_headers


def test_provider_headers_only_add_opencode_session_for_opencode_hosts():
    with model_session("sess-123"):
        opencode_headers = provider_headers("https://opencode.ai/inference/go/openai/v1")
        assert opencode_headers == {"User-Agent": USER_AGENT, "x-opencode-session": "sess-123"}

        other_headers = provider_headers("https://api.deepseek.com")
        assert other_headers == {"User-Agent": USER_AGENT}
        assert "x-opencode-session" not in other_headers


def test_provider_headers_fallback_session_when_unbound():
    h1 = provider_headers("https://opencode.ai/inference/go/anthropic")
    h2 = provider_headers("https://opencode.ai/inference/go/anthropic")
    assert h1["x-opencode-session"] == h2["x-opencode-session"]
    assert h1["x-opencode-session"].startswith("ethbot-")


def test_deepseek_model_passes_opencode_headers_without_polluting_params(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            msg = SimpleNamespace(content="OK", tool_calls=[])
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=None)

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(deepseek_module, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(deepseek_module, "DEEPSEEK_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
    monkeypatch.setattr(deepseek_module, "DEEPSEEK_API_KEY", "test-key")

    model = deepseek_module.DeepSeekModel("deepseek-v4.1-flash")
    with model_session("sess-abc"):
        resp = model.chat([{"role": "user", "content": "hi"}])

    assert resp.text == "OK"
    assert captured["init"]["default_headers"] == {"User-Agent": USER_AGENT}
    assert captured["extra_headers"] == {"User-Agent": USER_AGENT, "x-opencode-session": "sess-abc"}


def test_claude_model_passes_opencode_headers(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn", "usage": {}}

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        return FakeResponse()

    monkeypatch.setattr(claude_module.httpx, "post", fake_post)
    model = claude_module.ClaudeModel(
        "deepseek-v4.1-flash",
        api_key="test-key",
        base_url="https://opencode.ai/inference/go/anthropic",
    )
    with model_session("sess-xyz"):
        resp = model.chat([{"role": "user", "content": "hi"}])

    assert resp.text == "OK"
    assert captured["url"] == "https://opencode.ai/inference/go/anthropic/v1/messages"
    assert captured["headers"]["User-Agent"] == USER_AGENT
    assert captured["headers"]["x-opencode-session"] == "sess-xyz"
