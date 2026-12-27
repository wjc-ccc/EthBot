"""HTTP 访问控制：跨站 Origin 在服务端拒绝、可选 Bearer token、非本机监听必须带 token。"""
from __future__ import annotations
from unittest.mock import Mock
from tests.agent_fakes import make_gateway

import pytest

from agent.core.channel.channel_frontier import FrontierChannel
from tests.agent_fakes import make_agent
from agent.core.event_bus import EventBus
from agent.core.gateway.gateway import Gateway
from agent.core.gateway.http_api import FrontierHttpServer
from agent.types.channel import OutboundReply
from agent.types.model import ModelResponse
from tests.gateway.test_debug_memory_api import _request, _start_server, _stop_server

_FRONTEND = "http://localhost:5173"


class _CountingModel:
    name = "counting"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools=None, **kwargs):
        self.calls += 1
        return ModelResponse(text="pong")


@pytest.fixture
def running(session_store):
    model = _CountingModel()
    gateway = make_gateway(agent=make_agent(model=model, event_bus=EventBus()), store=session_store, workers=1)
    gateway.register_channel(FrontierChannel())
    gateway.start()
    servers = []

    def serve(**options):
        server, port = _start_server(
            gateway, enable_memory_debug=False, allowed_origins=(_FRONTEND,), **options
        )
        servers.append(server)
        return port

    try:
        yield model, serve
    finally:
        for server in servers:
            _stop_server(server)
        gateway.stop()


def test_cross_site_post_is_rejected_before_agent_runs(running):
    model, serve = running
    port = serve()
    status, body, headers = _request(
        port, "POST", "/api/chat",
        headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        body={"text": "执行一下"},
    )
    assert status == 403
    assert body["error"] == "origin not allowed"
    assert "Access-Control-Allow-Origin" not in headers
    assert model.calls == 0


def test_allowed_origin_is_echoed_instead_of_wildcard(running):
    model, serve = running
    port = serve()
    status, body, headers = _request(
        port, "POST", "/api/chat",
        headers={"Origin": _FRONTEND, "Content-Type": "application/json"},
        body={"text": "ping"},
    )
    assert status == 200 and body["reply"] == "pong"
    assert headers["Access-Control-Allow-Origin"] == _FRONTEND
    assert model.calls == 1


def test_preflight_checks_origin_only(running):
    _, serve = running
    port = serve(api_token="secret")
    allowed, _, headers = _request(port, "OPTIONS", "/api/chat", headers={"Origin": _FRONTEND})
    assert allowed == 204
    assert "Authorization" in headers["Access-Control-Allow-Headers"]
    denied, _, _ = _request(port, "OPTIONS", "/api/chat", headers={"Origin": "https://evil.example"})
    assert denied == 403


def test_token_is_required_when_configured(running):
    model, serve = running
    port = serve(api_token="secret")
    missing, error, _ = _request(port, "GET", "/api/status")
    wrong, _, _ = _request(port, "GET", "/api/status", headers={"Authorization": "Bearer nope"})
    ok, body, _ = _request(port, "GET", "/api/status", headers={"Authorization": "Bearer secret"})
    assert (missing, wrong, ok) == (401, 401, 200)
    assert error == {"error": "unauthorized"}
    assert body["running"] is True
    assert "frontier" in body["channels"]
    assert isinstance(body["sessions"], list)
    assert body["model"] == "counting"
    assert model.calls == 0


def test_non_loopback_bind_requires_token(session_store):
    gateway = make_gateway(agent=make_agent(model=_CountingModel(), event_bus=EventBus()), store=session_store)
    with pytest.raises(ValueError, match="api_token"):
        FrontierHttpServer(gateway, host="0.0.0.0", port=0)


def test_chat_and_reset_target_the_requested_session(running):
    model, serve = running
    port = serve()
    identity = {"chat_id": "room-1", "user_id": "alice"}
    assert _request(port, "GET", "/api/sessions")[:2] == (200, {"sessions": []})
    status, data, headers = _request(port, "POST", "/api/chat", body={**identity, "text": "你好"})
    assert status == 200 and data["reply"] == "pong" and data["error"] is None
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    before, = _request(port, "GET", "/api/sessions")[1]["sessions"]
    assert data["session_id"] == before["session_id"]
    assert data["session_key"] == before["session_key"]
    assert isinstance(data["turn_id"], str) and data["turn_id"]
    assert ":room-1:user:alice" in before["session_key"]
    assert before["author_id"] == "alice" and before["message_count"] > 0

    status, data, _ = _request(port, "POST", "/api/reset", body=identity)
    after, = _request(port, "GET", "/api/sessions")[1]["sessions"]
    assert status == 200 and after["session_id"] in data["reply"]
    assert data["session_id"] == after["session_id"]
    assert data["session_key"] == after["session_key"]
    assert data["turn_id"] is None
    assert after["session_key"] == before["session_key"]
    assert after["session_id"] != before["session_id"] and after["message_count"] == 0
    assert model.calls == 1


@pytest.mark.parametrize("path", ["/api/chat", "/api/reset"])
def test_invalid_body_never_reaches_gateway(running, monkeypatch, path):
    _, serve = running
    port = serve()
    ask = Mock(return_value=OutboundReply(text="unexpected"))
    monkeypatch.setattr(Gateway, "ask", ask)
    for raw in (b'', b'{"broken"', b'[]', b'null', b'"text"', b'42', b'{"text":"ping","x":NaN}'):
        status, data, headers = _request(port, "POST", path, body=raw)
        assert status == 400 and data["error"]
        assert headers["Content-Type"].startswith("application/json")
    ask.assert_not_called()
    assert _request(port, "GET", "/api/sessions")[1]["sessions"] == []


def test_blank_chat_and_unknown_path_do_not_call_model(running):
    model, serve = running
    port = serve()
    for text in ("  ", None, [], 42):
        status, data, _ = _request(port, "POST", "/api/chat", body={"text": text})
        assert status == 400 and "text" in data["error"]
    status, data, _ = _request(port, "GET", "/api/unknown")
    assert status == 404 and data["error"]
    assert model.calls == 0


@pytest.mark.parametrize("path", ["/api/chat", "/api/reset"])
def test_gateway_errors_are_visible_to_frontier(running, monkeypatch, path):
    _, serve = running
    port = serve()
    for error in ("等待 Agent 回复超时", "处理失败"):
        monkeypatch.setattr(Gateway, "ask", Mock(return_value=OutboundReply(text="", metadata={"error": error})))
        status, data, _ = _request(port, "POST", path, body={"text": "ping"})
        assert status == 200 and data == {
            "reply": "",
            "error": error,
            "session_id": None,
            "turn_id": None,
            "session_key": None,
        }
