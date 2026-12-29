"""Debug memory HTTP API — flag 关 404，开则只读当前 frontier 身份。"""
from __future__ import annotations
from tests.agent_fakes import make_gateway, SnapshotMemory

import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.channel.channel_frontier import FrontierChannel
from tests.agent_fakes import make_agent
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.types.memory.scope import IdentityScope
from agent.core.memory.memory_scope import build_memory_scope, ensure_scope_dir
from agent.types.memory.source import TurnRecord
from agent.types.conversation import Message
from agent.types.channel import SessionSource
from agent.core.gateway.gateway import Gateway
from agent.core.gateway.http_api import FrontierHttpServer
from agent.core.gateway.session_key import build_session_key
from agent.core.storage.sqlite.document_registry import SqliteDocumentRegistry
from agent.core.storage.sqlite.session_store import SqliteSessionStore


def _free_port():
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _turn(session, scope):
    return TurnRecord(
        turn_id="t-debug",
        session_id=session.session_id,
        user_message_id=session.messages[-1].message_id,
        started_at=1000,
        finished_at=1001,
        status="completed",
    )


@pytest.fixture
def memory_stack(tmp_path):
    db = tmp_path / "memory.db"
    root = tmp_path / "memory"
    store = RuntimeStorage.open(db).sessions
    memory_context = MemoryContextLoader(
        root=root,
        document_registry=RuntimeStorage.open(db).documents,
    )
    source = SessionSource(
        channel="frontier", chat_id="web", chat_type="dm", user_id="web-user"
    )
    scope = build_memory_scope(source)
    session_key = build_session_key(source)
    session = store.get_or_create(
        session_key, scope=scope, channel="frontier", author_id="web-user"
    )
    session.add_message(Message(role="user", content_text="debug-me", turn_id="t-debug"))
    store.commit_turn(session, _turn(session, scope), scope=scope)
    return {
        "store": store,
        "memory_context": memory_context,
        "session": session,
        "session_key": session_key,
        "scope": scope,
        "root": root,
    }


class _StubModel:
    name = "stub"

    def chat(self, messages, tools=None, **kwargs):
        raise AssertionError("debug API 不应调用模型")


def _gateway(memory_stack) -> Gateway:
    gateway = make_gateway(
        agent=make_agent(model=_StubModel()),
        store=memory_stack["store"],
        memory=SnapshotMemory(memory_stack["memory_context"]),
    )
    gateway.register_channel(FrontierChannel())
    return gateway


def _start_server(gateway, *, enable_memory_debug: bool, **options):
    port = _free_port()
    server = FrontierHttpServer(
        gateway, port=port, enable_memory_debug=enable_memory_debug,
        storage=RuntimeStorage.open(gateway.agent.store.db.path),
        memory=gateway.agent.memory, perception_trace=gateway.agent.trace.perception,
        request_contexts=gateway.agent.request_contexts, **options
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _stop_server(server):
    server.shutdown()
    server.server_close()


def _request(port, method, path, *, headers=None, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    payload = body
    if body is not None and not isinstance(body, bytes):
        payload = json.dumps(body).encode("utf-8")
    conn.request(method, path, body=payload, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    result = resp.status, json.loads(raw) if raw else {}, dict(resp.getheaders())
    conn.close()
    return result


def _get(port, path):
    status, body, _ = _request(port, "GET", path)
    return status, body


def test_perception_context_persists_iterations_and_obeys_debug_auth(memory_stack):
    from agent.core.perception.perception_trace import PerceptionTrace
    from agent.types.perception.result import PerceptionMetrics, PerceptionResult

    session = memory_stack["session"]
    session.add_message(Message(role="user", content_text="snapshot user"))
    trace = PerceptionTrace()
    text = "HEAD-" + "完整内容" * 3000 + "-TAIL"
    result = PerceptionResult(messages=[{"role": "system", "content": "first"}],
                             metrics=PerceptionMetrics(trace_id="t-full"))
    trace.record(result, iteration=1)
    result = result.model_copy(update={"messages": [{"role": "user", "content": text}]})
    trace.record(result, iteration=2)
    tools = [{"function": {"name": "test_tool", "description": "完整定义"}}]
    trace.record_failure("t-full", 3, "context_build_failed")
    turn = _turn(session, memory_stack["scope"]).model_copy(update={"turn_id": "t-full"})
    memory_stack["store"].commit_turn(
        session, turn, scope=memory_stack["scope"], perception=trace.get("t-full"))
    # 新 Gateway 读取持久化摘要。
    gateway = _gateway(memory_stack)
    gateway.agent.trace.perception = PerceptionTrace()
    server, port = _start_server(gateway, enable_memory_debug=True, api_token="test-token")
    try:
        path = "/api/debug/memory/trace?turn_id=t-full&iteration=2"
        assert _get(port, path)[0] == 401
        status, body, _ = _request(port, "GET", path, headers={"Authorization": "Bearer test-token"})
        assert status == 200
        assert body["build"]["iteration"] == 2 and body["build"]["status"] == "built"
        assert "metrics" not in body["build"] and body["build"]["error_text"] is None
        assert body["build"]["cache_hit_rate"] is None
        assert text not in json.dumps(body, ensure_ascii=False)
        assert "完整定义" not in json.dumps(body, ensure_ascii=False)
        assert len(body["iterations"]) == 3
        assert "builds" not in body["trace"]
        _, failed, _ = _request(port, "GET", "/api/debug/memory/trace?turn_id=t-full&iteration=3",
                               headers={"Authorization": "Bearer test-token"})
        assert failed["unavailable_reason"] is None
        assert failed["build"]["status"] == "failed"
        assert failed["build"]["error_text"] == "context_build_failed"
        assert _request(port, "GET", "/api/debug/memory/trace?turn_id=t-full&iteration=0",
                        headers={"Authorization": "Bearer test-token"})[0] == 400
        _, legacy, _ = _request(port, "GET", "/api/debug/memory/trace?turn_id=t-debug&iteration=1",
                               headers={"Authorization": "Bearer test-token"})
        assert legacy["unavailable_reason"] == "summary_not_saved"
        assert legacy["build"] is None
    finally:
        _stop_server(server)
    server, port = _start_server(gateway, enable_memory_debug=False)
    try:
        assert _get(port, "/api/debug/memory/trace?turn_id=t-full&iteration=2")[0] == 404
    finally:
        _stop_server(server)


def test_debug_session_404_when_flag_off(memory_stack):
    gateway = _gateway(memory_stack)
    server, port = _start_server(gateway, enable_memory_debug=False)
    try:
        status, body = _get(port, "/api/debug/memory/session?chat_id=web&user_id=web-user")
        assert status == 404
        assert "error" in body
    finally:
        _stop_server(server)


def test_debug_session_returns_messages_when_flag_on(memory_stack):
    gateway = _gateway(memory_stack)
    server, port = _start_server(gateway, enable_memory_debug=True)
    try:
        status, body = _get(port, "/api/debug/memory/session?chat_id=web&user_id=web-user")
        assert status == 200
        assert body["session_key"] == memory_stack["session_key"]
        assert body["session_id"] == memory_stack["session"].session_id
        assert any(m.get("content_text") == "debug-me" for m in body["messages"])
    finally:
        _stop_server(server)


def test_invalid_table_pagination_is_a_json_error(memory_stack):
    server, port = _start_server(_gateway(memory_stack), enable_memory_debug=True)
    try:
        status, body = _get(port, "/api/debug/tables/rows?limit=invalid")
        assert status == 400
        assert "limit" in body["error"]
    finally:
        _stop_server(server)


def test_debug_context_returns_frozen_snapshot_and_revisions(memory_stack):
    scope_dir = ensure_scope_dir(memory_stack["root"], memory_stack["scope"])
    (scope_dir / "MEMORY.md").write_text(
        "# MEMORY\n用户偏好中文\n", encoding="utf-8"
    )

    gateway = _gateway(memory_stack)
    server, port = _start_server(gateway, enable_memory_debug=True)
    try:
        status, body = _get(
            port, "/api/debug/memory/context?chat_id=web&user_id=web-user"
        )
        assert status == 200
        assert body["rendered"][0]["kind"] == "memory_manual"
        assert "用户偏好中文" in body["rendered"][0]["content"]
        assert body["snapshot"]["documents"][0]["book"]["layer"] == "user"
    finally:
        _stop_server(server)


def test_debug_sessions_turns_and_turn_detail_are_queryable(memory_stack):
    gateway = _gateway(memory_stack)
    server, port = _start_server(gateway, enable_memory_debug=True)
    try:
        status, sessions = _get(
            port, "/api/debug/memory/sessions?chat_id=web&user_id=web-user"
        )
        assert status == 200
        assert sessions["sessions"][0]["session_id"] == memory_stack["session"].session_id

        session_id = memory_stack["session"].session_id
        status, turns = _get(port, f"/api/debug/memory/turns?session_id={session_id}")
        assert status == 200
        assert turns["turns"][0]["turn_id"] == "t-debug"

        status, detail = _get(port, "/api/debug/memory/turn?turn_id=t-debug")
        assert status == 200
        assert detail["messages"][0]["content_text"] == "debug-me"
        assert detail["perception_trace"] is None
    finally:
        _stop_server(server)


def _request_raw(port, method, path, *, headers=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    result = resp.status, raw, dict(resp.getheaders())
    conn.close()
    return result


def test_perception_auto_recall_and_memory_8stage_funnel_debug_apis(tmp_path):
    from datetime import datetime, timezone
    from agent.core.storage.sqlite.memory_digests import put_memory_digest
    from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
    from agent.core.storage.sqlite.memory_store import put_user_memory
    from agent.types.channel import InboundEvent
    from agent.types.memory.categories import UserCardKind
    from agent.types.memory.items import UserMemoryItem, make_slot_key
    from agent.types.model import ModelResponse
    from tests.memory.test_memory_trace_8stage_funnel import assert_strict_8stage_funnel_invariants

    class _ReplyModel:
        name = "stub-reply"

        def chat(self, messages, tools=None, **kwargs):
            return ModelResponse(text="我记得你喜欢用 pytest 跑单元测试。")

    db_path = tmp_path / "agent.db"
    mem_root = tmp_path / "memory"
    storage = RuntimeStorage.open(db_path)
    source = SessionSource(channel="frontier", chat_id="web", chat_type="dm", user_id="web-user")
    scope = build_memory_scope(source)

    scope_dir = ensure_scope_dir(mem_root, scope)
    (scope_dir / "MEMORY.md").write_text("# Manual\n始终中文回答。\n", encoding="utf-8")

    with storage.db.write() as conn:
        put_memory_digest(
            conn,
            scope.storage_key,
            "用户偏好用 pytest 写回归测试，并坚持先验证边界条件。",
            source_card_count=3,
            source_fingerprint="fp-debug-1",
        )
        put_user_memory(
            conn,
            UserMemoryItem(
                card_id="c-pref-1",
                scope_key=scope.storage_key,
                kind=UserCardKind.STABLE_PREFERENCE,
                slot_key=make_slot_key(UserCardKind.STABLE_PREFERENCE, "user", "lang"),
                payload={"subject": "user", "attribute": "lang", "content": "偏好中文简洁回复"},
                keywords=("中文", "简洁"),
                source_refs=(),
                updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
        )
        put_user_memory(
            conn,
            UserMemoryItem(
                card_id="c-fact-hit",
                scope_key=scope.storage_key,
                kind=UserCardKind.ONGOING_FACT,
                slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "user", "testing"),
                payload={"subject": "user", "attribute": "testing", "content": "项目使用 pytest 运行 Python 回归测试"},
                keywords=("pytest", "回归测试"),
                source_refs=(),
                updated_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
            ),
        )
        put_user_memory(
            conn,
            UserMemoryItem(
                card_id="c-fact-miss",
                scope_key=scope.storage_key,
                kind=UserCardKind.ONGOING_FACT,
                slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "user", "food"),
                payload={"subject": "user", "attribute": "food", "content": "喜欢喝乌龙茶"},
                keywords=("乌龙茶",),
                source_refs=(),
                updated_at=datetime(2026, 1, 3, tzinfo=timezone.utc),
            ),
        )

    retriever = MemoryRetriever(storage.db, document_root=mem_root)
    loader = MemoryContextLoader(
        root=mem_root,
        document_registry=storage.documents,
        experience_retriever=retriever,
    )
    gateway = make_gateway(
        agent=make_agent(model=_ReplyModel()),
        store=storage.sessions,
        memory=SnapshotMemory(loader),
    )
    gateway.register_channel(FrontierChannel())
    gateway.start()
    try:
        reply = gateway.ask(InboundEvent(text="帮我用 pytest 跑一下回归测试", source=source), timeout=10)
    finally:
        gateway.stop()

    turn_id = reply.metadata["turn_id"]
    server, port = _start_server(
        gateway,
        enable_memory_debug=True,
        observe_databases={"agent": db_path},
    )
    try:
        # 1. Perception trace list exposes Memory auto-recall column group
        status, p_list = _get(port, "/api/debug/traces?module=perception")
        assert status == 200
        col_groups = {c["name"]: c["group"] for c in p_list["columns"]}
        for col in ("auto_recall_triggered", "auto_recall_count", "pinned_preference_count", "has_memory_digest"):
            assert col_groups[col] == "Memory auto-recall"
        p_row = next(r for r in p_list["rows"] if r["turn_id"] == turn_id)
        assert p_row["auto_recall_triggered"] is True
        assert p_row["auto_recall_count"] == 1
        assert p_row["pinned_preference_count"] == 1
        assert p_row["has_memory_digest"] is True

        # 2. Perception trace detail returns build.memory_recall, summary, and memory_trace_id cross-link
        status, p_detail = _get(port, f"/api/debug/memory/trace?turn_id={turn_id}")
        assert status == 200
        assert "metrics" not in p_detail["build"]
        mr = p_detail["build"]["memory_recall"]
        assert mr["auto_recall_triggered"] is True
        assert mr["manual_injected"] is True
        assert mr["document_count"] == 1
        assert mr["pinned_preference_count"] == 1
        assert mr["has_digest"] is True
        assert mr["digest_chars"] > 0
        assert mr["recalled_count"] == 1
        assert mr["recalled_fact_count"] == 1
        assert "card:c-fact-hit" in mr["recalled_refs"]
        assert "card:c-pref-1" in mr["pinned_refs"]
        assert len(mr["included_experience_message_ids"]) == 1
        assert p_detail["summary"]["auto_recall_triggered"] is True
        assert p_detail["summary"]["auto_recall_count"] == 1
        memory_trace_id = p_detail["memory_trace_id"]
        assert memory_trace_id is not None

        # 3. Memory trace detail & dedicated funnel endpoint return strict 8-stage funnel + entered_context + all_cards
        for endpoint in (
            f"/api/debug/traces/memory?trace_id={memory_trace_id}",
            f"/api/debug/traces/memory/funnel?trace_id={memory_trace_id}",
        ):
            status, m_detail = _get(port, endpoint)
            assert status == 200
            assert_strict_8stage_funnel_invariants(m_detail["recall_funnel"], expected_entered_refs={"card:c-fact-hit"})
            entered_refs = {item["reference"] for item in m_detail["entered_context"]}
            assert {"card:c-pref-1", "digest:l2", "card:c-fact-hit"}.issubset(entered_refs)
            by_cid = {c["card_id"]: c for c in m_detail["all_cards"]}
            assert set(by_cid) == {"c-pref-1", "c-fact-hit", "c-fact-miss"}
            assert by_cid["c-fact-hit"]["final_outcome"] == "entered_context"
            assert by_cid["c-pref-1"]["final_outcome"] == "pinned_in_l3"
            assert by_cid["c-fact-miss"]["final_outcome"] == "eliminated"
            assert by_cid["c-fact-miss"]["eliminated_at_stage"] == 3

        # 4. Live context preview with ?query=... returns 8-stage funnel
        status, ctx_preview = _get(port, "/api/debug/memory/context?chat_id=web&user_id=web-user&query=pytest")
        assert status == 200
        assert ctx_preview["query"] == "pytest"
        preview_refs = {entry["reference"] for entry in ctx_preview["snapshot"]["experience_entries"]}
        assert "card:c-fact-hit" in preview_refs
        assert_strict_8stage_funnel_invariants(ctx_preview["recall_funnel"], expected_entered_refs=preview_refs)
        assert len(ctx_preview["all_cards"]) == 3

        # 5. Live Trace Visualizer HTML served on both /debug/traces and /api/debug/traces/view
        for view_path in ("/debug/traces", "/api/debug/traces/view"):
            status, html, headers = _request_raw(port, "GET", view_path)
            assert status == 200
            assert "text/html" in headers.get("Content-Type", "")
            assert "EthBot Trace Visualizer" in html
            assert "八阶段淘汰漏斗" in html
            assert "Memory Auto-Recall" in html
    finally:
        _stop_server(server)

    # Verify 404 when debug flag disabled
    server_off, port_off = _start_server(gateway, enable_memory_debug=False)
    try:
        for view_path in ("/debug/traces", "/api/debug/traces/view"):
            assert _request_raw(port_off, "GET", view_path)[0] == 404
    finally:
        _stop_server(server_off)

    # Verify 401 when api_token required and missing, 200 when Bearer token supplied
    server_auth, port_auth = _start_server(gateway, enable_memory_debug=True, api_token="secret-trace-token")
    try:
        for view_path in ("/debug/traces", "/api/debug/traces/view"):
            assert _request_raw(port_auth, "GET", view_path)[0] == 401
            ok_status, ok_html, _ = _request_raw(
                port_auth, "GET", view_path, headers={"Authorization": "Bearer secret-trace-token"}
            )
            assert ok_status == 200
            assert "EthBot Trace Visualizer" in ok_html
    finally:
        _stop_server(server_auth)

