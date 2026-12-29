"""记忆卡片管理 API、L2 摘要联动失效、SSE 实时通知与内置工作台回归测试。"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from http.client import HTTPConnection
from threading import Thread

import pytest

from agent.core.channel.channel_frontier import FrontierChannel
from agent.core.event_bus import EventBus
from agent.core.gateway.http_api import FrontierHttpServer
from agent.core.gateway.session_key import build_session_key
from agent.core.memory.memory_scope import build_memory_scope
from agent.core.runtime import build_runtime
from agent.core.storage.sqlite.memory_digests import put_memory_digest, read_memory_digest
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.channel import SessionSource
from agent.types.conversation import Message
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.source import TurnRecord
from agent.types.model import ModelResponse
from agent.types.runtime import RuntimeConfig
from tests.agent_fakes import make_agent, make_gateway
from tests.gateway.test_debug_memory_api import _free_port, _request, _start_server, _stop_server

_FRONTEND = "http://localhost:5173"


class _StubModel:
    name = "stub-memory-cards"

    def chat(self, messages, tools=None, **kwargs):
        return ModelResponse(text="好的，我记住了。")


def _raw_get(port: int, path: str, *, headers=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    result = resp.status, raw, dict(resp.getheaders())
    conn.close()
    return result


def _seed_memory_env(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "agent.db")
    source_a = SessionSource(channel="frontier", chat_id="web", chat_type="dm", user_id="web-user")
    scope_a = build_memory_scope(source_a)
    session_key_a = build_session_key(source_a)
    session_a = storage.sessions.get_or_create(
        session_key_a, scope=scope_a, channel="frontier", author_id="web-user"
    )
    msg1 = Message(
        message_id="msg-pref-1",
        role="user",
        content_text="我平时喜欢喝冰美式，不加糖。",
        turn_id="turn-1",
        created_at=1_760_000_000_000,
    )
    msg2 = Message(
        message_id="msg-fact-2",
        role="user",
        content_text="我目前在做 EthBot 记忆系统优化。",
        turn_id="turn-2",
        created_at=1_760_000_060_000,
    )
    session_a.add_message(msg1)
    storage.sessions.commit_turn(
        session_a,
        TurnRecord(
            turn_id="turn-1",
            session_id=session_a.session_id,
            user_message_id=msg1.message_id,
            started_at=1_760_000_000_000,
            finished_at=1_760_000_001_000,
            status="completed",
        ),
        scope=scope_a,
    )
    session_a.add_message(msg2)
    storage.sessions.commit_turn(
        session_a,
        TurnRecord(
            turn_id="turn-2",
            session_id=session_a.session_id,
            user_message_id=msg2.message_id,
            started_at=1_760_000_060_000,
            finished_at=1_760_000_061_000,
            status="completed",
        ),
        scope=scope_a,
    )

    pref_card = storage.memory.put(
        UserMemoryItem(
            card_id="card-pref-coffee",
            scope_key=scope_a.storage_key,
            kind=UserCardKind.STABLE_PREFERENCE,
            slot_key=make_slot_key(UserCardKind.STABLE_PREFERENCE, "user", "coffee"),
            payload={"subject": "user", "attribute": "coffee", "content": "用户偏好喝无糖冰美式咖啡"},
            keywords=("咖啡", "冰美式", "无糖"),
            source_refs=(CardSourceRefItem(source_type="message", source_id="msg-pref-1"),),
            status=UserCardStatus.ACTIVE,
            revision=1,
            embedding={"model": "test-emb", "vector": [0.1, 0.2, 0.3]},
        )
    )
    fact_card = storage.memory.put(
        UserMemoryItem(
            card_id="card-fact-project",
            scope_key=scope_a.storage_key,
            kind=UserCardKind.ONGOING_FACT,
            slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "user", "current_project"),
            payload={"subject": "user", "attribute": "current_project", "content": "正在优化 EthBot 记忆系统"},
            keywords=("EthBot", "记忆系统"),
            source_refs=(CardSourceRefItem(source_type="message", source_id="msg-fact-2"),),
            status=UserCardStatus.ACTIVE,
            revision=1,
        )
    )
    exp_card = storage.memory.put(
        UserMemoryItem(
            card_id="card-exp-pytest",
            scope_key=scope_a.storage_key,
            kind=UserCardKind.REUSABLE_EXPERIENCE,
            slot_key=None,
            payload={
                "applicability": "运行后端测试时",
                "action": "在根目录执行 python -m pytest -q",
                "outcome": "快速验证全部单元测试",
                "limitations": "需先安装 requirements-dev.txt",
                "outcome_status": "success",
            },
            keywords=("pytest", "后端测试"),
            source_refs=(CardSourceRefItem(source_type="message", source_id="msg-fact-2"),),
            status=UserCardStatus.ACTIVE,
            revision=1,
        )
    )

    with storage.db.write() as conn:
        put_memory_digest(
            conn,
            scope_a.storage_key,
            "## User Profile\n- 偏好无糖冰美式咖啡\n- 正在优化 EthBot 记忆系统",
            source_card_count=3,
            source_fingerprint="fp-initial",
        )

    # 另一个用户的卡片，验证严格作用域隔离
    source_b = SessionSource(channel="frontier", chat_id="web", chat_type="dm", user_id="other-user")
    scope_b = build_memory_scope(source_b)
    other_card = storage.memory.put(
        UserMemoryItem(
            card_id="card-other-user",
            scope_key=scope_b.storage_key,
            kind=UserCardKind.PROFILE,
            slot_key=make_slot_key(UserCardKind.PROFILE, "user", "city"),
            payload={"subject": "user", "attribute": "city", "content": "居住在杭州"},
            keywords=("杭州",),
            source_refs=(),
            status=UserCardStatus.ACTIVE,
            revision=1,
        )
    )

    return {
        "storage": storage,
        "scope_a": scope_a,
        "session_a": session_a,
        "pref_card": pref_card,
        "fact_card": fact_card,
        "exp_card": exp_card,
        "other_card": other_card,
    }


@pytest.fixture
def cards_server(tmp_path):
    env = _seed_memory_env(tmp_path)
    storage = env["storage"]
    event_bus = EventBus()
    gateway = make_gateway(
        agent=make_agent(model=_StubModel(), event_bus=event_bus),
        store=storage.sessions,
        workers=1,
    )
    gateway.register_channel(FrontierChannel())
    gateway.start()
    servers = []

    def serve(*, enable_memory_debug: bool = False, **options):
        port = _free_port()
        server = FrontierHttpServer(
            gateway,
            port=port,
            enable_memory_debug=enable_memory_debug,
            storage=storage,
            allowed_origins=(_FRONTEND,),
            **options,
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append(server)
        return port

    try:
        yield env, gateway, serve
    finally:
        for server in servers:
            _stop_server(server)
        gateway.stop()


def test_list_filter_search_provenance_and_scope_isolation(cards_server):
    env, _, serve = cards_server
    port = serve(enable_memory_debug=False)

    # 即使关闭 memory_debug，用户记忆卡片管理接口仍正常工作
    status, data, _ = _request(port, "GET", "/api/memory/cards")
    assert status == 200
    assert data["counts"] == {"all": 3, "active": 3, "deleted": 0, "superseded": 0, "disabled": 0}
    assert len(data["cards"]) == 3
    by_id = {c["card_id"]: c for c in data["cards"]}

    pref = by_id["card-pref-coffee"]
    assert pref["kind"] == "stable_preference"
    assert pref["kind_label"] == "稳定偏好"
    assert pref["is_pinned"] is True
    assert pref["has_embedding"] is True
    assert pref["turn_ids"] == ["turn-1"]
    assert pref["session_ids"] == [env["session_a"].session_id]
    assert pref["sources"][0]["content_text"] == "我平时喜欢喝冰美式，不加糖。"

    # 按 turn_id 过滤
    status, by_turn, _ = _request(port, "GET", "/api/memory/cards?turn_id=turn-1")
    assert status == 200
    assert [c["card_id"] for c in by_turn["cards"]] == ["card-pref-coffee"]

    # 按 kind 与关键词（含原话内容）过滤
    status, by_kind, _ = _request(port, "GET", "/api/memory/cards?kind=reusable_experience")
    assert status == 200
    assert [c["card_id"] for c in by_kind["cards"]] == ["card-exp-pytest"]
    assert "条件：运行后端测试时" in by_kind["cards"][0]["content"]

    status, by_q, _ = _request(port, "GET", "/api/memory/cards?q=%E4%B8%8D%E5%8A%A0%E7%B3%96")
    assert status == 200
    assert [c["card_id"] for c in by_q["cards"]] == ["card-pref-coffee"]

    # 单卡详情与作用域隔离
    status, detail, _ = _request(port, "GET", "/api/memory/cards/card-pref-coffee")
    assert status == 200 and detail["card"]["card_id"] == "card-pref-coffee"

    status, forbidden_detail, _ = _request(port, "GET", "/api/memory/cards/card-other-user")
    assert status == 404 and "error" in forbidden_detail

    status, other_list, _ = _request(port, "GET", "/api/memory/cards?user_id=other-user")
    assert status == 200
    assert [c["card_id"] for c in other_list["cards"]] == ["card-other-user"]

    # 非法筛选与非法 ID 返回 400
    assert _request(port, "GET", "/api/memory/cards?status=bogus")[0] == 400
    assert _request(port, "GET", "/api/memory/cards?kind=bogus")[0] == 400
    assert _request(port, "GET", "/api/memory/cards?limit=bad")[0] == 400
    assert _request(port, "GET", "/api/memory/cards/bad/id")[0] == 400


def test_delete_restore_invalidates_l2_digest_audits_and_emits_sse(cards_server):
    env, gateway, serve = cards_server
    storage = env["storage"]
    port = serve()
    events_q = gateway.events.subscribe()
    try:
        # 乐观版本冲突返回 409 且不改库
        status, err, _ = _request(
            port, "DELETE", "/api/memory/cards/card-pref-coffee?expected_revision=99"
        )
        assert status == 409 and "版本" in err["error"]

        # 正常软删除卡片
        status, deleted, _ = _request(
            port,
            "DELETE",
            "/api/memory/cards/card-pref-coffee?expected_revision=1",
            body={"reason": "不再喝咖啡"},
        )
        assert status == 200
        assert deleted["deleted"] is True
        assert deleted["digest_invalidated"] is True
        assert deleted["card"]["status"] == "deleted"

        # L2 综合摘要缓存必须同步失效，防止旧摘要继续泄漏已删内容
        with storage.db.read() as conn:
            assert read_memory_digest(conn, env["scope_a"].storage_key) is None

        # 审计日志已记录
        audits = storage.audit.list_recent(10)
        assert any(
            a.op == "memory_card_delete"
            and a.target == "card:card-pref-coffee"
            and a.reason == "不再喝咖啡"
            for a in audits
        )

        # SSE 事件已广播
        emitted = list(events_q.queue)
        assert any(
            e.type == "memory_card_deleted" and e.data.get("card_id") == "card-pref-coffee"
            for e in emitted
        )

        # 重复删除返回 409；跨用户删除返回 404
        assert _request(port, "DELETE", "/api/memory/cards/card-pref-coffee")[0] == 409
        assert _request(port, "DELETE", "/api/memory/cards/card-other-user")[0] == 404

        # 撤销恢复卡片
        status, restored, _ = _request(port, "POST", "/api/memory/cards/card-pref-coffee/restore")
        assert status == 200
        assert restored["restored"] is True
        assert restored["card"]["status"] == "active"
        assert any(
            e.type == "memory_card_restored" and e.data.get("card_id") == "card-pref-coffee"
            for e in list(events_q.queue)
        )

        # 再次恢复已生效卡片返回 409
        assert _request(port, "POST", "/api/memory/cards/card-pref-coffee/restore")[0] == 409

        # 同槽位已有新 active 卡片时，恢复旧 deleted 卡片返回 409 而不是 500
        assert _request(port, "DELETE", "/api/memory/cards/card-pref-coffee")[0] == 200
        storage.memory.put(
            UserMemoryItem(
                card_id="card-pref-coffee-new",
                scope_key=env["scope_a"].storage_key,
                kind=UserCardKind.STABLE_PREFERENCE,
                slot_key=make_slot_key(UserCardKind.STABLE_PREFERENCE, "user", "coffee"),
                payload={"subject": "user", "attribute": "coffee", "content": "用户改喝热拿铁"},
                keywords=("拿铁",),
                source_refs=(CardSourceRefItem(source_type="message", source_id="msg-pref-1"),),
                status=UserCardStatus.ACTIVE,
                revision=1,
            )
        )
        status, conflict, _ = _request(port, "POST", "/api/memory/cards/card-pref-coffee/restore")
        assert status == 409 and "同一槽位" in conflict["error"]
    finally:
        gateway.events.unsubscribe(events_q)


def test_overview_ui_serving_same_origin_and_auth_enforcement(cards_server):
    env, _, serve = cards_server
    port = serve(api_token="top-secret")

    # 1) 内置 UI 静态外壳允许直接浏览器打开（不含敏感业务数据）
    status, html, headers = _raw_get(port, "/")
    assert status == 200
    assert "text/html" in headers["Content-Type"]
    assert "EthBot 问答与记忆卡片工作台" in html

    status_ui, _, _ = _raw_get(port, "/ui")
    assert status_ui == 200

    # 2) 所有 /api/memory/* 严格校验 Bearer Token
    assert _request(port, "GET", "/api/memory/cards")[0] == 401
    assert _request(port, "GET", "/api/memory/overview")[0] == 401
    assert _request(port, "DELETE", "/api/memory/cards/card-pref-coffee")[0] == 401
    assert _request(port, "POST", "/api/memory/cards/card-pref-coffee/restore")[0] == 401

    # 3) 跨站 Origin 严格返回 403 且不会误删卡片
    evil_headers = {"Origin": "https://evil.example", "Authorization": "Bearer top-secret"}
    assert _raw_get(port, "/", headers={"Origin": "https://evil.example"})[0] == 403
    assert _request(port, "GET", "/api/memory/cards", headers=evil_headers)[0] == 403
    assert _request(port, "DELETE", "/api/memory/cards/card-pref-coffee", headers=evil_headers)[0] == 403
    assert env["storage"].memory.get("card-pref-coffee").status is UserCardStatus.ACTIVE

    # 4) 同源 Origin（内置页面向同端口发起请求）放行且正常返回 L0/L1/L2 总览
    same_origin_headers = {
        "Origin": f"http://127.0.0.1:{port}",
        "Authorization": "Bearer top-secret",
    }
    status, overview, _ = _request(port, "GET", "/api/memory/overview", headers=same_origin_headers)
    assert status == 200
    assert overview["l1"]["counts"]["active"] == 3
    assert overview["l1"]["pinned_active"] == 1
    assert overview["l2"]["digest"]["available"] is True
    assert "无糖冰美式" in overview["l2"]["digest"]["content"]
    assert overview["l0"]["total_episodes"] == 2

    # 5) 同源 DELETE 带合法 Token 正常生效
    status, deleted, _ = _request(
        port, "DELETE", "/api/memory/cards/card-fact-project", headers=same_origin_headers
    )
    assert status == 200 and deleted["deleted"] is True


def test_end_to_end_chat_extract_sse_list_delete_and_context_removal(tmp_path, monkeypatch):
    """完整闭环：对话 -> 后台提取 -> SSE 推送 -> 接口检视 -> 删除卡片 -> 冻结上下文立即移除。"""
    monkeypatch.setenv("JEVMODEL_API_KEY", "")
    monkeypatch.setenv("MEMORY_EMBEDDING_API_KEY", "")

    class _ChatAndExtractModel:
        name = "e2e-extract-model"

        def chat(self, messages, tools=None, **kwargs):
            system_text = messages[0].get("content", "") if messages else ""
            if "长期记忆提炼器" in system_text:
                payload = {
                    "cards": [
                        {
                            "kind": "stable_preference",
                            "source_turn_refs": ["T1"],
                            "subject": "user",
                            "attribute": "drink",
                            "content": "用户平时只喝无糖冰美式咖啡",
                            "keywords": ["咖啡", "冰美式", "无糖"],
                        }
                    ],
                    "skipped": [],
                }
                return ModelResponse(text=json.dumps(payload, ensure_ascii=False))
            return ModelResponse(text="明白，我会记住你喜欢无糖冰美式。")

    class _Registry:
        def __init__(self):
            self.model = _ChatAndExtractModel()

        def get(self, *args):
            return self.model

    runtime = build_runtime(
        RuntimeConfig(use_memory=True, data_root=tmp_path),
        model_registry=_Registry(),
    )
    runtime.start()
    events_q = runtime.events.subscribe()
    port = _free_port()
    server = FrontierHttpServer(
        runtime.gateway,
        port=port,
        enable_memory_debug=True,
        storage=runtime.storage,
        memory=runtime.memory,
        perception_trace=runtime.perception_trace,
        request_contexts=runtime.agent.request_contexts,
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1) 发送问答
        status, chat_resp, _ = _request(
            port,
            "POST",
            "/api/chat",
            body={"text": "我平时只喝无糖冰美式咖啡，请记住这个偏好。", "user_id": "u-e2e", "chat_id": "web"},
        )
        assert status == 200 and chat_resp["error"] is None
        turn_id = chat_resp["turn_id"]

        # 2) 手动触发提取（若首轮已自动冲刷，也会安全唤醒后台）
        status, ext_resp, _ = _request(
            port,
            "POST",
            "/api/memory/extract",
            body={"user_id": "u-e2e", "chat_id": "web"},
        )
        assert status == 200 and "enqueued" in ext_resp

        # 等待后台 worker 完成提取并收到 memory_extraction_completed 事件
        deadline = time.monotonic() + 8.0
        cards_payload = None
        while time.monotonic() < deadline:
            _, cards_payload, _ = _request(
                port, "GET", f"/api/memory/cards?user_id=u-e2e&chat_id=web&turn_id={turn_id}"
            )
            if cards_payload["cards"]:
                break
            time.sleep(0.1)

        assert cards_payload and len(cards_payload["cards"]) == 1
        card = cards_payload["cards"][0]
        assert "无糖冰美式" in card["content"]
        assert card["turn_ids"] == [turn_id]
        assert card["is_pinned"] is True

        # 校验 SSE 事件流收到了 memory_extraction_completed
        emitted = list(events_q.queue)
        assert any(
            e.type == "memory_extraction_completed" and card["card_id"] in (e.data.get("card_ids") or [])
            for e in emitted
        )

        # 3) 冻结上下文预览应包含该常驻偏好，且 /api/status 与 /api/debug/memory/session 契约与内置界面一致
        status, status_payload, _ = _request(port, "GET", "/api/status")
        assert status == 200 and status_payload["memory_enabled"] is True

        status, sess_payload, _ = _request(
            port, "GET", "/api/debug/memory/session?user_id=u-e2e&chat_id=web"
        )
        assert status == 200
        assert any(
            m.get("turn_id") == turn_id and m.get("source_type") != "system_injected"
            for m in sess_payload["messages"]
        )

        status, ctx_before, _ = _request(
            port, "GET", "/api/debug/memory/context?user_id=u-e2e&chat_id=web"
        )
        assert status == 200
        assert any("无糖冰美式" in b["content"] for b in ctx_before["rendered"])

        # 4) 在界面接口删除卡片后，冻结上下文立即不再包含该卡片
        status, del_resp, _ = _request(
            port, "DELETE", f"/api/memory/cards/{card['card_id']}?user_id=u-e2e&chat_id=web"
        )
        assert status == 200 and del_resp["deleted"] is True

        status, ctx_after, _ = _request(
            port, "GET", "/api/debug/memory/context?user_id=u-e2e&chat_id=web"
        )
        assert status == 200
        assert all("无糖冰美式" not in b["content"] for b in ctx_after["rendered"])
    finally:
        runtime.events.unsubscribe(events_q)
        _stop_server(server)
        runtime.stop()


def test_deleted_card_does_not_resurrect_from_older_messages_and_extract_503_when_disabled(cards_server):
    from agent.types.memory.extraction import MemoryProposal, MemoryReviewResult

    env, _, serve = cards_server
    storage = env["storage"]
    scope = env["scope_a"]
    port = serve()

    # 未挂载 memory 模块时，手动触发提取应清晰返回 503
    status, err, _ = _request(port, "POST", "/api/memory/extract")
    assert status == 503 and "unavailable" in err["error"]

    # 删除卡片（其 updated_at 刷新为当前时间，晚于历史消息时间 1_760_000_000_000）
    status, deleted, _ = _request(port, "DELETE", "/api/memory/cards/card-pref-coffee")
    assert status == 200 and deleted["card"]["status"] == "deleted"

    # turn-1 提交时调度器已自动入队首轮提取任务；直接领取并验证 committer 以 deleted_source_not_newer 拒绝复活
    claimed = storage.memory_jobs.claim(job_type="extract")
    assert claimed is not None and "turn-1" in claimed.input["turn_ids"]

    candidate = UserMemoryItem(
        card_id="card-pref-coffee-resurrect",
        scope_key=scope.storage_key,
        kind=UserCardKind.STABLE_PREFERENCE,
        slot_key=make_slot_key(UserCardKind.STABLE_PREFERENCE, "user", "coffee"),
        payload={"subject": "user", "attribute": "coffee", "content": "用户偏好喝无糖冰美式咖啡"},
        keywords=("咖啡",),
        source_refs=(CardSourceRefItem(source_type="message", source_id="msg-pref-1"),),
        status=UserCardStatus.ACTIVE,
        revision=1,
    )
    proposal = MemoryProposal(
        proposal_id="p-resurrect",
        kind=UserCardKind.STABLE_PREFERENCE,
        payload=candidate.payload,
        keywords=candidate.keywords,
        source_refs=candidate.source_refs,
        source_texts={"msg-pref-1": "我平时喜欢喝冰美式，不加糖。"},
        accepted=True,
        user_item=candidate,
    )
    summary = storage.review_committer.commit(claimed, MemoryReviewResult(candidates=(proposal,)))
    assert summary["card_ids"] == []
    assert any(r["reason"] == "deleted_source_not_newer" for r in summary["rejected"])
    assert storage.memory.get("card-pref-coffee-resurrect") is None

