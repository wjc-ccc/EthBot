"""任务看板独立存储与 /api/board/* HTTP 接口测试。"""
from __future__ import annotations

import json
import socket
import time
from http.client import HTTPConnection

import pytest

from agent.core.channel.channel_frontier import FrontierChannel
from agent.core.event_bus import EventBus
from agent.core.storage.sqlite.notes_store import NotesStore
from agent.types.model import ModelResponse
from agent.types.notes import BoardItemCreate, BoardItemUpdate
from tests.agent_fakes import make_agent, make_gateway
from tests.gateway.test_debug_memory_api import _request, _start_server, _stop_server

_FRONTEND = "http://localhost:5173"


class _StubModel:
    name = "stub-board"

    def chat(self, messages, tools=None, **kwargs):
        return ModelResponse(text="ok")


def _raw_request(port: int, method: str, path: str, *, headers=None, raw_body: bytes | None = None):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=raw_body, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    result = resp.status, json.loads(raw) if raw else {}, dict(resp.getheaders())
    conn.close()
    return result


@pytest.fixture
def board_server(session_store, tmp_path):
    gateway = make_gateway(
        agent=make_agent(model=_StubModel(), event_bus=EventBus()),
        store=session_store,
        workers=1,
    )
    gateway.register_channel(FrontierChannel())
    gateway.start()
    notes_store = NotesStore(tmp_path / "notes.db")
    servers = []

    def serve(*, with_store: bool = True, enable_memory_debug: bool = False, **options):
        server, port = _start_server(
            gateway,
            enable_memory_debug=enable_memory_debug,
            notes_store=notes_store if with_store else None,
            allowed_origins=(_FRONTEND,),
            **options,
        )
        servers.append(server)
        return port

    try:
        yield notes_store, serve, tmp_path
    finally:
        for server in servers:
            _stop_server(server)
        notes_store.close()
        gateway.stop()


def test_notes_store_crud_filters_search_and_isolation(tmp_path):
    agent_db = tmp_path / "agent.db"
    agent_db.write_text("placeholder", encoding="utf-8")

    store = NotesStore(tmp_path / "notes.db")
    first = store.create_item(
        BoardItemCreate(
            title="记忆召回遗漏 100% 匹配项",
            kind="badcase",
            priority="high",
            problem="输入 `100%_test` 时未召回",
            solution="改用 ESCAPE 转义",
            evaluation="补一条含 `%` 与 `_` 的单元测试",
            tags=["memory", "memory", " bm25 "],
            session_id="sess-01",
            turn_id="turn-01",
        )
    )
    second = store.create_item(
        BoardItemCreate(
            title="支持自动汇总周报",
            kind="idea",
            status="in_progress",
            priority="low",
            tags=["mem"],
        )
    )
    assert first.tags == ["memory", "bm25"]
    assert first.completed_at is None

    # 删除 agent.db 不影响独立 notes.db
    agent_db.unlink()
    assert store.get_item(first.id) is not None

    # 标签精确匹配：tag="mem" 不应误匹配 "memory"
    by_tag = store.list_items(tag="mem")
    assert [item["id"] for item in by_tag["items"]] == [second.id]
    assert by_tag["counts"] == {"all": 1, "todo": 0, "in_progress": 1, "to_verify": 0, "done": 0}

    # 模糊搜索应对 % 和 _ 安全转义且大小写不敏感
    by_q = store.list_items(q="100%_TEST")
    assert [item["id"] for item in by_q["items"]] == [first.id]

    # 仅筛选 status 时，counts 仍反映同条件下各状态总数
    by_status = store.list_items(status="in_progress")
    assert [item["id"] for item in by_status["items"]] == [second.id]
    assert by_status["counts"]["all"] == 2
    assert by_status["counts"]["todo"] == 1
    assert by_status["counts"]["in_progress"] == 1

    # 状态切到 done 自动写入 completed_at，撤回后清空
    done_item = store.update_item(first.id, BoardItemUpdate(status="done"))
    assert done_item is not None and done_item.completed_at is not None
    reopened = store.update_item(first.id, BoardItemUpdate(status="to_verify"))
    assert reopened is not None and reopened.completed_at is None

    assert store.delete_item(second.id) is True
    assert store.delete_item(second.id) is False


def test_board_http_crud_works_without_memory_debug(board_server):
    _, serve, _ = board_server
    port = serve(enable_memory_debug=False)

    # 创建
    status, created, _ = _request(
        port,
        "POST",
        "/api/board/items",
        body={
            "title": "工具输出过长导致截断",
            "kind": "badcase",
            "priority": "high",
            "problem": "大文件输出丢失尾部错误栈",
            "solution": "保留头尾摘要",
            "evaluation": "构造 20KB 报错输出做回归测试",
            "tags": ["action", "perception"],
            "session_id": "s-1",
            "turn_id": "t-1",
        },
    )
    assert status == 201
    item = created["item"]
    assert item["status"] == "todo"
    assert item["tags"] == ["action", "perception"]

    # 列表筛选
    status, listed, _ = _request(port, "GET", "/api/board/items?kind=badcase&tag=action&q=t-1")
    assert status == 200
    assert len(listed["items"]) == 1
    assert listed["counts"]["todo"] == 1

    # 局部更新
    status, updated, _ = _request(
        port,
        "PATCH",
        f"/api/board/items/{item['id']}",
        body={"status": "done", "evaluation": "已验证通过"},
    )
    assert status == 200
    assert updated["item"]["status"] == "done"
    assert updated["item"]["completed_at"] is not None
    assert updated["item"]["evaluation"] == "已验证通过"

    # 删除与二次删除 404
    status, deleted, _ = _request(port, "DELETE", f"/api/board/items/{item['id']}")
    assert status == 200 and deleted == {"deleted": True, "id": item["id"]}
    status, _, _ = _request(port, "DELETE", f"/api/board/items/{item['id']}")
    assert status == 404


def test_board_http_validation_and_unavailable_store(board_server):
    _, serve, _ = board_server
    port = serve()

    # 空标题 / 非法枚举 / 未知字段 / NUL 字符
    for payload in (
        {"title": "   "},
        {"title": "ok", "kind": "unknown"},
        {"title": "ok", "extra_field": 1},
        {"title": "\x00abc"},
        {"title": "ok", "problem": "bad\x00text"},
        {"title": "ok", "tags": ["mem\x00ory"]},
        {"title": "ok", "session_id": "s\x001"},
    ):
        status, _, _ = _request(port, "POST", "/api/board/items", body=payload)
        assert status == 400

    # 创建后测试 PATCH 的 null 字段与 NUL 字符均返回 400 且不改库
    status, created, _ = _request(port, "POST", "/api/board/items", body={"title": "合法标题"})
    assert status == 201
    created_id = created["item"]["id"]
    for bad_patch in (
        {"title": None},
        {"problem": None},
        {"status": None},
        {"tags": None},
        {"title": "\x00injected"},
        {"solution": "a\x00b"},
    ):
        status, _, _ = _request(port, "PATCH", f"/api/board/items/{created_id}", body=bad_patch)
        assert status == 400
    status, listed, _ = _request(port, "GET", "/api/board/items")
    assert status == 200 and listed["items"][0]["title"] == "合法标题"

    # 非法 JSON 与非对象 JSON
    status, _, _ = _raw_request(port, "POST", "/api/board/items", raw_body=b"{bad")
    assert status == 400
    status, _, _ = _raw_request(port, "POST", "/api/board/items", raw_body=b'["not-dict"]')
    assert status == 400

    # 超大请求体返回 413
    status, _, _ = _raw_request(
        port,
        "POST",
        "/api/board/items",
        headers={"Content-Length": str(1024 * 1024 + 10)},
        raw_body=b"",
    )
    assert status == 413

    # 非法 ID 与不存在 ID
    status, _, _ = _request(port, "PATCH", "/api/board/items/bad/id", body={"title": "x"})
    assert status == 400
    status, _, _ = _request(port, "PATCH", "/api/board/items/nonexistent", body={"title": "x"})
    assert status == 404

    # 列表非法过滤参数
    status, _, _ = _request(port, "GET", "/api/board/items?status=invalid")
    assert status == 400

    # 未挂载 notes_store 时返回 503
    no_store_port = serve(with_store=False)
    status, body, _ = _request(no_store_port, "GET", "/api/board/items")
    assert status == 503 and "unavailable" in body["error"]


def test_board_http_auth_cors_and_chat_context(board_server):
    notes_store, serve, _ = board_server
    port = serve(api_token="top-secret")

    # 预检允许 PATCH 与 DELETE
    status, _, headers = _request(
        port, "OPTIONS", "/api/board/items/abc", headers={"Origin": _FRONTEND}
    )
    assert status == 204
    assert "PATCH" in headers["Access-Control-Allow-Methods"]
    assert "DELETE" in headers["Access-Control-Allow-Methods"]

    # 无 token 拒绝，跨站 Origin 拒绝
    status, _, _ = _request(port, "GET", "/api/board/items")
    assert status == 401
    status, _, _ = _request(
        port,
        "POST",
        "/api/board/items",
        headers={"Origin": "https://evil.example", "Authorization": "Bearer top-secret"},
        body={"title": "evil"},
    )
    assert status == 403
    assert notes_store.list_items()["items"] == []

    # 合法 token + 合法 Origin 创建后，跨站 PATCH / DELETE 仍被拦截
    auth_headers = {"Origin": _FRONTEND, "Authorization": "Bearer top-secret"}
    status, created, _ = _request(
        port, "POST", "/api/board/items", headers=auth_headers, body={"title": "legit"}
    )
    assert status == 201
    item_id = created["item"]["id"]

    for method in ("PATCH", "DELETE"):
        status, _, _ = _request(
            port,
            method,
            f"/api/board/items/{item_id}",
            headers={"Origin": "https://evil.example", "Authorization": "Bearer top-secret"},
            body={"status": "done"} if method == "PATCH" else None,
        )
        assert status == 403
    assert notes_store.get_item(item_id).status == "todo"

    # /api/chat 返回 session_id、turn_id 和 session_key 供前端带入上下文
    status, chat_body, _ = _request(
        port,
        "POST",
        "/api/chat",
        headers=auth_headers,
        body={"text": "hello"},
    )
    assert status == 200
    assert chat_body["reply"] == "ok"
    assert isinstance(chat_body["session_id"], str) and chat_body["session_id"]
    assert isinstance(chat_body["turn_id"], str) and chat_body["turn_id"]
    assert chat_body["session_key"] == "agent:main:frontier:dm:web:user:web-user"

    # 手输 /new 返回新 session_id 且 turn_id 为空
    status, new_body, _ = _request(
        port,
        "POST",
        "/api/chat",
        headers=auth_headers,
        body={"text": "/new"},
    )
    assert status == 200
    assert new_body["session_id"] and new_body["session_id"] != chat_body["session_id"]
    assert not new_body["turn_id"]

    # /api/reset 同样返回新 session_id 且 turn_id 为空
    status, reset_body, _ = _request(
        port,
        "POST",
        "/api/reset",
        headers=auth_headers,
        body={},
    )
    assert status == 200
    assert reset_body["session_id"] and reset_body["session_id"] != new_body["session_id"]
    assert not reset_body["turn_id"]


def test_rejected_request_with_unsent_body_or_expect_continue_does_not_block(board_server):
    _, serve, _ = board_server
    port = serve(api_token="top-secret")

    # 1) Expect: 100-continue 未发正文时应立即返回 403 而不阻塞
    for extra_header in ("Expect: 100-continue\r\n", ""):
        started = time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            raw_req = (
                "POST /api/board/items HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Origin: https://evil.example\r\n"
                "Authorization: Bearer top-secret\r\n"
                "Content-Length: 50\r\n"
                f"{extra_header}"
                "\r\n"
            ).encode("ascii")
            sock.sendall(raw_req)
            response = sock.recv(4096).decode("utf-8", errors="replace")
        elapsed = time.monotonic() - started
        assert "403" in response.splitlines()[0]
        assert elapsed < 1.0
