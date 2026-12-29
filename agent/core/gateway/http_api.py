"""
FrontierHttpServer — 可视化前端的 HTTP / SSE 入口

供前端接入的 Web 服务：
    POST /api/chat      : 发送消息，同步获取 Agent 回复（走完整 MessageBus 链路）
    GET  /api/events    : SSE 实时事件流（turn_start / llm_response / tool_call ...）
    GET  /api/status    : Gateway 运行状态（channel / 队列 / 会话 / 模型 / 工具）
    GET  /api/sessions  : 当前会话列表
    POST /api/reset     : 重开指定会话（等同 /new）
    GET/POST /api/board/items, PATCH/DELETE /api/board/items/{id} : 任务看板读写
    GET  /api/debug/memory/session :（flag）当前用户 SQLite 会话只读视图
    GET  /api/debug/memory/sessions :（flag）当前用户全部 session（含已结束）
    GET  /api/debug/memory/turns :（flag）指定 session 的 turn 列表
    GET  /api/debug/memory/turn :（flag）指定 turn 的消息、工具和 Perception trace
    GET  /api/debug/memory/trace :（flag）指定 turn 的 Perception trace 指标
    GET  /api/debug/memory/context :（flag）当前用户冻结 MemorySnapshot 预览
    GET  /api/debug/tables         :（flag）已登记 SQLite 的表目录
    GET  /api/debug/tables/rows    :（flag）指定表的分页行
    GET  /api/debug/traces/modules :（flag）已注册 trace 模式
    GET  /api/debug/traces         :（flag）某一模式的 trace 列表
    GET  /api/debug/traces/perception/context :（flag）指定 turn 的请求上下文快照
    GET  /api/debug/traces/memory  :（flag）记忆 trace 详情（/run、/runs、/source 查询运行与来源）

不引入 fastapi/flask：ThreadingHTTPServer 每个连接一个线程，
与 Gateway 的线程模型天然匹配；SSE 长连接就是一个阻塞读队列的线程。

访问控制（每个请求先过 _authorized）：
    - 带 Origin 且不在 allowed_origins 的请求直接 403：CORS 只拦浏览器读响应，
      拦不住跨站「简单请求」本身被执行
    - 配置 api_token 后，请求必须带 Authorization: Bearer <token>
    - 监听非本机地址时必须配置 api_token
这是操作者接口：body 中的 user_id / chat_id 由调用方指定（支持多身份）。
"""
from __future__ import annotations

import hmac
import json
import logging
import queue
import re
import select
import time
from collections.abc import Iterable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..channel.channel_frontier import FrontierChannel
from agent.types.events import LoopEvent
from agent.types.notes import BoardItemCreate, BoardItemUpdate
from agent.types.storage import AuditEntry
from pydantic import ValidationError
from agent.types.perception.trace import PerceptionTurnTrace
from ..gateway.session_key import build_session_key
from agent.core.memory.experience_rendering import card_text
from agent.core.memory.memory_scope import build_memory_scope
from ..storage.sqlite.catalog import CatalogError, list_catalog, read_table_page
from ..storage.sqlite.errors import RevisionConflictError
from ..storage.sqlite.memory_card_mutation import MemoryCardConflictError
from .gateway import Gateway
from .memory_card_queries import get_memory_card_detail, get_memory_overview, list_memory_cards
from .trace_modules import list_modules, list_traces, perception_summary
from agent.types.model_usage import cache_hit_rate
from .memory_trace_queries import trace_detail, run_detail, source_detail, list_runs

logger = logging.getLogger(__name__)

# SSE 心跳间隔（秒）：防止代理/浏览器静默断连
from agent.types.observability import ObservabilityConfig
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BOARD_BODY_BYTES = 1024 * 1024
_BOARD_ITEM_PATH_RE = re.compile(r"^/api/board/items/([A-Za-z0-9_-]{1,64})$")
_MEMORY_CARD_PATH_RE = re.compile(r"^/api/memory/cards/([A-Za-z0-9_:-]{1,128})$")
_MEMORY_CARD_RESTORE_PATH_RE = re.compile(r"^/api/memory/cards/([A-Za-z0-9_:-]{1,128})/restore$")
_UI_INDEX_PATH = Path(__file__).resolve().parent / "ui" / "index.html"


def _event_to_json(event: LoopEvent) -> str:
    return event.model_dump_json()


class _Handler(BaseHTTPRequestHandler):
    """请求处理器。gateway 由 server 实例挂上来（self.server.gateway）。"""

    server: "FrontierHttpServer"

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def _send_cors(self) -> None:
        origin = self.headers.get("Origin")
        if not origin or origin not in self.server.allowed_origins:
            return
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _drain_small_body(self, limit: int = 65536, timeout: float = 0.05) -> None:
        # Expect: 100-continue 客户端尚未发送正文，直接跳过避免等待
        if self.headers.get("Expect"):
            self.close_connection = True
            return
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return
        try:
            length = int(raw_len)
        except ValueError:
            self.close_connection = True
            return
        if not (0 < length <= limit):
            self.close_connection = True
            return
        self.close_connection = True
        remaining = length
        deadline = time.monotonic() + timeout
        prev_timeout = None
        try:
            prev_timeout = self.connection.gettimeout()
            while remaining > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                ready, _, _ = select.select([self.connection], [], [], min(left, 0.02))
                if not ready:
                    break
                self.connection.settimeout(min(left, 0.02))
                chunk = self.rfile.read1(min(remaining, 8192)) if hasattr(self.rfile, "read1") else self.rfile.read(remaining)
                if not chunk:
                    break
                remaining -= len(chunk)
        except (TimeoutError, OSError, ValueError):
            pass
        finally:
            try:
                self.connection.settimeout(prev_timeout)
            except (OSError, ValueError):
                pass

    def _is_same_origin(self, origin: str) -> bool:
        parsed = urlparse(origin)
        if parsed.scheme != "http" or parsed.path or parsed.query or parsed.fragment:
            return False
        bound_host, bound_port = self.server.server_address[:2]
        if parsed.port != bound_port:
            return False
        if bound_host in _LOOPBACK_HOSTS and parsed.hostname in _LOOPBACK_HOSTS:
            return True
        return parsed.hostname == bound_host

    def _origin_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if origin and origin not in self.server.allowed_origins and not self._is_same_origin(origin):
            self._drain_small_body()
            self._send_json({"error": "origin not allowed"}, status=403)
            return False
        return True

    def _authorized(self) -> bool:
        if not self._origin_allowed():
            return False
        token = self.server.api_token
        if token is None:
            return True
        supplied = self.headers.get("Authorization", "").encode("utf-8")
        if hmac.compare_digest(supplied, f"Bearer {token}".encode("utf-8")):
            return True
        self._drain_small_body()
        self._send_json({"error": "unauthorized"}, status=401)
        return False

    def _read_json_body(self) -> dict | None:
        def reject_nonfinite(value):
            raise ValueError(value)

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        for encoding in ("utf-8", "gbk"):
            try:
                body = json.loads(raw.decode(encoding), parse_constant=reject_nonfinite)
                return body if isinstance(body, dict) else None
            except UnicodeDecodeError:
                continue
            except (ValueError, RecursionError):
                return None
        return None

    def _read_board_json_body(self) -> tuple[dict | None, int | None, str | None]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len == "":
            length = 0
        else:
            try:
                length = int(raw_len)
                if length < 0:
                    raise ValueError()
            except ValueError:
                return None, 400, "invalid Content-Length"
        if length > _MAX_BOARD_BODY_BYTES:
            return None, 413, "request body too large"
        if length == 0:
            return {}, None, None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, 400, "invalid JSON body"
        if not isinstance(parsed, dict):
            return None, 400, "JSON body must be an object"
        return parsed, None, None

    def _parse_path(self) -> tuple[str, dict]:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        # parse_qs → list；取首个标量
        query = {k: (v[0] if v else "") for k, v in qs.items()}
        return parsed.path, query

    def log_message(self, fmt, *args):
        logger.debug("http %s", fmt % args)

    def do_OPTIONS(self) -> None:
        # 预检请求不带 Authorization，只校验 Origin
        if not self._origin_allowed():
            return
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        path, query = self._parse_path()
        if path in ("/", "/ui"):
            if not self._origin_allowed():
                return
            self._handle_ui_index()
            return
        if not self._authorized():
            return
        if path == "/api/status":
            self._send_json(self.server.gateway.status())
        elif path == "/api/sessions":
            self._send_json({"sessions": self.server.storage.sessions.list_sessions()})
        elif path == "/api/events":
            self._handle_sse()
        elif path == "/api/board/items":
            self._handle_board_list(query)
        elif path == "/api/memory/cards":
            self._handle_memory_cards_list(query)
        elif path == "/api/memory/overview":
            self._handle_memory_overview(query)
        elif (card_match := _MEMORY_CARD_PATH_RE.match(path)) is not None:
            self._handle_memory_card_detail(card_match.group(1), query)
        elif path.startswith("/api/memory/cards/"):
            self._send_json({"error": "invalid card id"}, status=400)
        elif path == "/api/debug/memory/session":
            self._handle_debug_session(query)
        elif path == "/api/debug/memory/sessions":
            self._handle_debug_sessions(query)
        elif path == "/api/debug/memory/turns":
            self._handle_debug_turns(query)
        elif path == "/api/debug/memory/turn":
            self._handle_debug_turn(query)
        elif path == "/api/debug/memory/trace":
            self._handle_debug_trace(query)
        elif path == "/api/debug/memory/context":
            self._handle_debug_context(query)
        elif path == "/api/debug/tables":
            self._handle_debug_tables()
        elif path == "/api/debug/tables/rows":
            self._handle_debug_table_rows(query)
        elif path == "/api/debug/traces/modules":
            self._handle_debug_trace_modules()
        elif path == "/api/debug/traces":
            self._handle_debug_traces(query)
        elif path == "/api/debug/traces/perception/context":
            self._handle_debug_request_context(query)
        elif path in ("/api/debug/traces/memory", "/api/debug/traces/memory/run", "/api/debug/traces/memory/runs", "/api/debug/traces/memory/source"):
            self._handle_debug_memory_trace(query, path)
        else:
            self._send_json({"error": f"unknown path: {path}"}, status=404)

    def do_POST(self) -> None:
        if not self._authorized():
            return
        path, query = self._parse_path()
        if path == "/api/board/items":
            self._handle_board_create()
            return
        if path == "/api/memory/extract":
            self._handle_memory_extract(query)
            return
        if (restore_match := _MEMORY_CARD_RESTORE_PATH_RE.match(path)) is not None:
            self._handle_memory_card_restore(restore_match.group(1), query)
            return
        if path.startswith("/api/memory/cards/") and path.endswith("/restore"):
            self._send_json({"error": "invalid card id"}, status=400)
            return
        if path not in ("/api/chat", "/api/reset"):
            self._send_json({"error": f"unknown path: {path}"}, status=404)
            return
        body = self._read_json_body()
        if body is None:
            self._send_json({"error": "请求体必须是 JSON 对象"}, status=400)
            return
        if path == "/api/chat":
            self._handle_chat(body)
        else:
            self._handle_reset(body)

    def do_PATCH(self) -> None:
        if not self._authorized():
            return
        path, _query = self._parse_path()
        match = _BOARD_ITEM_PATH_RE.match(path)
        if match:
            self._handle_board_update(match.group(1))
        elif path.startswith("/api/board/items/"):
            self._send_json({"error": "invalid item id"}, status=400)
        else:
            self._send_json({"error": f"unknown path: {path}"}, status=404)

    def do_DELETE(self) -> None:
        if not self._authorized():
            return
        path, query = self._parse_path()
        match = _BOARD_ITEM_PATH_RE.match(path)
        if match:
            self._handle_board_delete(match.group(1))
        elif path.startswith("/api/board/items/"):
            self._send_json({"error": "invalid item id"}, status=400)
        elif (card_match := _MEMORY_CARD_PATH_RE.match(path)) is not None:
            self._handle_memory_card_delete(card_match.group(1), query)
        elif path.startswith("/api/memory/cards/"):
            self._send_json({"error": "invalid card id"}, status=400)
        else:
            self._send_json({"error": f"unknown path: {path}"}, status=404)

    def _require_notes_store(self):
        store = self.server.notes_store
        if store is None:
            self._send_json({"error": "board store unavailable"}, status=503)
            return None
        return store

    def _handle_board_list(self, query: dict) -> None:
        store = self._require_notes_store()
        if store is None:
            return
        try:
            payload = store.list_items(
                kind=query.get("kind") or None,
                status=query.get("status") or None,
                priority=query.get("priority") or None,
                tag=query.get("tag") or None,
                q=query.get("q") or None,
            )
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        self._send_json(payload)

    def _handle_board_create(self) -> None:
        store = self._require_notes_store()
        if store is None:
            return
        body, err_status, err_msg = self._read_board_json_body()
        if err_status is not None:
            self._send_json({"error": err_msg}, status=err_status)
            return
        try:
            data = BoardItemCreate.model_validate(body)
        except ValidationError as exc:
            msg = exc.errors()[0].get("msg", "invalid payload") if exc.errors() else str(exc)
            self._send_json({"error": msg}, status=400)
            return
        item = store.create_item(data)
        self._send_json({"item": item.model_dump(mode="json")}, status=201)

    def _handle_board_update(self, item_id: str) -> None:
        store = self._require_notes_store()
        if store is None:
            return
        body, err_status, err_msg = self._read_board_json_body()
        if err_status is not None:
            self._send_json({"error": err_msg}, status=err_status)
            return
        try:
            patch = BoardItemUpdate.model_validate(body)
        except ValidationError as exc:
            msg = exc.errors()[0].get("msg", "invalid payload") if exc.errors() else str(exc)
            self._send_json({"error": msg}, status=400)
            return
        item = store.update_item(item_id, patch)
        if item is None:
            self._send_json({"error": "item not found"}, status=404)
            return
        self._send_json({"item": item.model_dump(mode="json")})

    def _handle_board_delete(self, item_id: str) -> None:
        store = self._require_notes_store()
        if store is None:
            return
        if not store.delete_item(item_id):
            self._send_json({"error": "item not found"}, status=404)
            return
        self._send_json({"deleted": True, "id": item_id})

    def _handle_ui_index(self) -> None:
        if not _UI_INDEX_PATH.is_file():
            self._send_json({"error": "built-in ui not found"}, status=404)
            return
        body = _UI_INDEX_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def _require_storage(self):
        storage = self.server.storage
        if storage is None or getattr(storage, "memory", None) is None:
            self._send_json({"error": "memory storage unavailable"}, status=503)
            return None
        return storage

    @staticmethod
    def _parse_optional_revision(raw_value) -> int | None:
        if raw_value is None or raw_value == "":
            return None
        if isinstance(raw_value, bool):
            raise ValueError("expected_revision 必须是正整数")
        value = int(raw_value)
        if value < 1:
            raise ValueError("expected_revision 必须是正整数")
        return value

    def _handle_memory_cards_list(self, query: dict) -> None:
        storage = self._require_storage()
        if storage is None:
            return
        try:
            limit = int(query.get("limit") or 100)
            offset = int(query.get("offset") or 0)
        except ValueError:
            self._send_json({"error": "limit and offset must be integers"}, status=400)
            return
        source = FrontierChannel.build_source(query)
        scope = build_memory_scope(source)
        try:
            payload = list_memory_cards(
                storage,
                scope.storage_key,
                status=query.get("status") or None,
                kind=query.get("kind") or None,
                session_id=query.get("session_id") or None,
                turn_id=query.get("turn_id") or None,
                q=query.get("q") or None,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        self._send_json(payload)

    def _handle_memory_card_detail(self, raw_card_id: str, query: dict) -> None:
        storage = self._require_storage()
        if storage is None:
            return
        card_id = raw_card_id.removeprefix("card:")
        source = FrontierChannel.build_source(query)
        scope = build_memory_scope(source)
        detail = get_memory_card_detail(storage, scope.storage_key, card_id)
        if detail is None:
            self._send_json({"error": "memory card not found"}, status=404)
            return
        self._send_json({"card": detail})

    def _handle_memory_overview(self, query: dict) -> None:
        storage = self._require_storage()
        if storage is None:
            return
        try:
            episode_limit = int(query.get("episode_limit") or 30)
        except ValueError:
            self._send_json({"error": "episode_limit must be an integer"}, status=400)
            return
        source = FrontierChannel.build_source(query)
        scope = build_memory_scope(source)
        self._send_json(
            get_memory_overview(storage, scope.storage_key, episode_limit=episode_limit)
        )

    def _handle_memory_card_delete(self, raw_card_id: str, query: dict) -> None:
        storage = self._require_storage()
        if storage is None:
            return
        body, err_status, err_msg = self._read_board_json_body()
        if err_status is not None:
            self._send_json({"error": err_msg}, status=err_status)
            return
        merged = {**query, **(body or {})}
        try:
            expected_revision = self._parse_optional_revision(merged.get("expected_revision"))
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        reason = str(merged.get("reason") or "ui_delete").strip()[:200]
        card_id = raw_card_id.removeprefix("card:")
        source = FrontierChannel.build_source(merged)
        scope = build_memory_scope(source)
        try:
            updated, digest_invalidated = storage.memory.delete_card(
                card_id,
                scope_key=scope.storage_key,
                expected_revision=expected_revision,
            )
        except LookupError:
            self._send_json({"error": "memory card not found"}, status=404)
            return
        except (RevisionConflictError, MemoryCardConflictError) as exc:
            self._send_json({"error": str(exc)}, status=409)
            return
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        if getattr(storage, "audit", None) is not None:
            storage.audit.append(
                AuditEntry(
                    actor="user",
                    op="memory_card_delete",
                    target=f"card:{updated.card_id}",
                    content_preview=card_text(updated),
                    reason=reason,
                    scope_key=scope.storage_key,
                )
            )
        if self.server.memory is not None and hasattr(self.server.memory, "notify_worker"):
            self.server.memory.notify_worker()

        session_key = build_session_key(source, agent_id=self.server.gateway.agent_id)
        self.server.gateway.events.publish(
            LoopEvent(
                type="memory_card_deleted",
                session_key=session_key,
                data={
                    "card_id": updated.card_id,
                    "kind": updated.kind.value,
                    "status": updated.status.value,
                    "revision": updated.revision,
                    "scope_key": scope.storage_key,
                    "digest_invalidated": digest_invalidated,
                },
            )
        )
        detail = get_memory_card_detail(storage, scope.storage_key, updated.card_id)
        self._send_json(
            {
                "deleted": True,
                "card": detail,
                "digest_invalidated": digest_invalidated,
            }
        )

    def _handle_memory_card_restore(self, raw_card_id: str, query: dict) -> None:
        storage = self._require_storage()
        if storage is None:
            return
        body, err_status, err_msg = self._read_board_json_body()
        if err_status is not None:
            self._send_json({"error": err_msg}, status=err_status)
            return
        merged = {**query, **(body or {})}
        try:
            expected_revision = self._parse_optional_revision(merged.get("expected_revision"))
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        card_id = raw_card_id.removeprefix("card:")
        source = FrontierChannel.build_source(merged)
        scope = build_memory_scope(source)
        try:
            updated, digest_invalidated = storage.memory.restore_card(
                card_id,
                scope_key=scope.storage_key,
                expected_revision=expected_revision,
            )
        except LookupError:
            self._send_json({"error": "memory card not found"}, status=404)
            return
        except (RevisionConflictError, MemoryCardConflictError) as exc:
            self._send_json({"error": str(exc)}, status=409)
            return
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        if getattr(storage, "audit", None) is not None:
            storage.audit.append(
                AuditEntry(
                    actor="user",
                    op="memory_card_restore",
                    target=f"card:{updated.card_id}",
                    content_preview=card_text(updated),
                    reason="ui_restore",
                    scope_key=scope.storage_key,
                )
            )
        if self.server.memory is not None and hasattr(self.server.memory, "notify_worker"):
            self.server.memory.notify_worker()

        session_key = build_session_key(source, agent_id=self.server.gateway.agent_id)
        self.server.gateway.events.publish(
            LoopEvent(
                type="memory_card_restored",
                session_key=session_key,
                data={
                    "card_id": updated.card_id,
                    "kind": updated.kind.value,
                    "status": updated.status.value,
                    "revision": updated.revision,
                    "scope_key": scope.storage_key,
                    "digest_invalidated": digest_invalidated,
                },
            )
        )
        detail = get_memory_card_detail(storage, scope.storage_key, updated.card_id)
        self._send_json(
            {
                "restored": True,
                "card": detail,
                "digest_invalidated": digest_invalidated,
            }
        )

    def _handle_memory_extract(self, query: dict) -> None:
        memory = self.server.memory
        if memory is None or not hasattr(memory, "trigger_extract"):
            self._send_json({"error": "memory extraction unavailable"}, status=503)
            return
        body, err_status, err_msg = self._read_board_json_body()
        if err_status is not None:
            self._send_json({"error": err_msg}, status=err_status)
            return
        merged = {**query, **(body or {})}
        source = FrontierChannel.build_source(merged)
        scope = build_memory_scope(source)
        session_id = str(merged.get("session_id") or "").strip() or None
        result = memory.trigger_extract(scope, session_id=session_id)
        self._send_json({"scope_key": scope.storage_key, **result})

    def _handle_chat(self, body: dict) -> None:
        if not isinstance(body.get("text"), str) or not body["text"].strip():
            self._send_json({"error": "text 不能为空"}, status=400)
            return
        gateway = self.server.gateway
        channel = gateway.get_channel("frontier")
        if channel is None:
            self._send_json({"error": "frontier channel 未注册"}, status=500)
            return
        event = channel.parse_to_InboundEvent(body)
        reply = gateway.ask(event)
        meta = reply.metadata or {}
        self._send_json({
            "reply": reply.text,
            "error": meta.get("error"),
            "session_id": meta.get("session_id"),
            "turn_id": meta.get("turn_id"),
            "session_key": meta.get("session_key"),
        })

    def _handle_reset(self, body: dict) -> None:
        gateway = self.server.gateway
        channel = gateway.get_channel("frontier")
        if channel is None:
            self._send_json({"error": "frontier channel 未注册"}, status=500)
            return
        reply = gateway.ask(channel.parse_to_InboundEvent({**body, "text": "/new"}))
        meta = reply.metadata or {}
        payload = {
            "reply": reply.text,
            "session_id": meta.get("session_id"),
            "turn_id": meta.get("turn_id"),
            "session_key": meta.get("session_key"),
        }
        if error := meta.get("error"):
            payload["error"] = error
        self._send_json(payload)

    def _require_debug(self) -> bool:
        if not self.server.enable_memory_debug:
            self._send_json({"error": "memory debug disabled"}, status=404)
            return False
        return True

    def _handle_debug_session(self, query: dict) -> None:
        if not self._require_debug():
            return
        gateway = self.server.gateway
        source = FrontierChannel.build_source(query)
        session_key = build_session_key(source, agent_id=gateway.agent_id)
        requested_session_id = str(query.get("session_id") or "")
        session = (
            self.server.storage.sessions.get_session(requested_session_id)
            if requested_session_id
            else self.server.storage.sessions.find(session_key)
        )
        if session is None:
            self._send_json({
                "session_key": session_key,
                "session_id": None,
                "messages": [],
                "tool_calls": [],
                "message_count": 0,
                "status": None,
                "channel": source.channel,
                "author_id": source.user_id,
            })
            return
        self._send_json({
            "session_key": session.session_key,
            "session_id": session.session_id,
            "channel": session.channel,
            "author_id": session.author_id,
            "status": session.status,
            "message_count": session.message_count,
            "messages": [
                {
                    "message_id": m.message_id,
                    "turn_id": m.turn_id,
                    "role": m.role,
                    "source_type": m.source_type,
                    "content_text": m.content_text,
                    "created_at": m.created_at,
                    "seq_id": m.seq_id,
                }
                for m in session.messages
            ],
            "tool_calls": [
                tc.model_dump(mode="json") for tc in session.tool_calls
            ],
        })

    def _handle_debug_sessions(self, query: dict) -> None:
        if not self._require_debug():
            return
        source = FrontierChannel.build_source(query)
        scope = build_memory_scope(source)
        store = self.server.storage.sessions
        reader = getattr(store, "list_debug_sessions", None)
        sessions = reader(scope_key=scope.storage_key) if reader else []
        self._send_json({"sessions": sessions, "scope_key": scope.storage_key})

    def _handle_debug_turns(self, query: dict) -> None:
        if not self._require_debug():
            return
        session_id = str(query.get("session_id") or "")
        store = self.server.storage.sessions
        reader = getattr(getattr(store, "executions", None), "list_turns", None)
        turns = reader(session_id) if session_id and reader else []
        self._send_json({"session_id": session_id, "turns": turns})

    def _handle_debug_turn(self, query: dict) -> None:
        if not self._require_debug():
            return
        turn_id = str(query.get("turn_id") or "")
        store = self.server.storage.sessions
        reader = getattr(getattr(store, "executions", None), "get_turn", None)
        turn = reader(turn_id) if turn_id and reader else None
        if turn is None:
            self._send_json({"error": "turn not found"}, status=404)
            return
        self._send_json(turn)

    def _handle_debug_trace(self, query: dict) -> None:
        if not self._require_debug():
            return
        turn_id = str(query.get("turn_id") or "")
        raw_iteration = query.get("iteration")
        iteration = None
        if raw_iteration is not None:
            try:
                iteration = int(str(raw_iteration))
                if iteration < 1:
                    raise ValueError()
            except ValueError:
                self._send_json({"error": "iteration must be a positive integer"}, status=400)
                return
        store = self.server.storage.sessions
        reader = getattr(getattr(store, "executions", None), "get_turn", None)
        persisted_turn = reader(turn_id) if turn_id and reader else None
        persisted = persisted_turn.get("perception_trace") if persisted_turn else None
        trace = self.server.perception_trace
        latest = trace.get(turn_id) if trace and turn_id else (trace.latest() if trace else None)
        payload = persisted or (latest.model_dump(mode="json") if latest else None)
        try:
            payload = PerceptionTurnTrace.model_validate(payload).model_dump(mode="json") if isinstance(payload, dict) and payload.get("builds") is not None else None
        except ValidationError:
            payload = None
        builds = payload.get("builds", []) if payload else []
        selected = next((build for build in builds if build.get("iteration") == iteration), None) if iteration is not None else (builds[-1] if builds else None)
        if selected is not None:
            main = [call for call in selected["calls"] if call.get("purpose") == "main"]
            selected = {**selected,
                "cache_hit_rate": cache_hit_rate((call.get("input_token_count"), call.get("cached_input_tokens")) for call in main),
                "calls": [{**call, "cache_hit_rate": cache_hit_rate([(call.get("input_token_count"), call.get("cached_input_tokens"))])} for call in selected["calls"]]}
        self._send_json({
            "turn_id": turn_id or (latest.trace_id if latest else None),
            "trace": {"trace_id": payload.get("trace_id")} if payload else None,
            "summary": perception_summary(payload),
            "window": trace.snapshot().model_dump(mode="json") if trace else None,
            "iterations": [{"iteration": build.get("iteration"), "status": build.get("status"), "error_text": build.get("error_text")} for build in builds],
            "build": selected,
            "unavailable_reason": "summary_not_saved" if not builds else "iteration_not_found" if selected is None else None,
        })

    def _handle_debug_request_context(self, query: dict) -> None:
        if not self._require_debug():
            return
        turn_id = str(query.get('turn_id') or '')
        purpose = str(query.get('purpose') or 'main')
        try:
            iteration, attempt = int(query.get('iteration') or 0), int(query.get('attempt') or 0)
            if not turn_id or iteration < 1 or attempt < 1 or purpose != 'main':
                raise ValueError()
        except (TypeError, ValueError):
            self._send_json({'error': 'turn_id, positive iteration/attempt and purpose=main are required'}, status=400)
            return
        recorder = self.server.request_contexts
        context = recorder.get(turn_id, iteration, purpose, attempt) if recorder is not None else None
        self._send_json(dict(turn_id=turn_id, iteration=iteration, purpose=purpose, attempt=attempt,
            available=context is not None, context=context,
            unavailable_reason=None if context is not None else 'request_context_not_saved'))

    def _handle_debug_tables(self) -> None:
        if not self._require_debug():
            return
        self._send_json(list_catalog(self.server.observe_databases))

    def _handle_debug_table_rows(self, query: dict) -> None:
        if not self._require_debug():
            return
        try:
            limit = int(query.get("limit") or self.server.config.default_page_size)
            offset = int(query.get("offset") or 0)
        except ValueError:
            self._send_json({"error": "limit and offset must be integers"}, status=400)
            return
        try:
            filters = json.loads(str(query.get("filters") or "{}"))
            if not isinstance(filters, dict):
                raise ValueError("filters must be an object")
            page = read_table_page(
                self.server.observe_databases,
                str(query.get("database") or ""),
                str(query.get("table") or ""),
                limit=limit, config=self.server.config,
                offset=offset,
                filters=filters,
            )
        except (CatalogError, ValueError, TypeError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        self._send_json(page)

    def _handle_debug_trace_modules(self) -> None:
        if not self._require_debug():
            return
        self._send_json(list_modules())

    def _handle_debug_memory_trace(self, query, route):
        if not self._require_debug():
            return
        try:
            path = self.server.observe_databases.get("agent")
            if path is None or not Path(path).is_file():
                raise CatalogError("unknown database")
            trace_id = str(query.get("trace_id") or "")
            if route.endswith("/runs"):
                payload = list_runs(path, card_id=str(query.get("card_id") or ""), job_id=str(query.get("job_id") or ""),
                    run_id=str(query.get("run_id") or ""), limit=int(query.get("limit") or self.server.config.default_page_size), offset=int(query.get("offset") or 0), config=self.server.config)
            elif route.endswith("/run"):
                payload = run_detail(path, str(query.get("run_id") or ""), trace_id or None)
            elif route.endswith("/source"):
                payload = source_detail(path, trace_id, str(query.get("source_ref") or ""))
            else:
                payload = trace_detail(path, trace_id)
        except (CatalogError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        self._send_json(payload)

    def _handle_debug_traces(self, query: dict) -> None:
        if not self._require_debug():
            return
        try:
            limit = int(query.get("limit") or self.server.config.default_page_size)
            offset = int(query.get("offset") or 0)
        except ValueError:
            self._send_json({"error": "limit and offset must be integers"}, status=400)
            return
        try:
            filters = json.loads(str(query.get("filters") or "{}"))
            if not isinstance(filters, dict):
                raise ValueError("filters must be an object")
            payload = list_traces(
                self.server.observe_databases,
                str(query.get("module") or ""),
                session_id=str(query.get("session_id") or "") or None,
                limit=limit, config=self.server.config,
                offset=offset,
                filters=filters,
            )
        except (CatalogError, ValueError, TypeError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        self._send_json(payload)

    def _handle_debug_context(self, query: dict) -> None:
        if not self._require_debug():
            return
        memory_context = self.server.memory
        if memory_context is None:
            self._send_json({
                "snapshot": None,
                "error": "memory not enabled",
            })
            return
        source = FrontierChannel.build_source(query)
        scope = build_memory_scope(source)
        snapshot = memory_context.freeze(
            scope, session_id=str(query.get("session_id") or "debug-preview"), persist=False
        )
        self._send_json({
            "scope_kind": scope.scope_kind,
            "scope_key": scope.storage_key,
            "snapshot": snapshot.model_dump(mode="json"),
            "rendered": [block.model_dump(mode="json") for block in snapshot.render()],
        })

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self._send_cors()
        self.end_headers()

        bus = self.server.gateway.events
        q = bus.subscribe()
        logger.info("SSE 客户端接入，当前订阅数=%d", len(bus._subscribers))
        try:
            while True:
                try:
                    event = q.get(timeout=self.server.config.sse_heartbeat)
                    self.wfile.write(f"data: {_event_to_json(event)}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        finally:
            self.close_connection = True
            bus.unsubscribe(q)
            logger.info("SSE 客户端断开")


class FrontierHttpServer(ThreadingHTTPServer):
    """挂着 Gateway 的 HTTP 服务。daemon_threads=True 保证主进程退出不卡。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        gateway: Gateway,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        storage=None,
        notes_store=None,
        perception_trace=None,
        memory=None,
        request_contexts=None,
        config: ObservabilityConfig | None = None,
        enable_memory_debug: bool = False,
        observe_databases: Mapping[str, Path] | None = None,
        api_token: str | None = None,
        allowed_origins: Iterable[str] = (),
    ):
        if host not in _LOOPBACK_HOSTS and not api_token:
            raise ValueError(f"监听非本机地址 {host} 时必须配置 api_token")
        self.config = config or ObservabilityConfig()
        self.storage = storage
        self.notes_store = notes_store
        self.perception_trace = perception_trace
        self.memory = memory
        self.request_contexts = request_contexts
        self.gateway = gateway
        self.enable_memory_debug = enable_memory_debug
        self.observe_databases = dict(observe_databases or {})
        self.api_token = api_token or None
        self.allowed_origins = frozenset(allowed_origins)
        super().__init__((host, port), _Handler)
        logger.info(
            "HTTP API 就绪: http://%s:%d (memory_debug=%s token=%s origins=%s)",
            host,
            port,
            enable_memory_debug,
            self.api_token is not None,
            sorted(self.allowed_origins),
        )
