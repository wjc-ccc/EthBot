"""记忆卡片列表、来源溯源与层级记忆总览查询。

职责：面向前端工作台与管理 API，聚合 L1 卡片、来源原话（消息/工具）、
后台提取状态以及 PR #15 的 L0 原文片段与 L2 综合画像摘要。
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from agent.core.memory.experience_rendering import card_text
from agent.core.storage.sqlite.codec import milliseconds
from agent.core.storage.sqlite.memory_digests import read_memory_digest
from agent.core.storage.sqlite.memory_episodes import query_episodes
from agent.core.storage.sqlite.memory_store import query_user_memories, read_user_memory
from agent.types.memory.categories import UserCardKind, UserCardStatus

CARD_KIND_LABELS: dict[str, str] = {
    UserCardKind.PROFILE.value: "个人画像",
    UserCardKind.STABLE_PREFERENCE.value: "稳定偏好",
    UserCardKind.ONGOING_FACT.value: "持续事实",
    UserCardKind.REUSABLE_EXPERIENCE.value: "可复用经验",
}

CARD_STATUS_LABELS: dict[str, str] = {
    UserCardStatus.ACTIVE.value: "生效中",
    UserCardStatus.DELETED.value: "已删除",
    UserCardStatus.SUPERSEDED.value: "已替代",
    UserCardStatus.DISABLED.value: "已停用",
}

VALID_CARD_STATUSES = frozenset(CARD_STATUS_LABELS)
VALID_CARD_KINDS = frozenset(CARD_KIND_LABELS)
_PINNED_SUBJECTS = frozenset({"user", "assistant"})


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        is not None
    )


def _batch_resolve_sources(
    conn: sqlite3.Connection,
    cards: tuple,
    *,
    scope_key: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """批量加载所有卡片引用的消息与工具调用来源，避免逐卡 N+1 查询。"""
    message_ids: set[str] = set()
    tool_ids: set[str] = set()
    for card in cards:
        for ref in card.source_refs:
            if ref.source_type == "message":
                message_ids.add(ref.source_id)
            elif ref.source_type == "tool_call":
                tool_ids.add(ref.source_id)

    messages_map: dict[str, dict[str, Any]] = {}
    if message_ids:
        placeholders = ",".join("?" for _ in message_ids)
        rows = conn.execute(
            "SELECT m.message_id, m.session_id, m.turn_id, m.role, m.content_text, m.created_at "
            "FROM messages m JOIN sessions s ON s.session_id=m.session_id "
            f"WHERE s.scope_key=? AND m.message_id IN ({placeholders})",
            (scope_key, *sorted(message_ids)),
        ).fetchall()
        for row in rows:
            messages_map[row[0]] = {
                "source_type": "message",
                "source_id": row[0],
                "session_id": row[1],
                "turn_id": row[2],
                "role": row[3],
                "content_text": row[4] or "",
                "created_at": int(row[5] or 0),
                "available": True,
            }

    tools_map: dict[str, dict[str, Any]] = {}
    if tool_ids:
        placeholders = ",".join("?" for _ in tool_ids)
        rows = conn.execute(
            "SELECT tc.tool_call_id, tc.session_id, tc.turn_id, tc.tool_name, tc.status, tc.created_at "
            "FROM tool_calls tc JOIN sessions s ON s.session_id=tc.session_id "
            f"WHERE s.scope_key=? AND tc.tool_call_id IN ({placeholders})",
            (scope_key, *sorted(tool_ids)),
        ).fetchall()
        for row in rows:
            tools_map[row[0]] = {
                "source_type": "tool_call",
                "source_id": row[0],
                "session_id": row[1],
                "turn_id": row[2],
                "tool_name": row[3],
                "status": row[4],
                "created_at": int(row[5] or 0),
                "available": True,
            }

    return messages_map, tools_map


def serialize_memory_card(
    card,
    *,
    messages_map: dict[str, dict[str, Any]],
    tools_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """将 UserMemoryItem 序列化为面向界面与 API 的卡片结构，附带来源原话。"""
    sources: list[dict[str, Any]] = []
    session_ids: list[str] = []
    turn_ids: list[str] = []
    seen_sessions: set[str] = set()
    seen_turns: set[str] = set()

    for ref in card.source_refs:
        if ref.source_type == "message":
            resolved = messages_map.get(ref.source_id)
            if resolved is not None:
                sources.append(resolved)
                if resolved["session_id"] and resolved["session_id"] not in seen_sessions:
                    seen_sessions.add(resolved["session_id"])
                    session_ids.append(resolved["session_id"])
                if resolved["turn_id"] and resolved["turn_id"] not in seen_turns:
                    seen_turns.add(resolved["turn_id"])
                    turn_ids.append(resolved["turn_id"])
            else:
                sources.append(
                    {
                        "source_type": "message",
                        "source_id": ref.source_id,
                        "session_id": None,
                        "turn_id": None,
                        "role": None,
                        "content_text": "",
                        "created_at": 0,
                        "available": False,
                    }
                )
        elif ref.source_type == "tool_call":
            resolved = tools_map.get(ref.source_id)
            if resolved is not None:
                sources.append(resolved)
                if resolved["session_id"] and resolved["session_id"] not in seen_sessions:
                    seen_sessions.add(resolved["session_id"])
                    session_ids.append(resolved["session_id"])
                if resolved["turn_id"] and resolved["turn_id"] not in seen_turns:
                    seen_turns.add(resolved["turn_id"])
                    turn_ids.append(resolved["turn_id"])
            else:
                sources.append(
                    {
                        "source_type": "tool_call",
                        "source_id": ref.source_id,
                        "session_id": None,
                        "turn_id": None,
                        "available": False,
                    }
                )
        else:
            sources.append(
                {
                    "source_type": ref.source_type,
                    "source_id": ref.source_id,
                    "session_id": None,
                    "turn_id": None,
                    "available": True,
                }
            )

    kind_value = card.kind.value
    status_value = card.status.value
    subject = card.payload.get("subject")
    attribute = card.payload.get("attribute")
    is_pinned = (
        status_value == UserCardStatus.ACTIVE.value
        and kind_value == UserCardKind.STABLE_PREFERENCE.value
        and subject in _PINNED_SUBJECTS
    )
    updated_ms = milliseconds(card.updated_at) if card.updated_at is not None else 0
    embedding = card.embedding if isinstance(card.embedding, dict) else None

    return {
        "card_id": card.card_id,
        "scope_key": card.scope_key,
        "kind": kind_value,
        "kind_label": CARD_KIND_LABELS.get(kind_value, kind_value),
        "status": status_value,
        "status_label": CARD_STATUS_LABELS.get(status_value, status_value),
        "slot_key": card.slot_key,
        "subject": subject,
        "attribute": attribute,
        "content": card_text(card),
        "payload": dict(card.payload),
        "keywords": list(card.keywords),
        "revision": card.revision,
        "updated_at": updated_ms,
        "is_pinned": is_pinned,
        "has_embedding": embedding is not None and bool(embedding.get("vector")),
        "embedding_model": embedding.get("model") if embedding else None,
        "stats": {
            "used_count": card.used_count,
            "judge_count": card.judge_count,
            "effective_count": card.effective_count,
            "helpful_count": card.helpful_count,
            "harmful_count": card.harmful_count,
        },
        "source_refs": [ref.model_dump(mode="json") for ref in card.source_refs],
        "sources": sources,
        "session_ids": session_ids,
        "turn_ids": turn_ids,
    }


def _matches_query(card_data: dict[str, Any], needle: str) -> bool:
    haystack_parts = [
        card_data["card_id"],
        card_data["content"],
        card_data["slot_key"] or "",
        card_data["kind_label"],
        card_data["subject"] or "",
        card_data["attribute"] or "",
        " ".join(card_data["keywords"]),
        " ".join(str(v) for v in card_data["payload"].values()),
        " ".join(str(s.get("content_text") or "") for s in card_data["sources"]),
    ]
    return needle in "\n".join(haystack_parts).casefold()


def _read_pipeline_status(
    conn: sqlite3.Connection,
    scope_key: str,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    pending_rows = conn.execute(
        "SELECT t.turn_id, t.session_id FROM turns t JOIN sessions s USING(session_id) "
        "WHERE s.scope_key=? AND t.memory_pending=1 "
        "ORDER BY t.finished_at DESC, t.turn_id DESC",
        (scope_key,),
    ).fetchall()
    pending_turns_total = len(pending_rows)
    pending_turn_ids = [
        row[0]
        for row in pending_rows
        if not session_id or row[1] == session_id
    ][:50]

    pending_jobs = conn.execute(
        "SELECT COUNT(*) FROM memory_jobs "
        "WHERE scope_key=? AND job_type='extract' AND status IN ('pending','running')",
        (scope_key,),
    ).fetchone()[0]

    latest_row = conn.execute(
        "SELECT job_id, status, input_json, result_json, created_at, completed_at, last_error "
        "FROM memory_jobs WHERE scope_key=? AND job_type='extract' "
        "ORDER BY created_at DESC, job_id DESC LIMIT 1",
        (scope_key,),
    ).fetchone()
    last_extract_job = None
    if latest_row is not None:
        job_input = json.loads(latest_row[2]) if latest_row[2] else {}
        job_result = json.loads(latest_row[3]) if latest_row[3] else None
        last_extract_job = {
            "job_id": latest_row[0],
            "status": latest_row[1],
            "session_id": job_input.get("session_id"),
            "turn_ids": list(job_input.get("turn_ids") or []),
            "trigger": job_input.get("trigger"),
            "result": job_result,
            "created_at": int(latest_row[4] or 0),
            "completed_at": int(latest_row[5]) if latest_row[5] is not None else None,
            "last_error": latest_row[6],
        }

    episode_count = 0
    if _has_table(conn, "memory_episodes"):
        episode_count = conn.execute(
            "SELECT COUNT(*) FROM memory_episodes WHERE scope_key=?",
            (scope_key,),
        ).fetchone()[0]

    digest_info = None
    if _has_table(conn, "memory_digests"):
        digest = read_memory_digest(conn, scope_key)
        if digest is not None and digest.content.strip():
            preview = " ".join(digest.content.split())
            digest_info = {
                "available": True,
                "revision": digest.revision,
                "source_card_count": digest.source_card_count,
                "updated_at": digest.updated_at,
                "preview": preview[:180] + ("…" if len(preview) > 180 else ""),
            }

    return {
        "pending_turns": pending_turns_total,
        "pending_turn_ids": pending_turn_ids,
        "pending_jobs": int(pending_jobs),
        "last_extract_job": last_extract_job,
        "episode_count": int(episode_count),
        "digest": digest_info,
    }


def list_memory_cards(
    storage,
    scope_key: str,
    *,
    status: str | None = None,
    kind: str | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """查询当前作用域的记忆卡片列表，返回来源溯源、状态计数与提取管道状态。"""
    status_filter = (status or "").strip().lower() or None
    if status_filter == "all":
        status_filter = None
    if status_filter is not None and status_filter not in VALID_CARD_STATUSES:
        raise ValueError(f"非法的卡片状态筛选: {status_filter}")

    kind_filter = (kind or "").strip().lower() or None
    if kind_filter == "all":
        kind_filter = None
    if kind_filter is not None and kind_filter not in VALID_CARD_KINDS:
        raise ValueError(f"非法的卡片类型筛选: {kind_filter}")

    bounded_limit = max(1, min(int(limit), 200))
    bounded_offset = max(0, int(offset))
    needle = (q or "").strip().casefold()

    with storage.db.read() as conn:
        cards = query_user_memories(
            conn,
            "scope_key=? ORDER BY updated_at DESC, card_id ASC",
            (scope_key,),
        )
        messages_map, tools_map = _batch_resolve_sources(conn, cards, scope_key=scope_key)
        serialized = [
            serialize_memory_card(card, messages_map=messages_map, tools_map=tools_map)
            for card in cards
        ]
        pipeline = _read_pipeline_status(conn, scope_key, session_id=session_id)

    # 先按会话、轮次与关键词过滤，以便状态计数与当前过滤上下文保持一致
    scoped = serialized
    if session_id:
        scoped = [c for c in scoped if session_id in c["session_ids"]]
    if turn_id:
        scoped = [c for c in scoped if turn_id in c["turn_ids"]]
    if needle:
        scoped = [c for c in scoped if _matches_query(c, needle)]

    counts = {
        "all": len(scoped),
        "active": 0,
        "deleted": 0,
        "superseded": 0,
        "disabled": 0,
    }
    for card_data in scoped:
        st = card_data["status"]
        if st in counts:
            counts[st] += 1

    by_status = (
        [c for c in scoped if c["status"] == status_filter]
        if status_filter is not None
        else scoped
    )
    kind_counts = {k: 0 for k in CARD_KIND_LABELS}
    for card_data in by_status:
        kd = card_data["kind"]
        if kd in kind_counts:
            kind_counts[kd] += 1

    filtered = (
        [c for c in by_status if c["kind"] == kind_filter]
        if kind_filter is not None
        else by_status
    )

    page = filtered[bounded_offset : bounded_offset + bounded_limit]
    return {
        "scope_key": scope_key,
        "cards": page,
        "total": len(filtered),
        "limit": bounded_limit,
        "offset": bounded_offset,
        "counts": counts,
        "kind_counts": kind_counts,
        "pipeline": pipeline,
    }


def get_memory_card_detail(storage, scope_key: str, card_id: str) -> dict[str, Any] | None:
    """获取单张记忆卡片的完整详情及关联来源。"""
    with storage.db.read() as conn:
        card = read_user_memory(conn, card_id, scope_key=scope_key)
        if card is None:
            return None
        messages_map, tools_map = _batch_resolve_sources(conn, (card,), scope_key=scope_key)
        return serialize_memory_card(card, messages_map=messages_map, tools_map=tools_map)


def get_memory_overview(
    storage,
    scope_key: str,
    *,
    episode_limit: int = 30,
) -> dict[str, Any]:
    """返回 L0 原文片段、L1 卡片统计、L2 综合画像摘要与提取任务历史。"""
    bounded_episodes = max(1, min(int(episode_limit), 100))
    with storage.db.read() as conn:
        cards = query_user_memories(
            conn,
            "scope_key=? ORDER BY updated_at DESC, card_id ASC",
            (scope_key,),
        )
        counts = {"all": len(cards), "active": 0, "deleted": 0, "superseded": 0, "disabled": 0}
        kind_counts = {k: 0 for k in CARD_KIND_LABELS}
        embedded_active = 0
        pinned_active = 0
        for card in cards:
            st = card.status.value
            if st in counts:
                counts[st] += 1
            if st == UserCardStatus.ACTIVE.value:
                kd = card.kind.value
                if kd in kind_counts:
                    kind_counts[kd] += 1
                if isinstance(card.embedding, dict) and card.embedding.get("vector"):
                    embedded_active += 1
                if kd == UserCardKind.STABLE_PREFERENCE.value and card.payload.get("subject") in _PINNED_SUBJECTS:
                    pinned_active += 1

        episodes_list: list[dict[str, Any]] = []
        if _has_table(conn, "memory_episodes"):
            episodes = query_episodes(conn, scope_key)
            for ep in reversed(episodes[-bounded_episodes:]):
                episodes_list.append(
                    {
                        "episode_id": ep.episode_id,
                        "session_id": ep.session_id,
                        "turn_id": ep.turn_id,
                        "occurred_at": ep.occurred_at,
                        "display_text": ep.display_text,
                        "has_embedding": isinstance(ep.embedding, dict) and bool(ep.embedding.get("vector")),
                        "updated_at": ep.updated_at,
                    }
                )

        digest_payload = None
        if _has_table(conn, "memory_digests"):
            digest = read_memory_digest(conn, scope_key)
            if digest is not None and digest.content.strip():
                digest_payload = {
                    "available": True,
                    "content": digest.content,
                    "revision": digest.revision,
                    "source_card_count": digest.source_card_count,
                    "source_fingerprint": digest.source_fingerprint,
                    "updated_at": digest.updated_at,
                }

        pipeline = _read_pipeline_status(conn, scope_key)
        recent_jobs_rows = conn.execute(
            "SELECT job_id, status, input_json, result_json, created_at, completed_at, last_error "
            "FROM memory_jobs WHERE scope_key=? AND job_type='extract' "
            "ORDER BY created_at DESC, job_id DESC LIMIT 10",
            (scope_key,),
        ).fetchall()
        recent_jobs = []
        for row in recent_jobs_rows:
            job_input = json.loads(row[2]) if row[2] else {}
            job_result = json.loads(row[3]) if row[3] else None
            recent_jobs.append(
                {
                    "job_id": row[0],
                    "status": row[1],
                    "session_id": job_input.get("session_id"),
                    "turn_ids": list(job_input.get("turn_ids") or []),
                    "trigger": job_input.get("trigger"),
                    "result": job_result,
                    "created_at": int(row[4] or 0),
                    "completed_at": int(row[5]) if row[5] is not None else None,
                    "last_error": row[6],
                }
            )

    return {
        "scope_key": scope_key,
        "l1": {
            "counts": counts,
            "active_by_kind": kind_counts,
            "embedded_active": embedded_active,
            "pinned_active": pinned_active,
        },
        "l0": {
            "total_episodes": pipeline["episode_count"],
            "episodes": episodes_list,
        },
        "l2": {
            "digest": digest_payload,
        },
        "pipeline": pipeline,
        "recent_jobs": recent_jobs,
    }
