"""Golden 记忆评测数据集加载器与可复现 SQLite 评测世界构造器。

职责：
1. 读取并校验 `personal_agent_golden_v1.json` 等基准数据集；
2. 在给定工作目录中初始化 `RuntimeStorage`、`MarkdownDocuments`，写入受控的
   L0 会话/消息/工具输出/已登记 Markdown 文档与 L1/L3 记忆卡片；
3. 计算跨目录稳定的数据库内容指纹、文档逻辑引用映射与全量上下文基线，供 8 阶段评测复用。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.core.memory.memory_scope import ensure_scope_dir
from agent.core.prompt.renderers import render_card
from agent.core.storage.sqlite.codec import dumps
from agent.core.storage.sqlite.execution_store import (
    insert_message,
    insert_tool_call,
    insert_turn,
)
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_store import put_user_memory, query_user_memories
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.storage.sqlite.session_store import SqliteSessionStore
from agent.types.conversation import Message, Session, ToolCall
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.layers import MemoryLayer
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord
from eval.schemas import EvalSampleItem

DEFAULT_DATASET_PATH = Path(__file__).with_name("personal_agent_golden_v1.json")


@dataclass(frozen=True)
class LoadedDataset:
    """已加载并完成 Schema 校验的 Golden 数据集快照。"""

    dataset_version: str
    samples: tuple[EvalSampleItem, ...]
    raw: dict[str, Any]


@dataclass
class SeededEvalWorld:
    """已灌入 Golden 记忆库的可运行评测世界上下文。"""

    storage: RuntimeStorage
    memory_root: Path
    project_root: Path
    documents: MarkdownDocuments
    scopes: dict[str, IdentityScope]
    policy_paths: tuple[Path, ...]
    project_paths: tuple[Path, ...]
    db_fingerprint: str
    ref_aliases: dict[str, str]
    expected_chunk_needles: dict[str, tuple[str, ...]]
    full_dump_text: str
    full_dump_chars: int

    def resolve_ref(self, ref: str) -> str:
        """将数据集中的逻辑引用（如 doc:RUNBOOK.md）解析为当前数据库真实引用。"""
        return self.ref_aliases.get(ref, ref)

    def close(self) -> None:
        """关闭底层 SQLite 写连接，释放临时目录文件句柄。"""
        self.storage.db.close()


def _parse_utc_datetime(value: str) -> datetime:
    """解析 ISO-8601 UTC 时间字符串，确保带时区信息。"""
    normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_utc_ms(value: str | int) -> int:
    """将 ISO-8601 字符串或毫秒整数统一转换为 UTC 毫秒时间戳。"""
    if isinstance(value, int):
        return value
    return int(_parse_utc_datetime(value).timestamp() * 1000)


def load_dataset(path: str | Path | None = None) -> LoadedDataset:
    """加载并校验 Golden 记忆评测数据集 JSON 文件。"""
    dataset_path = DEFAULT_DATASET_PATH if path is None else Path(path)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"数据集根节点必须为 JSON 对象：{dataset_path}")

    dataset_version = raw.get("dataset_version")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValueError("数据集缺少合法的 dataset_version")

    raw_samples = raw.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("数据集缺少非空的 samples 列表")

    samples: list[EvalSampleItem] = []
    seen_ids: set[str] = set()
    for entry in raw_samples:
        sample = EvalSampleItem.model_validate(entry)
        if sample.sample_id in seen_ids:
            raise ValueError(f"发现重复的样本 ID：{sample.sample_id}")
        seen_ids.add(sample.sample_id)
        samples.append(sample)

    return LoadedDataset(
        dataset_version=dataset_version.strip(),
        samples=tuple(samples),
        raw=raw,
    )


def _cleanup_sqlite_files(db_path: Path) -> None:
    """清理旧的 SQLite 数据库及 WAL/SHM 附属文件，确保同目录重复装配幂等。"""
    for candidate in (
        db_path,
        db_path.with_name(db_path.name + "-wal"),
        db_path.with_name(db_path.name + "-shm"),
    ):
        if candidate.exists():
            candidate.unlink()


def _build_scopes(raw_scopes: dict[str, Any]) -> dict[str, IdentityScope]:
    """按数据集声明构建所有测试身份 Scope。"""
    if not isinstance(raw_scopes, dict) or not raw_scopes:
        raise ValueError("数据集缺少 scopes 定义")
    scopes: dict[str, IdentityScope] = {}
    for alias, fields in raw_scopes.items():
        if not isinstance(fields, dict):
            raise ValueError(f"scope[{alias}] 必须为对象")
        scopes[alias] = IdentityScope(
            organization_id=fields.get("organization_id"),
            tenant_id=fields.get("tenant_id"),
            user_id=fields.get("user_id"),
            project_id=fields.get("project_id"),
        )
    return scopes


def _write_and_register_documents(
    *,
    raw_documents: list[dict[str, Any]],
    scopes: dict[str, IdentityScope],
    storage: RuntimeStorage,
    memory_root: Path,
    project_root: Path,
) -> tuple[MarkdownDocuments, tuple[Path, ...], tuple[Path, ...], dict[str, str], list[tuple[str, str]]]:
    """将 Markdown 文档落盘并通过 MarkdownDocuments + DocumentRegistry 完成版本登记。"""
    policy_paths_list: list[Path] = []
    project_paths_list: list[Path] = []
    staged_specs: list[tuple[dict[str, Any], MemoryLayer, IdentityScope, Path | None]] = []

    for doc in raw_documents:
        layer = MemoryLayer(doc["layer"])
        filename = doc["filename"]
        content = doc["content"]
        scope_key = doc.get("user_id", "u_eval")
        scope = scopes[scope_key]

        if layer is MemoryLayer.USER:
            scope_dir = ensure_scope_dir(memory_root, scope)
            target_path = (scope_dir / filename).resolve()
            target_path.write_text(content, encoding="utf-8")
            staged_specs.append((doc, layer, scope, None if filename == "MEMORY.md" else target_path))
        elif layer is MemoryLayer.PROJECT:
            target_path = (project_root / filename).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(content, encoding="utf-8")
            project_paths_list.append(target_path)
            staged_specs.append((doc, layer, scope, target_path))
        elif layer is MemoryLayer.POLICY:
            target_path = (memory_root / filename).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(content, encoding="utf-8")
            policy_paths_list.append(target_path)
            staged_specs.append((doc, layer, scope, target_path))
        else:
            raise ValueError(f"不支持的文档层级：{layer}")

    policy_paths = tuple(policy_paths_list)
    project_paths = tuple(project_paths_list)
    documents = MarkdownDocuments(
        memory_root,
        storage.db,
        policy_paths=policy_paths,
        project_paths=project_paths,
    )

    ref_aliases: dict[str, str] = {}
    primary_doc_texts: list[tuple[str, str]] = []
    for doc, layer, scope, target_path in staged_specs:
        read_result = documents.read(scope, layer, target_path, persist=True)
        if read_result.diagnostics:
            messages = "; ".join(diag.message for diag in read_result.diagnostics)
            raise ValueError(f"文档 {doc['filename']} 校验失败：{messages}")
        doc_id = storage.documents.register(read_result.snapshot)
        alias = doc.get("ref_alias")
        if alias:
            ref_aliases[alias] = f"document:{doc_id}"
        if doc.get("user_id", "u_eval") == "u_eval":
            primary_doc_texts.append((doc["filename"], read_result.snapshot.content))

    return documents, policy_paths, project_paths, ref_aliases, primary_doc_texts


def _seed_sessions(
    conn,
    *,
    raw_sessions: list[dict[str, Any]],
    scopes: dict[str, IdentityScope],
) -> None:
    """将 L0 历史会话、轮次、消息与工具调用按外键顺序原子写入 SQLite。"""
    for raw_session in raw_sessions:
        scope = scopes[raw_session["user_id"]]
        created_at = _parse_utc_ms(raw_session["created_at"])
        updated_at = _parse_utc_ms(raw_session.get("updated_at", raw_session["created_at"]))
        last_active_at = _parse_utc_ms(raw_session.get("last_active_at", raw_session.get("updated_at", raw_session["created_at"])))

        session = Session(
            session_id=raw_session["session_id"],
            session_key=raw_session["session_key"],
            is_current=bool(raw_session.get("is_current", False)),
            scope_key=scope.storage_key,
            organization_id=scope.organization_id,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            project_id=scope.project_id,
            channel=raw_session.get("channel", "eval"),
            author_id=raw_session.get("author_id", raw_session["user_id"]),
            status=raw_session.get("status", "completed"),
            created_at=created_at,
            updated_at=updated_at,
            last_active_at=last_active_at,
        )
        SqliteSessionStore._upsert_session(conn, session, scope)

        seq_cursor = 0
        for turn_index, raw_turn in enumerate(raw_session.get("turns", ())):
            started_at = _parse_utc_ms(raw_turn["started_at"])
            finished_at = _parse_utc_ms(raw_turn["finished_at"])
            turn_messages = raw_turn.get("messages", ())
            user_message_id = raw_turn.get("user_message_id")
            if not user_message_id:
                user_message_id = next(
                    (msg["message_id"] for msg in turn_messages if msg.get("role") == "user"),
                    "",
                )
            turn = TurnRecord(
                turn_id=raw_turn["turn_id"],
                session_id=session.session_id,
                sequence_no=turn_index,
                status=raw_turn.get("status", "completed"),
                started_at=started_at,
                finished_at=finished_at,
                input_token_count=raw_turn.get("input_token_count"),
                output_token_count=raw_turn.get("output_token_count"),
                error_text=raw_turn.get("error_text"),
                memory_pending=False,
                user_message_id=user_message_id,
            )
            insert_turn(conn, turn, scope_key=scope.storage_key)
            # 历史评测样本已完成记忆沉淀，不进入后台待提取队列。
            conn.execute("UPDATE turns SET memory_pending=0 WHERE turn_id=?", (turn.turn_id,))

            for raw_call in raw_turn.get("tool_calls", ()):
                call_created = _parse_utc_ms(raw_call.get("created_at", raw_turn["started_at"]))
                call_finished = _parse_utc_ms(raw_call.get("finished_at", raw_turn["finished_at"]))
                call = ToolCall(
                    tool_call_id=raw_call["tool_call_id"],
                    session_id=session.session_id,
                    turn_id=turn.turn_id,
                    tool_name=raw_call["tool_name"],
                    status=raw_call.get("status", "success"),
                    created_at=call_created,
                    provider_tool_call_id=raw_call.get("provider_tool_call_id"),
                    readback_reference=raw_call.get("readback_reference"),
                    error_text=raw_call.get("error_text"),
                    effect_state=raw_call.get("effect_state"),
                    finished_at=call_finished,
                    duration_ms=int(raw_call.get("duration_ms", max(0, call_finished - call_created))),
                    arguments_json=dict(raw_call.get("arguments_json") or {}),
                    result_json=raw_call.get("result_json"),
                )
                insert_tool_call(conn, call)

            for raw_msg in turn_messages:
                msg_created = _parse_utc_ms(raw_msg.get("created_at", raw_turn["started_at"]))
                role = raw_msg["role"]
                message = Message(
                    message_id=raw_msg["message_id"],
                    session_id=session.session_id,
                    turn_id=turn.turn_id,
                    seq_id=raw_msg.get("seq_id", seq_cursor),
                    role=role,
                    author_id=raw_msg.get("author_id", raw_session["user_id"] if role == "user" else ""),
                    status=raw_msg.get("status", "completed"),
                    source_type=raw_msg.get("source_type"),
                    content_text=raw_msg["content_text"],
                    created_at=msg_created,
                    iteration=raw_msg.get("iteration"),
                    finish_reason=raw_msg.get("finish_reason"),
                    tool_call_id=raw_msg.get("tool_call_id") if role == "tool" else None,
                )
                insert_message(conn, message)
                seq_cursor = max(seq_cursor + 1, message.seq_id + 1)


def _seed_cards(
    conn,
    *,
    raw_cards: list[dict[str, Any]],
    scopes: dict[str, IdentityScope],
) -> None:
    """将 L1/L3 记忆卡片校验为 UserMemoryItem 并写入 memory_cards 表。"""
    for raw_card in raw_cards:
        scope = scopes[raw_card["user_id"]]
        kind = UserCardKind(raw_card["kind"])
        status = UserCardStatus(raw_card.get("status", "active"))
        payload = {str(k): str(v) for k, v in raw_card["payload"].items()}
        if kind is UserCardKind.REUSABLE_EXPERIENCE:
            slot_key = None
        else:
            slot_key = make_slot_key(kind, payload["subject"], payload["attribute"])
            declared_slot = raw_card.get("slot_key")
            if declared_slot is not None and declared_slot != slot_key:
                raise ValueError(
                    f"卡片 {raw_card['card_id']} 的 slot_key({declared_slot}) 与计算值({slot_key})不一致"
                )

        source_refs = tuple(
            CardSourceRefItem.model_validate(ref)
            for ref in raw_card.get("source_refs", ())
        )
        updated_at = _parse_utc_datetime(raw_card["updated_at"])
        item = UserMemoryItem(
            card_id=raw_card["card_id"],
            scope_key=scope.storage_key,
            kind=kind,
            slot_key=slot_key,
            payload=payload,
            keywords=tuple(raw_card.get("keywords", ())),
            source_refs=source_refs,
            status=status,
            revision=int(raw_card.get("revision", 1)),
            updated_at=updated_at,
            used_count=int(raw_card.get("used_count", 0)),
            judge_count=int(raw_card.get("judge_count", 0)),
            effective_count=int(raw_card.get("effective_count", 0)),
            helpful_count=int(raw_card.get("helpful_count", 0)),
            harmful_count=int(raw_card.get("harmful_count", 0)),
            embedding=raw_card.get("embedding"),
        )
        put_user_memory(conn, item, expected_revision=0, now=updated_at)


def _compute_db_fingerprint(storage: RuntimeStorage, *, dataset_version: str) -> str:
    """基于逻辑内容计算跨临时目录稳定的数据库 SHA-256 指纹。"""
    with storage.db.read() as conn:
        cards = conn.execute(
            "SELECT card_id,scope_key,kind,slot_key,status,revision,updated_at,"
            "payload_json,keywords_json,source_refs_json "
            "FROM memory_cards ORDER BY card_id"
        ).fetchall()
        messages = conn.execute(
            "SELECT message_id,session_id,turn_id,seq_id,role,content_text,created_at "
            "FROM messages ORDER BY session_id,seq_id"
        ).fetchall()
        tool_calls = conn.execute(
            "SELECT tool_call_id,session_id,turn_id,tool_name,status,error_text,result_json,created_at "
            "FROM tool_calls ORDER BY tool_call_id"
        ).fetchall()
        docs = [
            (row[0], row[1], Path(row[2]).name if row[2] else "", row[3])
            for row in conn.execute(
                "SELECT scope_key,type,path,content_hash FROM memory_documents ORDER BY scope_key,type,path"
            ).fetchall()
        ]
    canonical = dumps(
        {
            "dataset_version": dataset_version,
            "cards": cards,
            "messages": messages,
            "tool_calls": tool_calls,
            "documents": docs,
        }
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_full_dump(
    storage: RuntimeStorage,
    *,
    primary_scope: IdentityScope,
    primary_doc_texts: list[tuple[str, str]],
) -> str:
    """构造无过滤全量记忆拼接基线，用于评测阶段 8 的上下文压缩率计算。"""
    sections: list[str] = []

    with storage.db.read() as conn:
        active_cards = query_user_memories(
            conn,
            "scope_key=? AND status='active' ORDER BY kind, card_id",
            (primary_scope.storage_key,),
        )
        messages = conn.execute(
            "SELECT m.message_id, m.role, m.content_text "
            "FROM messages m JOIN sessions s ON s.session_id = m.session_id "
            "WHERE s.scope_key=? AND m.role IN ('user','assistant') "
            "ORDER BY m.created_at, m.seq_id",
            (primary_scope.storage_key,),
        ).fetchall()
        tool_calls = conn.execute(
            "SELECT c.tool_call_id, c.tool_name, c.error_text, c.result_json "
            "FROM tool_calls c JOIN sessions s ON s.session_id = c.session_id "
            "WHERE s.scope_key=? ORDER BY c.created_at, c.tool_call_id",
            (primary_scope.storage_key,),
        ).fetchall()

    sections.append("## Active Memory Cards")
    for card in active_cards:
        sections.append(render_card(card))

    sections.append("## Registered Markdown Documents")
    for filename, content in primary_doc_texts:
        sections.append(f"### Document: {filename}\n{content}")

    sections.append("## Historical Conversation Transcripts")
    for message_id, role, content in messages:
        sections.append(f"[message:{message_id} | {role}] {content}")

    sections.append("## Historical Tool Outputs")
    for call_id, tool_name, error_text, result_json in tool_calls:
        parsed = json.loads(result_json) if result_json else {}
        body = parsed.get("text") if isinstance(parsed, dict) and parsed.get("text") else (error_text or result_json or "")
        sections.append(f"[tool:{call_id} | {tool_name}] {body}")

    return "\n\n".join(sections)


def seed_eval_world(dataset: LoadedDataset, workdir: str | Path) -> SeededEvalWorld:
    """将 Golden 数据集完整写入独立工作目录，返回可直接评测的 SeededEvalWorld。"""
    root = Path(workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "eval_memory.db"
    memory_root = root / "memory"
    project_root = root / "project"
    memory_root.mkdir(parents=True, exist_ok=True)
    project_root.mkdir(parents=True, exist_ok=True)
    _cleanup_sqlite_files(db_path)

    scopes = _build_scopes(dataset.raw.get("scopes", {}))
    if "u_eval" not in scopes:
        raise ValueError("数据集必须包含主评测用户 u_eval 的 scope 定义")

    storage = RuntimeStorage.open(db_path)
    try:
        documents, policy_paths, project_paths, ref_aliases, primary_doc_texts = (
            _write_and_register_documents(
                raw_documents=dataset.raw.get("documents", []),
                scopes=scopes,
                storage=storage,
                memory_root=memory_root,
                project_root=project_root,
            )
        )

        with storage.db.write() as conn:
            _seed_sessions(
                conn,
                raw_sessions=dataset.raw.get("sessions", []),
                scopes=scopes,
            )
            _seed_cards(
                conn,
                raw_cards=dataset.raw.get("cards", []),
                scopes=scopes,
            )

        db_fingerprint = _compute_db_fingerprint(
            storage,
            dataset_version=dataset.dataset_version,
        )
        raw_needles = dataset.raw.get("expected_chunk_needles", {})
        expected_chunk_needles = {
            str(sample_id): tuple(str(needle) for needle in needles)
            for sample_id, needles in raw_needles.items()
        }
        full_dump_text = _build_full_dump(
            storage,
            primary_scope=scopes["u_eval"],
            primary_doc_texts=primary_doc_texts,
        )

        return SeededEvalWorld(
            storage=storage,
            memory_root=memory_root,
            project_root=project_root,
            documents=documents,
            scopes=scopes,
            policy_paths=policy_paths,
            project_paths=project_paths,
            db_fingerprint=db_fingerprint,
            ref_aliases=ref_aliases,
            expected_chunk_needles=expected_chunk_needles,
            full_dump_text=full_dump_text,
            full_dump_chars=len(full_dump_text),
        )
    except BaseException:
        storage.db.close()
        raise
