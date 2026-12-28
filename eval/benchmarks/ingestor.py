"""多基准真实 L0→L1→L2/L3 装配与提炼器（支持版本化磁盘缓存与零网络离线模式）。

职责：
1. 将 PersonaMem / LoCoMo / LongMemEval 的原始多会话时间戳对话忠实写入 EthBot SQLite（sessions/turns/messages）；
2. 调用 EthBot 生产级 MemoryExtractor + MemoryBatchReviewer（或离线确定性提炼器）从 L0 提炼 L1/L3 记忆卡片，
   并按生产同款 slot_key 冲突覆写规则写入 memory_cards（旧卡标为 superseded 保留演化链）；
3. 按提炼器代码/Prompt 指纹与会话内容哈希在 `eval/.cache/extracted_cards/` 做版本化缓存，
   确保超参数实验与复测零重复开销，一旦升级提炼器即自动失效重提。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.core.memory.memory_batch_reviewer import MemoryBatchReviewer
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.memory_extractor import MemoryExtractor
from agent.core.memory.memory_validator import MemoryValidator
from agent.core.model.request_context import model_session
from agent.core.storage.sqlite.execution_store import insert_message, insert_turn
from agent.core.storage.sqlite.memory_store import put_user_memory, query_user_memories
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.storage.sqlite.session_store import SqliteSessionStore
from agent.types.conversation import Message, Session
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.memory.extractor import MemoryExtractionConfig
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord
from agent.types.prompt import PromptConfig

logger = logging.getLogger(__name__)

EXTRACT_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "extracted_cards"

_LOCOMO_DT_RE = re.compile(
    r"(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s*(\d{4})",
    re.IGNORECASE,
)
_LME_DT_RE = re.compile(
    r"(\d{4})/(\d{2})/(\d{2})\s*(?:\([^)]*\))?\s*(\d{2}):(\d{2})"
)
_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def parse_benchmark_timestamp_ms(raw: str, *, fallback_index: int = 0) -> int:
    """将 LoCoMo / LongMemEval / ISO 日期文本稳定解析为 UTC 毫秒时间戳。"""
    text = (raw or "").strip()
    if text:
        m = _LOCOMO_DT_RE.search(text)
        if m:
            hour = int(m.group(1))
            minute = int(m.group(2))
            ampm = m.group(3).lower()
            day = int(m.group(4))
            month = _MONTHS.get(m.group(5).lower(), 1)
            year = int(m.group(6))
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            dt = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)

        m2 = _LME_DT_RE.search(text)
        if m2:
            dt = datetime(
                int(m2.group(1)),
                int(m2.group(2)),
                int(m2.group(3)),
                int(m2.group(4)),
                int(m2.group(5)),
                tzinfo=timezone.utc,
            )
            return int(dt.timestamp() * 1000)

        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return int(parsed.timestamp() * 1000)
        except ValueError:
            pass

    base = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=fallback_index)
    return int(base.timestamp() * 1000)


def format_utc_date(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def compute_extractor_fingerprint(model_name: str, *, offline: bool) -> str:
    """计算当前生产提炼 Prompt、校验器与模型名的内容指纹，用于缓存自动失效。"""
    if offline:
        return "offline-heuristic-v1"
    prompt_text = PromptConfig().memory_extraction_prompt
    validator_ver = MemoryValidator.version
    extractor_ver = MemoryExtractor.version
    # 一并纳入 MemoryExtractor/MemoryBatchReviewer 源码摘要，确保代码升级自动刷新提炼缓存
    ext_src = inspect.getsource(MemoryExtractor.extract_batch)
    rev_src = inspect.getsource(MemoryBatchReviewer.review_batch)
    raw = f"{model_name}|{extractor_ver}|{validator_ver}|{prompt_text}|{ext_src}|{rev_src}"
    return f"ethbot-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


@dataclass(frozen=True)
class RawTurnUnit:
    """标准化的一轮对话输入，用于统一写入 SQLite L0 与送入 MemoryExtractor。"""

    turn_id: str
    user_message_id: str
    user_text: str
    occurred_at_ms: int
    author_id: str
    assistant_messages: tuple[tuple[str, str], ...] = ()  # ((message_id, text), ...)
    date_label: str = ""
    causal_index: int = 0


@dataclass(frozen=True)
class RawSessionUnit:
    """标准化的一个历史会话单元。"""

    session_id: str
    date_label: str
    started_at_ms: int
    turns: tuple[RawTurnUnit, ...]


def write_sessions_to_sqlite(
    storage: RuntimeStorage,
    scope: IdentityScope,
    sessions: list[RawSessionUnit],
) -> tuple[list[Session], dict[str, list[TurnRecord]]]:
    """将标准化 L0 会话与消息忠实写入 SQLite，并返回内存 Session 与 TurnRecord 映射。"""
    built_sessions: list[Session] = []
    turns_by_session: dict[str, list[TurnRecord]] = {}

    with storage.db.write() as conn:
        for s_unit in sessions:
            if not s_unit.turns:
                continue
            finished_ms = max(t.occurred_at_ms for t in s_unit.turns) + 1000
            session = Session(
                session_id=s_unit.session_id,
                session_key=f"bench:{s_unit.session_id}",
                scope_key=scope.storage_key,
                organization_id=scope.organization_id,
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                project_id=scope.project_id,
                channel="benchmark",
                author_id=scope.user_id or "user",
                status="completed",
                created_at=s_unit.started_at_ms,
                updated_at=finished_ms,
                last_active_at=finished_ms,
            )
            SqliteSessionStore._upsert_session(conn, session, scope)

            seq = 0
            turn_records: list[TurnRecord] = []
            for turn_idx, t_unit in enumerate(s_unit.turns):
                turn_rec = TurnRecord(
                    turn_id=t_unit.turn_id,
                    session_id=session.session_id,
                    sequence_no=turn_idx,
                    status="completed",
                    started_at=t_unit.occurred_at_ms,
                    finished_at=t_unit.occurred_at_ms + 500,
                    memory_pending=False,
                    user_message_id=t_unit.user_message_id,
                )
                insert_turn(conn, turn_rec, scope_key=scope.storage_key)
                conn.execute("UPDATE turns SET memory_pending=0 WHERE turn_id=?", (turn_rec.turn_id,))
                turn_records.append(turn_rec)

                user_msg = Message(
                    message_id=t_unit.user_message_id,
                    session_id=session.session_id,
                    turn_id=t_unit.turn_id,
                    seq_id=seq,
                    role="user",
                    author_id=t_unit.author_id,
                    status="completed",
                    content_text=t_unit.user_text,
                    created_at=t_unit.occurred_at_ms,
                )
                insert_message(conn, user_msg)
                session.messages.append(user_msg)
                seq += 1

                for a_offset, (a_mid, a_text) in enumerate(t_unit.assistant_messages, start=1):
                    asst_msg = Message(
                        message_id=a_mid,
                        session_id=session.session_id,
                        turn_id=t_unit.turn_id,
                        seq_id=seq,
                        role="assistant",
                        author_id="",
                        status="completed",
                        content_text=a_text,
                        created_at=t_unit.occurred_at_ms + a_offset * 100,
                    )
                    insert_message(conn, asst_msg)
                    session.messages.append(asst_msg)
                    seq += 1

            built_sessions.append(session)
            turns_by_session[session.session_id] = turn_records

    return built_sessions, turns_by_session


def _offline_extract_session(
    scope: IdentityScope,
    session_unit: RawSessionUnit,
) -> dict[str, Any]:
    """离线零网络模式下的轻量确定性 L0→L1 提炼器（仅用于 CI 冒烟测试）。"""
    cards: list[dict[str, Any]] = []
    for idx, t in enumerate(session_unit.turns):
        text = t.user_text.strip()
        if not text:
            continue
        snippet = text[:260]
        kind = "profile" if (idx == 0 and "Current user persona:" in text) else "ongoing_fact"
        subj = "user" if kind == "profile" else (t.author_id or "user")
        attr = f"turn_{session_unit.session_id}_{idx}"
        content_text = f"[{t.date_label}] {snippet}" if t.date_label else snippet
        payload = {"subject": subj, "attribute": attr, "content": content_text}
        words = [w for w in re.findall(r"[A-Za-z0-9_'-]{4,}", snippet)][:6] or ["memory"]
        cards.append(
            {
                "card_id": f"off_{hashlib.sha1(f'{session_unit.session_id}:{t.turn_id}'.encode()).hexdigest()[:12]}",
                "kind": kind,
                "slot_key": make_slot_key(UserCardKind(kind), subj, attr),
                "payload": payload,
                "keywords": list(dict.fromkeys(words)),
                "source_refs": [{"source_type": "message", "source_id": t.user_message_id}],
                "updated_at_ms": t.occurred_at_ms,
            }
        )
    return {"cards": cards, "proposed": len(cards), "accepted": len(cards), "rejected": []}


def _extract_single_session_live(
    *,
    storage_dir: Path,
    scope: IdentityScope,
    session_unit: RawSessionUnit,
    llm_model,
    batch_size: int = 8,
) -> dict[str, Any]:
    """在隔离临时库上用 EthBot 生产级 MemoryExtractor + MemoryBatchReviewer 提炼单个会话。"""
    tmp_db = storage_dir / f"ext_{hashlib.sha1(session_unit.session_id.encode()).hexdigest()[:10]}.db"
    tmp_storage = RuntimeStorage(tmp_db)
    try:
        sessions, turns_map = write_sessions_to_sqlite(tmp_storage, scope, [session_unit])
        if not sessions:
            return {"cards": [], "proposed": 0, "accepted": 0, "rejected": []}
        session = sessions[0]
        turns = turns_map[session.session_id]

        extractor = MemoryExtractor(
            llm_model,
            tmp_storage.memory,
            config=MemoryExtractionConfig(),
        )
        reviewer = MemoryBatchReviewer(extractor, validator=MemoryValidator())

        accepted_cards: list[dict[str, Any]] = []
        rejected_codes: list[str] = []
        proposed_total = 0

        turn_time_map = {t.turn_id: t.started_at for t in turns}
        msg_time_map = {m.message_id: m.created_at for m in session.messages}

        for start in range(0, len(turns), batch_size):
            chunk_turns = tuple(turns[start : start + batch_size])
            chunk_sessions = tuple(session for _ in chunk_turns)
            try:
                with model_session(f"bench-ext-{session.session_id}-{start}"):
                    result = reviewer.review_batch(chunk_turns, chunk_sessions)
            except Exception as exc:
                logger.warning("提炼会话失败 session=%s start=%d err=%s", session.session_id, start, exc)
                rejected_codes.append(f"extract_error:{type(exc).__name__}")
                continue

            proposed_total += len(result.candidates)
            for cand in result.candidates:
                if not cand.accepted or cand.user_item is None:
                    rejected_codes.extend(cand.validation_codes or ("rejected",))
                    continue
                item = cand.user_item
                # 计算该卡最早/最晚来源消息时间戳作为卡片更新时间（确保因果排序）
                src_times = [
                    msg_time_map[ref.source_id]
                    for ref in item.source_refs
                    if ref.source_type == "message" and ref.source_id in msg_time_map
                ]
                ts_ms = max(src_times) if src_times else turn_time_map[chunk_turns[-1].turn_id]
                # 同步写入临时库供后续同会话批次查重/更新（同 slot_key 旧 active 卡先标为 superseded）
                with tmp_storage.db.write() as conn:
                    ts_dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
                    if item.slot_key:
                        for prev_slot in query_user_memories(
                            conn,
                            "scope_key=? AND slot_key=? AND status='active' AND card_id!=?",
                            (item.scope_key, item.slot_key, item.card_id),
                        ):
                            put_user_memory(
                                conn,
                                prev_slot.model_copy(update={"status": UserCardStatus.SUPERSEDED}),
                                expected_revision=prev_slot.revision,
                                now=prev_slot.updated_at or ts_dt,
                            )
                    prev_tmp = query_user_memories(conn, "card_id=?", (item.card_id,))
                    exp_rev = prev_tmp[0].revision if prev_tmp else 0
                    put_user_memory(
                        conn,
                        item,
                        expected_revision=exp_rev,
                        now=ts_dt,
                    )
                accepted_cards.append(
                    {
                        "card_id": item.card_id,
                        "kind": item.kind.value,
                        "slot_key": item.slot_key,
                        "payload": dict(item.payload),
                        "keywords": list(item.keywords),
                        "source_refs": [
                            {"source_type": r.source_type, "source_id": r.source_id}
                            for r in item.source_refs
                        ],
                        "updated_at_ms": ts_ms,
                    }
                )
        return {
            "cards": accepted_cards,
            "proposed": proposed_total,
            "accepted": len(accepted_cards),
            "rejected": rejected_codes,
        }
    finally:
        tmp_storage.db.close()
        for p in (tmp_db, tmp_db.with_name(tmp_db.name + "-wal"), tmp_db.with_name(tmp_db.name + "-shm")):
            if p.exists():
                p.unlink()


def extract_and_commit_sessions(
    *,
    storage: RuntimeStorage,
    scope: IdentityScope,
    sessions: list[RawSessionUnit],
    llm_model=None,
    model_name: str = "deepseek-v4.1-flash",
    offline: bool = False,
    cache_dir: Path | None = EXTRACT_CACHE_DIR,
    max_workers: int = 6,
    tmp_work_dir: Path,
) -> dict[str, Any]:
    """并发提炼全部 L0 会话并按时间顺序将 L1/L3 卡片提交入库（含跨会话 slot_key superseded 演化链）。"""
    fp = compute_extractor_fingerprint(model_name, offline=offline)
    effective_cache = (cache_dir / fp) if (cache_dir is not None and not offline) else None
    if effective_cache is not None:
        effective_cache.mkdir(parents=True, exist_ok=True)

    # 先将所有原始 L0 会话写入目标 SQLite
    write_sessions_to_sqlite(storage, scope, sessions)

    # 按会话哈希命中缓存或并发调用提炼器
    session_hashes: list[str] = []
    cached_results: dict[int, dict[str, Any]] = {}
    missing_indices: list[int] = []

    for idx, s_unit in enumerate(sessions):
        sig_payload = json.dumps(
            {
                "session_id": s_unit.session_id,
                "date_label": s_unit.date_label,
                "turns": [
                    {
                        "turn_id": t.turn_id,
                        "uid": t.user_message_id,
                        "u": t.user_text,
                        "ts": t.occurred_at_ms,
                        "a": list(t.assistant_messages),
                    }
                    for t in s_unit.turns
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        h = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
        session_hashes.append(h)
        if effective_cache is not None:
            cfile = effective_cache / f"{h}.json"
            if cfile.is_file():
                try:
                    cached_results[idx] = json.loads(cfile.read_text(encoding="utf-8"))
                    continue
                except (OSError, json.JSONDecodeError):
                    pass
        missing_indices.append(idx)

    if missing_indices:
        if offline or llm_model is None:
            for idx in missing_indices:
                cached_results[idx] = _offline_extract_session(scope, sessions[idx])
        else:
            ext_tmp = tmp_work_dir / "ext_scratch"
            ext_tmp.mkdir(parents=True, exist_ok=True)

            def _worker(idx: int) -> tuple[int, dict[str, Any]]:
                res = _extract_single_session_live(
                    storage_dir=ext_tmp,
                    scope=scope,
                    session_unit=sessions[idx],
                    llm_model=llm_model,
                )
                if effective_cache is not None:
                    (effective_cache / f"{session_hashes[idx]}.json").write_text(
                        json.dumps(res, ensure_ascii=False),
                        encoding="utf-8",
                    )
                return idx, res

            with ThreadPoolExecutor(max_workers=min(max_workers, len(missing_indices))) as pool:
                for idx, res in pool.map(_worker, missing_indices):
                    cached_results[idx] = res

    # 按时间顺序将所有提炼卡片写入目标库，同 slot_key 旧卡标为 superseded（保留完整演化历史）
    total_proposed = 0
    total_accepted = 0
    total_superseded = 0
    rejection_counts: dict[str, int] = {}
    used_ids: set[str] = set()

    with storage.db.write() as conn:
        active_by_slot: dict[str, UserMemoryItem] = {}
        for existing in query_user_memories(conn, "scope_key=? AND status='active'", (scope.storage_key,)):
            if existing.slot_key:
                active_by_slot[existing.slot_key] = existing
            used_ids.add(existing.card_id)

        for idx in range(len(sessions)):
            res = cached_results.get(idx, {})
            total_proposed += int(res.get("proposed", 0))
            for code in res.get("rejected", ()):
                rejection_counts[code] = rejection_counts.get(code, 0) + 1

            for raw_card in res.get("cards", ()):
                cid = str(raw_card["card_id"])
                if cid in used_ids:
                    cid = f"{cid}_{idx}"
                used_ids.add(cid)
                kind = UserCardKind(raw_card["kind"])
                slot_key = raw_card.get("slot_key")
                ts_ms = int(raw_card.get("updated_at_ms") or sessions[idx].started_at_ms)
                updated_dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
                source_refs = tuple(
                    CardSourceRefItem(source_type=r["source_type"], source_id=r["source_id"])
                    for r in raw_card.get("source_refs", ())
                )
                if not source_refs:
                    continue

                prev = active_by_slot.get(slot_key) if slot_key else None
                revision = 1
                if prev is not None:
                    # 同一 slot_key 出现更新时，旧卡转为 superseded，保留演化记录
                    if prev.payload.get("content") == raw_card["payload"].get("content"):
                        continue
                    superseded_prev = prev.model_copy(update={"status": UserCardStatus.SUPERSEDED})
                    put_user_memory(
                        conn,
                        superseded_prev,
                        expected_revision=prev.revision,
                        now=prev.updated_at or updated_dt,
                    )
                    revision = prev.revision + 1
                    total_superseded += 1

                item = UserMemoryItem(
                    card_id=cid,
                    scope_key=scope.storage_key,
                    kind=kind,
                    status=UserCardStatus.ACTIVE,
                    revision=revision,
                    slot_key=slot_key,
                    payload=dict(raw_card["payload"]),
                    keywords=tuple(raw_card.get("keywords") or ("memory",)),
                    source_refs=source_refs,
                    updated_at=updated_dt,
                )
                item = put_user_memory(conn, item, now=updated_dt)
                if slot_key:
                    active_by_slot[slot_key] = item
                total_accepted += 1

    return {
        "extractor_fingerprint": fp,
        "sessions_ingested": len(sessions),
        "cards_proposed": total_proposed,
        "cards_committed": total_accepted,
        "cards_superseded": total_superseded,
        "rejection_counts": rejection_counts,
    }


def ensure_scope_embeddings(
    storage: RuntimeStorage,
    scope: IdentityScope,
    embedding,
) -> int:
    """为指定 scope 内全部 active 记忆卡片补齐向量缓存（保持历史 updated_at 时间戳不被覆写）。"""
    if embedding is None:
        return 0
    with storage.db.read() as conn:
        orig_times = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT card_id, updated_at FROM memory_cards WHERE scope_key=?",
                (scope.storage_key,),
            ).fetchall()
        }
    batch_size = max(1, int(getattr(embedding, "batch_size", 16)))
    worker = MemoryEmbeddingWorker(
        storage,
        embedding=embedding,
        config=MemoryExperienceConfig(embedding_batch_size=batch_size, embedding_timeout_seconds=30.0),
    )
    total = 0
    for _ in range(200):
        res = worker.run_once(scope=scope)
        total += res.embedded
        if res.embedded == 0 or res.errors > 0 or res.skipped > 0:
            break
    if total > 0 and orig_times:
        with storage.db.write() as conn:
            conn.executemany(
                "UPDATE memory_cards SET updated_at=? WHERE card_id=? AND scope_key=?",
                [(ts, cid, scope.storage_key) for cid, ts in orig_times.items()],
            )
    return total
