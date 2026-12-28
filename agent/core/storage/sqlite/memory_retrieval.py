"""SQLite 记忆检索实现：分层召回（L0-L3）、结构化切片、实体保护改写、可审计过滤与透明融合。"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Callable, Iterable

from agent.core.memory.experience_rendering import (
    card_maturity,
    card_references,
    card_text,
    episodes_block,
    experience_entry,
    persona_block,
    preferences_block,
    scenes_block,
)
from agent.core.memory.memory_bm25 import MemoryBM25
from agent.core.memory.memory_chunker import MemoryChunker
from agent.core.memory.memory_embedding import cached_embedding, cosine_similarity
from agent.core.memory.memory_query_rewriter import MemoryQueryRewriter
from agent.core.memory.memory_reranker import MemoryReranker, PassThroughReranker
from agent.core.memory.retrieval_terms import (
    _allowed_document_scopes,
    _contains,
    _entity_match,
    _evidence_refs,
    _excerpt,
    _terms,
    _timestamp,
)
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.types.memory.categories import UserCardKind
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.document import MemoryManualError
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.memory.items import UserMemoryItem
from agent.types.memory.layers import MemoryLayer
from agent.types.memory.pipeline import (
    MemoryChunkItem,
    MemoryFilterDecisionItem,
    MemoryFusionBreakdownItem,
    MemoryQueryRewriteItem,
    MemoryRetrievalTrace,
    MemorySceneItem,
)
from agent.types.memory.retrieval import MemoryReadPage, MemoryRetrievalConfig, MemorySearchHit
from agent.types.memory.scope import IdentityScope, is_identity_scope, is_personal_scope
from agent.types.prompt import PromptConfig
from .document_registry import DOCUMENT_LAYERS, DOCUMENT_TYPES
from .memory_jobs import SqliteMemoryJobs

logger = logging.getLogger(__name__)


class MemoryRetriever:
    """只读检索；每次操作都由调用方提供可信的 IdentityScope。"""

    def __init__(
        self,
        database,
        *,
        document_root: str | Path | None = None,
        allowed_document_paths: Iterable[str | Path] = (),
        documents: MarkdownDocuments | None = None,
        now_ms: Callable[[], int] | None = None,
        experience_config: MemoryExperienceConfig | None = None,
        memory_jobs=None,
        config: MemoryRetrievalConfig | None = None,
        context_config: MemoryContextConfig | None = None,
        embedding=None,
        rewrite_model=None,
        query_rewriter: MemoryQueryRewriter | None = None,
        reranker: MemoryReranker | None = None,
        chunker: MemoryChunker | None = None,
    ) -> None:
        self.config = config or MemoryRetrievalConfig()
        self.context_config = context_config or MemoryContextConfig()
        self._index = MemoryBM25(config=self.config)
        self._chunker = chunker or MemoryChunker(
            max_chars=self.config.chunk_max_chars,
            overlap_chars=self.config.chunk_overlap_chars,
        )
        self._rewriter = query_rewriter or MemoryQueryRewriter(
            mode=self.config.rewrite_mode,
            model=rewrite_model,
            config=self.config,
        )
        self._reranker: MemoryReranker = reranker or PassThroughReranker()
        self._embedding = embedding
        self._query_vec_cache: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()
        self._query_vec_lock = threading.RLock()
        self.db = database
        self._clock = now_ms
        self._jobs = memory_jobs or SqliteMemoryJobs(database, config=experience_config)
        self._experience_config = experience_config or MemoryExperienceConfig()
        self.document_root = Path(document_root).resolve() if document_root else None
        self.allowed_document_paths = frozenset(Path(path).resolve() for path in allowed_document_paths)
        self._documents = documents or MarkdownDocuments(
            self.document_root or Path.cwd(),
            database,
            policy_paths=self.allowed_document_paths,
            project_paths=self.allowed_document_paths,
        )

    def pinned_profiles(
        self,
        scope: IdentityScope,
        *,
        limit: int | None = None,
        max_chars: int | None = None,
        note: str | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        """选择当前个人身份下的 L3 核心用户画像（仅 active 且 subject 为 user/assistant）。"""
        self._require_scope(scope)
        limit = self.context_config.pinned_profile_limit if limit is None else limit
        max_chars = self.context_config.pinned_profile_max_chars if max_chars is None else max_chars
        if not is_personal_scope(scope) or limit <= 0 or max_chars <= 0:
            return ()
        from .memory_store import query_user_memories
        from agent.core.prompt.renderers import render_card_compact

        where = (
            "scope_key=? AND kind='profile' AND status='active' "
            "AND json_extract(payload_json, '$.subject') IN ('user', 'assistant') "
            "ORDER BY updated_at DESC, card_id ASC"
        )
        with self.db.read() as conn:
            candidates = query_user_memories(conn, where, (scope.storage_key,))
        block_note = PromptConfig().memory_persona_note if note is None else note
        selected_hits: list[MemorySearchHit] = []
        rendered_entries: list[str] = []
        for card in candidates:
            if len(selected_hits) >= limit:
                break
            content = render_card_compact(card)
            reason = "L3常驻用户画像"
            entry_text = experience_entry("card:" + card.card_id, reason, content)
            trial_block = persona_block([*rendered_entries, entry_text], note=block_note)
            if len(trial_block) > max_chars:
                continue
            rendered_entries.append(entry_text)
            selected_hits.append(
                self._card_hit(card, score=1.0, query="", content=content, reason=reason)
            )
        return tuple(selected_hits)

    def pinned_preferences(
        self,
        scope: IdentityScope,
        *,
        limit: int | None = None,
        max_chars: int | None = None,
        note: str | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        """选择当前个人身份下的全局稳定偏好与演化轨迹（仅 active 且 subject 为 user/assistant）。"""
        self._require_scope(scope)
        limit = self.context_config.pinned_preference_limit if limit is None else limit
        max_chars = self.context_config.pinned_preference_max_chars if max_chars is None else max_chars
        if not is_personal_scope(scope) or limit <= 0 or max_chars <= 0:
            return ()
        from .memory_store import query_user_memories
        from agent.core.prompt.renderers import render_card_compact

        where = (
            "scope_key=? AND kind='stable_preference' AND status='active' "
            "AND json_extract(payload_json, '$.subject') IN ('user', 'assistant') "
            "ORDER BY updated_at DESC, card_id ASC"
        )
        sup_where = (
            "scope_key=? AND kind='stable_preference' AND status='superseded' "
            "ORDER BY updated_at ASC, card_id ASC"
        )
        with self.db.read() as conn:
            candidates = query_user_memories(conn, where, (scope.storage_key,))
            superseded_prefs = query_user_memories(conn, sup_where, (scope.storage_key,))
        sup_by_slot: dict[str, list[str]] = {}
        for old_card in superseded_prefs:
            if old_card.slot_key:
                sup_by_slot.setdefault(old_card.slot_key, []).append(card_text(old_card))

        block_note = PromptConfig().memory_preferences_note if note is None else note
        selected_hits: list[MemorySearchHit] = []
        rendered_entries: list[str] = []
        for card in candidates:
            if len(selected_hits) >= limit:
                break
            evo = tuple(sup_by_slot.get(card.slot_key or "", ()))
            content = render_card_compact(card, superseded_contents=evo)
            reason = "常驻全局偏好"
            entry_text = experience_entry("card:" + card.card_id, reason, content)
            trial_block = preferences_block([*rendered_entries, entry_text], note=block_note)
            if len(trial_block) > max_chars:
                continue
            rendered_entries.append(entry_text)
            selected_hits.append(
                self._card_hit(card, score=1.0, query="", content=content, reason=reason)
            )
        return tuple(selected_hits)

    def scene_index(
        self,
        scope: IdentityScope,
        *,
        limit: int | None = None,
        max_chars: int | None = None,
        note: str | None = None,
    ) -> tuple[MemorySceneItem, ...]:
        """按项目/人物/话题实时聚合 L2 紧凑目录与演化摘要，零异步漂移且严格受预算约束。"""
        self._require_scope(scope)
        limit = self.context_config.scene_index_limit if limit is None else limit
        max_chars = self.context_config.scene_index_max_chars if max_chars is None else max_chars
        if not is_personal_scope(scope) or limit <= 0 or max_chars <= 0:
            return ()
        from .memory_store import query_user_memories

        where = (
            "scope_key=? AND status IN ('active', 'superseded') "
            "ORDER BY updated_at DESC, card_id ASC"
        )
        with self.db.read() as conn:
            all_cards = query_user_memories(conn, where, (scope.storage_key,))

        active_cards = [c for c in all_cards if c.status.value == "active"]
        superseded_cards = [c for c in all_cards if c.status.value == "superseded"]

        grouped: dict[str, list[UserMemoryItem]] = {}
        superseded_by_subject: dict[str, list[UserMemoryItem]] = {}
        for card in active_cards:
            if card.kind not in (UserCardKind.ONGOING_FACT, UserCardKind.REUSABLE_EXPERIENCE):
                continue
            subject = str(card.payload.get("subject") or "").strip()
            if not subject or subject in {"user", "assistant"}:
                continue
            grouped.setdefault(subject, []).append(card)
        for card in superseded_cards:
            subject = str(card.payload.get("subject") or "").strip()
            if subject:
                superseded_by_subject.setdefault(subject, []).append(card)

        # 纯个人场景（无独立项目/第三方实体时）按用户主题域聚合成 L2 个人场景索引
        if not grouped and active_cards:
            user_facts = [
                c
                for c in active_cards
                if c.kind in (UserCardKind.ONGOING_FACT, UserCardKind.STABLE_PREFERENCE)
                and str(c.payload.get("subject") or "").strip() in {"user", "assistant", ""}
            ]
            for card in user_facts:
                attr = str(card.payload.get("attribute") or "").strip()
                domain = attr.split("_", 1)[0] if "_" in attr else (attr or "general")
                grouped.setdefault(domain, []).append(card)

        if not grouped:
            return ()

        # 按最新活跃时间与卡片热度降序构建 L2 场景条目
        ordered_subjects = sorted(
            grouped.keys(),
            key=lambda s: (
                -max((_timestamp(c.updated_at) for c in grouped[s]), default=0.0),
                -len(grouped[s]),
                s,
            ),
        )
        block_note = PromptConfig().memory_scenes_note if note is None else note
        selected_scenes: list[MemorySceneItem] = []
        rendered_lines: list[str] = []
        for subject in ordered_subjects:
            if len(selected_scenes) >= limit:
                break
            items = grouped[subject]
            fact_items = [c for c in items if c.kind is not UserCardKind.REUSABLE_EXPERIENCE]
            exp_items = [c for c in items if c.kind is UserCardKind.REUSABLE_EXPERIENCE]
            sup_items = superseded_by_subject.get(subject, [])
            topics: list[str] = []
            for card in items:
                topic = str(card.payload.get("attribute") or "").strip()
                if not topic and card.keywords:
                    topic = card.keywords[0]
                if topic and topic not in topics:
                    topics.append(topic)
                if len(topics) >= 5:
                    break
            summary = "涵盖 " + "、".join(topics) if topics else "场景相关记忆"
            evo_note = f"演化：含 {len(sup_items)} 条历史更替" if sup_items else ""
            latest_ts = max(
                (c.updated_at for c in items if c.updated_at is not None),
                default=None,
            )
            scene = MemorySceneItem(
                scene_id=f"scene:{subject.casefold()}",
                subject=subject,
                fact_count=len(fact_items),
                experience_count=len(exp_items),
                superseded_count=len(sup_items),
                summary=summary[:90],
                evolution_note=evo_note,
                card_ids=tuple(c.card_id for c in items[:6]),
                updated_at=latest_ts,
            )
            line = scene.render()
            trial_block = scenes_block([*rendered_lines, line], note=block_note)
            if len(trial_block) > max_chars:
                continue
            rendered_lines.append(line)
            selected_scenes.append(scene)
        return tuple(selected_scenes)

    def chunks_for_ref(self, scope: IdentityScope, reference: str) -> tuple[MemoryChunkItem, ...]:
        """按引用返回当前记忆版本下的结构化切片列表，供评测阶段 2 与检索复用。"""
        self._require_scope(scope)
        ref = reference.strip()
        prefix, sep, identity = ref.partition(":")
        if not sep or not identity:
            return ()
        if prefix == "card":
            from .memory_store import read_user_memory
            with self.db.read() as conn:
                item = read_user_memory(conn, identity, scope_key=scope.storage_key)
            if item is None or item.status.value not in ("active", "disabled"):
                return ()
            return (self._chunker.chunk_card(item),)
        if prefix == "document":
            row = self._document(scope, identity)
            if not row:
                return ()
            content = self._registered_content(scope, row[1], row[2], row[3])
            if content is None:
                return ()
            return self._chunker.chunk_markdown(ref, content, title=Path(row[2]).name)
        if prefix == "message":
            with self.db.read() as conn:
                row = conn.execute(
                    "SELECT m.role, m.content_text FROM messages m "
                    "JOIN sessions s ON s.session_id=m.session_id "
                    "WHERE m.message_id=? AND s.scope_key=? AND m.role IN ('user','assistant','tool')",
                    (identity, scope.storage_key),
                ).fetchone()
            if not row:
                return ()
            return self._chunker.chunk_text(ref, "message", row[1], heading_path=(str(row[0]),))
        if prefix == "tool":
            with self.db.read() as conn:
                row = conn.execute(
                    "SELECT c.tool_name, c.error_text, c.result_json FROM tool_calls c "
                    "JOIN sessions s ON s.session_id=c.session_id "
                    "WHERE c.tool_call_id=? AND s.scope_key=?",
                    (identity, scope.storage_key),
                ).fetchone()
            if not row:
                return ()
            content = self._tool_content(row[1], row[2])
            return self._chunker.chunk_text(ref, "tool", content, heading_path=(str(row[0]),))
        return ()

    def recall(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int | None = None,
        exclude_card_ids: Iterable[str] | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        limit = self.context_config.experience_limit if limit is None else limit
        return self._recall(scope, query, limit=limit, exclude_card_ids=exclude_card_ids)[0]

    def explain_recall(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int | None = None,
        exclude_card_ids: Iterable[str] | None = None,
    ) -> dict:
        """只读返回同一正式召回路径的计分与排除原因，不创建曝光或修改计数。"""
        limit = self.context_config.experience_limit if limit is None else limit
        trace = self.trace_recall(scope, query, limit=limit, exclude_card_ids=exclude_card_ids)
        return {
            "query": query,
            "rewritten_query": trace.rewrite.rewritten_query,
            "requested_k": limit,
            "actual_k": len(trace.hits),
            "effective_limit": max(limit, 0),
            "fusion_method": trace.fusion_method,
            "fusion_params": dict(trace.fusion_params),
            "rerank_mode": trace.rerank_mode,
            "selected_ids": [hit.card_id for hit in trace.hits],
            "candidates": list(trace.candidates),
        }

    def trace_recall(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int | None = None,
        exclude_card_ids: Iterable[str] | None = None,
    ) -> MemoryRetrievalTrace:
        """返回自动召回链路的完整 8 阶段追踪对象（改写、过滤、双路、融合、重排与筛选）。"""
        limit = self.context_config.experience_limit if limit is None else limit
        hits, candidates, trace = self._recall(
            scope, query, limit=limit, exclude_card_ids=exclude_card_ids
        )
        del hits, candidates
        return trace

    def recall_with_trace(self, scope, query, *, limit=None, exclude_card_ids=None):
        limit = self.context_config.experience_limit if limit is None else limit
        hits, candidates, trace = self._recall(
            scope, query, limit=limit, exclude_card_ids=exclude_card_ids
        )
        return hits, candidates, trace.rewrite.lexical_terms or _terms(query, config=self.config)

    def _embed_queries(self, texts: list[str]) -> list[tuple[float, ...] | None]:
        """带进程内线程安全 LRU 缓存的分批查询向量计算，防止大批量超限并减少远程延迟。"""
        if self._embedding is None or not texts:
            return [None for _ in texts]
        model_name = str(getattr(self._embedding, "model", "") or "")
        results: list[tuple[float, ...] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        if self.config.query_embedding_cache_size > 0 and model_name:
            with self._query_vec_lock:
                for idx, text in enumerate(texts):
                    key = (model_name, text)
                    cached = self._query_vec_cache.get(key)
                    if cached is not None:
                        self._query_vec_cache.move_to_end(key)
                        results[idx] = cached
                    else:
                        missing_indices.append(idx)
                        missing_texts.append(text)
        else:
            missing_indices = list(range(len(texts)))
            missing_texts = list(texts)

        if missing_texts:
            batch_size = max(1, int(getattr(self._embedding, "batch_size", 16) or 16))
            for start in range(0, len(missing_texts), batch_size):
                chunk_texts = missing_texts[start : start + batch_size]
                chunk_indices = missing_indices[start : start + batch_size]
                try:
                    vectors = self._embedding.embed_batch(chunk_texts)
                    if len(vectors) == len(chunk_texts):
                        for idx, text, vec in zip(chunk_indices, chunk_texts, vectors):
                            vec_tuple = tuple(float(v) for v in vec)
                            results[idx] = vec_tuple
                            if self.config.query_embedding_cache_size > 0 and model_name:
                                with self._query_vec_lock:
                                    self._query_vec_cache[(model_name, text)] = vec_tuple
                                    if len(self._query_vec_cache) > self.config.query_embedding_cache_size:
                                        self._query_vec_cache.popitem(last=False)
                except Exception:
                    logger.warning("在线查询向量计算失败，已平滑降级纯 BM25")
                    break
        return results

    def _filter_cards(
        self,
        all_cards: list[UserMemoryItem],
        query: str,
        *,
        rewrite: MemoryQueryRewriteItem,
        excluded_ids: set[str],
        allow_disabled: bool = False,
        allow_superseded: bool = False,
    ) -> tuple[list[UserMemoryItem], dict[str, MemoryFilterDecisionItem], set[str]]:
        """阶段 4：显式可审计过滤链（状态、演化放行、常驻去重、单/跨项目精细主体路由）。"""
        def _status_allowed(status_val: str) -> bool:
            if status_val == "active":
                return True
            if allow_disabled and status_val == "disabled":
                return True
            if allow_superseded and status_val == "superseded":
                return True
            return False

        active_pool = [
            c
            for c in all_cards
            if _status_allowed(c.status.value)
            and c.card_id not in excluded_ids
        ]

        # 识别 query 中显式提及的项目/实体主体集合（单主体严格隔离，多主体对比放行所涉主体）。
        requested_subjects: set[str] = set()
        for subject in rewrite.mentioned_subjects:
            if subject and subject not in {"user", "assistant"}:
                requested_subjects.add(subject)
        for card in active_pool:
            if _entity_match(card, query):
                subject = card.payload.get("subject")
                if subject and subject not in {"user", "assistant"}:
                    requested_subjects.add(subject)

        allowed: list[UserMemoryItem] = []
        decisions: dict[str, MemoryFilterDecisionItem] = {}

        for card in all_cards:
            ref = f"card:{card.card_id}"
            status_ok = _status_allowed(card.status.value)
            pinned_ok = card.card_id not in excluded_ids
            subject = card.payload.get("subject")
            subject_ok = True
            if requested_subjects:
                # 若明确点名 1 个或多个项目/人物（含跨项目对比 A 和 B），只保留被点名主体与全局卡；
                # 跨项目汇总且未点名具体主体时 requested_subjects 为空，自动放行全部主体。
                subject_ok = (
                    not subject
                    or subject in requested_subjects
                    or subject in {"user", "assistant"}
                )

            reason: str | None = None
            if not status_ok:
                reason = "recall_disabled" if card.status.value == "disabled" else f"status_{card.status.value}"
            elif not pinned_ok:
                reason = "pinned"
            elif not subject_ok:
                reason = f"subject_filtered(requested={','.join(sorted(requested_subjects))})"

            passed = reason is None
            decisions[card.card_id] = MemoryFilterDecisionItem(
                reference=ref,
                card_id=card.card_id,
                passed=passed,
                reason=reason,
                checks={
                    "status_active": status_ok,
                    "not_pinned": pinned_ok,
                    "subject_allowed": subject_ok,
                },
            )
            if passed:
                allowed.append(card)
        return allowed, decisions, requested_subjects

    def _rank_hybrid(
        self,
        cards,
        query: str,
        *,
        candidate_limit: int | None = None,
        rewrite: MemoryQueryRewriteItem | None = None,
        already_filtered: bool = False,
    ) -> tuple[list[tuple[UserMemoryItem, dict]], dict[str, float]]:
        """共享 BM25 + Embedding 可调权融合排序；无合格向量或失败时平滑降级完整 BM25。"""
        if not cards or not query.strip():
            return [], {}

        cards_list = list(cards)
        known_subjects = tuple(
            sorted(
                {
                    str(c.payload.get("subject"))
                    for c in cards_list
                    if c.payload.get("subject") and c.payload.get("subject") not in {"user", "assistant"}
                }
            )
        )
        effective_rewrite = rewrite or self._rewriter.rewrite(query, known_subjects=known_subjects)

        if already_filtered:
            allowed = cards_list
        else:
            allowed, _, _ = self._filter_cards(
                cards_list,
                query,
                rewrite=effective_rewrite,
                excluded_ids=set(),
                allow_disabled=True,
                allow_superseded=effective_rewrite.query_intent in {"evolution", "temporal"},
            )
        if not allowed:
            return [], {}

        # Stage 5a: BM25 召回（纯相关性排序；若 Stage 4 已按显式主体过滤且仍有非主体检索词，剥离主体名避免同主体无关卡靠名字刷高 BM25）
        bm25_query = query
        requested_subjs = {
            s.casefold()
            for s in effective_rewrite.mentioned_subjects
            if s and s not in {"user", "assistant"}
        }
        if requested_subjs:
            stripped = query
            for subj in effective_rewrite.mentioned_subjects:
                if subj and subj not in {"user", "assistant"}:
                    stripped = re.sub(
                        r"(?<![A-Za-z0-9_])" + re.escape(subj) + r"(?![A-Za-z0-9_])",
                        " ",
                        stripped,
                        flags=re.IGNORECASE,
                    )
            if _terms(stripped, config=self.config):
                bm25_query = stripped

        extra_bm25_terms: list[str] = []
        if effective_rewrite.mode != "off":
            extra_bm25_terms.extend(effective_rewrite.lexical_terms)
            for sq in effective_rewrite.sub_queries[:3]:
                extra_bm25_terms.extend(_terms(sq, config=self.config))
        if requested_subjs and bm25_query != query:
            extra_bm25_terms = [t for t in extra_bm25_terms if t.casefold() not in requested_subjs]
        bm25_ranked = self._index.rank(
            allowed,
            bm25_query,
            extra_terms=tuple(dict.fromkeys(extra_bm25_terms)),
            apply_subject_filter=False,
            prioritize_entity=False,
        )
        bm25_top = bm25_ranked[:candidate_limit] if candidate_limit is not None else bm25_ranked
        bm25_map: dict[str, tuple[int, float]] = {
            card.card_id: (rank, float(score))
            for rank, (card, score) in enumerate(bm25_top, 1)
        }
        max_bm25 = max((score for _, score in bm25_top), default=0.0)

        # Stage 5b: 语义向量召回（支持原 query、改写语义句与多跳子查询多路取最大值）
        vec_map: dict[str, tuple[int, float]] = {}
        raw_vector_scores: dict[str, float] = {}
        if self._embedding is not None:
            model_name = getattr(self._embedding, "model", None)
            cached = [
                (card, vector)
                for card in allowed
                if model_name and (vector := cached_embedding(card, model_name)) is not None
            ]
            if cached:
                query_texts = [query]
                if effective_rewrite.mode != "off":
                    if (
                        effective_rewrite.semantic_query
                        and effective_rewrite.semantic_query.strip() != query.strip()
                    ):
                        query_texts.append(effective_rewrite.semantic_query.strip())
                    for sq in effective_rewrite.sub_queries[:3]:
                        sq_clean = sq.strip()
                        if sq_clean and sq_clean not in query_texts:
                            query_texts.append(sq_clean)
                query_vectors = [vec for vec in self._embed_queries(query_texts) if vec is not None]
                if query_vectors:
                    vec_hits: list[tuple[UserMemoryItem, float]] = []
                    for card, vector in cached:
                        sims = [
                            cosine_similarity(q_vec, vector)
                            for q_vec in query_vectors
                            if len(q_vec) == len(vector)
                        ]
                        if not sims:
                            continue
                        sim = max(sims)
                        raw_vector_scores[card.card_id] = sim
                        if sim >= self.config.vector_min_similarity:
                            vec_hits.append((card, sim))
                    vec_hits.sort(key=lambda pair: (-pair[1], pair[0].card_id))
                    vec_top = vec_hits[:candidate_limit] if candidate_limit is not None else vec_hits
                    vec_map = {
                        card.card_id: (rank, float(sim))
                        for rank, (card, sim) in enumerate(vec_top, 1)
                    }

        # Stage 6: 透明融合（意图自适应权重 + 保留完整参数、单路贡献分与名次）
        by_id = {card.card_id: card for card in allowed}
        merged_ids = set(bm25_map) | set(vec_map)
        use_hybrid = bool(vec_map)
        rrf_k = self.config.rrf_k
        if effective_rewrite.query_intent == "keyword":
            bm25_weight = max(self.config.bm25_weight, 1.3)
            vector_weight = min(self.config.vector_weight, 1.3)
        else:
            bm25_weight = self.config.bm25_weight
            vector_weight = self.config.vector_weight
        fusion_method = self.config.fusion_method if use_hybrid else "bm25_only"
        fusion_params = {
            "rrf_k": rrf_k,
            "rrf_candidate_limit": candidate_limit,
            "bm25_weight": bm25_weight,
            "vector_weight": vector_weight,
            "vector_min_similarity": self.config.vector_min_similarity,
            "entity_match_boost": self.config.entity_match_boost,
            "query_intent": effective_rewrite.query_intent,
        }

        ranked: list[tuple[UserMemoryItem, dict]] = []
        for card_id in merged_ids:
            card = by_id[card_id]
            bm25_entry = bm25_map.get(card_id)
            vec_entry = vec_map.get(card_id)
            bm25_rank = bm25_entry[0] if bm25_entry else None
            bm25_score = bm25_entry[1] if bm25_entry else 0.0
            vec_rank = vec_entry[0] if vec_entry else None
            vec_score = vec_entry[1] if vec_entry else raw_vector_scores.get(card_id)

            if use_hybrid and fusion_method == "weighted_score":
                bm25_norm = (bm25_score / max_bm25) if (bm25_rank is not None and max_bm25 > 0) else 0.0
                vec_norm = max(0.0, float(vec_score)) if vec_rank is not None and vec_score is not None else 0.0
                bm25_contrib = bm25_weight * bm25_norm
                vec_contrib = vector_weight * vec_norm
                raw_score = bm25_contrib + vec_contrib
            elif use_hybrid:
                bm25_contrib = (bm25_weight / (rrf_k + bm25_rank)) if bm25_rank is not None else 0.0
                vec_contrib = (vector_weight / (rrf_k + vec_rank)) if vec_rank is not None else 0.0
                raw_score = bm25_contrib + vec_contrib
            else:
                bm25_contrib = bm25_score
                vec_contrib = 0.0
                raw_score = bm25_score

            matched_entity = _entity_match(card, query)
            entity_boost = self.config.entity_match_boost if matched_entity else 0.0
            score = raw_score * (1.0 + entity_boost)

            if bm25_rank is not None and vec_rank is not None:
                mode = "hybrid"
            elif vec_rank is not None:
                mode = "vector"
            else:
                mode = "bm25"

            breakdown = MemoryFusionBreakdownItem(
                method=fusion_method,
                params=fusion_params,
                bm25_rank=bm25_rank,
                bm25_score=bm25_score,
                bm25_contribution=bm25_contrib,
                vector_rank=vec_rank,
                vector_score=vec_score,
                vector_contribution=vec_contrib,
                entity_boost=entity_boost,
                raw_score=raw_score,
                final_score=score,
            )
            ranked.append(
                (
                    card,
                    dict(
                        score=score,
                        raw_fusion_score=raw_score,
                        bm25_score=bm25_score,
                        bm25_rank=bm25_rank,
                        bm25_contribution=bm25_contrib,
                        vector_score=vec_score,
                        vector_rank=vec_rank,
                        vector_contribution=vec_contrib,
                        entity_boost=entity_boost,
                        retrieval_mode=mode,
                        matched_entity=matched_entity,
                        fusion_method=fusion_method,
                        fusion_breakdown=breakdown.model_dump(mode="json"),
                    ),
                )
            )
        ranked.sort(
            key=lambda pair: (
                -pair[1]["score"],
                -(pair[1]["vector_score"] if pair[1]["vector_score"] is not None else -1.0),
                -_timestamp(pair[0].updated_at),
                pair[0].card_id,
            )
        )
        return ranked, raw_vector_scores

    @staticmethod
    def _match_reason(mode: str, matched_entity: bool) -> str:
        if mode == "hybrid":
            return "混合检索项目匹配" if matched_entity else "BM25+语义向量混合匹配"
        if mode == "vector":
            return "语义向量项目匹配" if matched_entity else "语义向量匹配"
        return "BM25项目匹配" if matched_entity else "BM25关键词与正文匹配"

    def _recall(self, scope, query, *, limit, exclude_card_ids=None):
        self._require_scope(scope)
        empty_rewrite = self._rewriter.rewrite(query or "", mode=self.config.rewrite_mode)
        if not is_personal_scope(scope) or not query.strip() or limit <= 0:
            empty_trace = MemoryRetrievalTrace(
                operation="recall",
                query=query,
                rewrite=empty_rewrite,
                vector_available=self._embedding is not None,
                fusion_method=self.config.fusion_method,
                fusion_params={
                    "rrf_k": self.config.rrf_k,
                    "rrf_candidate_limit": self.config.rrf_candidate_limit,
                    "bm25_weight": self.config.bm25_weight,
                    "vector_weight": self.config.vector_weight,
                    "vector_min_similarity": self.config.vector_min_similarity,
                },
                rerank_mode=self._reranker.mode,
                top_n=max(0, int(limit)),
            )
            return (), [], empty_trace

        config = self._experience_config
        if exclude_card_ids is None:
            pinned_hits = (*self.pinned_profiles(scope), *self.pinned_preferences(scope))
            excluded = {hit.card_id for hit in pinned_hits if hit.card_id}
        else:
            excluded = {cid for cid in exclude_card_ids if cid}

        cards = list(self._cards(scope))
        pinned_slot_keys = {
            c.slot_key for c in cards if c.card_id in excluded and c.slot_key
        }
        known_subjects = tuple(
            sorted(
                {
                    str(c.payload.get("subject"))
                    for c in cards
                    if c.status.value == "active"
                    and c.payload.get("subject")
                    and c.payload.get("subject") not in {"user", "assistant"}
                }
            )
        )
        rewrite = self._rewriter.rewrite(query, known_subjects=known_subjects)
        allow_superseded = rewrite.query_intent in {"evolution", "temporal"}
        if allow_superseded:
            all_cards = list(self._cards(scope, include_superseded=True))
            # L3 常驻偏好/画像已内联渲染演化前轨迹，避免同槽位旧版本重复灌入 L1 造成语义干扰
            cards = [
                c
                for c in all_cards
                if not (
                    c.status.value == "superseded"
                    and c.slot_key
                    and c.slot_key in pinned_slot_keys
                )
            ]
        allowed, filter_decisions, _ = self._filter_cards(
            cards,
            query,
            rewrite=rewrite,
            excluded_ids=excluded,
            allow_disabled=False,
            allow_superseded=allow_superseded,
        )
        query_terms = rewrite.lexical_terms or _terms(query, config=self.config)

        # 在数据库读事务外执行混合排序（含可选在线查询向量请求）
        hybrid_ranked, raw_vector_scores = self._rank_hybrid(
            allowed,
            query,
            candidate_limit=self.config.rrf_candidate_limit,
            rewrite=rewrite,
            already_filtered=True,
        )
        hybrid_by_id = {card.card_id: meta for card, meta in hybrid_ranked}
        vector_used = any(meta.get("vector_rank") is not None for _, meta in hybrid_ranked)
        fusion_method = self.config.fusion_method if vector_used else "bm25_only"

        rows = []
        explanations = []
        with self.db.read() as conn:
            for card in cards:
                is_exp = card.kind is UserCardKind.REUSABLE_EXPERIENCE
                card_terms = set(
                    _terms(" ".join((*card.keywords, *card.payload.values())), config=self.config)
                )
                decision = filter_decisions[card.card_id]
                meta = hybrid_by_id.get(card.card_id)
                if is_exp:
                    maturity = card_maturity(card, config.maturity_prior)
                    unused = self._jobs.unused_count(card, conn=conn)
                    # RRF 分数带较窄，使用有界比例校准（rrf_maturity_scale），避免经验成熟度碾压 #1 事实卡。
                    maturity_gain = (
                        self.config.rrf_maturity_scale
                        if (meta is not None and meta.get("fusion_method") == "weighted_rrf")
                        else config.maturity_weight
                    )
                    multiplier = (1.0 + maturity_gain * maturity) if config.enabled else 1.0
                    unused_multiplier = (
                        config.unused_weight
                        if config.enabled and unused >= config.unused_threshold and not card.helpful_count
                        else 1.0
                    )
                else:
                    maturity = 0.0
                    unused = 0
                    multiplier = 1.0
                    unused_multiplier = 1.0

                base_score = meta["score"] if meta is not None else 0.0
                score = base_score * multiplier * unused_multiplier
                filter_reason = None if decision.passed else decision.reason
                if not decision.passed:
                    reason = decision.reason
                elif meta is None:
                    if card.card_id in raw_vector_scores:
                        reason = "vector_below_threshold"
                    else:
                        reason = "no_match" if self._embedding is not None else "no_keyword_match"
                else:
                    reason = None

                row = dict(
                    reference="card:" + card.card_id,
                    card_id=card.card_id,
                    revision=card.revision,
                    kind=card.kind.value,
                    subject=card.payload.get("subject"),
                    content=card_text(card),
                    content_origin="execution_snapshot",
                    filter_passed=decision.passed,
                    filter_reason=filter_reason,
                    base_score=base_score,
                    bm25_score=meta["bm25_score"] if meta is not None else 0.0,
                    bm25_rank=meta["bm25_rank"] if meta is not None else None,
                    bm25_contribution=meta["bm25_contribution"] if meta is not None else 0.0,
                    vector_score=meta["vector_score"] if meta is not None else raw_vector_scores.get(card.card_id),
                    vector_rank=meta["vector_rank"] if meta is not None else None,
                    vector_contribution=meta["vector_contribution"] if meta is not None else 0.0,
                    entity_boost=meta["entity_boost"] if meta is not None else 0.0,
                    retrieval_mode=meta["retrieval_mode"] if meta is not None else "none",
                    fusion_method=meta["fusion_method"] if meta is not None else fusion_method,
                    maturity=maturity,
                    maturity_multiplier=multiplier,
                    unused_count=unused,
                    unused_multiplier=unused_multiplier,
                    score=score,
                    fusion_score=score,
                    matched_entity=_entity_match(card, query),
                    matched_keywords=[k for k in card.keywords if _contains(query, k)],
                    matched_terms=[term for term in query_terms if term in card_terms],
                    rank=None,
                    fusion_rank=None,
                    pre_rank=None,
                    post_rank=None,
                    rank_delta=None,
                    selection_rank=None,
                    selected=False,
                    exclusion_reason=reason,
                    **{
                        k: getattr(card, k)
                        for k in ("used_count", "judge_count", "effective_count", "helpful_count", "harmful_count")
                    },
                )
                explanations.append(row)
                if reason is None:
                    rows.append((card, row))

        # Stage 6 融合排序（按融合+效用校准后的最终分排序，高语义分平局占优）
        rows.sort(
            key=lambda pair: (
                -pair[1]["score"],
                -(pair[1]["vector_score"] if pair[1]["vector_score"] is not None else -1.0),
                pair[0].used_count if pair[0].kind is UserCardKind.REUSABLE_EXPERIENCE else 0,
                -_timestamp(pair[0].updated_at),
                pair[0].card_id,
            )
        )
        for index, (_, row) in enumerate(rows, 1):
            row["fusion_rank"] = index

        # Stage 7 可插拔 Rerank（无外部模型时为直通，保持融合名次与得分不变）
        reranked_rows, _ = self._reranker.rerank(query, rows, top_n=limit)

        # Stage 7/8 Top-N、相对相关度尾剪枝与字符预算三重裁剪
        hits: list[MemorySearchHit] = []
        recall_budget = self.context_config.recall_max_chars
        used_chars = 0
        top_score = float(reranked_rows[0][1].get("score", 0.0)) if reranked_rows else 0.0
        for index, (card, row) in enumerate(reranked_rows, 1):
            # 同步写回原 explanation 字典，保持 explain_recall 与 trace_recall 完全一致
            target_row = next(r for r in explanations if r["card_id"] == card.card_id)
            target_row.update(
                rank=index,
                selection_rank=index,
                pre_rank=row.get("pre_rank", index),
                post_rank=row.get("post_rank", index),
                rank_delta=row.get("rank_delta", 0),
                rerank_mode=row.get("rerank_mode", self._reranker.mode),
            )
            if len(hits) >= limit:
                target_row["exclusion_reason"] = "limit"
                continue
            # 超过核心 Top-4 的扩展槽位剪枝弱相关纯 BM25 单泛词低余弦噪声（须同时满足相对得分 < 0.42x，绝不误剪有效语义向量、实体匹配或 PersonaMem 尾卡）
            if (
                len(hits) >= 4
                and top_score > 0
                and target_row["score"] < top_score * 0.42
                and target_row["vector_rank"] is None
                and not target_row["matched_entity"]
                and len(target_row["matched_terms"]) <= 1
                and target_row["vector_score"] is not None
                and target_row["vector_score"] < self.config.vector_min_similarity - 0.03
            ):
                target_row["exclusion_reason"] = "tail_relevance_cutoff"
                continue
            if (
                len(hits) >= 5
                and rewrite.query_intent not in {"multi_hop", "temporal", "evolution"}
                and top_score > 0
                and target_row["score"] < top_score * 0.48
                and (target_row["bm25_rank"] is None or target_row["bm25_rank"] > 5)
                and target_row["vector_rank"] is None
            ):
                target_row["exclusion_reason"] = "tail_relevance_cutoff"
                continue
            content = self._experience_text(card)
            reason = self._match_reason(target_row["retrieval_mode"], target_row["matched_entity"])
            entry_len = len(experience_entry("card:" + card.card_id, reason, content)) + 2
            if recall_budget > 0 and hits and used_chars + entry_len > recall_budget:
                target_row["exclusion_reason"] = "char_budget"
                continue
            used_chars += entry_len
            target_row["selected"] = True
            hits.append(
                self._card_hit(card, score=target_row["score"], query=query, content=content, reason=reason)
            )

        ordered_explanations = sorted(
            explanations, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["card_id"])
        )
        fusion_params = {
            "rrf_k": self.config.rrf_k,
            "rrf_candidate_limit": self.config.rrf_candidate_limit,
            "bm25_weight": self.config.bm25_weight,
            "vector_weight": self.config.vector_weight,
            "vector_min_similarity": self.config.vector_min_similarity,
            "entity_match_boost": self.config.entity_match_boost,
            "rrf_maturity_scale": self.config.rrf_maturity_scale,
        }
        trace = MemoryRetrievalTrace(
            operation="recall",
            query=query,
            rewrite=rewrite,
            filter_decisions=tuple(filter_decisions.values()),
            vector_available=bool(self._embedding is not None and (vector_used or bool(raw_vector_scores))),
            fusion_method=fusion_method,
            fusion_params=fusion_params,
            rerank_mode=self._reranker.mode,
            top_n=limit,
            candidates=tuple(ordered_explanations),
            selected_refs=tuple(hit.reference for hit in hits),
            hits=tuple(hits),
            all_hits=tuple(hits),
        )
        return tuple(hits), ordered_explanations, trace

    def recall_episodes(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int | None = None,
        max_chars: int | None = None,
        exclude_session_id: str | None = None,
        covered_card_texts: Iterable[str] = (),
        covered_source_refs: Iterable[str] = (),
        rewrite: MemoryQueryRewriteItem | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        """L0+L1 协同历史对话片段召回：BM25 + 语义向量混合 RRF，按命中 Chunk 精准摘录、互补去重与防误触发门控。"""
        self._require_scope(scope)
        limit = self.context_config.episode_limit if limit is None else limit
        max_chars = self.context_config.episode_max_chars if max_chars is None else max_chars
        if not is_personal_scope(scope) or not query.strip() or limit <= 0 or max_chars <= 0:
            return ()

        effective_rewrite = rewrite or self._rewriter.rewrite(query)
        if effective_rewrite.query_intent == "chitchat":
            return ()

        sql = (
            "SELECT m.session_id, COALESCE(NULLIF(m.turn_id, ''), m.message_id) AS grp_id, "
            "m.message_id, m.role, m.content_text, m.created_at, m.seq_id "
            "FROM messages m JOIN sessions s ON s.session_id=m.session_id "
            "WHERE s.scope_key=? AND m.role IN ('user','assistant') "
            "AND COALESCE(m.source_type, '') != 'system_injected'"
        )
        args: list[object] = [scope.storage_key]
        if exclude_session_id:
            sql += " AND m.session_id != ?"
            args.append(exclude_session_id)
        sql += " ORDER BY m.created_at ASC, m.seq_id ASC"

        with self.db.read() as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
        if not rows:
            return ()

        # 按 (session_id, turn_id) 聚合为完整对话轮次（保留 user + assistant 配对上下文与精确时间戳）
        episodes_order: list[tuple[str, str]] = []
        ep_buckets: dict[tuple[str, str], dict] = {}
        for sess_id, grp_id, msg_id, role, content, created_at, _seq_id in rows:
            text = (content or "").strip()
            if not text:
                continue
            key = (str(sess_id), str(grp_id))
            if key not in ep_buckets:
                episodes_order.append(key)
                ep_buckets[key] = {
                    "session_id": str(sess_id),
                    "ts_ms": int(created_at or 0),
                    "user_msgs": [],
                    "asst_msgs": [],
                }
            bucket = ep_buckets[key]
            ts_val = int(created_at or 0)
            if ts_val and (bucket["ts_ms"] == 0 or ts_val < bucket["ts_ms"]):
                bucket["ts_ms"] = ts_val
            if role == "user":
                bucket["user_msgs"].append((str(msg_id), text))
            else:
                bucket["asst_msgs"].append((str(msg_id), text))

        if not episodes_order:
            return ()

        episodes: list[dict] = []
        chunks: list[MemoryChunkItem] = []
        chunk_to_ep: dict[str, tuple[int, str, str]] = {}

        for ep_idx, key in enumerate(episodes_order):
            b = ep_buckets[key]
            ts_ms = b["ts_ms"]
            date_str = (
                datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
                if ts_ms > 0
                else ""
            )
            u_joined = "\n".join(txt for _, txt in b["user_msgs"])
            a_joined = "\n".join(txt for _, txt in b["asst_msgs"])
            primary_u_id = b["user_msgs"][0][0] if b["user_msgs"] else b["asst_msgs"][0][0]
            date_prefix = f"[{date_str}] " if (date_str and date_str not in u_joined[:32]) else ""
            full_text_parts = []
            if u_joined:
                full_text_parts.append(f"{date_prefix}{u_joined}")
            if a_joined:
                full_text_parts.append(f"Assistant: {a_joined}")
            full_text = "\n".join(full_text_parts)
            # 向量编码文本：保留用户发言与关键助手内容（有界防超长）
            if u_joined and a_joined:
                embed_text = f"{date_prefix}{u_joined[:450]}\nAssistant: {a_joined[:450]}"
            else:
                embed_text = full_text[:900]

            episodes.append(
                {
                    "ep_idx": ep_idx,
                    "session_id": b["session_id"],
                    "primary_msg_id": primary_u_id,
                    "all_msg_refs": tuple(
                        f"message:{mid}" for mid, _ in (*b["user_msgs"], *b["asst_msgs"])
                    ),
                    "ts_ms": ts_ms,
                    "date_str": date_str,
                    "u_msgs": b["user_msgs"],
                    "a_msgs": b["asst_msgs"],
                    "u_text": u_joined,
                    "a_text": a_joined,
                    "full_text": full_text,
                    "embed_text": embed_text,
                }
            )
            for mid, txt in b["user_msgs"]:
                for ch in self._chunker.chunk_text(f"message:{mid}", "message", txt, heading_path=("user", date_str)):
                    chunks.append(ch)
                    chunk_to_ep[ch.chunk_id] = (ep_idx, mid, "user")
            for mid, txt in b["asst_msgs"]:
                for ch in self._chunker.chunk_text(f"message:{mid}", "message", txt, heading_path=("assistant", date_str)):
                    chunks.append(ch)
                    chunk_to_ep[ch.chunk_id] = (ep_idx, mid, "assistant")

        # Path A: 双语 BM25 切片检索（融合改写扩展词与子查询）
        extra_bm25_terms: list[str] = []
        if effective_rewrite.mode != "off":
            extra_bm25_terms.extend(effective_rewrite.lexical_terms)
            for sq in effective_rewrite.sub_queries[:3]:
                extra_bm25_terms.extend(_terms(sq, config=self.config))
        query_terms = tuple(dict.fromkeys((*_terms(query, config=self.config), *extra_bm25_terms)))

        bm25_ranked = self._index.rank_chunks(
            chunks,
            query,
            extra_terms=tuple(dict.fromkeys(extra_bm25_terms)),
        )
        bm25_best: dict[int, tuple[float, MemoryChunkItem, str, str]] = {}
        for ch, score in bm25_ranked:
            ep_idx, mid, role = chunk_to_ep[ch.chunk_id]
            if ep_idx not in bm25_best or score > bm25_best[ep_idx][0]:
                bm25_best[ep_idx] = (float(score), ch, mid, role)
        bm25_sorted = sorted(bm25_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
        cand_cap = max(self.config.rrf_candidate_limit, limit * 6)
        bm25_map: dict[int, tuple[int, float]] = {
            ep_idx: (rank, info[0])
            for rank, (ep_idx, info) in enumerate(bm25_sorted[:cand_cap], 1)
        }

        # Path B: 语义向量召回（支持多跳子查询，大历史自动按 BM25+近因有界采样）
        vec_map: dict[int, tuple[int, float]] = {}
        raw_vec_scores: dict[int, float] = {}
        if self._embedding is not None:
            pool_limit = self.config.episode_vector_pool_limit
            if len(episodes) <= pool_limit:
                pool_indices = list(range(len(episodes)))
            else:
                bm25_pick = [ep_idx for ep_idx, _ in bm25_sorted[: pool_limit // 2]]
                picked_set = set(bm25_pick)
                recent_pick = [
                    i for i in range(len(episodes) - 1, -1, -1) if i not in picked_set
                ][: pool_limit - len(bm25_pick)]
                pool_indices = [*bm25_pick, *recent_pick]

            query_texts = [query]
            if effective_rewrite.mode != "off":
                if (
                    effective_rewrite.semantic_query
                    and effective_rewrite.semantic_query.strip() != query.strip()
                ):
                    query_texts.append(effective_rewrite.semantic_query.strip())
                for sq in effective_rewrite.sub_queries[:3]:
                    sq_clean = sq.strip()
                    if sq_clean and sq_clean not in query_texts:
                        query_texts.append(sq_clean)

            q_vecs = [v for v in self._embed_queries(query_texts) if v is not None]
            if q_vecs and pool_indices:
                ep_texts = [episodes[i]["embed_text"] for i in pool_indices]
                ep_vecs = self._embed_queries(ep_texts)
                vec_hits: list[tuple[int, float]] = []
                for ep_idx, ep_vec in zip(pool_indices, ep_vecs):
                    if ep_vec is None:
                        continue
                    sims = [
                        cosine_similarity(qv, ep_vec)
                        for qv in q_vecs
                        if len(qv) == len(ep_vec)
                    ]
                    if not sims:
                        continue
                    sim = max(sims)
                    raw_vec_scores[ep_idx] = sim
                    if sim >= self.config.episode_vector_min_similarity:
                        vec_hits.append((ep_idx, sim))
                vec_hits.sort(key=lambda pair: (-pair[1], pair[0]))
                vec_map = {
                    ep_idx: (rank, float(sim))
                    for rank, (ep_idx, sim) in enumerate(vec_hits[:cand_cap], 1)
                }

        # 阶段 4/6 相关性门控 + Weighted RRF 融合
        merged_indices = set(bm25_map) | set(vec_map)
        if not merged_indices:
            return ()

        use_hybrid = bool(vec_map)
        rrf_k = self.config.rrf_k
        if effective_rewrite.query_intent == "keyword":
            bm25_weight = max(self.config.bm25_weight, 1.3)
            vector_weight = min(self.config.vector_weight, 1.3)
        else:
            bm25_weight = self.config.bm25_weight
            vector_weight = self.config.vector_weight
        has_protected = bool(effective_rewrite.protected_entities)

        scored: list[tuple[float, float, int]] = []
        for ep_idx in merged_indices:
            ep = episodes[ep_idx]
            bm_entry = bm25_map.get(ep_idx)
            vc_entry = vec_map.get(ep_idx)
            bm_rank = bm_entry[0] if bm_entry else None
            vc_rank = vc_entry[0] if vc_entry else None
            vc_score = vc_entry[1] if vc_entry else raw_vec_scores.get(ep_idx, 0.0)

            matched_protected = any(
                _contains(ep["full_text"], ent) for ent in effective_rewrite.protected_entities
            )
            matched_term_count = sum(1 for t in query_terms if _contains(ep["full_text"], t))

            # 严格防误触发门控：避免未知外部实体或单泛词 BM25 噪声触发假阳性召回
            if self._embedding is not None and raw_vec_scores:
                if has_protected and not matched_protected and vc_score < max(0.50, self.config.episode_vector_min_similarity + 0.06):
                    continue
                if vc_rank is None:
                    if not matched_protected and not (bm_rank is not None and bm_rank <= 10 and matched_term_count >= 2):
                        continue
            else:
                if bm_rank is None or (not matched_protected and matched_term_count < 1):
                    continue

            if use_hybrid:
                score = (
                    (bm25_weight / (rrf_k + bm_rank)) if bm_rank is not None else 0.0
                ) + (
                    (vector_weight / (rrf_k + vc_rank)) if vc_rank is not None else 0.0
                )
            else:
                score = bm_entry[1] if bm_entry else 0.0

            if matched_protected:
                score *= 1.0 + self.config.entity_match_boost
            scored.append((score, float(vc_score), ep_idx))

        if not scored:
            return ()

        scored.sort(key=lambda item: (-item[0], -item[1], -episodes[item[2]]["ts_ms"], item[2]))

        # 软会话多样性重排（贪心乘性衰减 0.78^k）：
        # 同一 session 已入选 k 条后，其后续轮次按 0.78^k 温和衰减——既让跨会话强相关证据（如不同日期的另一半价格）稳居前位，
        # 又不至于让低分无关干扰会话挤掉同一会话内的高分修订/续写轮（如个性化更新后的表格或关键明细）。
        remaining = list(scored)
        session_selected_counts: dict[str, int] = {}
        reordered: list[tuple[float, float, int]] = []
        while remaining:
            best_idx = 0
            best_eff = -1.0
            for idx_r, entry in enumerate(remaining):
                sess_id = episodes[entry[2]]["session_id"]
                cnt = session_selected_counts.get(sess_id, 0)
                eff = entry[0] * (0.78 ** cnt)
                if eff > best_eff:
                    best_eff = eff
                    best_idx = idx_r
            picked = remaining.pop(best_idx)
            sess_id = episodes[picked[2]]["session_id"]
            session_selected_counts[sess_id] = session_selected_counts.get(sess_id, 0) + 1
            reordered.append(picked)
        scored = reordered

        # 互补去重准备：已入上下文的 L1/L3 单张卡片若已完整覆盖该轮短对话信息，跳过重复注入
        covered_ref_set = {r for r in covered_source_refs if r}
        covered_term_sets = [
            set(_terms(txt, config=self.config))
            for txt in covered_card_texts
            if txt and txt.strip()
        ]
        covered_blob = "\n".join(txt for txt in covered_card_texts if txt)

        is_quant_query = bool(
            re.search(
                r"\b(?:how\s+much|how\s+many|budget|cost|price|allocat\w*|fee|rate|salary|spend|spent|save|saved|total|amount)\b|多少|预算|费用|价格|花了|省了",
                query,
                re.IGNORECASE,
            )
        )
        quant_fig_re = re.compile(
            r"\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|dollars?|euros?|pounds?|hours?|mins?|minutes?|days?|weeks?|months?|years?|%|元|美元|小时|天)\b",
            re.IGNORECASE,
        )
        quant_section_re = re.compile(
            r"(?:budget|cost|price|fee|total|allocat\w*|预算|费用|价格)\s*[:：]?",
            re.IGNORECASE,
        )

        def _chunk_window(full_str: str, matched_chunk: MemoryChunkItem | None, cap: int) -> str:
            if len(full_str) <= cap:
                return full_str
            if matched_chunk is not None and matched_chunk.content:
                ch_text = " ".join(matched_chunk.content.split())
                if len(ch_text) <= cap:
                    center_start = max(0, matched_chunk.offset - max(0, (cap - len(matched_chunk.content)) // 2))
                    center_end = min(len(full_str), center_start + cap)
                    primary = ("…" if center_start else "") + " ".join(full_str[center_start:center_end].split()) + ("…" if center_end < len(full_str) else "")
                else:
                    primary = _excerpt(ch_text, query_terms, limit=cap, leading_chars=120)
            else:
                primary = _excerpt(full_str, query_terms, limit=cap, leading_chars=120)

            # 数值/预算类长回复双窗兜底：若标题/导语命中段不含金额或数量，但正文后段存在预算/金额段落，采用双窗拼接确保关键数值不被截断
            if is_quant_query and not quant_fig_re.search(primary) and cap >= 260:
                best_pos: int | None = None
                best_rank = -1
                for m in quant_fig_re.finditer(full_str):
                    pos = m.start()
                    win = full_str[max(0, pos - 120) : min(len(full_str), pos + 120)]
                    rank = 2 if "$" in m.group(0) else 1
                    if quant_section_re.search(win):
                        rank += 3
                    rank += sum(1 for t in query_terms if _contains(win, t))
                    if rank > best_rank:
                        best_rank = rank
                        best_pos = pos
                if best_pos is not None:
                    head_cap = max(120, int(cap * 0.42))
                    tail_cap = max(120, cap - head_cap - 12)
                    head_snip = primary[:head_cap].rstrip() + "…"
                    q_start = max(0, best_pos - int(tail_cap * 0.45))
                    q_end = min(len(full_str), q_start + tail_cap)
                    q_snip = ("…" if q_start else "") + " ".join(full_str[q_start:q_end].split()) + ("…" if q_end < len(full_str) else "")
                    return f"{head_snip}\n[...]\n{q_snip}"
            return primary

        snippet_cap = self.config.episode_snippet_chars
        block_note = PromptConfig().memory_episodes_note
        chosen: list[tuple[int, MemorySearchHit, str]] = []
        rendered_entries: list[str] = []

        for score, _vc_score, ep_idx in scored:
            if len(chosen) >= limit:
                break
            ep = episodes[ep_idx]
            bm_info = bm25_best.get(ep_idx)
            ref_msg_id = ep["primary_msg_id"]
            matched_role = "user"
            matched_chunk: MemoryChunkItem | None = None
            if bm_info is not None:
                matched_chunk = bm_info[1]
                if bm_info[3] == "assistant":
                    ref_msg_id = bm_info[2]
                    matched_role = "assistant"
            if not ep["u_text"] and ep["a_msgs"]:
                ref_msg_id = ep["a_msgs"][0][0]
                matched_role = "assistant"

            # 源引用级与单卡级互补去重：仅当短轮次已被已入上下文的单张 L1/L3 卡片充分覆盖时跳过，避免跨卡词面并集误删真实证据
            is_short_turn = len(ep["u_text"]) <= 260 and len(ep["a_text"]) <= 260
            if (
                covered_ref_set
                and is_short_turn
                and matched_role != "assistant"
                and effective_rewrite.query_intent not in {"temporal", "evolution"}
                and any(r in covered_ref_set for r in ep["all_msg_refs"])
            ):
                continue
            if (
                covered_term_sets
                and not ep["a_text"]
                and (not ep["date_str"] or ep["date_str"] in covered_blob)
            ):
                ep_terms = set(_terms(ep["full_text"], config=self.config))
                if ep_terms and any(
                    len(ep_terms & c_set) / len(ep_terms) >= 0.85 for c_set in covered_term_sets if c_set
                ):
                    continue

            # 按命中 Chunk 精准摘录（助手长回复命中时把 75% 窗口分配给助手命中 Chunk，绝不截断答案行！）
            date_prefix = (
                f"[{ep['date_str']}] "
                if (ep["date_str"] and ep["date_str"] not in ep["u_text"][:32])
                else ""
            )
            parts: list[str] = []
            if ep["u_text"] and ep["a_text"]:
                if matched_role == "assistant":
                    u_cap = min(220, int(snippet_cap * 0.25))
                    u_snip = _excerpt(ep["u_text"], query_terms, limit=u_cap, leading_chars=60)
                    a_cap = max(240, snippet_cap - len(u_snip) - 20)
                    a_snip = _chunk_window(ep["a_text"], matched_chunk, a_cap)
                else:
                    u_cap = int(snippet_cap * 0.55)
                    u_snip = _chunk_window(ep["u_text"], matched_chunk, u_cap)
                    a_cap = min(420, max(180, snippet_cap - len(u_snip) - 20))
                    a_snip = _chunk_window(ep["a_text"], None, a_cap)
                parts.append(f"{date_prefix}User: {u_snip}")
                parts.append(f"Assistant: {a_snip}")
            elif ep["u_text"]:
                u_snip = _chunk_window(ep["u_text"], matched_chunk, snippet_cap)
                parts.append(f"{date_prefix}{u_snip}")
                # 短单轮对话（如多轮闲聊中的 1 句回复）附带同会话相邻 1 句，补全问答上下文
                if len(u_snip) < 200:
                    if ep_idx + 1 < len(episodes) and episodes[ep_idx + 1]["session_id"] == ep["session_id"]:
                        nxt = episodes[ep_idx + 1]["u_text"]
                        if nxt:
                            parts.append("Next: " + " ".join(nxt.split())[:180])
                    elif ep_idx > 0 and episodes[ep_idx - 1]["session_id"] == ep["session_id"]:
                        prv = episodes[ep_idx - 1]["u_text"]
                        if prv:
                            parts.insert(0, "Prev: " + " ".join(prv.split())[:180])
            else:
                a_snip = _chunk_window(ep["a_text"], matched_chunk, snippet_cap)
                parts.append(f"{date_prefix}Assistant: {a_snip}")
            body = "\n".join(parts)

            bm_hit = ep_idx in bm25_map
            vc_hit = ep_idx in vec_map
            if bm_hit and vc_hit:
                reason = "L0历史对话BM25+向量协同命中"
            elif vc_hit:
                reason = "L0历史对话语义向量协同命中"
            else:
                reason = "L0历史对话关键词协同命中"

            ref = f"message:{ref_msg_id}"
            entry_text = experience_entry(ref, reason, body)
            trial_block = episodes_block([*rendered_entries, entry_text], note=block_note)
            if len(trial_block) > max_chars:
                if chosen:
                    continue
                # 至少尝试保留首条高分片段（缩减后）
                short_body = body[: max(120, max_chars - len(block_note) - 120)]
                entry_text = experience_entry(ref, reason, short_body)
                body = short_body
            rendered_entries.append(entry_text)
            hit = MemorySearchHit(
                reference=ref,
                source="history",
                title=f"历史对话({ep['date_str']})" if ep["date_str"] else "历史对话",
                snippet=body,
                matched_keywords=tuple(t for t in query_terms if _contains(body, t))[:6],
                evidence_refs=(),
                score=float(score),
                created_at=ep["ts_ms"] / 1000 if ep["ts_ms"] else 0.0,
                kind="episode",
                content=body,
                match_reason=reason,
            )
            chosen.append((ep["ts_ms"], hit, ref))

        # 时间线 / 偏好演化类查询按时间从早到晚排列，便于模型精确计算日期与演变过程
        if effective_rewrite.query_intent in {"temporal", "evolution"}:
            chosen.sort(key=lambda item: (item[0], item[2]))
        return tuple(item[1] for item in chosen)

    def trace_search(
        self,
        scope: IdentityScope,
        query: str,
        *,
        source: str = "all",
        kind: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        source_message_ids: Iterable[str] | None = None,
    ) -> MemoryRetrievalTrace:
        """执行主动检索并返回 8 阶段完整追踪（结构化 Chunk BM25 + 卡片混合检索）。"""
        hits, all_hits, trace = self._search_internal(
            scope,
            query,
            source=source,
            kind=kind,
            limit=limit,
            offset=offset,
            source_message_ids=source_message_ids,
        )
        del hits, all_hits
        return trace

    def search(
        self,
        scope: IdentityScope,
        query: str,
        *,
        source: str = "all",
        kind: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        source_message_ids: Iterable[str] | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        hits, _, _ = self._search_internal(
            scope,
            query,
            source=source,
            kind=kind,
            limit=limit,
            offset=offset,
            source_message_ids=source_message_ids,
        )
        return hits

    def _search_internal(
        self,
        scope: IdentityScope,
        query: str,
        *,
        source: str = "all",
        kind: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        source_message_ids: Iterable[str] | None = None,
    ) -> tuple[tuple[MemorySearchHit, ...], tuple[MemorySearchHit, ...], MemoryRetrievalTrace]:
        self._require_scope(scope)
        if source not in {"all", "card", "history", "raw"}:
            raise ValueError("source 必须为 all/card/history/raw")
        if kind not in {None, "profile", "stable_preference", "ongoing_fact", "reusable_experience"}:
            raise ValueError("未知记忆卡片类别")
        limit = self.config.search_limit if limit is None else limit
        limit = max(1, min(limit, self.config.max_search_limit))
        offset = max(0, offset)
        query = query.strip()[: self.config.query_chars]

        cards_for_subjects = list(self._cards(scope)) if source in {"all", "card"} else []
        known_subjects = tuple(
            sorted(
                {
                    str(c.payload.get("subject"))
                    for c in cards_for_subjects
                    if c.payload.get("subject") and c.payload.get("subject") not in {"user", "assistant"}
                }
            )
        )
        rewrite = self._rewriter.rewrite(query, known_subjects=known_subjects)

        if source_message_ids is not None:
            if (
                not isinstance(source_message_ids, (list, tuple))
                or not source_message_ids
                or len(source_message_ids) > self.config.source_message_limit
                or any(
                    not isinstance(value, str) or not value or len(value) > self.config.reference_chars
                    for value in source_message_ids
                )
            ):
                raise ValueError(f"source_message_ids 必须是1到{self.config.source_message_limit}个有效消息ID")
            if source not in {"all", "card"}:
                raise ValueError("来源消息反查只适用于卡片")
            page_hits = self._search_cards_by_source(
                scope, query, tuple(dict.fromkeys(source_message_ids)), kind, limit, offset
            )
            trace = MemoryRetrievalTrace(
                operation="search",
                query=query,
                rewrite=rewrite,
                vector_available=False,
                fusion_method="source_message_lookup",
                fusion_params={"source": source, "limit": limit},
                rerank_mode=self._reranker.mode,
                top_n=limit,
                selected_refs=tuple(h.reference for h in page_hits),
                hits=page_hits,
                all_hits=page_hits,
            )
            return page_hits, page_hits, trace

        references = self._known_references(scope, query)
        if references or query.partition(":")[0] in {"card", "message", "tool", "document", "manual"}:
            hits = []
            for reference in references:
                page = self.read(scope, reference, limit=self.config.snippet_chars)
                if page is None or source not in {"all", page.source}:
                    continue
                item = None
                if page.source == "card":
                    from agent.core.storage.sqlite.memory_store import read_user_memory
                    with self.db.read() as conn:
                        item = read_user_memory(conn, reference.partition(":")[2], scope_key=scope.storage_key)
                    if kind and item.kind.value != kind:
                        continue
                hits.append(
                    MemorySearchHit(
                        reference=reference,
                        source=page.source,
                        title=(
                            item.payload.get("subject") or card_text(item)[: self.config.title_chars]
                        )
                        if item
                        else reference,
                        snippet=page.content,
                        matched_keywords=(query,),
                        evidence_refs=_evidence_refs(item) if item else (),
                        score=self.config.exact_match_score,
                        created_at=0.0,
                        match_reason="按ID精确命中",
                        kind=item.kind.value if item else None,
                        card_id=item.card_id if item else None,
                        revision=item.revision if item else None,
                    )
                )
            self._trace_search(hits, (), offset, limit)
            sliced = tuple(hits[offset : offset + limit])
            trace_cands = tuple(
                dict(
                    reference=h.reference,
                    bm25_rank=idx,
                    bm25_score=h.score,
                    vector_rank=None,
                    vector_score=None,
                    pre_rank=idx,
                    post_rank=idx,
                    rank_delta=0,
                    score=h.score,
                )
                for idx, h in enumerate(hits, 1)
            )
            trace = MemoryRetrievalTrace(
                operation="search",
                query=query,
                rewrite=rewrite,
                vector_available=False,
                fusion_method="exact_id",
                fusion_params={"source": source, "limit": limit},
                rerank_mode=self._reranker.mode,
                top_n=limit,
                candidates=trace_cands,
                selected_refs=tuple(h.reference for h in sliced),
                hits=sliced,
                all_hits=tuple(hits),
            )
            return sliced, tuple(hits), trace

        terms = rewrite.lexical_terms or _terms(query, config=self.config)
        if not terms and not (source in {"all", "card"} and self._embedding is not None and query):
            empty_trace = MemoryRetrievalTrace(
                operation="search",
                query=query,
                rewrite=rewrite,
                vector_available=self._embedding is not None and source in {"all", "card"},
                fusion_method=f"search_{source}",
                fusion_params={"source": source, "limit": limit},
                rerank_mode=self._reranker.mode,
                top_n=limit,
            )
            return (), (), empty_trace

        card_hits: list[MemorySearchHit] = []
        card_meta_by_ref: dict[str, dict] = {}
        other_hits: list[MemorySearchHit] = []
        if source in {"all", "card"}:
            ranked_cards, _ = self._rank_hybrid(
                list(self._cards(scope, kind=kind)),
                query,
                candidate_limit=None,
                rewrite=rewrite,
            )
            for card, meta in ranked_cards:
                hit = self._card_hit(
                    card,
                    score=meta["score"],
                    query=query,
                    reason=self._match_reason(meta["retrieval_mode"], meta["matched_entity"]),
                )
                card_hits.append(hit)
                card_meta_by_ref[hit.reference] = meta
        if terms and source in {"all", "history"}:
            other_hits.extend(self._search_messages(scope, query, terms, rewrite))
        if terms and source in {"all", "raw"}:
            other_hits.extend(self._search_tools(scope, query, terms, rewrite))
            other_hits.extend(self._search_documents(scope, query, terms, rewrite))
        other_hits.sort(key=lambda hit: (-hit.score, -hit.created_at, hit.reference))
        results = [*card_hits, *other_hits]
        self._trace_search(results, terms, offset, limit)
        sliced = tuple(results[offset : offset + limit])

        trace_cands = []
        for idx, hit in enumerate(results, 1):
            meta = card_meta_by_ref.get(hit.reference)
            if meta is not None:
                trace_cands.append(
                    dict(
                        reference=hit.reference,
                        bm25_rank=meta.get("bm25_rank"),
                        bm25_score=meta.get("bm25_score", 0.0),
                        vector_rank=meta.get("vector_rank"),
                        vector_score=meta.get("vector_score"),
                        pre_rank=idx,
                        post_rank=idx,
                        rank_delta=0,
                        score=hit.score,
                    )
                )
            else:
                trace_cands.append(
                    dict(
                        reference=hit.reference,
                        bm25_rank=idx,
                        bm25_score=hit.score,
                        vector_rank=None,
                        vector_score=None,
                        pre_rank=idx,
                        post_rank=idx,
                        rank_delta=0,
                        score=hit.score,
                    )
                )
        trace = MemoryRetrievalTrace(
            operation="search",
            query=query,
            rewrite=rewrite,
            vector_available=bool(self._embedding is not None and source in {"all", "card"}),
            fusion_method=(
                self.config.fusion_method
                if source in {"all", "card"} and any(m.get("vector_rank") is not None for m in card_meta_by_ref.values())
                else f"chunk_bm25_{source}"
            ),
            fusion_params={"source": source, "limit": limit},
            rerank_mode=self._reranker.mode,
            top_n=limit,
            candidates=tuple(trace_cands),
            selected_refs=tuple(h.reference for h in sliced),
            hits=sliced,
            all_hits=tuple(results),
        )
        return sliced, tuple(results), trace

    def _trace_search(self, results, terms, offset, limit):
        from agent.core.memory.memory_trace import trace_data
        start = max(0, offset)
        end = start + max(1, min(limit, self.config.max_search_limit))
        trace_data(
            terms=list(terms),
            candidates=[
                dict(
                    source_ref=hit.reference,
                    source_version=str(hit.revision) if hit.revision is not None else None,
                    content=hit.content or hit.snippet,
                    content_origin="execution_snapshot" if hit.content else "search_excerpt",
                    rank=index + 1,
                    score=hit.score,
                    matched_keywords=list(hit.matched_keywords),
                    selected=start <= index < end,
                    exclusion_reason=None if start <= index < end else "pagination",
                    match_reason=hit.match_reason,
                )
                for index, hit in enumerate(results)
            ],
        )

    def rank_cards(self, scope, query, *, kind=None):
        self._require_scope(scope)
        return tuple(self._search_cards(scope, query, _terms(query, config=self.config), kind))

    def _search_cards_by_source(self, scope, query, identities, kind, limit, offset):
        from .memory_store import query_user_memories
        marks = ",".join("?" for _ in identities)
        where = (
            "scope_key=? AND status IN ('active','disabled') AND EXISTS "
            "(SELECT 1 FROM json_each(source_refs_json) r "
            "WHERE json_extract(r.value,'$.source_type')='message' "
            "AND json_extract(r.value,'$.source_id') IN (" + marks + "))"
        )
        args = [scope.storage_key, *identities]
        if kind:
            where += " AND kind=?"
            args.append(kind)
        with self.db.read() as conn:
            cards = query_user_memories(conn, where, tuple(args))
        if query:
            cards = [c for c, _ in self._index.rank(cards, query)]
        hits = tuple(self._card_hit(card, score=1, query=query) for card in cards)
        self._trace_search(hits, _terms(query, config=self.config), offset, limit)
        return hits[offset : offset + limit]

    def read(
        self,
        scope: IdentityScope,
        reference: str,
        *,
        offset: int = 0,
        limit: int | None = None,
        query: str | None = None,
    ) -> MemoryReadPage | None:
        self._require_scope(scope)
        limit = self.config.read_limit if limit is None else limit
        reference = reference.strip()
        prefix, separator, identity = reference.partition(":")
        if prefix not in {"card", "message", "tool", "document", "manual", "scene"}:
            references = self._known_references(scope, reference)
            pages = [self.read(scope, ref, offset=offset, limit=limit) for ref in references]
            pages = [page for page in pages if page is not None]
            if len(pages) > 1:
                raise ValueError("ID对应多类记录，请使用明确引用：" + "、".join(p.reference for p in pages))
            if not pages:
                return None
            return (
                self.read(scope, pages[0].reference, offset=offset, limit=limit, query=query)
                if query
                else pages[0]
            )
        if not separator or not identity or len(identity) > self.config.reference_chars:
            return None
        context: tuple[dict, ...] = ()
        card_revision = None
        if prefix == "scene":
            from agent.core.prompt.renderers import render_card
            all_cards = self._cards(scope, include_superseded=True)
            target_key = identity.strip().casefold()
            matched = [
                c
                for c in all_cards
                if str(c.payload.get("subject") or "").strip().casefold() == target_key
                or (
                    str(c.payload.get("subject") or "").strip() in {"user", "assistant", ""}
                    and str(c.payload.get("attribute") or "").strip().casefold().startswith(target_key)
                )
            ]
            if not matched:
                return None
            matched.sort(key=lambda c: (c.status.value != "active", -_timestamp(c.updated_at), c.card_id))
            body = "\n\n---\n\n".join(render_card(c) for c in matched)
            source = "card"
        elif prefix == "card":
            from agent.core.storage.sqlite.memory_store import read_user_memory
            with self.db.read() as conn:
                item = read_user_memory(conn, identity, scope_key=scope.storage_key)
            if item is None or item.status.value not in ("active", "disabled"):
                return None
            from agent.core.prompt.renderers import render_card
            body = render_card(item)
            source = "card"
            card_revision = item.revision
        elif prefix == "message":
            with self.db.read() as conn:
                row = conn.execute(
                    "SELECT m.session_id,m.seq_id,m.role,m.content_text,m.source_type "
                    "FROM messages m JOIN sessions s ON s.session_id=m.session_id "
                    "WHERE m.message_id=? AND s.scope_key=? AND m.role IN ('user','assistant','tool')",
                    (identity, scope.storage_key),
                ).fetchone()
                if not row:
                    return None
                neighbors = conn.execute(
                    "SELECT message_id,role,content_text FROM messages WHERE session_id=? "
                    "AND seq_id BETWEEN ? AND ? AND role IN ('user','assistant') "
                    "ORDER BY seq_id",
                    (row[0], row[1] - 1, row[1] + 1),
                ).fetchall()
            body = row[3]
            context = tuple(
                {
                    "reference": f"message:{mid}",
                    "role": role,
                    "snippet": _excerpt(text, (), limit=self.config.neighbor_snippet_chars),
                }
                for mid, role, text in neighbors
                if mid != identity
            )
            source = "raw" if row[2] == "tool" else "history"
        elif prefix == "tool":
            with self.db.read() as conn:
                row = conn.execute(
                    "SELECT c.error_text,c.result_json FROM tool_calls c JOIN sessions s "
                    "ON s.session_id=c.session_id WHERE c.tool_call_id=? AND s.scope_key=?",
                    (identity, scope.storage_key),
                ).fetchone()
            if not row:
                return None
            body = self._tool_content(*row)
            source = "raw"
        elif prefix == "document":
            row = self._document(scope, identity)
            if not row:
                return None
            body = self._registered_content(scope, row[1], row[2], row[3])
            if body is None:
                return None
            actual_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if actual_hash != row[3]:
                context = ({"notice": "文档内容已改变；返回当前文件内容，注册时版本已过期"},)
            source = "raw"
        elif prefix == "manual":
            try:
                revision = int(identity)
            except ValueError:
                return None
            if revision < 1 or not is_personal_scope(scope):
                return None
            try:
                body = self._documents.read_revision(scope, revision)
            except MemoryManualError:
                return None
            if body is None:
                return None
            source = "raw"
        else:
            return None
        offset, limit = max(0, offset), max(1, min(limit, self.config.max_read_limit))
        if query:
            match = re.search(re.escape(query), body[offset:], re.IGNORECASE)
            if match is None:
                raise ValueError("当前引用在指定offset之后没有匹配内容")
            offset = max(
                offset,
                offset
                + match.start()
                - min(self.config.read_leading_chars, limit // self.config.read_leading_divisor),
            )
        end = min(len(body), offset + limit)
        return MemoryReadPage(
            reference=reference,
            source=source,
            content=body[offset:end],
            offset=offset,
            next_offset=end if end < len(body) else None,
            total_chars=len(body),
            context=context,
            card_revision=card_revision,
        )

    def _known_references(self, scope: IdentityScope, identity: str) -> tuple[str, ...]:
        """只按主键定位，不能把ID是否出现在正文中当成存在性判断。"""
        prefix, separator, value = identity.partition(":")
        if separator and prefix in {"card", "message", "tool", "document", "manual", "scene"}:
            return (identity,) if value else ()
        if not identity or len(identity) > self.config.reference_chars:
            return ()
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT 'message:'||m.message_id FROM messages m JOIN sessions s ON s.session_id=m.session_id "
                "WHERE m.message_id=? AND s.scope_key=? AND m.role IN ('user','assistant','tool') "
                "UNION ALL SELECT 'tool:'||t.tool_call_id FROM tool_calls t JOIN sessions s ON s.session_id=t.session_id "
                "WHERE t.tool_call_id=? AND s.scope_key=? "
                "UNION ALL SELECT 'card:'||card_id FROM memory_cards WHERE card_id=? AND scope_key=?",
                (identity, scope.storage_key, identity, scope.storage_key, identity, scope.storage_key),
            ).fetchall()
        result = [row[0] for row in rows]
        if self._document(scope, identity):
            result.append("document:" + identity)
        return tuple(result)

    @staticmethod
    def _read_offset(content: str, terms: tuple[str, ...]) -> int:
        for term in sorted(terms, key=len, reverse=True):
            match = re.search(re.escape(term), content, re.IGNORECASE)
            if match:
                return match.start()
        return 0

    @staticmethod
    def _require_scope(scope: IdentityScope) -> None:
        if not is_identity_scope(scope):
            raise ValueError("缺少运行时 memory scope")

    def _now_ms(self) -> int:
        from agent.core.storage.sqlite.codec import milliseconds
        return self._clock() if self._clock is not None else milliseconds()

    def _cards(self, scope, *, kind=None, include_superseded: bool = False):
        from .memory_store import query_user_memories
        statuses = "('active','disabled','superseded')" if include_superseded else "('active','disabled')"
        where = f"scope_key=? AND status IN {statuses}"
        args = [scope.storage_key]
        if kind:
            where += " AND kind=?"
            args.append(kind)
        with self.db.read() as conn:
            return query_user_memories(conn, where, tuple(args))

    @staticmethod
    def _experience_text(item):
        from agent.core.prompt.renderers import render_card
        return render_card(item)

    def _search_cards(self, scope, query, terms, kind):
        del terms
        ranked, _ = self._rank_hybrid(list(self._cards(scope, kind=kind)), query, candidate_limit=None)
        return [
            self._card_hit(
                card,
                score=meta["score"],
                query=query,
                reason=self._match_reason(meta["retrieval_mode"], meta["matched_entity"]),
            )
            for card, meta in ranked
        ]

    def _card_hit(self, item, *, score, query, content=None, reason="BM25关键词与正文匹配"):
        text = card_text(item)
        return MemorySearchHit(
            reference="card:" + item.card_id,
            source="card",
            title=item.payload.get("subject") or text[: self.config.title_chars],
            snippet=_excerpt(
                text,
                _terms(query, config=self.config),
                limit=self.config.snippet_chars,
                leading_chars=self.config.snippet_leading_chars,
            ),
            matched_keywords=tuple(k for k in item.keywords if _contains(query, k)),
            evidence_refs=card_references(item),
            score=float(score),
            created_at=_timestamp(item.updated_at),
            kind=item.kind.value,
            content=content,
            match_reason=reason,
            card_id=item.card_id,
            revision=item.revision,
        )

    def _search_messages(self, scope, query: str, terms: tuple[str, ...], rewrite: MemoryQueryRewriteItem):
        """对 L0 对话历史切片后做 BM25 相关性排序，保留精确 chunk 偏移。"""
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT m.message_id,m.role,m.content_text,m.created_at FROM messages m "
                "JOIN sessions s ON s.session_id=m.session_id WHERE s.scope_key=? "
                "AND m.role IN ('user','assistant')",
                (scope.storage_key,),
            ).fetchall()
        chunks: list[MemoryChunkItem] = []
        meta_by_ref: dict[str, tuple[str, str, float]] = {}
        for identity, role, content, created_at in rows:
            if not content or not content.strip():
                continue
            ref = f"message:{identity}"
            meta_by_ref[ref] = (role, content, created_at / 1000)
            chunks.extend(self._chunker.chunk_text(ref, "message", content, heading_path=(role,)))

        ranked_chunks = self._index.rank_chunks(
            chunks,
            query,
            extra_terms=rewrite.lexical_terms if rewrite.mode != "off" else (),
        )
        best_by_ref: dict[str, tuple[MemoryChunkItem, float]] = {}
        for chunk, score in ranked_chunks:
            if chunk.source_ref not in best_by_ref or score > best_by_ref[chunk.source_ref][1]:
                best_by_ref[chunk.source_ref] = (chunk, score)

        hits = []
        for ref, (chunk, score) in best_by_ref.items():
            role, content, created_at = meta_by_ref[ref]
            matches = tuple(term for term in terms if _contains(chunk.content, term))
            hits.append(
                MemorySearchHit(
                    reference=ref,
                    source="history",
                    title="用户消息" if role == "user" else "助手回复",
                    snippet=chunk.content[: self.config.snippet_chars],
                    read_offset=chunk.offset,
                    matched_keywords=matches,
                    evidence_refs=(),
                    score=float(score * self.config.history_match_weight),
                    created_at=created_at,
                    match_reason="对话原文BM25切片命中",
                )
            )
        return hits

    def _search_tools(self, scope, query: str, terms: tuple[str, ...], rewrite: MemoryQueryRewriteItem):
        """对 L0 工具输出切片后做 BM25 相关性排序，完整保留错误码与调优参数。"""
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT c.tool_call_id,c.tool_name,c.error_text,c.result_json,c.created_at "
                "FROM tool_calls c JOIN sessions s ON s.session_id=c.session_id WHERE s.scope_key=? "
                "AND c.tool_name NOT LIKE 'memory\\_%' ESCAPE '\\'",
                (scope.storage_key,),
            ).fetchall()
        chunks: list[MemoryChunkItem] = []
        meta_by_ref: dict[str, tuple[str, float]] = {}
        for identity, name, error_text, result_json, created_at in rows:
            content = self._tool_content(error_text, result_json)
            if not content or not content.strip():
                continue
            ref = f"tool:{identity}"
            meta_by_ref[ref] = (name, created_at / 1000)
            chunks.extend(self._chunker.chunk_text(ref, "tool", content, heading_path=(name,)))

        ranked_chunks = self._index.rank_chunks(
            chunks,
            query,
            extra_terms=rewrite.lexical_terms if rewrite.mode != "off" else (),
        )
        best_by_ref: dict[str, tuple[MemoryChunkItem, float]] = {}
        for chunk, score in ranked_chunks:
            if chunk.source_ref not in best_by_ref or score > best_by_ref[chunk.source_ref][1]:
                best_by_ref[chunk.source_ref] = (chunk, score)

        hits = []
        for ref, (chunk, score) in best_by_ref.items():
            name, created_at = meta_by_ref[ref]
            matches = tuple(term for term in terms if _contains(chunk.content, term))
            hits.append(
                MemorySearchHit(
                    reference=ref,
                    source="raw",
                    title=f"工具输出：{name}",
                    snippet=chunk.content[: self.config.snippet_chars],
                    read_offset=chunk.offset,
                    matched_keywords=matches,
                    evidence_refs=(),
                    score=float(score * self.config.history_match_weight),
                    created_at=created_at,
                    match_reason="工具原文BM25切片命中",
                )
            )
        return hits

    @staticmethod
    def _tool_content(error_text, result_json) -> str:
        parsed = json.loads(result_json) if isinstance(result_json, str) and result_json else result_json
        if isinstance(parsed, dict) and parsed.get("text"):
            return str(parsed["text"])
        if error_text:
            return str(error_text)
        if not isinstance(parsed, dict):
            return ""
        from agent.core.prompt.renderers import _fields
        return "\n".join(_fields({key: value for key, value in parsed.items() if key != "text"}))

    def _document(self, scope: IdentityScope, identity: str):
        clauses = ["(type=? AND scope_key=?)" for _ in _allowed_document_scopes(scope)]
        values = [
            value for layer, key in _allowed_document_scopes(scope) for value in (DOCUMENT_TYPES[layer], key)
        ]
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT document_id,type,path,content_hash,last_loaded_at FROM memory_documents WHERE document_id=? AND ("
                + " OR ".join(clauses)
                + ")",
                (identity, *values),
            ).fetchone()
        if not row or not row[2] or row[1] not in DOCUMENT_LAYERS:
            return None
        row = (row[0], DOCUMENT_LAYERS[row[1]], *row[2:])
        return row if self._document_path_allowed(scope, row[1], row[2]) else None

    def _document_path_allowed(self, scope: IdentityScope, layer: str, path: str) -> bool:
        resolved = Path(path).resolve()
        if layer == "user":
            return self.document_root is not None and resolved.is_relative_to(
                self.document_root / scope.storage_key
            )
        return resolved in self.allowed_document_paths

    def _registered_content(
        self, scope: IdentityScope, layer: str, path: str, registered_hash: str
    ) -> str | None:
        del registered_hash
        try:
            return self._documents.read(scope, MemoryLayer(layer), path, persist=False).snapshot.content
        except (OSError, UnicodeError, ValueError):
            return None

    def _search_documents(self, scope, query: str, terms: tuple[str, ...], rewrite: MemoryQueryRewriteItem):
        """对已登记 Markdown 文档按标题/问答/代码块结构化切片后做 BM25 排序，返回完整命中章节与精确偏移。"""
        clauses = ["(type=? AND scope_key=?)" for _ in _allowed_document_scopes(scope)]
        values = [
            value for layer, key in _allowed_document_scopes(scope) for value in (DOCUMENT_TYPES[layer], key)
        ]
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT document_id,type,path,content_hash,last_loaded_at FROM memory_documents WHERE "
                + " OR ".join(clauses),
                tuple(values),
            ).fetchall()

        all_chunks: list[MemoryChunkItem] = []
        meta_by_ref: dict[str, tuple[str, float]] = {}
        for identity, kind, path, content_hash, loaded_at in rows:
            layer = DOCUMENT_LAYERS.get(kind)
            if not path or layer is None:
                continue
            if not self._document_path_allowed(scope, layer, path):
                continue
            content = self._registered_content(scope, layer, path, content_hash)
            if content is None or not content.strip():
                continue
            ref = f"document:{identity}"
            title = Path(path).name
            meta_by_ref[ref] = (title, loaded_at / 1000 if loaded_at is not None else 0.0)
            all_chunks.extend(self._chunker.chunk_markdown(ref, content, title=title))

        ranked_chunks = self._index.rank_chunks(
            all_chunks,
            query,
            extra_terms=rewrite.lexical_terms if rewrite.mode != "off" else (),
        )
        best_by_ref: dict[str, tuple[MemoryChunkItem, float]] = {}
        for chunk, score in ranked_chunks:
            if chunk.source_ref not in best_by_ref or score > best_by_ref[chunk.source_ref][1]:
                best_by_ref[chunk.source_ref] = (chunk, score)

        hits = []
        for ref, (chunk, score) in best_by_ref.items():
            title, loaded_at = meta_by_ref[ref]
            matches = tuple(term for term in terms if _contains(chunk.content, term))
            heading_suffix = f" · {' / '.join(chunk.heading_path[-2:])}" if chunk.heading_path else ""
            # 结构化文档切片在 snippet 中完整保留问答对与代码块，避免 260 字暴力截断破坏围栏。
            snippet_cap = max(self.config.snippet_chars, int(self.config.chunk_max_chars * 1.8))
            hits.append(
                MemorySearchHit(
                    reference=ref,
                    source="raw",
                    title=f"{title}{heading_suffix}",
                    snippet=chunk.content[:snippet_cap],
                    read_offset=chunk.offset,
                    matched_keywords=matches,
                    evidence_refs=(),
                    score=float(score),
                    created_at=loaded_at,
                    match_reason="已登记 Markdown 结构化切片命中",
                )
            )
        return hits
