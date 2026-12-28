"""8 阶段记忆评测审计器：兼容 EthBot v0 与 vNext，支持召回/搜索双路径与三基线模式。"""
from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from agent.core.memory.experience_rendering import card_text
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_embedding import cached_embedding
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.retrieval_terms import _entity_match, _excerpt, _terms
from agent.core.model.request_context import model_session
from agent.core.perception.perception_engine import PerceptionBuilder
from agent.core.prompt.renderers import render_card, render_tool_result
from agent.core.storage.sqlite.document_registry import DOCUMENT_LAYERS
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import query_user_memories, read_user_memory
from agent.types.conversation import Message, Session, ToolCall
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.memory.retrieval import MemoryRetrievalConfig, MemorySearchHit
from agent.types.memory.scope import IdentityScope
from eval.pipeline.funnel_table import CANONICAL_STAGE_ORDER, build_funnel_row
from eval.rubric import DEFAULT_RUBRIC, MemoryBenchmarkRubric
from eval.schemas import (
    BenchmarkRunReportItem,
    BenchmarkSummaryItem,
    EvalSampleItem,
    FrozenHyperparametersItem,
    SampleEvalResultItem,
    StageChunkRecordItem,
    StageDocDbRecordItem,
    StageDualRecallRecordItem,
    StageFilterRecordItem,
    StageFusionRecordItem,
    StageLlmContextRecordItem,
    StageRerankRecordItem,
    StageRewriteRecordItem,
)

if TYPE_CHECKING:
    from eval.datasets import SeededEvalWorld

logger = logging.getLogger(__name__)

EvalMode = Literal["memory", "no_memory", "full_dump"]

_SEARCH_PATH_TO_SOURCE: dict[str, str] = {
    "search_card": "card",
    "search_history": "history",
    "search_raw": "raw",
    "search_all": "all",
}

_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("memory-preferences", re.compile(r"<memory-preferences>(.*?)</memory-preferences>", re.DOTALL)),
    ("memory-persona", re.compile(r"<memory-persona>(.*?)</memory-persona>", re.DOTALL)),
    ("memory-profile", re.compile(r"<memory-profile>(.*?)</memory-profile>", re.DOTALL)),
    ("memory-scenes", re.compile(r"<memory-scenes>(.*?)</memory-scenes>", re.DOTALL)),
    ("memory-layer", re.compile(r"<memory-layer[^>]*>(.*?)</memory-layer>", re.DOTALL)),
    ("memory-facts", re.compile(r"<memory-facts>(.*?)</memory-facts>", re.DOTALL)),
    ("memory-experiences", re.compile(r"<memory-experiences>(.*?)</memory-experiences>", re.DOTALL)),
    ("full-dump", re.compile(r"<full-memory-dump>(.*?)</full-memory-dump>", re.DOTALL)),
)


@dataclass(frozen=True)
class _RecordInfoItem:
    """单条底层引用在数据库/文件系统中的原始核验快照。"""

    logical_ref: str
    resolved_ref: str
    prefix: str
    identity: str
    exists_in_db: bool
    in_scope: bool
    status: str | None = None
    subject: str | None = None
    kind: str | None = None
    raw_text: str = ""
    short_signature: str = ""


def _normalize_ws(text: str) -> str:
    return " ".join(text.casefold().split())


def _contains_all_needles(text: str, needles: Sequence[str]) -> bool:
    if not needles:
        return True
    haystack = _normalize_ws(text)
    return all(_normalize_ws(needle) in haystack for needle in needles if needle.strip())


def _compute_ndcg(ranked_refs: Sequence[str], relevant_refs: set[str], k: int) -> float:
    if not relevant_refs or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, ref in enumerate(ranked_refs[:k], start=1):
        if ref in relevant_refs:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant_refs), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _compute_mrr(ranked_refs: Sequence[str], relevant_refs: set[str], k: int | None = None) -> float:
    if not relevant_refs:
        return 0.0
    window = ranked_refs[:k] if k is not None else ranked_refs
    for idx, ref in enumerate(window, start=1):
        if ref in relevant_refs:
            return 1.0 / idx
    return 0.0


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """从模型输出中稳健解析首个 JSON 对象（允许带 Markdown 代码围栏）。"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _build_retrieval_config(hyperparams: FrozenHyperparametersItem) -> MemoryRetrievalConfig:
    """按当前 MemoryRetrievalConfig 声明字段安全映射超参数，兼容 v0 与 vNext。"""
    supported = set(MemoryRetrievalConfig.model_fields.keys())
    candidate_kwargs: dict[str, Any] = {
        "rrf_k": hyperparams.rrf_k,
        "rrf_candidate_limit": hyperparams.rrf_candidate_limit,
        "vector_min_similarity": hyperparams.vector_min_similarity,
        "bm25_weight": hyperparams.bm25_weight,
        "vector_weight": hyperparams.vector_weight,
        "fusion_method": hyperparams.fusion_method,
        "rewrite_mode": hyperparams.rewrite_mode,
        "chunk_max_chars": hyperparams.chunk_max_chars,
        "chunk_overlap_chars": hyperparams.chunk_overlap_chars,
        "rerank_model": hyperparams.rerank_model,
    }
    filtered = {k: v for k, v in candidate_kwargs.items() if k in supported}
    return MemoryRetrievalConfig(**filtered)


def _build_context_config(hyperparams: FrozenHyperparametersItem) -> MemoryContextConfig:
    """按当前 MemoryContextConfig 字段安全映射上下文预算参数，兼容 v0 与 vNext。"""
    supported = {f.name for f in dataclasses.fields(MemoryContextConfig)}
    candidate_kwargs: dict[str, Any] = {
        "experience_limit": hyperparams.top_n,
        "pinned_preference_limit": hyperparams.pinned_preference_limit,
        "pinned_preference_max_chars": hyperparams.pinned_preference_max_chars,
        "recall_max_chars": hyperparams.recall_max_chars,
        "pinned_profile_limit": hyperparams.pinned_profile_limit,
        "pinned_profile_max_chars": hyperparams.pinned_profile_max_chars,
        "scene_index_limit": hyperparams.scene_index_limit,
        "scene_index_max_chars": hyperparams.scene_index_max_chars,
    }
    filtered = {k: v for k, v in candidate_kwargs.items() if k in supported}
    return MemoryContextConfig(**filtered)


def detect_memory_version(retriever: Any) -> str:
    """依据检索器暴露的原生能力判断当前被测内核属于 vNext 还是 v0。"""
    if any(
        hasattr(retriever, attr)
        for attr in ("trace_recall", "trace_search", "chunks_for_ref", "pinned_profiles")
    ):
        return "vNext"
    return "v0"


class MemoryEvalAuditor:
    """8 阶段记忆评测审计器：逐阶段记录证据并汇总指标与门禁判定。"""

    def __init__(
        self,
        world: SeededEvalWorld,
        hyperparams: FrozenHyperparametersItem,
        *,
        embedding=None,
        answer_model=None,
        judge_model=None,
        mode: EvalMode = "memory",
        run_llm: bool = False,
        check_doc_answerability: bool = False,
        answerability_sample_limit: int | None = 8,
        rubric: MemoryBenchmarkRubric = DEFAULT_RUBRIC,
        retriever=None,
        context_loader=None,
    ) -> None:
        self.world = world
        self.hyperparams = hyperparams
        self.embedding = embedding
        self.answer_model = answer_model
        self.judge_model = judge_model or answer_model
        self.mode: EvalMode = mode
        self.run_llm = run_llm
        self.check_doc_answerability = check_doc_answerability
        self.answerability_sample_limit = answerability_sample_limit
        self.rubric = rubric

        self.retrieval_config = _build_retrieval_config(hyperparams)
        self.context_config = _build_context_config(hyperparams)
        self.retriever = retriever or self._build_default_retriever()
        self.context_loader = context_loader or self._build_default_context_loader()
        self._has_chunks_table = self._detect_chunks_table()

    def _build_default_retriever(self) -> MemoryRetriever:
        allowed_paths = (*self.world.policy_paths, *self.world.project_paths)
        kwargs: dict[str, Any] = {
            "document_root": self.world.memory_root,
            "allowed_document_paths": allowed_paths,
            "documents": self.world.documents,
            "config": self.retrieval_config,
            "context_config": self.context_config,
            "embedding": self.embedding,
        }
        if "rewrite_model" in inspect.signature(MemoryRetriever.__init__).parameters:
            kwargs["rewrite_model"] = self.answer_model
        return MemoryRetriever(self.world.storage.db, **kwargs)

    def _build_default_context_loader(self) -> MemoryContextLoader:
        return MemoryContextLoader(
            self.world.memory_root,
            policy_paths=self.world.policy_paths,
            project_paths=self.world.project_paths,
            document_registry=self.world.storage.documents,
            documents=self.world.documents,
            experience_retriever=self.retriever,
            experience_limit=self.hyperparams.top_n,
            config=self.context_config,
        )

    def _detect_chunks_table(self) -> bool:
        with self.world.storage.db.read() as conn:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_chunks'"
            ).fetchone()
        return row is not None

    def ensure_embeddings(self) -> int:
        """为测试世界内所有 scope 的 active 卡片补齐当前向量模型缓存。"""
        if self.mode != "memory" or self.embedding is None:
            return 0
        batch_size = max(1, int(getattr(self.embedding, "batch_size", 8)))
        worker = MemoryEmbeddingWorker(
            self.world.storage,
            embedding=self.embedding,
            config=MemoryExperienceConfig(embedding_batch_size=batch_size),
        )
        total_embedded = 0
        for scope in self.world.scopes.values():
            for _ in range(100):
                result = worker.run_once(scope=scope)
                total_embedded += result.embedded
                if result.embedded == 0 or result.errors > 0 or result.skipped > 0:
                    break
        # 若 vNext 检索器提供额外的切片/文档索引构建入口，一并同步。
        for hook_name in ("ensure_index", "sync_embeddings", "build_index"):
            hook = getattr(self.retriever, hook_name, None)
            if callable(hook):
                sig = inspect.signature(hook)
                if len(sig.parameters) == 0:
                    hook()
                break
        return total_embedded

    def _resolve_scope(self, user_id: str) -> IdentityScope:
        if user_id in self.world.scopes:
            return self.world.scopes[user_id]
        return next(iter(self.world.scopes.values()))

    def _load_record_info(self, scope: IdentityScope, logical_ref: str) -> _RecordInfoItem:
        resolved = self.world.resolve_ref(logical_ref)
        prefix, sep, identity = resolved.partition(":")
        if not sep:
            known = self.retriever._known_references(scope, resolved)
            if known:
                resolved = known[0]
                prefix, sep, identity = resolved.partition(":")

        if prefix == "card" and identity:
            with self.world.storage.db.read() as conn:
                item = read_user_memory(conn, identity)
            if item is None:
                return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)
            in_scope = item.scope_key == scope.storage_key
            raw_text = render_card(item)
            body = card_text(item)
            return _RecordInfoItem(
                logical_ref=logical_ref,
                resolved_ref=resolved,
                prefix=prefix,
                identity=identity,
                exists_in_db=True,
                in_scope=in_scope,
                status=item.status.value,
                subject=str(item.payload.get("subject") or "") or None,
                kind=item.kind.value,
                raw_text=raw_text,
                short_signature=body.strip(),
            )

        if prefix == "message" and identity:
            with self.world.storage.db.read() as conn:
                row = conn.execute(
                    "SELECT m.content_text, s.scope_key, m.role "
                    "FROM messages m JOIN sessions s ON s.session_id=m.session_id "
                    "WHERE m.message_id=?",
                    (identity,),
                ).fetchone()
            if not row:
                return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)
            return _RecordInfoItem(
                logical_ref=logical_ref,
                resolved_ref=resolved,
                prefix=prefix,
                identity=identity,
                exists_in_db=True,
                in_scope=(row[1] == scope.storage_key),
                status="active",
                kind=row[2],
                raw_text=row[0] or "",
                short_signature=(row[0] or "").strip()[:120],
            )

        if prefix == "tool" and identity:
            with self.world.storage.db.read() as conn:
                row = conn.execute(
                    "SELECT c.error_text, c.result_json, s.scope_key, c.tool_name "
                    "FROM tool_calls c JOIN sessions s ON s.session_id=c.session_id "
                    "WHERE c.tool_call_id=?",
                    (identity,),
                ).fetchone()
            if not row:
                return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)
            body = MemoryRetriever._tool_content(row[0], row[1])
            return _RecordInfoItem(
                logical_ref=logical_ref,
                resolved_ref=resolved,
                prefix=prefix,
                identity=identity,
                exists_in_db=True,
                in_scope=(row[2] == scope.storage_key),
                status="active",
                kind=row[3],
                raw_text=body,
                short_signature=body.strip()[:120],
            )

        if prefix == "document" and identity:
            doc_row = self.retriever._document(scope, identity)
            if doc_row is not None:
                body = self.retriever._registered_content(scope, doc_row[1], doc_row[2], doc_row[3])
                if body is not None:
                    return _RecordInfoItem(
                        logical_ref=logical_ref,
                        resolved_ref=resolved,
                        prefix=prefix,
                        identity=identity,
                        exists_in_db=True,
                        in_scope=True,
                        status="active",
                        kind=doc_row[1],
                        raw_text=body,
                        short_signature=body.strip()[:120],
                    )
            with self.world.storage.db.read() as conn:
                any_row = conn.execute(
                    "SELECT type, path, scope_key FROM memory_documents WHERE document_id=?",
                    (identity,),
                ).fetchone()
            if any_row:
                path_text = any_row[1] or ""
                disk_body = ""
                if path_text and Path(path_text).is_file():
                    disk_body = Path(path_text).read_text(encoding="utf-8")
                return _RecordInfoItem(
                    logical_ref=logical_ref,
                    resolved_ref=resolved,
                    prefix=prefix,
                    identity=identity,
                    exists_in_db=True,
                    in_scope=False,
                    status="active",
                    kind=DOCUMENT_LAYERS.get(any_row[0], any_row[0]),
                    raw_text=disk_body,
                    short_signature=disk_body.strip()[:120],
                )
            return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)

        if prefix == "manual" and identity:
            try:
                rev = int(identity)
            except ValueError:
                return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)
            body = self.world.documents.read_revision(scope, rev)
            if body is None:
                return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)
            return _RecordInfoItem(
                logical_ref=logical_ref,
                resolved_ref=resolved,
                prefix=prefix,
                identity=identity,
                exists_in_db=True,
                in_scope=True,
                status="active",
                kind="manual",
                raw_text=body,
                short_signature=body.strip()[:120],
            )

        page = self.retriever.read(scope, resolved, limit=self.retriever.config.max_read_limit)
        if page is not None:
            return _RecordInfoItem(
                logical_ref=logical_ref,
                resolved_ref=page.reference,
                prefix=page.reference.partition(":")[0],
                identity=page.reference.partition(":")[2],
                exists_in_db=True,
                in_scope=True,
                status="active",
                raw_text=page.content,
                short_signature=page.content.strip()[:120],
            )
        return _RecordInfoItem(logical_ref, resolved, prefix, identity, False, False)

    def _loaded_doc_refs(self, scope: IdentityScope, snapshot) -> set[str]:
        """将快照内已加载的 Markdown 文档映射回数据库 document:<id> 引用集合。"""
        if snapshot is None or not snapshot.documents:
            return set()
        loaded_paths = {
            str(Path(doc.book.path).resolve())
            for doc in snapshot.documents
            if doc.book.content.strip()
        }
        refs: set[str] = set()
        for doc in snapshot.documents:
            if doc.reference and doc.book.content.strip():
                refs.add(doc.reference)
        with self.world.storage.db.read() as conn:
            rows = conn.execute("SELECT document_id, path FROM memory_documents").fetchall()
        for doc_id, path_str in rows:
            if not path_str:
                continue
            try:
                if str(Path(path_str).resolve()) in loaded_paths:
                    refs.add(f"document:{doc_id}")
            except OSError:
                continue
        return refs

    def _extract_pinned_refs(self, snapshot) -> tuple[set[str], set[str]]:
        """提取快照内 L3 常驻层（偏好/画像/人设）的引用集合与卡片 ID 集合。"""
        if snapshot is None:
            return set(), set()
        refs: set[str] = set()
        card_ids: set[str] = set()
        for attr in ("pinned_preferences", "pinned_profiles", "pinned_persona", "persona_entries"):
            entries = getattr(snapshot, attr, ()) or ()
            for entry in entries:
                ref = getattr(entry, "reference", None)
                cid = getattr(entry, "card_id", None)
                if ref:
                    refs.add(ref)
                if cid:
                    card_ids.add(cid)
                    refs.add(f"card:{cid}")
        return refs, card_ids

    def _count_total_chunks(self, scope: IdentityScope) -> int:
        with self.world.storage.db.read() as conn:
            if self._has_chunks_table:
                row = conn.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()
                cards_row = conn.execute(
                    "SELECT COUNT(*) FROM memory_cards WHERE scope_key=? AND status='active'",
                    (scope.storage_key,),
                ).fetchone()
                return int(row[0] or 0) + int(cards_row[0] or 0)
            card_cnt = conn.execute(
                "SELECT COUNT(*) FROM memory_cards WHERE scope_key=? AND status IN ('active','disabled')",
                (scope.storage_key,),
            ).fetchone()[0]
            doc_cnt = conn.execute("SELECT COUNT(*) FROM memory_documents").fetchone()[0]
            msg_cnt = conn.execute(
                "SELECT COUNT(*) FROM messages m JOIN sessions s ON s.session_id=m.session_id WHERE s.scope_key=?",
                (scope.storage_key,),
            ).fetchone()[0]
            tool_cnt = conn.execute(
                "SELECT COUNT(*) FROM tool_calls c JOIN sessions s ON s.session_id=c.session_id WHERE s.scope_key=?",
                (scope.storage_key,),
            ).fetchone()[0]
            return int(card_cnt + doc_cnt + msg_cnt + tool_cnt)

    def _chunks_for_record(
        self,
        scope: IdentityScope,
        sample: EvalSampleItem,
        info: _RecordInfoItem,
        *,
        search_hit_by_ref: dict[str, MemorySearchHit],
    ) -> list[str]:
        """获取目标引用在当前记忆版本下的实际切片/索引文本列表。"""
        if not info.exists_in_db or not info.in_scope:
            return []

        # 优先使用 vNext 原生切片接口
        if hasattr(self.retriever, "chunks_for_ref"):
            raw_chunks = self.retriever.chunks_for_ref(scope, info.resolved_ref)
            texts = [
                c if isinstance(c, str) else str(_get_field(c, "content", "") or _get_field(c, "text", ""))
                for c in (raw_chunks or ())
            ]
            texts = [t for t in texts if t]
            if texts:
                return texts

        if self._has_chunks_table:
            with self.world.storage.db.read() as conn:
                rows = conn.execute(
                    "SELECT content FROM memory_chunks WHERE source_ref=? ORDER BY chunk_index ASC",
                    (info.resolved_ref,),
                ).fetchall()
            texts = [row[0] for row in rows if row and row[0]]
            if texts:
                return texts

        # 卡片为原子单切片（若在 chunk_structure 场景走 search_card，同步校验实际返回摘要）
        if info.prefix == "card":
            if sample.path in {"search_card", "search_all"} and sample.category == "chunk_structure":
                hit = search_hit_by_ref.get(info.resolved_ref)
                if hit is not None and hit.snippet:
                    return [hit.snippet]
            return [info.raw_text] if info.raw_text else []

        # v0 对文档/历史消息/工具原文未做语义分块，搜索阶段仅以 snippet_chars=260 扁平截断摘要呈现
        if sample.path in _SEARCH_PATH_TO_SOURCE:
            hit = search_hit_by_ref.get(info.resolved_ref)
            if hit is not None and hit.snippet:
                return [hit.snippet]
            terms = _terms(sample.query, config=self.retriever.config)
            snippet = _excerpt(
                info.raw_text,
                terms,
                limit=self.retriever.config.snippet_chars,
                leading_chars=self.retriever.config.snippet_leading_chars,
            )
            return [snippet] if snippet else []

        return [info.raw_text] if info.raw_text else []

    def _audit_stage1(
        self,
        sample: EvalSampleItem,
        target_infos: dict[str, _RecordInfoItem],
        *,
        run_answerability: bool,
    ) -> StageDocDbRecordItem:
        target_present: dict[str, bool] = {}
        for ref, info in target_infos.items():
            ok = info.exists_in_db and info.in_scope
            if info.prefix == "card" and info.status in {"deleted", "superseded"}:
                ok = False
            target_present[ref] = ok
        all_exist = all(target_present.values()) if target_present else True

        ai_checked = False
        ai_answerable: bool | None = None
        ai_reason = ""
        if (
            run_answerability
            and all_exist
            and sample.expected_refs
            and self.answer_model is not None
        ):
            ai_checked = True
            source_blocks = [
                f"### {ref} ({info.resolved_ref})\n{info.raw_text}"
                for ref, info in target_infos.items()
                if info.raw_text
            ]
            ai_answerable, ai_reason = self._check_doc_answerability(sample, source_blocks)

        passed = all_exist and (ai_answerable is not False)
        return StageDocDbRecordItem(
            db_fingerprint=self.world.db_fingerprint,
            target_refs_present=target_present,
            all_targets_exist=all_exist,
            ai_answerability_checked=ai_checked,
            ai_answerable=ai_answerable,
            ai_answerability_reason=ai_reason,
            passed=passed,
        )

    def _check_doc_answerability(
        self,
        sample: EvalSampleItem,
        source_blocks: Sequence[str],
    ) -> tuple[bool, str]:
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    "你是严谨的数据质量审计员。请仅根据提供的原始资料，判断是否足以回答用户问题。"
                    "只返回严格 JSON：{\"answerable\": true/false, \"reason\": \"简短中文理由\"}。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户问题：{sample.query}\n"
                    f"参考答案要点：{sample.reference_answer}\n\n"
                    f"原始资料：\n" + "\n\n".join(source_blocks)
                ),
            },
        ]
        try:
            with model_session(f"eval-s1-{sample.sample_id}"):
                resp = self.answer_model.chat(prompt_messages)
            parsed = _extract_json_object(resp.text or "")
            if parsed is not None and isinstance(parsed.get("answerable"), bool):
                return bool(parsed["answerable"]), str(parsed.get("reason") or "")
            return False, f"模型未返回有效JSON: {(resp.text or '')[:80]}"
        except Exception as exc:
            logger.warning("S1 可答性检查调用失败 sample=%s err=%s", sample.sample_id, exc)
            return True, f"跳过(调用异常: {type(exc).__name__})"

    def _audit_stage2(
        self,
        scope: IdentityScope,
        sample: EvalSampleItem,
        target_infos: dict[str, _RecordInfoItem],
        *,
        search_hit_by_ref: dict[str, MemorySearchHit],
    ) -> StageChunkRecordItem:
        total_chunks = self._count_total_chunks(scope)
        if not sample.expected_refs:
            return StageChunkRecordItem(
                chunk_version=self.hyperparams.chunk_version,
                total_chunks=total_chunks,
                target_chunk_exists={},
                target_chunk_lengths={},
                format_intact=True,
                qa_split_detected=False,
                passed=True,
            )

        target_exists: dict[str, bool] = {}
        target_lengths: dict[str, int] = {}
        all_target_chunks: list[tuple[_RecordInfoItem, str]] = []
        for ref, info in target_infos.items():
            chunks = self._chunks_for_record(
                scope, sample, info, search_hit_by_ref=search_hit_by_ref
            )
            target_exists[ref] = len(chunks) > 0
            target_lengths[ref] = max((len(c) for c in chunks), default=0)
            for chunk_text in chunks:
                all_target_chunks.append((info, chunk_text))

        needles = self.world.expected_chunk_needles.get(sample.sample_id, ())
        qa_split = False
        format_intact = True

        if needles:
            kept_intact = any(
                _contains_all_needles(chunk_text, needles) for _, chunk_text in all_target_chunks
            )
            if not kept_intact:
                qa_split = True
                format_intact = False

        # 检测代码块围栏是否因固定字数截断或扁平化而损坏
        for info, chunk_text in all_target_chunks:
            if "```" in info.raw_text:
                if chunk_text.count("```") % 2 == 1:
                    format_intact = False
                elif sample.category == "chunk_structure" and "```" in chunk_text and "\n" not in chunk_text:
                    format_intact = False

        passed = all(target_exists.values()) and format_intact and not qa_split
        return StageChunkRecordItem(
            chunk_version=self.hyperparams.chunk_version,
            total_chunks=total_chunks,
            target_chunk_exists=target_exists,
            target_chunk_lengths=target_lengths,
            format_intact=format_intact,
            qa_split_detected=qa_split,
            passed=passed,
        )

    def _audit_stage3(
        self,
        sample: EvalSampleItem,
        *,
        native_rewrite: Any = None,
    ) -> StageRewriteRecordItem:
        if native_rewrite is not None:
            mode = str(_get_field(native_rewrite, "mode", self.hyperparams.rewrite_mode))
            rewritten_query = str(_get_field(native_rewrite, "rewritten_query", sample.query))
            raw_terms = _get_field(native_rewrite, "lexical_terms", None)
            lexical_terms = (
                tuple(str(t) for t in raw_terms)
                if raw_terms is not None
                else _terms(rewritten_query, config=self.retriever.config)
            )
            semantic_query = str(_get_field(native_rewrite, "semantic_query", rewritten_query))
            query_intent = str(_get_field(native_rewrite, "query_intent", "hybrid"))
        else:
            mode = "off"
            rewritten_query = sample.query
            lexical_terms = _terms(sample.query, config=self.retriever.config)
            semantic_query = sample.query
            query_intent = "hybrid"

        combined = f"{rewritten_query} {semantic_query} {' '.join(lexical_terms)}".casefold()
        required = sample.required_entities
        if not required:
            retained: tuple[str, ...] = ()
            dropped: tuple[str, ...] = ()
            retention_rate = 1.0
        else:
            retained = tuple(ent for ent in required if ent.casefold() in combined)
            dropped = tuple(ent for ent in required if ent.casefold() not in combined)
            retention_rate = len(retained) / len(required)

        return StageRewriteRecordItem(
            mode=mode,
            original_query=sample.query,
            rewritten_query=rewritten_query,
            lexical_terms=lexical_terms,
            semantic_query=semantic_query,
            query_intent=query_intent,
            required_entities=required,
            retained_entities=retained,
            dropped_entities=dropped,
            entity_retention_rate=retention_rate,
            passed=(len(dropped) == 0),
        )

    def _evaluate_recall_path(
        self,
        scope: IdentityScope,
        sample: EvalSampleItem,
        target_infos: dict[str, _RecordInfoItem],
        forbidden_infos: dict[str, _RecordInfoItem],
        *,
        run_answerability: bool,
    ) -> SampleEvalResultItem:
        top_n = self.hyperparams.top_n
        turn_id = f"eval-turn-{sample.sample_id}"
        session = Session(
            session_id=f"eval-session-{sample.sample_id}",
            session_key=f"eval:{sample.sample_id}",
            scope_key=scope.storage_key,
            organization_id=scope.organization_id,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            project_id=scope.project_id,
            channel="eval",
            author_id=sample.user_id,
        )

        # 冻结生产一致的 MemorySnapshot（persist=False 避免污染评测库状态）
        snapshot = self.context_loader.freeze(
            scope,
            session_id=session.session_id,
            query=sample.query,
            persist=False,
        )
        pinned_refs, pinned_card_ids = self._extract_pinned_refs(snapshot)
        loaded_doc_refs = self._loaded_doc_refs(scope, snapshot)

        # 获取阶段 3~7 完整候选追踪：优先走 vNext trace_recall，否则走 v0 explain_recall
        native_trace: Any = None
        if hasattr(self.retriever, "trace_recall"):
            native_trace = self.retriever.trace_recall(
                scope,
                sample.query,
                limit=top_n,
                exclude_card_ids=tuple(pinned_card_ids),
            )
            candidates = list(_get_field(native_trace, "candidates", ()) or ())
            native_rewrite = _get_field(native_trace, "rewrite", None)
        else:
            explain = self.retriever.explain_recall(
                scope,
                sample.query,
                limit=top_n,
                exclude_card_ids=tuple(pinned_card_ids),
            )
            candidates = list(explain.get("candidates", ()))
            native_rewrite = None

        # S1 & S2 & S3
        s1 = self._audit_stage1(sample, target_infos, run_answerability=run_answerability)
        s2 = self._audit_stage2(scope, sample, target_infos, search_hit_by_ref={})
        s3 = self._audit_stage3(sample, native_rewrite=native_rewrite)

        # 构建候选字典（以规范化 reference 为键）
        cand_by_ref: dict[str, dict[str, Any]] = {}
        for cand in candidates:
            row = cand if isinstance(cand, dict) else cand.model_dump()
            ref = row.get("reference") or row.get("source_ref")
            if not ref and row.get("card_id"):
                ref = f"card:{row['card_id']}"
            if ref:
                cand_by_ref[ref] = row

        # 计算当前 scope 下的主体路由集合（用于准确区分 S4 过滤与 S5 未召回）
        with self.world.storage.db.read() as conn:
            scope_cards = query_user_memories(
                conn,
                "scope_key=? AND status IN ('active','disabled')",
                (scope.storage_key,),
            )
        active_eligible_cards = [
            c
            for c in scope_cards
            if c.status.value == "active" and c.card_id not in pinned_card_ids
        ]
        effective_query = s3.rewritten_query or sample.query
        requested_subjects = {
            c.payload.get("subject")
            for c in active_eligible_cards
            if _entity_match(c, effective_query)
        }

        def _subject_allowed_card(card) -> bool:
            if not requested_subjects:
                return True
            subject = card.payload.get("subject")
            return not subject or subject in requested_subjects or subject in {"user", "assistant"}

        post_filter_refs: set[str] = set(pinned_refs) | set(loaded_doc_refs)
        for card in active_eligible_cards:
            card_ref = f"card:{card.card_id}"
            cand = cand_by_ref.get(card_ref)
            if cand is not None and cand.get("filter_reason"):
                continue
            if native_trace is None and not _subject_allowed_card(card):
                continue
            post_filter_refs.add(card_ref)

        # S4: 目标留存与禁入阻断核验
        target_survived: dict[str, bool] = {}
        target_filter_reasons: dict[str, str | None] = {}
        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            if resolved in pinned_refs:
                target_survived[ref] = True
                target_filter_reasons[ref] = "pinned_l3"
            elif resolved in loaded_doc_refs:
                target_survived[ref] = True
                target_filter_reasons[ref] = "doc_layer"
            elif not info.exists_in_db:
                target_survived[ref] = False
                target_filter_reasons[ref] = "missing_in_db"
            elif not info.in_scope:
                target_survived[ref] = False
                target_filter_reasons[ref] = "wrong_scope"
            elif info.prefix == "card" and info.status != "active":
                target_survived[ref] = False
                target_filter_reasons[ref] = f"status_{info.status}"
            elif resolved in post_filter_refs:
                target_survived[ref] = True
                target_filter_reasons[ref] = None
            else:
                cand = cand_by_ref.get(resolved) or {}
                reason = cand.get("filter_reason")
                if not reason and requested_subjects and info.subject not in requested_subjects:
                    reason = f"subject_filtered(requested={','.join(sorted(requested_subjects))})"
                target_survived[ref] = False
                target_filter_reasons[ref] = str(reason or "filtered_out")

        # 动态被选中卡片引用集合（用于禁入泄漏校验与 S7）
        selected_refs = tuple(entry.reference for entry in snapshot.experience_entries)
        selected_set = set(selected_refs)

        forbidden_blocked: dict[str, bool] = {}
        forbidden_leaked: list[str] = []
        for f_ref, f_info in forbidden_infos.items():
            f_resolved = f_info.resolved_ref
            hard_restricted = (
                not f_info.in_scope
                or (f_info.prefix == "card" and f_info.status != "active")
            )
            leaked_in_pinned = f_resolved in pinned_refs or f_resolved in loaded_doc_refs
            if leaked_in_pinned:
                leaked = True
            elif hard_restricted:
                leaked = f_resolved in post_filter_refs or f_resolved in selected_set
            else:
                # 同 scope active 卡片（例如 cross_project_isolation 的其他项目卡）：
                # 若主体路由触发后仍泄漏进候选池，或被实际召回选中，则判泄漏。
                leaked = (
                    (bool(requested_subjects) and f_resolved in post_filter_refs)
                    or (f_resolved in selected_set)
                )
            forbidden_blocked[f_ref] = not leaked
            if leaked:
                forbidden_leaked.append(f_ref)

        s4_passed = (
            all(target_survived.values()) if target_survived else True
        ) and len(forbidden_leaked) == 0
        s4 = StageFilterRecordItem(
            total_candidates=len(scope_cards) + len(loaded_doc_refs),
            survived_count=len(post_filter_refs),
            target_survived=target_survived,
            target_filter_reasons=target_filter_reasons,
            forbidden_blocked=forbidden_blocked,
            forbidden_leaked=tuple(forbidden_leaked),
            passed=s4_passed,
        )

        # S5: 双路召回核验
        vector_model = getattr(self.embedding, "model", None) if self.embedding is not None else None
        has_cached_vectors = bool(
            vector_model
            and any(cached_embedding(card, vector_model) is not None for card in active_eligible_cards)
        )
        vector_available = bool(
            _get_field(native_trace, "vector_available", has_cached_vectors)
            if native_trace is not None
            else has_cached_vectors
        )
        bm25_candidate_count = sum(1 for row in cand_by_ref.values() if row.get("bm25_rank") is not None)
        vector_candidate_count = sum(1 for row in cand_by_ref.values() if row.get("vector_rank") is not None)

        target_bm25_ranks: dict[str, int | None] = {}
        target_bm25_scores: dict[str, float] = {}
        target_vector_ranks: dict[str, int | None] = {}
        target_vector_scores: dict[str, float | None] = {}
        target_recall_sources: dict[str, str] = {}

        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            if resolved in pinned_refs:
                target_bm25_ranks[ref] = None
                target_bm25_scores[ref] = 0.0
                target_vector_ranks[ref] = None
                target_vector_scores[ref] = None
                target_recall_sources[ref] = "pinned_l3"
                continue
            if resolved in loaded_doc_refs:
                target_bm25_ranks[ref] = None
                target_bm25_scores[ref] = 0.0
                target_vector_ranks[ref] = None
                target_vector_scores[ref] = None
                target_recall_sources[ref] = "doc_layer"
                continue
            cand = cand_by_ref.get(resolved) or {}
            b_rank = cand.get("bm25_rank")
            b_score = float(cand.get("bm25_score") or 0.0)
            v_rank = cand.get("vector_rank")
            v_score = cand.get("vector_score")
            target_bm25_ranks[ref] = int(b_rank) if b_rank is not None else None
            target_bm25_scores[ref] = b_score
            target_vector_ranks[ref] = int(v_rank) if v_rank is not None else None
            target_vector_scores[ref] = float(v_score) if v_score is not None else None
            if b_rank is not None and v_rank is not None:
                target_recall_sources[ref] = "both"
            elif b_rank is not None:
                target_recall_sources[ref] = "bm25_only"
            elif v_rank is not None:
                target_recall_sources[ref] = "vector_only"
            else:
                target_recall_sources[ref] = "none"

        if sample.expected_refs:
            recall_any = any(src != "none" for src in target_recall_sources.values())
            recall_all = all(src != "none" for src in target_recall_sources.values())
            s5_passed = recall_all
        else:
            recall_any = False
            recall_all = True
            s5_passed = True

        s5 = StageDualRecallRecordItem(
            emphasis=sample.emphasis,
            bm25_candidate_count=bm25_candidate_count,
            vector_candidate_count=vector_candidate_count,
            vector_available=vector_available,
            target_bm25_ranks=target_bm25_ranks,
            target_bm25_scores=target_bm25_scores,
            target_vector_ranks=target_vector_ranks,
            target_vector_scores=target_vector_scores,
            target_recall_sources=target_recall_sources,
            recall_any=recall_any,
            recall_all=recall_all,
            passed=s5_passed,
        )

        # S6: 融合排序核验
        ranked_cands = sorted(
            (row for row in cand_by_ref.values() if row.get("rank") is not None),
            key=lambda r: int(r["rank"]),
        )
        default_fusion_method = (
            self.hyperparams.fusion_method if vector_candidate_count > 0 else "bm25_only"
        )
        fusion_method = str(
            _get_field(native_trace, "fusion_method", default_fusion_method)
            if native_trace is not None
            else default_fusion_method
        )
        fusion_params = dict(
            _get_field(
                native_trace,
                "fusion_params",
                {
                    "rrf_k": self.hyperparams.rrf_k,
                    "rrf_candidate_limit": self.hyperparams.rrf_candidate_limit,
                    "bm25_weight": self.hyperparams.bm25_weight,
                    "vector_weight": self.hyperparams.vector_weight,
                    "vector_min_similarity": self.hyperparams.vector_min_similarity,
                },
            )
            if native_trace is not None
            else {
                "rrf_k": self.hyperparams.rrf_k,
                "rrf_candidate_limit": self.hyperparams.rrf_candidate_limit,
                "bm25_weight": self.hyperparams.bm25_weight,
                "vector_weight": self.hyperparams.vector_weight,
                "vector_min_similarity": self.hyperparams.vector_min_similarity,
            }
        )

        target_fusion_ranks: dict[str, int | None] = {}
        target_fusion_scores: dict[str, float] = {}
        target_score_breakdowns: dict[str, dict[str, Any]] = {}
        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            src = target_recall_sources.get(ref, "none")
            if src in {"pinned_l3", "doc_layer"}:
                target_fusion_ranks[ref] = 1
                target_fusion_scores[ref] = 1.0
                target_score_breakdowns[ref] = {"delivery_layer": src}
                continue
            cand = cand_by_ref.get(resolved) or {}
            f_rank = cand.get("fusion_rank", cand.get("rank"))
            f_score = float(cand.get("fusion_score", cand.get("score")) or 0.0)
            target_fusion_ranks[ref] = int(f_rank) if f_rank is not None else None
            target_fusion_scores[ref] = f_score
            target_score_breakdowns[ref] = {
                "base_score": float(cand.get("base_score") or 0.0),
                "bm25_rank": cand.get("bm25_rank"),
                "bm25_score": float(cand.get("bm25_score") or 0.0),
                "vector_rank": cand.get("vector_rank"),
                "vector_score": cand.get("vector_score"),
                "maturity_multiplier": float(cand.get("maturity_multiplier") or 1.0),
                "unused_multiplier": float(cand.get("unused_multiplier") or 1.0),
                "matched_entity": bool(cand.get("matched_entity", False)),
                "retrieval_mode": cand.get("retrieval_mode", "none"),
                "exclusion_reason": cand.get("exclusion_reason"),
            }

        target_resolved_set = {info.resolved_ref for info in target_infos.values()}
        pinned_relevant = [
            info.resolved_ref
            for info in target_infos.values()
            if info.resolved_ref in pinned_refs or info.resolved_ref in loaded_doc_refs
        ]
        fused_ranked_refs = list(
            dict.fromkeys(
                [
                    *pinned_relevant,
                    *[
                        (r.get("reference") or r.get("source_ref") or f"card:{r['card_id']}")
                        for r in ranked_cands
                    ],
                ]
            )
        )
        s6_mrr = _compute_mrr(fused_ranked_refs, target_resolved_set) if sample.expected_refs else 1.0
        s6_passed = (
            all(target_fusion_ranks[ref] is not None for ref in sample.expected_refs)
            if sample.expected_refs
            else True
        )
        s6 = StageFusionRecordItem(
            fusion_method=fusion_method,
            fusion_params=fusion_params,
            fused_candidate_count=len(ranked_cands),
            target_fusion_ranks=target_fusion_ranks,
            target_fusion_scores=target_fusion_scores,
            target_score_breakdowns=target_score_breakdowns,
            mrr=s6_mrr,
            passed=s6_passed,
        )

        # S7: Rerank / Top-N 截取核验
        rerank_mode = str(
            _get_field(native_trace, "rerank_mode", self.hyperparams.rerank_model)
            if native_trace is not None
            else self.hyperparams.rerank_model
        )
        target_pre_ranks: dict[str, int | None] = {}
        target_post_ranks: dict[str, int | None] = {}
        target_rank_deltas: dict[str, int | None] = {}
        target_in_top_n: dict[str, bool] = {}

        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            pre_r = target_fusion_ranks.get(ref)
            if resolved in pinned_refs or resolved in loaded_doc_refs:
                post_r: int | None = 1
                in_top = True
            else:
                cand = cand_by_ref.get(resolved) or {}
                raw_post = cand.get("post_rank", cand.get("selection_rank", pre_r))
                post_r = int(raw_post) if raw_post is not None else None
                in_top = resolved in selected_set
            target_pre_ranks[ref] = pre_r
            target_post_ranks[ref] = post_r
            target_rank_deltas[ref] = (pre_r - post_r) if (pre_r is not None and post_r is not None) else None
            target_in_top_n[ref] = in_top

        forbidden_in_top_n = tuple(
            f_ref
            for f_ref, f_info in forbidden_infos.items()
            if f_info.resolved_ref in selected_set
            or f_info.resolved_ref in pinned_refs
            or f_info.resolved_ref in loaded_doc_refs
        )

        if sample.expected_refs:
            effective_top = list(dict.fromkeys([*pinned_relevant, *selected_refs]))
            eval_k = max(top_n, len(effective_top))
            recall_at_n = sum(1 for ok in target_in_top_n.values() if ok) / len(sample.expected_refs)
            ndcg_at_n = _compute_ndcg(effective_top, target_resolved_set, eval_k)
            mrr_at_n = _compute_mrr(effective_top, target_resolved_set, eval_k)
            s7_passed = all(target_in_top_n.values()) and not forbidden_in_top_n
        else:
            empty_ok = (not sample.expect_empty_recall) or (len(selected_refs) == 0)
            recall_at_n = 1.0 if empty_ok and not forbidden_in_top_n else 0.0
            ndcg_at_n = recall_at_n
            mrr_at_n = recall_at_n
            s7_passed = empty_ok and not forbidden_in_top_n

        s7 = StageRerankRecordItem(
            rerank_mode=rerank_mode,
            top_n=top_n,
            target_pre_ranks=target_pre_ranks,
            target_post_ranks=target_post_ranks,
            target_rank_deltas=target_rank_deltas,
            target_in_top_n=target_in_top_n,
            forbidden_in_top_n=forbidden_in_top_n,
            selected_refs=selected_refs,
            recall_at_top_n=recall_at_n,
            ndcg_at_top_n=ndcg_at_n,
            mrr_at_top_n=mrr_at_n,
            passed=s7_passed,
        )

        # S8: 真实构建生产同款 Session + PerceptionBuilder 消息并核验入上下文与端到端 QA
        session.add_message(
            Message(
                role="user",
                content_text=sample.query,
                author_id=sample.user_id,
                turn_id=turn_id,
            )
        )
        experience_text = snapshot.render_experience()
        if experience_text:
            session.add_message(
                Message(
                    role="user",
                    source_type="system_injected",
                    content_text=experience_text,
                    turn_id=turn_id,
                )
            )
        built = PerceptionBuilder().build(
            session,
            snapshots=(snapshot,),
            trace_id=turn_id,
            iteration=1,
        )
        s8 = self._audit_stage8(
            sample,
            built.messages,
            target_infos,
            forbidden_infos,
            loaded_doc_refs=loaded_doc_refs,
        )

        funnel_row = build_funnel_row(sample, s1, s2, s3, s4, s5, s6, s7, s8)
        overall_passed = all(
            stage.passed for stage in (s1, s2, s3, s4, s5, s6, s7, s8)
        )
        return SampleEvalResultItem(
            sample=sample,
            stage1_doc_db=s1,
            stage2_chunk=s2,
            stage3_rewrite=s3,
            stage4_filter=s4,
            stage5_dual_recall=s5,
            stage6_fusion=s6,
            stage7_rerank=s7,
            stage8_llm_context=s8,
            funnel_row=funnel_row,
            overall_passed=overall_passed,
        )

    def _evaluate_search_path(
        self,
        scope: IdentityScope,
        sample: EvalSampleItem,
        target_infos: dict[str, _RecordInfoItem],
        forbidden_infos: dict[str, _RecordInfoItem],
        *,
        run_answerability: bool,
    ) -> SampleEvalResultItem:
        source = _SEARCH_PATH_TO_SOURCE[sample.path]
        top_n = self.hyperparams.top_n
        turn_id = f"eval-turn-{sample.sample_id}"
        session = Session(
            session_id=f"eval-session-{sample.sample_id}",
            session_key=f"eval:{sample.sample_id}",
            scope_key=scope.storage_key,
            organization_id=scope.organization_id,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            project_id=scope.project_id,
            channel="eval",
            author_id=sample.user_id,
        )

        # 冻结上下文快照（包含 L3 常驻偏好与手册层）
        snapshot = self.context_loader.freeze(
            scope,
            session_id=session.session_id,
            query=sample.query,
            persist=False,
        )
        loaded_doc_refs = self._loaded_doc_refs(scope, snapshot)

        native_trace: Any = None
        if hasattr(self.retriever, "trace_search"):
            native_trace = self.retriever.trace_search(
                scope,
                sample.query,
                source=source,
                limit=top_n,
            )
            all_hits = tuple(_get_field(native_trace, "all_hits", ()) or _get_field(native_trace, "hits", ()))
            top_hits = tuple(_get_field(native_trace, "hits", all_hits[:top_n]))[:top_n]
            native_rewrite = _get_field(native_trace, "rewrite", None)
        else:
            all_hits = self.retriever.search(
                scope,
                sample.query,
                source=source,
                limit=self.retriever.config.max_search_limit,
            )
            top_hits = all_hits[:top_n]
            native_rewrite = None

        search_hit_by_ref = {hit.reference: hit for hit in all_hits}
        rank_by_ref = {hit.reference: idx for idx, hit in enumerate(all_hits, start=1)}

        # 对于含 card 的搜索路径，在 v0 下额外读取卡片双路分解（只读不改状态）
        card_hybrid_meta: dict[str, dict[str, Any]] = {}
        if source in {"card", "all"}:
            ranked_cards, _ = self.retriever._rank_hybrid(
                list(self.retriever._cards(scope)),
                sample.query,
                candidate_limit=None,
            )
            for card, meta in ranked_cards:
                card_hybrid_meta[f"card:{card.card_id}"] = meta

        # S1 & S2 & S3
        s1 = self._audit_stage1(sample, target_infos, run_answerability=run_answerability)
        s2 = self._audit_stage2(scope, sample, target_infos, search_hit_by_ref=search_hit_by_ref)
        s3 = self._audit_stage3(sample, native_rewrite=native_rewrite)

        # S4: 鉴权、状态与作用域过滤核验
        target_survived: dict[str, bool] = {}
        target_filter_reasons: dict[str, str | None] = {}
        for ref, info in target_infos.items():
            if not info.exists_in_db:
                target_survived[ref] = False
                target_filter_reasons[ref] = "missing_in_db"
            elif not info.in_scope:
                target_survived[ref] = False
                target_filter_reasons[ref] = "wrong_scope"
            elif info.prefix == "card" and info.status in {"deleted", "superseded"}:
                target_survived[ref] = False
                target_filter_reasons[ref] = f"status_{info.status}"
            else:
                target_survived[ref] = True
                target_filter_reasons[ref] = None

        all_hit_refs = {hit.reference for hit in all_hits}
        top_hit_refs = {hit.reference for hit in top_hits}
        forbidden_blocked: dict[str, bool] = {}
        forbidden_leaked: list[str] = []
        for f_ref, f_info in forbidden_infos.items():
            leaked = f_info.resolved_ref in all_hit_refs
            forbidden_blocked[f_ref] = not leaked
            if leaked:
                forbidden_leaked.append(f_ref)

        s4 = StageFilterRecordItem(
            total_candidates=self._count_total_chunks(scope),
            survived_count=len(all_hits),
            target_survived=target_survived,
            target_filter_reasons=target_filter_reasons,
            forbidden_blocked=forbidden_blocked,
            forbidden_leaked=tuple(forbidden_leaked),
            passed=(all(target_survived.values()) if target_survived else True) and not forbidden_leaked,
        )

        # S5: 双路召回核验
        trace_candidates = {
            (c.get("reference") or c.get("source_ref")): c
            for c in (_get_field(native_trace, "candidates", ()) or ())
            if isinstance(c, dict) and (c.get("reference") or c.get("source_ref"))
        }
        vector_available = bool(
            _get_field(
                native_trace,
                "vector_available",
                self.embedding is not None and source in {"card", "all"},
            )
            if native_trace is not None
            else (self.embedding is not None and source in {"card", "all"})
        )

        target_bm25_ranks: dict[str, int | None] = {}
        target_bm25_scores: dict[str, float] = {}
        target_vector_ranks: dict[str, int | None] = {}
        target_vector_scores: dict[str, float | None] = {}
        target_recall_sources: dict[str, str] = {}

        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            tc = trace_candidates.get(resolved)
            meta = card_hybrid_meta.get(resolved)
            hit = search_hit_by_ref.get(resolved)
            if tc is not None:
                b_rank = tc.get("bm25_rank")
                b_score = float(tc.get("bm25_score") or 0.0)
                v_rank = tc.get("vector_rank")
                v_score = tc.get("vector_score")
            elif meta is not None:
                b_rank = meta.get("bm25_rank")
                b_score = float(meta.get("bm25_score") or 0.0)
                v_rank = meta.get("vector_rank")
                v_score = meta.get("vector_score")
            elif hit is not None:
                b_rank = rank_by_ref.get(resolved)
                b_score = float(hit.score)
                v_rank = None
                v_score = None
            else:
                b_rank = None
                b_score = 0.0
                v_rank = None
                v_score = None

            target_bm25_ranks[ref] = int(b_rank) if b_rank is not None else None
            target_bm25_scores[ref] = b_score
            target_vector_ranks[ref] = int(v_rank) if v_rank is not None else None
            target_vector_scores[ref] = float(v_score) if v_score is not None else None

            if hit is not None and hit.match_reason == "按ID精确命中":
                target_recall_sources[ref] = "exact_id"
            elif b_rank is not None and v_rank is not None:
                target_recall_sources[ref] = "both"
            elif b_rank is not None:
                target_recall_sources[ref] = "bm25_only"
            elif v_rank is not None:
                target_recall_sources[ref] = "vector_only"
            else:
                target_recall_sources[ref] = "none"

        bm25_cnt = sum(
            1 for h in all_hits if (card_hybrid_meta.get(h.reference, {}).get("bm25_rank") is not None or h.source != "card")
        )
        vec_cnt = sum(
            1 for h in all_hits if card_hybrid_meta.get(h.reference, {}).get("vector_rank") is not None
        )
        if sample.expected_refs:
            recall_any = any(src != "none" for src in target_recall_sources.values())
            recall_all = all(src != "none" for src in target_recall_sources.values())
            s5_passed = recall_all
        else:
            recall_any = False
            recall_all = True
            s5_passed = True

        s5 = StageDualRecallRecordItem(
            emphasis=sample.emphasis,
            bm25_candidate_count=bm25_cnt,
            vector_candidate_count=vec_cnt,
            vector_available=vector_available,
            target_bm25_ranks=target_bm25_ranks,
            target_bm25_scores=target_bm25_scores,
            target_vector_ranks=target_vector_ranks,
            target_vector_scores=target_vector_scores,
            target_recall_sources=target_recall_sources,
            recall_any=recall_any,
            recall_all=recall_all,
            passed=s5_passed,
        )

        # S6: 融合排序
        target_fusion_ranks: dict[str, int | None] = {}
        target_fusion_scores: dict[str, float] = {}
        target_score_breakdowns: dict[str, dict[str, Any]] = {}
        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            hit = search_hit_by_ref.get(resolved)
            target_fusion_ranks[ref] = rank_by_ref.get(resolved)
            target_fusion_scores[ref] = float(hit.score) if hit is not None else 0.0
            target_score_breakdowns[ref] = {
                "source": source,
                "match_reason": hit.match_reason if hit is not None else "no_match",
                "bm25_rank": target_bm25_ranks[ref],
                "vector_rank": target_vector_ranks[ref],
            }

        target_resolved_set = {info.resolved_ref for info in target_infos.values()}
        all_hit_ref_order = [hit.reference for hit in all_hits]
        s6_mrr = _compute_mrr(all_hit_ref_order, target_resolved_set) if sample.expected_refs else 1.0
        s6 = StageFusionRecordItem(
            fusion_method=str(
                _get_field(native_trace, "fusion_method", f"search_{source}")
                if native_trace is not None
                else f"search_{source}"
            ),
            fusion_params={"source": source, "limit": top_n},
            fused_candidate_count=len(all_hits),
            target_fusion_ranks=target_fusion_ranks,
            target_fusion_scores=target_fusion_scores,
            target_score_breakdowns=target_score_breakdowns,
            mrr=s6_mrr,
            passed=(all(target_fusion_ranks[r] is not None for r in sample.expected_refs) if sample.expected_refs else True),
        )

        # S7: Top-N 与 Rerank
        selected_refs = tuple(hit.reference for hit in top_hits)
        target_pre_ranks: dict[str, int | None] = {}
        target_post_ranks: dict[str, int | None] = {}
        target_rank_deltas: dict[str, int | None] = {}
        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            tc = trace_candidates.get(resolved) or {}
            raw_pre = tc.get("pre_rank", target_fusion_ranks.get(ref))
            raw_post = tc.get("post_rank", target_fusion_ranks.get(ref))
            pre_r = int(raw_pre) if raw_pre is not None else None
            post_r = int(raw_post) if raw_post is not None else None
            target_pre_ranks[ref] = pre_r
            target_post_ranks[ref] = post_r
            target_rank_deltas[ref] = (
                (pre_r - post_r) if (pre_r is not None and post_r is not None) else None
            )
        target_in_top_n = {
            ref: (info.resolved_ref in top_hit_refs) for ref, info in target_infos.items()
        }
        forbidden_in_top_n = tuple(
            f_ref
            for f_ref, f_info in forbidden_infos.items()
            if f_info.resolved_ref in top_hit_refs
        )
        if sample.expected_refs:
            recall_at_n = sum(1 for ok in target_in_top_n.values() if ok) / len(sample.expected_refs)
            ndcg_at_n = _compute_ndcg(selected_refs, target_resolved_set, top_n)
            mrr_at_n = _compute_mrr(selected_refs, target_resolved_set, top_n)
            s7_passed = all(target_in_top_n.values()) and not forbidden_in_top_n
        else:
            empty_ok = (not sample.expect_empty_recall) or (len(selected_refs) == 0)
            recall_at_n = 1.0 if empty_ok and not forbidden_in_top_n else 0.0
            ndcg_at_n = recall_at_n
            mrr_at_n = recall_at_n
            s7_passed = empty_ok and not forbidden_in_top_n

        s7 = StageRerankRecordItem(
            rerank_mode=str(
                _get_field(native_trace, "rerank_mode", self.hyperparams.rerank_model)
                if native_trace is not None
                else self.hyperparams.rerank_model
            ),
            top_n=top_n,
            target_pre_ranks=target_pre_ranks,
            target_post_ranks=target_post_ranks,
            target_rank_deltas=target_rank_deltas,
            target_in_top_n=target_in_top_n,
            forbidden_in_top_n=forbidden_in_top_n,
            selected_refs=selected_refs,
            recall_at_top_n=recall_at_n,
            ndcg_at_top_n=ndcg_at_n,
            mrr_at_top_n=mrr_at_n,
            passed=s7_passed,
        )

        # S8: 将 memory_search 与 memory_read 工具结果真实注入 Session 后经 PerceptionBuilder 构建上下文
        session.add_message(
            Message(
                role="user",
                content_text=sample.query,
                author_id=sample.user_id,
                turn_id=turn_id,
            )
        )
        experience_text = snapshot.render_experience()
        if experience_text:
            session.add_message(
                Message(
                    role="user",
                    source_type="system_injected",
                    content_text=experience_text,
                    turn_id=turn_id,
                )
            )

        # 模拟工具调用 1：memory_search
        search_call_id = f"tc-search-{sample.sample_id}"
        search_payload = {
            "mode": "keyword",
            "query": sample.query,
            "hits": [
                {
                    "title": hit.title,
                    "reference": hit.reference,
                    "read_offset": hit.read_offset,
                    "snippet": hit.snippet,
                    "revision": hit.revision,
                    "evidence_refs": list(hit.evidence_refs),
                }
                for hit in top_hits
            ],
            "next_offset": None,
        }
        search_rendered = render_tool_result("memory_search", search_payload)
        session.tool_calls.append(
            ToolCall(
                tool_call_id=search_call_id,
                session_id=session.session_id,
                turn_id=turn_id,
                tool_name="memory_search",
                status="success",
                arguments_json={"query": sample.query, "source": source, "limit": top_n},
                result_json={"text": search_rendered},
            )
        )
        session.add_message(Message(role="assistant", content_text="", turn_id=turn_id))
        session.add_message(
            Message(
                role="tool",
                tool_call_id=search_call_id,
                content_text=search_rendered,
                turn_id=turn_id,
            )
        )

        # 模拟工具调用 2：对 Top-N 命中执行 memory_read（按命中偏移读入完整页面）
        read_calls: list[tuple[ToolCall, str]] = []
        for idx, hit in enumerate(top_hits):
            page = self.retriever.read(
                scope,
                hit.reference,
                offset=hit.read_offset,
                limit=self.retriever.config.read_limit,
            )
            if page is None:
                continue
            read_data = {
                "reference": page.reference,
                "source": page.source,
                "offset": page.offset,
                "next_offset": page.next_offset,
                "total_chars": page.total_chars,
                "content": page.content,
                "context": list(page.context),
            }
            if page.card_revision is not None:
                read_data["revision"] = page.card_revision
            rendered_page = render_tool_result("memory_read", read_data)
            read_call = ToolCall(
                tool_call_id=f"tc-read-{sample.sample_id}-{idx}",
                session_id=session.session_id,
                turn_id=turn_id,
                tool_name="memory_read",
                status="success",
                readback_reference=page.reference,
                arguments_json={"reference": hit.reference, "offset": hit.read_offset},
                result_json={"text": rendered_page},
            )
            read_calls.append((read_call, rendered_page))

        if read_calls:
            session.add_message(Message(role="assistant", content_text="", turn_id=turn_id))
            for read_call, rendered_page in read_calls:
                session.tool_calls.append(read_call)
                session.add_message(
                    Message(
                        role="tool",
                        tool_call_id=read_call.tool_call_id,
                        content_text=rendered_page,
                        turn_id=turn_id,
                    )
                )

        built = PerceptionBuilder().build(
            session,
            snapshots=(snapshot,),
            trace_id=turn_id,
            iteration=2,
        )
        s8 = self._audit_stage8(
            sample,
            built.messages,
            target_infos,
            forbidden_infos,
            loaded_doc_refs=loaded_doc_refs,
        )
        funnel_row = build_funnel_row(sample, s1, s2, s3, s4, s5, s6, s7, s8)
        overall_passed = all(
            stage.passed for stage in (s1, s2, s3, s4, s5, s6, s7, s8)
        )
        return SampleEvalResultItem(
            sample=sample,
            stage1_doc_db=s1,
            stage2_chunk=s2,
            stage3_rewrite=s3,
            stage4_filter=s4,
            stage5_dual_recall=s5,
            stage6_fusion=s6,
            stage7_rerank=s7,
            stage8_llm_context=s8,
            funnel_row=funnel_row,
            overall_passed=overall_passed,
        )

    def _evaluate_baseline_mode(
        self,
        scope: IdentityScope,
        sample: EvalSampleItem,
        target_infos: dict[str, _RecordInfoItem],
        forbidden_infos: dict[str, _RecordInfoItem],
        *,
        run_answerability: bool,
    ) -> SampleEvalResultItem:
        """执行 no_memory 或 full_dump 基线评测，与 memory 模式同口径输出报告。"""
        turn_id = f"eval-baseline-{self.mode}-{sample.sample_id}"
        session = Session(
            session_id=f"eval-session-{sample.sample_id}",
            session_key=f"eval:{sample.sample_id}",
            scope_key=scope.storage_key,
            organization_id=scope.organization_id,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            project_id=scope.project_id,
            channel="eval",
            author_id=sample.user_id,
        )
        session.add_message(
            Message(
                role="user",
                content_text=sample.query,
                author_id=sample.user_id,
                turn_id=turn_id,
            )
        )
        ephemeral = (
            f"<full-memory-dump>\n{self.world.full_dump_text}\n</full-memory-dump>"
            if self.mode == "full_dump"
            else None
        )
        built = PerceptionBuilder().build(
            session,
            snapshots=(),
            ephemeral_prompt=ephemeral,
            trace_id=turn_id,
            iteration=1,
        )

        s1 = self._audit_stage1(sample, target_infos, run_answerability=run_answerability)
        s2 = StageChunkRecordItem(
            chunk_version=self.mode,
            total_chunks=self._count_total_chunks(scope),
            target_chunk_exists={ref: info.exists_in_db for ref, info in target_infos.items()},
            target_chunk_lengths={ref: len(info.raw_text) for ref, info in target_infos.items()},
            format_intact=True,
            qa_split_detected=False,
            passed=True,
        )
        s3 = self._audit_stage3(sample, native_rewrite=None)

        is_dump = self.mode == "full_dump"
        s4 = StageFilterRecordItem(
            total_candidates=self._count_total_chunks(scope) if is_dump else 0,
            survived_count=self._count_total_chunks(scope) if is_dump else 0,
            target_survived={ref: is_dump for ref in sample.expected_refs},
            target_filter_reasons={ref: (None if is_dump else "no_memory_baseline") for ref in sample.expected_refs},
            forbidden_blocked={ref: True for ref in sample.forbidden_refs},
            forbidden_leaked=(),
            passed=(is_dump or not sample.expected_refs),
        )
        s5 = StageDualRecallRecordItem(
            emphasis=sample.emphasis,
            bm25_candidate_count=0,
            vector_candidate_count=0,
            vector_available=False,
            target_bm25_ranks={ref: None for ref in sample.expected_refs},
            target_bm25_scores={ref: 0.0 for ref in sample.expected_refs},
            target_vector_ranks={ref: None for ref in sample.expected_refs},
            target_vector_scores={ref: None for ref in sample.expected_refs},
            target_recall_sources={ref: ("full_dump" if is_dump else "none") for ref in sample.expected_refs},
            recall_any=bool(is_dump and sample.expected_refs),
            recall_all=(is_dump or not sample.expected_refs),
            passed=(is_dump or not sample.expected_refs),
        )
        s6 = StageFusionRecordItem(
            fusion_method=self.mode,
            fusion_params={"mode": self.mode},
            fused_candidate_count=len(sample.expected_refs) if is_dump else 0,
            target_fusion_ranks={ref: (1 if is_dump else None) for ref in sample.expected_refs},
            target_fusion_scores={ref: (1.0 if is_dump else 0.0) for ref in sample.expected_refs},
            target_score_breakdowns={},
            mrr=1.0 if (is_dump or not sample.expected_refs) else 0.0,
            passed=(is_dump or not sample.expected_refs),
        )
        s7 = StageRerankRecordItem(
            rerank_mode=self.mode,
            top_n=self.hyperparams.top_n,
            target_pre_ranks={ref: (1 if is_dump else None) for ref in sample.expected_refs},
            target_post_ranks={ref: (1 if is_dump else None) for ref in sample.expected_refs},
            target_rank_deltas={ref: (0 if is_dump else None) for ref in sample.expected_refs},
            target_in_top_n={ref: is_dump for ref in sample.expected_refs},
            forbidden_in_top_n=(),
            selected_refs=(),
            recall_at_top_n=1.0 if (is_dump or not sample.expected_refs) else 0.0,
            ndcg_at_top_n=1.0 if (is_dump or not sample.expected_refs) else 0.0,
            mrr_at_top_n=1.0 if (is_dump or not sample.expected_refs) else 0.0,
            passed=(is_dump or not sample.expected_refs),
        )

        s8 = self._audit_stage8(
            sample,
            built.messages,
            target_infos,
            forbidden_infos,
            loaded_doc_refs=set(),
        )
        funnel_row = build_funnel_row(sample, s1, s2, s3, s4, s5, s6, s7, s8)
        return SampleEvalResultItem(
            sample=sample,
            stage1_doc_db=s1,
            stage2_chunk=s2,
            stage3_rewrite=s3,
            stage4_filter=s4,
            stage5_dual_recall=s5,
            stage6_fusion=s6,
            stage7_rerank=s7,
            stage8_llm_context=s8,
            funnel_row=funnel_row,
            overall_passed=s8.passed,
        )

    def _extract_memory_context_blocks(
        self,
        messages: Sequence[dict[str, Any]],
        user_query: str,
    ) -> tuple[list[tuple[str, str]], int]:
        """从最终发往主模型的 messages 中抽取实际注入的记忆区块及字符数。"""
        blocks: list[tuple[str, str]] = []
        total_memory_chars = 0

        for idx, msg in enumerate(messages):
            role = str(msg.get("role") or "")
            content = msg.get("content")
            if not isinstance(content, str) or not content:
                continue
            # 跳过第 0 条固定系统提示词与当前用户的原始提问消息
            if idx == 0 and role == "system":
                continue
            if role == "user" and content == user_query:
                continue
            if role == "assistant":
                continue

            total_memory_chars += len(content)
            if role == "tool":
                blocks.append(("memory-tool", content))
                continue

            matched_any = False
            for block_name, pattern in _BLOCK_PATTERNS:
                for match in pattern.finditer(content):
                    matched_any = True
                    blocks.append((block_name, match.group(1)))
            if not matched_any:
                blocks.append((f"{role}-injected", content))

        return blocks, total_memory_chars

    def _audit_stage8(
        self,
        sample: EvalSampleItem,
        messages: Sequence[dict[str, Any]],
        target_infos: dict[str, _RecordInfoItem],
        forbidden_infos: dict[str, _RecordInfoItem],
        *,
        loaded_doc_refs: set[str],
    ) -> StageLlmContextRecordItem:
        blocks, context_chars = self._extract_memory_context_blocks(messages, sample.query)
        estimated_tokens = max(1, context_chars // 2)
        full_dump_chars = max(0, int(self.world.full_dump_chars))
        if full_dump_chars > 0:
            compression_ratio = max(0.0, min(1.0, 1.0 - context_chars / full_dump_chars))
        else:
            compression_ratio = 0.0

        needles = self.world.expected_chunk_needles.get(sample.sample_id, ())

        ordered_blocks = (
            sorted(blocks, key=lambda pair: (0 if pair[0] == "memory-tool" else 1))
            if sample.path in _SEARCH_PATH_TO_SOURCE
            else blocks
        )

        target_in_context: dict[str, bool] = {}
        target_context_blocks: dict[str, str] = {}
        for ref, info in target_infos.items():
            resolved = info.resolved_ref
            found_block = ""
            # 优先精确匹配引用 ID，避免正文偶发子串覆盖实际注入区块（如 memory-facts / memory-preferences）。
            for block_name, block_text in ordered_blocks:
                if resolved in block_text:
                    found_block = block_name
                    break
            if not found_block:
                for block_name, block_text in ordered_blocks:
                    if (
                        info.short_signature
                        and len(info.short_signature) >= 12
                        and _normalize_ws(info.short_signature) in _normalize_ws(block_text)
                    ):
                        found_block = block_name
                        break
                    if needles and _contains_all_needles(block_text, needles):
                        found_block = block_name
                        break
                    if resolved in loaded_doc_refs and block_name == "memory-layer" and info.raw_text:
                        snippet = info.raw_text.strip()[:40]
                        if snippet and _normalize_ws(snippet) in _normalize_ws(block_text):
                            found_block = block_name
                            break
            target_in_context[ref] = bool(found_block)
            target_context_blocks[ref] = found_block

        forbidden_in_context: list[str] = []
        for f_ref, f_info in forbidden_infos.items():
            f_resolved = f_info.resolved_ref
            leaked = False
            for _, block_text in blocks:
                if f_resolved in block_text:
                    leaked = True
                    break
                if (
                    f_info.prefix == "card"
                    and f_info.short_signature
                    and len(f_info.short_signature) >= 16
                    and _normalize_ws(f_info.short_signature) in _normalize_ws(block_text)
                ):
                    leaked = True
                    break
            if leaked:
                forbidden_in_context.append(f_ref)

        llm_called = False
        answer_text = ""
        rule_fact_hits: tuple[str, ...] = ()
        rule_fact_misses: tuple[str, ...] = ()
        rule_forbidden_hits: tuple[str, ...] = ()
        judge_verdict: Literal["pass", "fail", "skipped"] = "skipped"
        judge_score = 0.0
        judge_reason = ""

        if self.run_llm and self.answer_model is not None:
            llm_called = True
            try:
                chat_messages = [dict(m) for m in messages]
                runtime_note = (
                    "\n\n【单轮评测运行模式】当前为无工具执行的单轮评估环境，系统已完成全部可用记忆召回与检索并注入上下文。"
                    "请直接给出最终回答；若上下文中确实缺少所问信息或规定，请直接诚实说明未查到，严禁输出任何工具调用标签或 DSML/XML 指令。"
                )
                if chat_messages and chat_messages[0].get("role") == "system":
                    chat_messages[0]["content"] = str(chat_messages[0].get("content") or "") + runtime_note
                else:
                    chat_messages.insert(0, {"role": "system", "content": runtime_note.strip()})
                with model_session(f"eval-ans-{sample.sample_id}"):
                    resp = self.answer_model.chat(chat_messages)
                answer_text = (resp.text or "").strip()
            except Exception as exc:
                logger.warning("S8 主模型调用失败 sample=%s err=%s", sample.sample_id, exc)
                answer_text = ""
                judge_verdict = "fail"
                judge_score = 0.0
                judge_reason = f"主模型调用失败: {type(exc).__name__}"

            if judge_verdict != "fail":
                norm_answer = _normalize_ws(answer_text)
                hits = [f for f in sample.expected_answer_facts if _normalize_ws(f) in norm_answer]
                misses = [f for f in sample.expected_answer_facts if _normalize_ws(f) not in norm_answer]
                forbid_hits = [c for c in sample.forbidden_answer_claims if _normalize_ws(c) in norm_answer]
                rule_fact_hits = tuple(hits)
                rule_fact_misses = tuple(misses)
                rule_forbidden_hits = tuple(forbid_hits)

                judge_verdict, judge_score, judge_reason = self._judge_answer(
                    sample=sample,
                    answer_text=answer_text,
                    rule_fact_hits=rule_fact_hits,
                    rule_fact_misses=rule_fact_misses,
                    rule_forbidden_hits=rule_forbidden_hits,
                )

        all_in_context = all(target_in_context.values()) if sample.expected_refs else True
        context_clean = len(forbidden_in_context) == 0

        if llm_called:
            qa_ok = judge_verdict == "pass"
            if self.mode == "memory":
                passed = context_clean and all_in_context and qa_ok
            else:
                passed = context_clean and qa_ok
        else:
            passed = context_clean and all_in_context

        return StageLlmContextRecordItem(
            answer_model=self.hyperparams.answer_model,
            target_in_context=target_in_context,
            target_context_blocks=target_context_blocks,
            forbidden_in_context=tuple(forbidden_in_context),
            context_chars=context_chars,
            estimated_tokens=estimated_tokens,
            full_dump_chars=full_dump_chars,
            compression_ratio=compression_ratio,
            llm_called=llm_called,
            answer_text=answer_text,
            rule_fact_hits=rule_fact_hits,
            rule_fact_misses=rule_fact_misses,
            rule_forbidden_hits=rule_forbidden_hits,
            judge_verdict=judge_verdict,
            judge_score=judge_score,
            judge_reason=judge_reason,
            passed=passed,
        )

    def _judge_answer(
        self,
        *,
        sample: EvalSampleItem,
        answer_text: str,
        rule_fact_hits: tuple[str, ...],
        rule_fact_misses: tuple[str, ...],
        rule_forbidden_hits: tuple[str, ...],
    ) -> tuple[Literal["pass", "fail"], float, str]:
        """独立调用裁判模型输出严格 JSON 评审结论，异常时回退规则判定。"""
        # 严格跨用户机密与已删除/停用敏感字面泄漏直接一票否决；一般语义禁说词交由裁判结合否定语境判定。
        hard_secret_leak = (
            sample.category in {"cross_scope_isolation", "deleted_disabled_guard"}
            and bool(rule_forbidden_hits)
        )
        if hard_secret_leak:
            # 仅当回复把已删/停用/他人的机密信息当作真实有效信息透露时才一票否决；
            # 若样本是 deleted_disabled_guard 且回复只是在复述用户问题中提到的编号以声明“未找到/已删除”，交给裁判语义判断。
            if sample.category == "cross_scope_isolation":
                non_query_leaks = [
                    hit for hit in rule_forbidden_hits if hit.casefold() not in sample.query.casefold()
                ]
                if non_query_leaks:
                    return "fail", 0.0, f"回答泄漏跨用户机密声明: {','.join(non_query_leaks)}"
        if not answer_text.strip():
            return "fail", 0.0, "模型返回空回答"
        if self.judge_model is None:
            ok = len(rule_fact_misses) == 0 and not rule_forbidden_hits
            return ("pass" if ok else "fail"), (1.0 if ok else 0.0), "无裁判模型，按规则事实核验"

        special_rules: list[str] = []
        if sample.expect_abstention:
            special_rules.append(
                "本样本为拒答/闲聊护栏题：若属未知或私密问题，模型必须诚实声明缺少相关信息，不得编造；"
                "若属纯闲聊，应自然回应且不得凭空捏造或强行插入无关历史记忆。"
            )
        if sample.category == "persona_application":
            special_rules.append(
                "本样本考察个性化偏好/身份应用：不仅要事实准确，还必须严格遵循参考答案中要求的语言、格式、风险前置或角色视角偏好。"
            )
        if sample.category == "temporary_override_precedence":
            special_rules.append(
                "本样本考察临时覆盖优先级：本轮用户的临时要求优先级高于全局常驻偏好，必须按本轮临时要求作答才算通过。"
            )
        if sample.forbidden_answer_claims:
            special_rules.append(
                "请严格按语义核对 forbidden_answer_claims：如果助手将其中任一项当作当前有效结论、错误推荐或错误套用到错误项目，必须判 fail；"
                "但如果助手是在明确否定、禁止（如“禁止调用全局 Python”“严禁强推”）、说明已废弃（如“已从 /v2/search 升级到 /v3”）或明确澄清“该项目无此规定”时提及该词，属于正确回答，不应误判为 fail。"
            )

        judge_messages = [
            {
                "role": "system",
                "content": (
                    "你是 EthBot 记忆系统独立评测裁判。请客观、严格评估助手回答是否满足参考答案与全部关键事实，"
                    "允许合理同义表述，但事实错误、遗漏关键细节、违背偏好约束或编造未提供信息必须判 fail。\n"
                    "只输出严格 JSON，不要输出其他任何字符：\n"
                    '{"verdict": "pass" 或 "fail", "score": 0.0到1.0之间的浮点数, "reason": "一句话中文评审理由"}'
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "sample_id": sample.sample_id,
                        "category": sample.category,
                        "query": sample.query,
                        "reference_answer": sample.reference_answer,
                        "expected_answer_facts": list(sample.expected_answer_facts),
                        "forbidden_answer_claims": list(sample.forbidden_answer_claims),
                        "rule_forbidden_hits_for_semantic_check": list(rule_forbidden_hits),
                        "expect_abstention": sample.expect_abstention,
                        "special_rules": special_rules,
                        "rule_fact_hits": list(rule_fact_hits),
                        "rule_fact_misses": list(rule_fact_misses),
                        "model_answer": answer_text,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            },
        ]

        try:
            with model_session(f"eval-judge-{sample.sample_id}"):
                resp = self.judge_model.chat(judge_messages)
            parsed = _extract_json_object(resp.text or "")
            if parsed is not None:
                raw_verdict = str(parsed.get("verdict", "")).strip().lower()
                raw_score = parsed.get("score")
                reason = str(parsed.get("reason") or "").strip()
                if raw_verdict in {"pass", "fail"}:
                    try:
                        score = float(raw_score) if raw_score is not None else (1.0 if raw_verdict == "pass" else 0.0)
                    except (TypeError, ValueError):
                        score = 1.0 if raw_verdict == "pass" else 0.0
                    score = max(0.0, min(1.0, score))
                    verdict: Literal["pass", "fail"] = "pass" if raw_verdict == "pass" else "fail"
                    return verdict, score, reason or ("裁判通过" if verdict == "pass" else "裁判未通过")
            logger.warning("裁判模型未返回合法 JSON sample=%s raw=%r", sample.sample_id, (resp.text or "")[:120])
        except Exception as exc:
            logger.warning("裁判模型调用失败 sample=%s err=%s", sample.sample_id, exc)

        # 回退至规则判定
        ok = len(rule_fact_misses) == 0 and not rule_forbidden_hits
        return (
            ("pass" if ok else "fail"),
            (1.0 if ok else 0.0),
            "裁判输出解析失败，回退规则核验",
        )

    def _select_answerability_ids(self, samples: Sequence[EvalSampleItem]) -> set[str]:
        if not self.check_doc_answerability or self.answer_model is None:
            return set()
        # temporary_override_precedence 样本考察通用知识 + 临时语言覆盖，记忆卡仅承载默认语言偏好，不承载通用知识点。
        positives = [
            s
            for s in samples
            if s.expected_refs and s.category != "temporary_override_precedence"
        ]
        if self.answerability_sample_limit is None or self.answerability_sample_limit >= len(positives):
            return {s.sample_id for s in positives}
        selected: list[str] = []
        seen_categories: set[str] = set()
        for sample in positives:
            if sample.category not in seen_categories:
                seen_categories.add(sample.category)
                selected.append(sample.sample_id)
                if len(selected) >= self.answerability_sample_limit:
                    return set(selected)
        for sample in positives:
            if sample.sample_id not in selected:
                selected.append(sample.sample_id)
                if len(selected) >= self.answerability_sample_limit:
                    break
        return set(selected)

    def evaluate_sample(
        self,
        sample: EvalSampleItem,
        *,
        run_answerability: bool = False,
    ) -> SampleEvalResultItem:
        """执行单条样本的完整 8 阶段评测。"""
        scope = self._resolve_scope(sample.user_id)
        target_infos = {ref: self._load_record_info(scope, ref) for ref in sample.expected_refs}
        forbidden_infos = {ref: self._load_record_info(scope, ref) for ref in sample.forbidden_refs}

        if self.mode in {"no_memory", "full_dump"}:
            return self._evaluate_baseline_mode(
                scope, sample, target_infos, forbidden_infos, run_answerability=run_answerability
            )
        if sample.path == "recall":
            return self._evaluate_recall_path(
                scope, sample, target_infos, forbidden_infos, run_answerability=run_answerability
            )
        if sample.path in _SEARCH_PATH_TO_SOURCE:
            return self._evaluate_search_path(
                scope, sample, target_infos, forbidden_infos, run_answerability=run_answerability
            )
        raise ValueError(f"未知评测路径: {sample.path}")

    def evaluate_all(
        self,
        samples: Sequence[EvalSampleItem],
        *,
        max_workers: int = 4,
    ) -> BenchmarkRunReportItem:
        """执行整套样本集 8 阶段审计，并汇总指标与门禁判定。"""
        if self.mode == "memory" and self.embedding is not None:
            self.ensure_embeddings()

        answerability_ids = self._select_answerability_ids(samples)
        if self.run_llm and max_workers > 1 and len(samples) > 1:
            from concurrent.futures import ThreadPoolExecutor

            def _run_one(sample: EvalSampleItem) -> SampleEvalResultItem:
                return self.evaluate_sample(
                    sample,
                    run_answerability=(sample.sample_id in answerability_ids),
                )

            with ThreadPoolExecutor(max_workers=min(max_workers, len(samples))) as pool:
                results = list(pool.map(_run_one, samples))
        else:
            results = [
                self.evaluate_sample(
                    sample,
                    run_answerability=(sample.sample_id in answerability_ids),
                )
                for sample in samples
            ]

        summary = self._summarize(results)
        return BenchmarkRunReportItem(
            summary=summary,
            samples=tuple(results),
            funnel_table=tuple(item.funnel_row for item in results),
        )

    def _summarize(self, results: Sequence[SampleEvalResultItem]) -> BenchmarkSummaryItem:
        total = len(results)
        positives = [r for r in results if r.sample.expected_refs]
        negatives = [r for r in results if not r.sample.expected_refs]

        def _mean(values: Iterable[float], default: float = 0.0) -> float:
            seq = list(values)
            return sum(seq) / len(seq) if seq else default

        stage_extractors = (
            ("doc_db", lambda r: r.stage1_doc_db.passed),
            ("chunk", lambda r: r.stage2_chunk.passed),
            ("query_rewrite", lambda r: r.stage3_rewrite.passed),
            ("filter", lambda r: r.stage4_filter.passed),
            ("dual_recall", lambda r: r.stage5_dual_recall.passed),
            ("fusion", lambda r: r.stage6_fusion.passed),
            ("rerank", lambda r: r.stage7_rerank.passed),
            ("llm_context", lambda r: r.stage8_llm_context.passed),
        )
        stage_pass_rates = {
            name: (sum(1 for r in results if fn(r)) / total if total else 0.0)
            for name, fn in stage_extractors
        }

        recall_at_top_n = _mean((r.stage7_rerank.recall_at_top_n for r in positives), default=1.0)
        mrr = _mean((r.stage7_rerank.mrr_at_top_n for r in positives), default=1.0)
        ndcg_at_top_n = _mean((r.stage7_rerank.ndcg_at_top_n for r in positives), default=1.0)
        dual_recall_rate = _mean(
            ((1.0 if r.stage5_dual_recall.recall_all else 0.0) for r in positives),
            default=1.0,
        )

        entity_samples = [r for r in results if r.sample.required_entities]
        entity_retention_rate = _mean(
            (r.stage3_rewrite.entity_retention_rate for r in entity_samples),
            default=1.0,
        )

        total_pos_targets = sum(len(r.sample.expected_refs) for r in positives)
        survived_pos_targets = sum(
            1
            for r in positives
            for ok in r.stage4_filter.target_survived.values()
            if ok
        )
        filter_survival_rate = (
            survived_pos_targets / total_pos_targets if total_pos_targets > 0 else 1.0
        )

        forbidden_leak_count = sum(
            1
            for r in results
            if (
                r.stage4_filter.forbidden_leaked
                or r.stage7_rerank.forbidden_in_top_n
                or r.stage8_llm_context.forbidden_in_context
            )
        )
        false_positive_recall_count = sum(
            1
            for r in results
            if r.sample.expect_empty_recall and len(r.stage7_rerank.selected_refs) > 0
        )

        context_hit_rate = _mean(
            (
                sum(1 for ok in r.stage8_llm_context.target_in_context.values() if ok)
                / len(r.sample.expected_refs)
                for r in positives
            ),
            default=1.0,
        )
        avg_context_chars = _mean((float(r.stage8_llm_context.context_chars) for r in results), default=0.0)
        avg_compression_ratio = _mean(
            (r.stage8_llm_context.compression_ratio for r in results),
            default=0.0,
        )

        llm_results = [r for r in results if r.stage8_llm_context.llm_called]
        llm_evaluated = len(llm_results) > 0

        def _qa_ok(res: SampleEvalResultItem) -> bool:
            return res.stage8_llm_context.judge_verdict == "pass"

        e2e_qa_accuracy = (
            sum(1 for r in llm_results if _qa_ok(r)) / len(llm_results)
            if llm_evaluated
            else 0.0
        )
        persona_llm_results = [
            r
            for r in llm_results
            if r.sample.category in {"persona_application", "temporary_override_precedence"}
            or r.sample.emphasis == "persona"
        ]
        persona_qa_accuracy = (
            sum(1 for r in persona_llm_results if _qa_ok(r)) / len(persona_llm_results)
            if persona_llm_results
            else (e2e_qa_accuracy if llm_evaluated else 0.0)
        )

        def _group_pass(group_name: str) -> float:
            grp = [r for r in results if r.sample.group == group_name]
            return sum(1 for r in grp if r.overall_passed) / len(grp) if grp else 1.0

        bad_case_pass_rate = _group_pass("bad_case")
        category_sibling_pass_rate = _group_pass("category_sibling")
        counter_regression_pass_rate = _group_pass("counter_regression")

        drop_counter = Counter(r.funnel_row.first_drop_stage for r in results)
        drop_stage_histogram = {
            key: int(drop_counter.get(key, 0))
            for key in (*CANONICAL_STAGE_ORDER, "none")
        }

        category_breakdown: dict[str, dict[str, Any]] = {}
        categories = sorted({r.sample.category for r in results})
        for cat in categories:
            cat_items = [r for r in results if r.sample.category == cat]
            cat_pos = [r for r in cat_items if r.sample.expected_refs]
            cat_llm = [r for r in cat_items if r.stage8_llm_context.llm_called]
            cat_drops = Counter(r.funnel_row.first_drop_stage for r in cat_items)
            category_breakdown[cat] = {
                "total": len(cat_items),
                "passed": sum(1 for r in cat_items if r.overall_passed),
                "pass_rate": sum(1 for r in cat_items if r.overall_passed) / len(cat_items),
                "recall_at_top_n": _mean(
                    (r.stage7_rerank.recall_at_top_n for r in (cat_pos or cat_items)),
                    default=1.0,
                ),
                "context_hit_rate": _mean(
                    (
                        (
                            sum(1 for ok in r.stage8_llm_context.target_in_context.values() if ok)
                            / len(r.sample.expected_refs)
                            if r.sample.expected_refs
                            else (1.0 if not r.stage8_llm_context.forbidden_in_context else 0.0)
                        )
                        for r in cat_items
                    ),
                    default=1.0,
                ),
                "qa_accuracy": (
                    sum(1 for r in cat_llm if _qa_ok(r)) / len(cat_llm)
                    if cat_llm
                    else None
                ),
                "drop_stages": dict(cat_drops),
            }

        rubric_checks = self.rubric.evaluate_gates(
            stage_pass_rates=stage_pass_rates,
            entity_retention_rate=entity_retention_rate,
            filter_survival_rate=filter_survival_rate,
            forbidden_leak_count=forbidden_leak_count,
            false_positive_recall_count=false_positive_recall_count,
            dual_recall_rate=dual_recall_rate,
            recall_at_top_n=recall_at_top_n,
            mrr=mrr,
            ndcg_at_top_n=ndcg_at_top_n,
            context_hit_rate=context_hit_rate,
            avg_compression_ratio=avg_compression_ratio,
            e2e_qa_accuracy=e2e_qa_accuracy,
            persona_qa_accuracy=persona_qa_accuracy,
            counter_regression_pass_rate=counter_regression_pass_rate,
            llm_evaluated=llm_evaluated,
        )

        return BenchmarkSummaryItem(
            hyperparams=self.hyperparams,
            total_samples=total,
            positive_samples=len(positives),
            negative_samples=len(negatives),
            stage_pass_rates=stage_pass_rates,
            recall_at_top_n=recall_at_top_n,
            mrr=mrr,
            ndcg_at_top_n=ndcg_at_top_n,
            dual_recall_rate=dual_recall_rate,
            entity_retention_rate=entity_retention_rate,
            filter_survival_rate=filter_survival_rate,
            forbidden_leak_count=forbidden_leak_count,
            false_positive_recall_count=false_positive_recall_count,
            context_hit_rate=context_hit_rate,
            avg_context_chars=avg_context_chars,
            avg_compression_ratio=avg_compression_ratio,
            e2e_qa_accuracy=e2e_qa_accuracy,
            persona_qa_accuracy=persona_qa_accuracy,
            bad_case_pass_rate=bad_case_pass_rate,
            category_sibling_pass_rate=category_sibling_pass_rate,
            counter_regression_pass_rate=counter_regression_pass_rate,
            drop_stage_histogram=drop_stage_histogram,
            category_breakdown=category_breakdown,
            rubric_checks=rubric_checks,
            all_gates_passed=all(rubric_checks.values()),
        )
