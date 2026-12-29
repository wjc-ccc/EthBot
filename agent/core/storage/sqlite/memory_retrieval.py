"""SQLite 记忆检索实现：原检索排序、作用域与分页规则保持。"""
from __future__ import annotations
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Callable, Iterable
from agent.types.memory.categories import UserCardKind
from agent.types.memory.items import UserMemoryItem
from agent.types.memory.scope import IdentityScope, is_identity_scope, is_personal_scope
from agent.types.memory.layers import MemoryLayer
from agent.types.memory.retrieval import MemoryReadPage, MemorySearchHit
from agent.types.memory.document import MemoryManualError
from agent.core.memory.experience_rendering import card_text, card_maturity, card_references, experience_entry, preferences_block
from agent.core.memory.memory_embedding import cached_embedding, cosine_similarity
from agent.types.prompt import PromptConfig
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.experience import MemoryExperienceConfig
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.memory.retrieval_terms import _normal, _terms, _contains, _specific_keyword, _timestamp, _excerpt, _allowed_document_scopes, _evidence_refs
from agent.core.memory.retrieval_terms import _entity_match
from agent.core.memory.memory_bm25 import EpisodeBM25, MemoryBM25, _card_subject_allowed
from agent.types.memory.retrieval import MemoryRetrievalConfig
from .memory_jobs import SqliteMemoryJobs
from .document_registry import DOCUMENT_TYPES, DOCUMENT_LAYERS

logger = logging.getLogger(__name__)


_UNSET = object()


class MemoryRetriever:
    """只读检索；每次操作都由调用方提供可信的 IdentityScope。"""

    def __init__(self, database, *, document_root: str | Path | None = None,
                 allowed_document_paths: Iterable[str | Path] = (), documents: MarkdownDocuments | None = None,
                 now_ms: Callable[[], int] | None = None,
                 experience_config: MemoryExperienceConfig | None = None, memory_jobs=None,
                 config: MemoryRetrievalConfig | None = None, context_config: MemoryContextConfig | None = None,
                 embedding=None, reranker=None) -> None:
        from collections import OrderedDict
        import threading

        self.config = config or MemoryRetrievalConfig()
        self.context_config = context_config or MemoryContextConfig()
        self._index = MemoryBM25(config=self.config)
        self._episode_index = EpisodeBM25(config=self.config)
        self._embedding = embedding
        self._reranker = reranker
        self._query_vec_cache: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()
        self._query_vec_lock = threading.Lock()
        self.db = database
        self._clock = now_ms
        self._jobs=memory_jobs or SqliteMemoryJobs(database,config=experience_config)
        self._experience_config = experience_config or MemoryExperienceConfig()
        self.document_root = Path(document_root).resolve() if document_root else None
        self.allowed_document_paths = frozenset(Path(path).resolve() for path in allowed_document_paths)
        self._documents = documents or MarkdownDocuments(self.document_root or Path.cwd(), database,
            policy_paths=self.allowed_document_paths, project_paths=self.allowed_document_paths)

    def pinned_preferences(
        self,
        scope: IdentityScope,
        *,
        limit: int | None = None,
        max_chars: int | None = None,
        note: str | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        """选择当前个人身份下的全局稳定偏好（仅 active 且 subject 为 user/assistant）。"""
        self._require_scope(scope)
        limit = self.context_config.pinned_preference_limit if limit is None else limit
        max_chars = self.context_config.pinned_preference_max_chars if max_chars is None else max_chars
        if not is_personal_scope(scope) or limit <= 0 or max_chars <= 0:
            return ()
        from .memory_store import query_user_memories

        where = (
            "scope_key=? AND kind='stable_preference' AND status='active' "
            "AND json_extract(payload_json, '$.subject') IN ('user', 'assistant') "
            "ORDER BY updated_at DESC, card_id ASC"
        )
        with self.db.read() as conn:
            candidates = query_user_memories(conn, where, (scope.storage_key,))
        block_note = PromptConfig().memory_preferences_note if note is None else note
        selected_hits: list[MemorySearchHit] = []
        rendered_entries: list[str] = []
        for card in candidates:
            if len(selected_hits) >= limit:
                break
            content = self._experience_text(card)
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
        hits, candidates = self._recall(scope, query, limit=limit, exclude_card_ids=exclude_card_ids)
        return {"query": query, "requested_k": limit, "actual_k": len(hits),
                "effective_limit": max(limit, 0),
                "selected_ids": [hit.card_id for hit in hits], "candidates": candidates}

    def embed_query(self, query: str) -> tuple[float, ...] | None:
        if self._embedding is None or not query.strip():
            return None
        model_name = str(getattr(self._embedding, "model", "") or "")
        cache_key = (model_name, query)
        with self._query_vec_lock:
            cached = self._query_vec_cache.get(cache_key)
            if cached is not None:
                self._query_vec_cache.move_to_end(cache_key)
                return cached
        try:
            vectors = self._embedding.embed_batch([query])
            if vectors:
                vec = tuple(vectors[0])
                with self._query_vec_lock:
                    self._query_vec_cache[cache_key] = vec
                    self._query_vec_cache.move_to_end(cache_key)
                    if len(self._query_vec_cache) > 64:
                        self._query_vec_cache.popitem(last=False)
                return vec
        except Exception:
            logger.warning("在线查询向量计算失败，已平滑降级纯 BM25")
        return None

    def recall_with_trace(self, scope, query, *, limit=None, exclude_card_ids=None, query_vector=_UNSET):
        limit = self.context_config.experience_limit if limit is None else limit
        hits, candidates = self._recall(
            scope, query, limit=limit, exclude_card_ids=exclude_card_ids, query_vector=query_vector
        )
        return hits, candidates, _terms(query, config=self.config)

    def _rank_hybrid(
        self,
        cards,
        query: str,
        *,
        candidate_limit: int | None = None,
        query_vector=_UNSET,
        diagnostics: dict | None = None,
    ) -> tuple[list[tuple[UserMemoryItem, dict]], dict[str, float]]:
        """共享 4-Field BM25 + Embedding 校准 RRF 混合排序；无合格向量或失败时平滑降级完整 BM25。"""
        if not cards or not query.strip():
            return [], {}
        requested = {c.payload.get("subject") for c in cards if _entity_match(c, query)}

        allowed = [card for card in cards if _card_subject_allowed(card, requested)]
        if not allowed:
            return [], {}

        bm25_ranked = self._index.rank(allowed, query)
        bm25_top = bm25_ranked[:candidate_limit] if candidate_limit is not None else bm25_ranked
        bm25_map: dict[str, tuple[int, float]] = {
            card.card_id: (rank, float(score))
            for rank, (card, score) in enumerate(bm25_top, 1)
        }
        max_bm25 = max((score for _, (_, score) in bm25_map.items()), default=0.0)

        vec_map: dict[str, tuple[int, float]] = {}
        raw_vector_scores: dict[str, float] = {}
        has_embedding_ids: set[str] = set()
        vec_full_hit_ids: set[str] = set()
        if self._embedding is not None:
            model_name = getattr(self._embedding, "model", None)
            cached = [
                (card, vector)
                for card in allowed
                if model_name and (vector := cached_embedding(card, model_name)) is not None
            ]
            has_embedding_ids = {card.card_id for card, _ in cached}
            if cached:
                q_vec = self.embed_query(query) if query_vector is _UNSET else query_vector
                if q_vec is not None:
                    q_dim = len(q_vec)
                    vec_hits: list[tuple[UserMemoryItem, float]] = []
                    for card, vector in cached:
                        if len(vector) != q_dim:
                            continue
                        sim = cosine_similarity(q_vec, vector)
                        raw_vector_scores[card.card_id] = sim
                        if sim >= self.config.vector_min_similarity:
                            vec_hits.append((card, sim))
                            vec_full_hit_ids.add(card.card_id)
                    vec_hits.sort(
                        key=lambda pair: (-(pair[1] * (1.08 if _entity_match(pair[0], query) else 1.0)), pair[0].card_id)
                    )
                    vec_top = vec_hits[:candidate_limit] if candidate_limit is not None else vec_hits
                    vec_map = {
                        card.card_id: (rank, float(sim))
                        for rank, (card, sim) in enumerate(vec_top, 1)
                    }

        by_id = {card.card_id: card for card in allowed}
        merged_ids = set(bm25_map) | set(vec_map)
        use_rrf = bool(vec_map)
        rrf_k = self.config.rrf_k
        thresh = self.config.vector_min_similarity
        thresh_span = max(1e-6, 1.0 - thresh)
        ranked: list[tuple[UserMemoryItem, dict]] = []
        for card_id in merged_ids:
            card = by_id[card_id]
            bm25_entry = bm25_map.get(card_id)
            vec_entry = vec_map.get(card_id)
            bm25_rank = bm25_entry[0] if bm25_entry else None
            bm25_score = bm25_entry[1] if bm25_entry else 0.0
            vec_rank = vec_entry[0] if vec_entry else None
            vec_score = vec_entry[1] if vec_entry else raw_vector_scores.get(card_id)
            if use_rrf:
                rrf_bm25 = (0.85 / (rrf_k + bm25_rank)) if bm25_rank is not None else 0.0
                rrf_vec = (1.35 / (rrf_k + vec_rank)) if vec_rank is not None else 0.0
                norm_bm25 = (bm25_score / max_bm25) if (bm25_rank is not None and max_bm25 > 0.0) else 0.0
                norm_vec = (
                    max(0.0, (vec_score - thresh) / thresh_span)
                    if (vec_score is not None and vec_score >= thresh)
                    else 0.0
                )
                score = rrf_bm25 + rrf_vec + 0.015 * norm_bm25 + 0.025 * norm_vec
            else:
                score = bm25_score
            if bm25_rank is not None and vec_rank is not None:
                mode = "hybrid"
            elif vec_rank is not None:
                mode = "vector"
            else:
                mode = "bm25"
            matched_entity = _entity_match(card, query)
            if matched_entity:
                score *= 1.15
            ranked.append(
                (
                    card,
                    dict(
                        score=score,
                        bm25_score=bm25_score,
                        bm25_rank=bm25_rank,
                        vector_score=vec_score,
                        vector_rank=vec_rank,
                        retrieval_mode=mode,
                        matched_entity=matched_entity,
                    ),
                )
            )
        ranked.sort(
            key=lambda pair: (
                -pair[1]["score"],
                -_timestamp(pair[0].updated_at),
                pair[0].card_id,
            )
        )
        if diagnostics is not None:
            diagnostics.update(
                bm25_full={card.card_id: (rank, float(score)) for rank, (card, score) in enumerate(bm25_ranked, 1)},
                bm25_top=dict(bm25_map),
                has_embedding=frozenset(has_embedding_ids),
                vec_full_hits=frozenset(vec_full_hit_ids),
                vec_top=dict(vec_map),
                use_rrf=use_rrf,
            )
        return ranked, raw_vector_scores

    @staticmethod
    def _match_reason(mode: str, matched_entity: bool) -> str:
        if mode == "graph_bridge":
            return "实体桥接图扩展项目匹配" if matched_entity else "实体桥接图扩展匹配"
        if mode == "hybrid":
            return "混合检索项目匹配" if matched_entity else "BM25+语义向量混合匹配"
        if mode == "vector":
            return "语义向量项目匹配" if matched_entity else "语义向量匹配"
        return "BM25项目匹配" if matched_entity else "BM25关键词与正文匹配"

    def _apply_l1_ppr_expansion(
        self,
        allowed: list[UserMemoryItem],
        hybrid_ranked: list[tuple[UserMemoryItem, dict]],
        raw_vector_scores: dict[str, float],
        query: str,
        *,
        external_ppr_scores: dict[str, float] | None = None,
        ppr_weight_multiplier: float = 1.0,
        preference_boost: float = 1.0,
    ) -> tuple[list[tuple[UserMemoryItem, dict]], int, int]:
        """Apply HippoRAG 2 1-hop entity-bridge PPR boosts & promotions strictly inside Stage-2 allowed cards."""
        if not self.config.graph_expansion_enabled or not hybrid_ranked:
            return hybrid_ranked, 0, 0
        if external_ppr_scores is None:
            from agent.core.memory.memory_graph import EntityBridgeGraph

            graph = EntityBridgeGraph.from_memories(cards=allowed, config=self.config)
            max_seed = max((meta["score"] for _, meta in hybrid_ranked), default=0.0)
            if max_seed <= 0.0:
                return hybrid_ranked, 0, 0
            seeds = {
                f"card:{card.card_id}": meta["score"] / max_seed
                for card, meta in hybrid_ranked[: self.config.graph_max_seeds]
            }
            ppr_scores = graph.expand_ppr(
                seeds,
                query=query,
                config=self.config,
                max_seeds=self.config.graph_max_seeds,
            ).scores
        else:
            ppr_scores = external_ppr_scores

        if not ppr_scores:
            return hybrid_ranked, 0, 0

        pre_order = [c.card_id for c, _ in hybrid_ranked]
        max_l1_score = max((meta["score"] for _, meta in hybrid_ranked), default=0.0)
        if max_l1_score <= 0.0:
            return hybrid_ranked, 0, 0
        boost_scale = self.config.graph_ppr_weight * ppr_weight_multiplier * max_l1_score

        updated_map: dict[str, tuple[UserMemoryItem, dict]] = {}
        for card, meta in hybrid_ranked:
            ppr_val = float(ppr_scores.get(f"card:{card.card_id}", 0.0))
            new_meta = dict(meta)
            new_meta["ppr_score"] = round(ppr_val, 4)
            score = float(meta["score"]) + (boost_scale * ppr_val if ppr_val > 0.0 else 0.0)
            if preference_boost != 1.0 and card.kind in (UserCardKind.STABLE_PREFERENCE, UserCardKind.PROFILE):
                score *= preference_boost
            new_meta["score"] = score
            updated_map[card.card_id] = (card, new_meta)

        # Promote newly discovered 1-hop entity-bridged cards (strictly inside Stage-2 allowed!)
        allowed_by_id = {c.card_id: c for c in allowed}
        seed_cards = [c for c, _ in hybrid_ranked[: self.config.graph_max_seeds]]
        seed_subjects = {
            str(c.payload.get("subject") or "").strip().casefold()
            for c in seed_cards
            if str(c.payload.get("subject") or "").strip().casefold() not in {"", "user", "assistant"}
        }
        bridge_min_cos = max(0.18, self.config.vector_min_similarity * 0.55)
        bridge_candidates: list[tuple[float, UserMemoryItem]] = []
        for nid, ppr_val in ppr_scores.items():
            if not nid.startswith("card:") or ppr_val < 0.28:
                continue
            cid = nid[5:]
            if cid in updated_map or cid not in allowed_by_id:
                continue
            cand = allowed_by_id[cid]
            # Semantic plausibility guard when embeddings are active: do not promote orthogonal topics
            cand_cos = raw_vector_scores.get(cid)
            if cand_cos is not None and cand_cos < bridge_min_cos:
                continue
            # Cross-subject guard: if candidate has a distinct specific subject not in seeds/query, require explicit mention
            cand_subj = str(cand.payload.get("subject") or "").strip()
            cand_subj_cf = cand_subj.casefold()
            if (
                seed_subjects
                and cand_subj_cf not in {"", "user", "assistant"}
                and cand_subj_cf not in seed_subjects
                and not _entity_match(cand, query)
            ):
                blob = " ".join((card_text(cand), *cand.keywords))
                if not any(_contains(blob, s) for s in seed_subjects):
                    continue
            bridge_candidates.append((float(ppr_val), cand))
        bridge_candidates.sort(key=lambda pair: (-pair[0], pair[1].card_id))

        added = 0
        for ppr_val, card in bridge_candidates[: self.config.graph_max_added]:
            matched_entity = _entity_match(card, query)
            bridge_score = boost_scale * ppr_val * (1.12 if matched_entity else 1.0)
            updated_map[card.card_id] = (
                card,
                dict(
                    score=bridge_score,
                    bm25_score=0.0,
                    bm25_rank=None,
                    vector_score=raw_vector_scores.get(card.card_id),
                    vector_rank=None,
                    retrieval_mode="graph_bridge",
                    matched_entity=matched_entity,
                    ppr_score=round(ppr_val, 4),
                ),
            )
            added += 1

        reranked = sorted(
            updated_map.values(),
            key=lambda pair: (
                -pair[1]["score"],
                -_timestamp(pair[0].updated_at),
                pair[0].card_id,
            ),
        )
        post_order = [c.card_id for c, _ in reranked[: len(pre_order)]]
        changes = sum(1 for a, b in zip(pre_order, post_order) if a != b) + added
        return reranked, added, changes

    def _finalize_l1_recall(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int,
        cards: list[UserMemoryItem],
        excluded: set[str],
        hybrid_ranked: list[tuple[UserMemoryItem, dict]],
        raw_vector_scores: dict[str, float],
    ) -> tuple[tuple[MemorySearchHit, ...], list[dict]]:
        config = self._experience_config
        query_terms = _terms(query, config=self.config)
        hybrid_by_id = {card.card_id: meta for card, meta in hybrid_ranked}
        rows = []
        explanations = []
        with self.db.read() as conn:
            for card in cards:
                is_exp = card.kind is UserCardKind.REUSABLE_EXPERIENCE
                card_terms = set(_terms(" ".join((*card.keywords, *card.payload.values())), config=self.config))
                if is_exp:
                    maturity = card_maturity(card, config.maturity_prior)
                    unused = self._jobs.unused_count(card, conn=conn)
                    multiplier = (1 + config.maturity_weight * maturity) if config.enabled else 1.0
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
                meta = hybrid_by_id.get(card.card_id)
                base_score = meta["score"] if meta is not None else 0.0
                score = base_score * multiplier * unused_multiplier
                if card.status.value != "active":
                    reason = "recall_disabled"
                elif card.card_id in excluded:
                    reason = "pinned"
                elif meta is None:
                    if card.card_id in raw_vector_scores:
                        reason = "vector_below_threshold"
                    else:
                        reason = "no_match" if self._embedding is not None else "no_keyword_match"
                else:
                    reason = None
                row = dict(
                    card_id=card.card_id,
                    revision=card.revision,
                    kind=card.kind.value,
                    content=card_text(card),
                    content_origin="execution_snapshot",
                    base_score=base_score,
                    bm25_score=meta["bm25_score"] if meta is not None else 0.0,
                    bm25_rank=meta["bm25_rank"] if meta is not None else None,
                    vector_score=meta["vector_score"] if meta is not None else raw_vector_scores.get(card.card_id),
                    vector_rank=meta["vector_rank"] if meta is not None else None,
                    retrieval_mode=meta["retrieval_mode"] if meta is not None else "none",
                    ppr_score=meta.get("ppr_score", 0.0) if meta is not None else 0.0,
                    maturity=maturity,
                    maturity_multiplier=multiplier,
                    unused_count=unused,
                    unused_multiplier=unused_multiplier,
                    score=score,
                    matched_entity=_entity_match(card, query),
                    matched_keywords=[k for k in card.keywords if _contains(query, k)],
                    matched_terms=[term for term in query_terms if term in card_terms],
                    rank=None,
                    selection_rank=None,
                    selected=False,
                    exclusion_reason=reason,
                    **{k: getattr(card, k) for k in ("used_count", "judge_count", "effective_count", "helpful_count", "harmful_count")},
                )
                explanations.append(row)
                if reason is None:
                    rows.append((card, row))
        with self.db.read() as conn:
            from .memory_digests import card_chronological_key, format_chronological_tag, message_chronology_map
            msg_chrono = message_chronology_map(conn, scope.storage_key)
        rows.sort(
            key=lambda pair: (
                -pair[1]["score"],
                pair[0].used_count if pair[0].kind is UserCardKind.REUSABLE_EXPERIENCE else 0,
                -_timestamp(pair[0].updated_at),
                pair[0].card_id,
            )
        )
        hits = []
        for index, (card, row) in enumerate(rows, 1):
            row.update(rank=index, selection_rank=index)
            if len(hits) >= limit:
                row["exclusion_reason"] = "limit"
                continue
            content = self._experience_text(card)
            reason = self._match_reason(row["retrieval_mode"], row["matched_entity"])
            order, ts_ms, _ = card_chronological_key(card, msg_chrono)
            chrono_tag = format_chronological_tag(order, ts_ms)
            if chrono_tag:
                reason = f"{reason} | {chrono_tag}"
            row["selected"] = True
            hits.append(self._card_hit(card, score=row["score"], query=query, content=content, reason=reason))
        return tuple(hits), sorted(explanations, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["card_id"]))

    def _recall(self, scope, query, *, limit, exclude_card_ids=None, query_vector=_UNSET):
        self._require_scope(scope)
        if not is_personal_scope(scope) or not query.strip() or limit <= 0:
            return (), []
        if exclude_card_ids is None:
            excluded = {hit.card_id for hit in self.pinned_preferences(scope) if hit.card_id}
        else:
            excluded = {cid for cid in exclude_card_ids if cid}
        cards = list(self._cards(scope))
        eligible = [card for card in cards if card.status.value == "active" and card.card_id not in excluded]
        requested = {c.payload.get("subject") for c in eligible if _entity_match(c, query)}
        allowed = [card for card in eligible if _card_subject_allowed(card, requested)]
        # 在数据库读事务外执行混合排序（含可选在线查询向量请求）
        hybrid_ranked, raw_vector_scores = self._rank_hybrid(
            eligible, query, candidate_limit=self.config.rrf_candidate_limit, query_vector=query_vector
        )
        hybrid_ranked, _, _ = self._apply_l1_ppr_expansion(
            allowed, hybrid_ranked, raw_vector_scores, query
        )
        return self._finalize_l1_recall(
            scope,
            query,
            limit=limit,
            cards=cards,
            excluded=excluded,
            hybrid_ranked=hybrid_ranked,
            raw_vector_scores=raw_vector_scores,
        )

    def read_digest(self, scope: IdentityScope) -> str | None:
        """Read cached L2 consolidated profile & preference-evolution digest for a personal scope."""
        self._require_scope(scope)
        if not is_personal_scope(scope):
            return None
        from .memory_digests import read_memory_digest

        with self.db.read() as conn:
            digest = read_memory_digest(conn, scope.storage_key)
        return digest.content if digest is not None and digest.content.strip() else None

    def _load_episodes_readonly(self, scope: IdentityScope, *, exclude_session_id: str | None = None):
        from .memory_episodes import MemoryEpisode, build_episode_texts, query_episodes

        with self.db.read() as conn:
            episodes = query_episodes(conn, scope.storage_key, exclude_session_id=exclude_session_id)
            if episodes:
                return episodes
            # Read-only fallback for legacy DBs where turns exist before memory_episodes backfill
            where = "WHERE s.scope_key=? AND t.status='completed'"
            args: list[str] = [scope.storage_key]
            if exclude_session_id:
                where += " AND t.session_id<>?"
                args.append(exclude_session_id)
            turns = conn.execute(
                "SELECT t.turn_id, t.session_id, t.user_message_id, t.started_at "
                "FROM turns t JOIN sessions s ON s.session_id=t.session_id "
                + where
                + " ORDER BY t.finished_at ASC, t.turn_id ASC",
                tuple(args),
            ).fetchall()
            if not turns:
                return ()
            built: list[MemoryEpisode] = []
            for turn_id, session_id, user_message_id, started_at in turns:
                msgs = conn.execute(
                    "SELECT message_id, role, content_text, source_type, status, created_at "
                    "FROM messages WHERE turn_id=? ORDER BY seq_id ASC",
                    (turn_id,),
                ).fetchall()
                u_row = next(
                    (
                        r for r in msgs
                        if r[0] == user_message_id
                        and r[1] == "user"
                        and r[3] != "system_injected"
                        and r[4] != "failed"
                    ),
                    None,
                )
                if u_row is None or not (u_row[2] or "").strip():
                    continue
                a_rows = [
                    r for r in msgs
                    if r[1] == "assistant"
                    and r[4] != "failed"
                    and r[3] not in {"system_injected", "failed_turn_partial", "gateway_generated"}
                    and (r[2] or "").strip()
                ]
                occ = int(u_row[5] or started_at or 0)
                search_text, display_text = build_episode_texts(
                    u_row[2] or "", [r[2] or "" for r in a_rows], occurred_at=occ
                )
                if not search_text:
                    continue
                built.append(
                    MemoryEpisode(
                        episode_id=turn_id,
                        scope_key=scope.storage_key,
                        session_id=session_id,
                        turn_id=turn_id,
                        user_message_id=u_row[0],
                        source_message_ids=tuple([u_row[0], *(r[0] for r in a_rows)]),
                        occurred_at=occ,
                        search_text=search_text,
                        display_text=display_text,
                        embedding=None,
                        updated_at=occ,
                    )
                )
            return tuple(built)

    def _rank_episodes_hybrid(
        self,
        episodes,
        query: str,
        *,
        candidate_limit: int | None = None,
        query_vector=_UNSET,
        diagnostics: dict | None = None,
    ) -> tuple[list[tuple], dict[str, float]]:
        """Calibrated BM25 + dense embedding hybrid ranking for L0 verbatim episodes."""
        from .memory_episodes import cached_episode_embedding

        if not episodes or not query.strip():
            return [], {}
        candidate_limit = self.config.rrf_candidate_limit if candidate_limit is None else candidate_limit
        bm25_ranked = self._episode_index.rank(episodes, query)
        bm25_top = bm25_ranked[:candidate_limit]
        bm25_map: dict[str, tuple[int, float]] = {
            ep.episode_id: (rank, float(score))
            for rank, (ep, score) in enumerate(bm25_top, 1)
        }
        max_bm25 = max((score for _, (_, score) in bm25_map.items()), default=0.0)

        vec_map: dict[str, tuple[int, float]] = {}
        raw_vec_scores: dict[str, float] = {}
        has_embedding_ids: set[str] = set()
        vec_full_hit_ids: set[str] = set()
        if self._embedding is not None:
            model_name = getattr(self._embedding, "model", None)
            cached = [
                (ep, vec)
                for ep in episodes
                if model_name and (vec := cached_episode_embedding(ep, model_name)) is not None
            ]
            has_embedding_ids = {ep.episode_id for ep, _ in cached}
            if cached:
                q_vec = self.embed_query(query) if query_vector is _UNSET else query_vector
                if q_vec is not None:
                    q_dim = len(q_vec)
                    vec_hits = []
                    for ep, vec in cached:
                        if len(vec) != q_dim:
                            continue
                        sim = cosine_similarity(q_vec, vec)
                        raw_vec_scores[ep.episode_id] = sim
                        if sim >= self.config.episode_vector_min_similarity:
                            vec_hits.append((ep, sim))
                            vec_full_hit_ids.add(ep.episode_id)
                    vec_hits.sort(key=lambda pair: (-pair[1], -pair[0].occurred_at, pair[0].episode_id))
                    vec_top = vec_hits[:candidate_limit]
                    vec_map = {
                        ep.episode_id: (rank, float(sim))
                        for rank, (ep, sim) in enumerate(vec_top, 1)
                    }

        by_id = {ep.episode_id: ep for ep in episodes}
        merged_ids = set(bm25_map) | set(vec_map)
        use_rrf = bool(vec_map)
        if diagnostics is not None:
            diagnostics.update(
                bm25_full={ep.episode_id: (rank, float(score)) for rank, (ep, score) in enumerate(bm25_ranked, 1)},
                bm25_top=dict(bm25_map),
                has_embedding=frozenset(has_embedding_ids),
                vec_full_hits=frozenset(vec_full_hit_ids),
                vec_top=dict(vec_map),
                use_rrf=use_rrf,
            )
        if not merged_ids:
            return [], raw_vec_scores

        rrf_k = self.config.rrf_k
        thresh = self.config.episode_vector_min_similarity
        thresh_span = max(1e-6, 1.0 - thresh)
        pre_rerank: list[tuple] = []
        for ep_id in merged_ids:
            ep = by_id[ep_id]
            b_entry = bm25_map.get(ep_id)
            v_entry = vec_map.get(ep_id)
            b_rank = b_entry[0] if b_entry else None
            b_score = b_entry[1] if b_entry else 0.0
            v_rank = v_entry[0] if v_entry else None
            v_score = v_entry[1] if v_entry else raw_vec_scores.get(ep_id)
            if use_rrf:
                rrf_b = (0.85 / (rrf_k + b_rank)) if b_rank is not None else 0.0
                rrf_v = (1.35 / (rrf_k + v_rank)) if v_rank is not None else 0.0
                norm_b = (b_score / max_bm25) if (b_rank is not None and max_bm25 > 0.0) else 0.0
                norm_v = (
                    max(0.0, (v_score - thresh) / thresh_span)
                    if (v_score is not None and v_score >= thresh)
                    else 0.0
                )
                base_score = rrf_b + rrf_v + 0.015 * norm_b + 0.025 * norm_v
            else:
                base_score = b_score
            if b_rank is not None and v_rank is not None:
                mode = "hybrid"
            elif v_rank is not None:
                mode = "vector"
            else:
                mode = "bm25"
            pre_rerank.append((ep, base_score, b_rank, b_score, v_rank, v_score, mode))

        pre_rerank.sort(key=lambda row: (-row[1], -row[0].occurred_at, row[0].episode_id))
        return pre_rerank, raw_vec_scores

    def _score_episode_stage6_candidates(
        self,
        episodes,
        pre_rerank: list[tuple],
        raw_vec_scores: dict[str, float],
        query: str,
        *,
        covered_message_ids: Iterable[str] = (),
        ppr_scores: dict[str, float] | None = None,
        ppr_weight_multiplier: float = 1.0,
        recognition_scores: dict[str, float] | None = None,
    ) -> tuple[list[tuple], int, int]:
        pre_order = [row[0].episode_id for row in pre_rerank]
        covered = set(covered_message_ids)
        by_id = {ep.episode_id: ep for ep in episodes}

        max_ep_score = max((row[1] for row in pre_rerank), default=0.0)
        ppr_scale = (self.config.graph_ppr_weight * ppr_weight_multiplier * max_ep_score) if max_ep_score > 0.0 else 0.0
        working = list(pre_rerank)
        existing_ep_ids = {row[0].episode_id for row in working}
        ppr_expanded_l0 = 0
        if ppr_scores and ppr_scale > 0.0:
            ep_bridge_min_cos = max(0.18, self.config.episode_vector_min_similarity * 0.55)
            bridge_eps = sorted(
                (
                    (float(val), by_id[nid[3:]])
                    for nid, val in ppr_scores.items()
                    if nid.startswith("ep:")
                    and val >= 0.28
                    and nid[3:] in by_id
                    and nid[3:] not in existing_ep_ids
                    and (raw_vec_scores.get(nid[3:]) is None or raw_vec_scores[nid[3:]] >= ep_bridge_min_cos)
                ),
                key=lambda pair: (-pair[0], -pair[1].occurred_at, pair[1].episode_id),
            )
            for val, ep in bridge_eps[: self.config.graph_max_added]:
                working.append((ep, ppr_scale * val, None, 0.0, None, raw_vec_scores.get(ep.episode_id), "graph_bridge"))
                ppr_expanded_l0 += 1

        query_entities = tuple(
            dict.fromkeys(
                tok
                for tok in re.findall(r"\b[A-Z][a-z]{2,}\b", query)
                if tok.casefold() not in self.config.stop_terms
            )
        )
        _change_cue_re = re.compile(
            r"\b(when|date|year|month|week|yesterday|ago|before|after|initially|originally|"
            r"used to|stopped|discontinued|switched|changed|stepped back|no longer|anymore|"
            r"because|reason|why|burnout|overwhelmed|instead|prefer|enjoy|dislike)\b",
            re.IGNORECASE,
        )
        query_wants_change = bool(_change_cue_re.search(query))
        reranked = []
        for ep, base_score, b_rank, b_score, v_rank, v_score, mode in working:
            in_l1 = ep.user_message_id in covered
            factor = 0.90 if in_l1 else 1.0
            if query_entities:
                ent_hits = sum(1 for ent in query_entities if _contains(ep.search_text, ent))
                if ent_hits > 0:
                    factor *= 1.0 + 0.08 * (ent_hits / len(query_entities))
                    if any(_contains(ep.search_text[:60], ent) for ent in query_entities):
                        factor *= 1.04
            if query_wants_change and _change_cue_re.search(ep.search_text):
                factor *= 1.08
            ppr_val = float(ppr_scores.get(f"ep:{ep.episode_id}", 0.0)) if ppr_scores else 0.0
            boosted_base = base_score + (ppr_scale * ppr_val if (mode != "graph_bridge" and ppr_val > 0.0) else 0.0)
            final_score = boosted_base * factor
            if recognition_scores and ep.episode_id in recognition_scores:
                final_score = float(recognition_scores[ep.episode_id])
            reranked.append((ep, final_score, base_score, b_rank, b_score, v_rank, v_score, mode, in_l1, ppr_val))
        reranked.sort(key=lambda row: (-row[1], -row[0].occurred_at, row[0].episode_id))
        post_order = [row[0].episode_id for row in reranked[: len(pre_order)]]
        rerank_changes = sum(1 for a, b in zip(pre_order, post_order) if a != b) + ppr_expanded_l0
        return reranked, ppr_expanded_l0, rerank_changes

    def _finalize_episode_recall(
        self,
        episodes,
        pre_rerank: list[tuple],
        raw_vec_scores: dict[str, float],
        query: str,
        *,
        limit: int,
        max_chars: int,
        covered_message_ids: Iterable[str] = (),
        ppr_scores: dict[str, float] | None = None,
        ppr_weight_multiplier: float = 1.0,
        recognition_scores: dict[str, float] | None = None,
        stage6_mode: str = "hipporag2_ppr_entity_bridge",
        extra_stage6: dict | None = None,
    ) -> tuple[tuple[MemorySearchHit, ...], list[dict], dict]:
        if not pre_rerank and not ppr_scores:
            return (), [], {"enabled": True, "mode": stage6_mode, "input_candidates": 0, "output_candidates": 0, "rerank_changes": 0}

        reranked, ppr_expanded_l0, rerank_changes = self._score_episode_stage6_candidates(
            episodes,
            pre_rerank,
            raw_vec_scores,
            query,
            covered_message_ids=covered_message_ids,
            ppr_scores=ppr_scores,
            ppr_weight_multiplier=ppr_weight_multiplier,
            recognition_scores=recognition_scores,
        )
        ep_order_map = {ep.episode_id: idx for idx, ep in enumerate(episodes, 1)}

        query_terms = _terms(query, config=self.config)
        selected_pairs: list[tuple[int, int, MemorySearchHit]] = []
        candidates: list[dict] = []
        seen_texts: set[str] = set()
        used_chars = 0
        for rank_idx, (ep, score, base_score, b_rank, b_score, v_rank, v_score, mode, in_l1, ppr_val) in enumerate(reranked, 1):
            norm_disp = _normal(ep.display_text)
            exclusion_reason = None
            selected = False
            if norm_disp in seen_texts:
                exclusion_reason = "duplicate_episode"
            elif len(selected_pairs) >= limit:
                exclusion_reason = "limit"
            elif used_chars + len(ep.display_text) + 64 > max_chars and selected_pairs:
                exclusion_reason = "char_budget"
            else:
                seen_texts.add(norm_disp)
                used_chars += len(ep.display_text) + 64
                selected = True
                ep_seq = ep_order_map.get(ep.episode_id, 0)
                base_reason = (
                    "L0识别重排精选" if (recognition_scores and ep.episode_id in recognition_scores)
                    else "L0实体桥接图扩展" if mode == "graph_bridge"
                    else "L0原话混合检索" if mode == "hybrid"
                    else "L0原话语义向量匹配" if mode == "vector"
                    else "L0原话BM25匹配"
                )
                reason = f"{base_reason} | #{ep_seq}" if ep_seq else base_reason
                selected_pairs.append(
                    (
                        ep.occurred_at,
                        ep_seq,
                        MemorySearchHit(
                            reference="message:" + ep.user_message_id,
                            source="history",
                            title="历史对话原文",
                            snippet=_excerpt(
                                ep.display_text,
                                query_terms,
                                limit=self.config.snippet_chars,
                                leading_chars=self.config.snippet_leading_chars,
                            ),
                            matched_keywords=tuple(t for t in query_terms if _contains(ep.search_text, t)),
                            evidence_refs=tuple("message:" + mid for mid in ep.source_message_ids),
                            score=float(score),
                            created_at=ep.occurred_at / 1000.0,
                            kind="episode",
                            content=ep.display_text,
                            match_reason=reason,
                            card_id=None,
                            revision=None,
                        ),
                    )
                )
            candidates.append(
                dict(
                    episode_id=ep.episode_id,
                    source_ref="message:" + ep.user_message_id,
                    user_message_id=ep.user_message_id,
                    source_message_ids=list(ep.source_message_ids),
                    kind="episode",
                    base_score=base_score,
                    bm25_score=b_score,
                    bm25_rank=b_rank,
                    vector_score=v_score,
                    vector_rank=v_rank,
                    retrieval_mode=mode,
                    ppr_score=round(ppr_val, 4),
                    covered_by_l1=in_l1,
                    score=score,
                    rank=rank_idx,
                    selected=selected,
                    exclusion_reason=exclusion_reason,
                )
            )

        # Present selected L0 episodes in chronological order (earliest -> latest) for timeline clarity
        selected_pairs.sort(key=lambda item: (item[0], item[1]))
        hits = [item[2] for item in selected_pairs]

        stage6_meta = {
            "enabled": True,
            "mode": stage6_mode,
            "input_candidates": len(pre_rerank),
            "output_candidates": len(reranked),
            "rerank_changes": rerank_changes,
            "ppr_expanded_l0": ppr_expanded_l0,
            "l0_selected": len(hits),
        }
        if extra_stage6:
            stage6_meta.update(extra_stage6)
        return tuple(hits), candidates, stage6_meta

    def recall_episodes_with_trace(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int | None = None,
        max_chars: int | None = None,
        exclude_session_id: str | None = None,
        covered_message_ids: Iterable[str] = (),
        query_vector=_UNSET,
    ) -> tuple[tuple[MemorySearchHit, ...], list[dict], dict]:
        """L0 verbatim episode hybrid retrieval (BM25 + dense embeddings) with Stage 6 dedup/budget packing."""
        self._require_scope(scope)
        limit = self.context_config.episode_limit if limit is None else limit
        max_chars = self.context_config.episode_max_chars if max_chars is None else max_chars
        if not is_personal_scope(scope) or not query.strip() or limit <= 0 or max_chars <= 0:
            return (), [], {"enabled": True, "mode": "hipporag2_ppr_entity_bridge", "input_candidates": 0, "output_candidates": 0, "rerank_changes": 0}

        episodes = self._load_episodes_readonly(scope, exclude_session_id=exclude_session_id)
        if not episodes:
            return (), [], {"enabled": True, "mode": "hipporag2_ppr_entity_bridge", "input_candidates": 0, "output_candidates": 0, "rerank_changes": 0}

        pre_rerank, raw_vec_scores = self._rank_episodes_hybrid(episodes, query, query_vector=query_vector)
        if not pre_rerank:
            return (), [], {"enabled": True, "mode": "hipporag2_ppr_entity_bridge", "input_candidates": 0, "output_candidates": 0, "rerank_changes": 0}

        ppr_scores = None
        bridge_entities: tuple[str, ...] = ()
        if self.config.graph_expansion_enabled:
            from agent.core.memory.memory_graph import EntityBridgeGraph

            graph = EntityBridgeGraph.from_memories(episodes=episodes, config=self.config)
            max_sc = max((row[1] for row in pre_rerank), default=0.0)
            if max_sc > 0.0:
                seeds = {
                    f"ep:{row[0].episode_id}": row[1] / max_sc
                    for row in pre_rerank[: self.config.graph_max_seeds]
                }
                ppr_res = graph.expand_ppr(
                    seeds, query=query, config=self.config, max_seeds=self.config.graph_max_seeds
                )
                ppr_scores = ppr_res.scores
                bridge_entities = ppr_res.bridge_entities

        return self._finalize_episode_recall(
            episodes,
            pre_rerank,
            raw_vec_scores,
            query,
            limit=limit,
            max_chars=max_chars,
            covered_message_ids=covered_message_ids,
            ppr_scores=ppr_scores,
            extra_stage6={"ppr_bridge_entities": list(bridge_entities)},
        )

    def recall_hierarchical(
        self,
        scope: IdentityScope,
        query: str,
        *,
        limit: int | None = None,
        episode_limit: int | None = None,
        episode_max_chars: int | None = None,
        exclude_card_ids: Iterable[str] | None = None,
        exclude_session_id: str | None = None,
        query_vector=_UNSET,
    ) -> tuple[tuple[MemorySearchHit, ...], list[dict], tuple[MemorySearchHit, ...], list[dict], tuple[str, ...], dict]:
        """Unified L1+L0 recall with Stage 1 MemR3 intent routing, HippoRAG 2 PPR, and Stage 6 recognition reranker."""
        from agent.core.memory.memory_intent import analyze_query_intent
        from agent.core.memory.memory_recall_funnel import FunnelInputs, build_recall_funnel

        self._require_scope(scope)
        limit = self.context_config.experience_limit if limit is None else limit
        episode_limit = self.context_config.episode_limit if episode_limit is None else episode_limit
        episode_max_chars = self.context_config.episode_max_chars if episode_max_chars is None else episode_max_chars
        terms = _terms(query, config=self.config)
        intent = analyze_query_intent(query)
        cand_limit = (
            self.config.rrf_list_candidate_limit
            if intent.wants_list_or_aggregation
            else self.config.rrf_candidate_limit
        )
        is_personal = is_personal_scope(scope)
        if exclude_card_ids is None:
            excluded = (
                {hit.card_id for hit in self.pinned_preferences(scope) if hit.card_id}
                if is_personal
                else set()
            )
        else:
            excluded = {cid for cid in exclude_card_ids if cid}

        all_scope_cards = list(self._all_scope_cards(scope))
        all_scope_episodes = (
            self._load_episodes_readonly(scope, exclude_session_id=None)
            if is_personal
            else ()
        )

        empty_s6 = {
            "enabled": True,
            "mode": "hipporag2_ppr_intent_fallback",
            "query_intent": intent.primary_intent,
            "input_candidates": 0,
            "output_candidates": 0,
            "rerank_changes": 0,
            "l0_selected": 0,
        }
        if not is_personal or not query.strip():
            recall_funnel, all_cards_inv, all_ep_summary = build_recall_funnel(
                FunnelInputs(
                    query=query,
                    terms=terms,
                    intent=intent,
                    is_personal=is_personal,
                    all_cards=all_scope_cards,
                    all_episodes=all_scope_episodes,
                    pinned_card_ids=frozenset(excluded),
                    exclude_session_id=exclude_session_id,
                    requested_subjects=frozenset(),
                    allowed_l1_ids=frozenset(),
                    l1_limit=limit,
                    l0_limit=episode_limit,
                    episode_max_chars=episode_max_chars,
                    rrf_pool_limit=cand_limit,
                    l1_pool_cap=intent.l1_pool_limit,
                    l0_pool_cap=intent.l0_pool_limit,
                    config=self.config,
                    embedding_enabled=self._embedding is not None,
                    embedding_model=getattr(self._embedding, "model", None) if self._embedding is not None else None,
                    query_vector_available=False,
                    graph_expansion_enabled=self.config.graph_expansion_enabled,
                    reranker_enabled=bool(self._reranker is not None and self.config.reranker_enabled),
                    experience_maturity_enabled=self._experience_config.enabled,
                )
            )
            empty_s6["recall_funnel"] = recall_funnel
            empty_s6["all_cards"] = all_cards_inv
            empty_s6["all_episodes_summary"] = all_ep_summary
            return (), [], (), [], terms, empty_s6

        q_vec = self.embed_query(query) if query_vector is _UNSET else query_vector

        cards = [c for c in all_scope_cards if c.status.value in ("active", "disabled")]
        eligible = [card for card in cards if card.status.value == "active" and card.card_id not in excluded]
        requested = {c.payload.get("subject") for c in eligible if _entity_match(c, query)}
        allowed_l1 = [card for card in eligible if _card_subject_allowed(card, requested)]
        l1_pool_cap = max(intent.l1_pool_limit, 20) if requested else intent.l1_pool_limit
        l0_pool_cap = max(intent.l0_pool_limit, 12) if requested else intent.l0_pool_limit

        l1_diag: dict = {}
        l1_hybrid: list[tuple[UserMemoryItem, dict]] = []
        l1_raw_vec: dict[str, float] = {}
        if limit > 0 and eligible:
            l1_hybrid, l1_raw_vec = self._rank_hybrid(
                eligible, query, candidate_limit=cand_limit, query_vector=q_vec, diagnostics=l1_diag
            )
        l1_rrf_map = {
            card.card_id: {
                "score": float(meta["score"]),
                "rank": rank,
                "retrieval_mode": meta["retrieval_mode"],
            }
            for rank, (card, meta) in enumerate(l1_hybrid, 1)
        }

        episodes = ()
        l0_diag: dict = {}
        l0_pre: list[tuple] = []
        l0_raw_vec: dict[str, float] = {}
        if episode_limit > 0 and episode_max_chars > 0:
            episodes = tuple(
                ep for ep in all_scope_episodes if not exclude_session_id or ep.session_id != exclude_session_id
            )
            if episodes:
                l0_pre, l0_raw_vec = self._rank_episodes_hybrid(
                    episodes, query, candidate_limit=cand_limit, query_vector=q_vec, diagnostics=l0_diag
                )
        l0_rrf_map = {
            row[0].episode_id: {
                "score": float(row[1]),
                "rank": rank,
                "retrieval_mode": row[6],
            }
            for rank, row in enumerate(l0_pre, 1)
        }

        # Stage 6a: Joint HippoRAG 2 Entity-Bridge 1-hop Local PPR across allowed L1 cards + L0 episodes
        ppr_scores: dict[str, float] = {}
        bridge_entities: tuple[str, ...] = ()
        if self.config.graph_expansion_enabled and (l1_hybrid or l0_pre):
            from agent.core.memory.memory_graph import EntityBridgeGraph

            graph = EntityBridgeGraph.from_memories(
                cards=allowed_l1, episodes=episodes, config=self.config
            )
            seeds: dict[str, float] = {}
            max_l1 = max((meta["score"] for _, meta in l1_hybrid), default=0.0)
            if max_l1 > 0.0:
                for card, meta in l1_hybrid[: self.config.graph_max_seeds]:
                    seeds[f"card:{card.card_id}"] = meta["score"] / max_l1
            max_l0 = max((row[1] for row in l0_pre), default=0.0)
            if max_l0 > 0.0:
                for row in l0_pre[: max(4, self.config.graph_max_seeds - 2)]:
                    seeds[f"ep:{row[0].episode_id}"] = 0.9 * (row[1] / max_l0)
            if seeds:
                ppr_res = graph.expand_ppr(
                    seeds,
                    query=query,
                    config=self.config,
                    max_seeds=self.config.graph_max_seeds * 2,
                )
                ppr_scores = ppr_res.scores
                bridge_entities = ppr_res.bridge_entities

        l1_expanded = 0
        l1_rerank_changes = 0
        l1_pre_ppr_ids = {card.card_id for card, _ in l1_hybrid}
        if l1_hybrid:
            l1_hybrid, l1_expanded, l1_rerank_changes = self._apply_l1_ppr_expansion(
                allowed_l1,
                l1_hybrid,
                l1_raw_vec,
                query,
                external_ppr_scores=ppr_scores,
                ppr_weight_multiplier=intent.ppr_weight_multiplier,
                preference_boost=intent.preference_boost,
            )
        ppr_bridged_l1_ids = {
            card.card_id
            for card, meta in l1_hybrid
            if card.card_id not in l1_pre_ppr_ids or meta.get("retrieval_mode") == "graph_bridge"
        }
        l1_post_ppr_scores = {card.card_id: float(meta["score"]) for card, meta in l1_hybrid}

        # Pre-score L0 candidates with PPR so newly bridged episodes can enter the Stage 6 recognition pool
        l0_stage6_preview: list[tuple] = []
        l0_pre_ids = {row[0].episode_id for row in l0_pre}
        if episode_limit > 0 and episode_max_chars > 0 and episodes and (l0_pre or ppr_scores):
            l0_stage6_preview, _, _ = self._score_episode_stage6_candidates(
                episodes,
                l0_pre,
                l0_raw_vec,
                query,
                ppr_scores=ppr_scores,
                ppr_weight_multiplier=intent.ppr_weight_multiplier,
            )
        ppr_bridged_l0_ids = {
            row[0].episode_id
            for row in l0_stage6_preview
            if row[0].episode_id not in l0_pre_ids or row[7] == "graph_bridge"
        }
        l0_post_ppr_scores = {row[0].episode_id: float(row[1]) for row in l0_stage6_preview}

        # Stage 6b: Optional Lightweight Recognition-Memory Reranker (MemR3 / HippoRAG 2) with deterministic fallback
        stage6_mode = "hipporag2_ppr_intent_fallback"
        recognition_ep_scores: dict[str, float] = {}
        reranker_selected_count = 0
        reranker_error = None
        reranker_used = False
        rerank_ordered_keys: tuple[str, ...] = ()
        rerank_scores: dict[str, float] = {}
        total_pool_size = len(l1_hybrid) + len(l0_stage6_preview)
        if (
            self._reranker is not None
            and self.config.reranker_enabled
            and total_pool_size >= self.config.reranker_min_candidates
        ):
            from agent.core.memory.memory_reranker import RerankCandidate
            from .memory_digests import card_chronological_key, format_chronological_tag, message_chronology_map

            with self.db.read() as conn:
                msg_chrono = message_chronology_map(conn, scope.storage_key)
            ep_order_map = {ep.episode_id: idx for idx, ep in enumerate(episodes, 1)}

            pool: list[RerankCandidate] = []
            for idx, (card, meta) in enumerate(l1_hybrid[:l1_pool_cap], 1):
                order, ts_ms, _ = card_chronological_key(card, msg_chrono)
                tag = format_chronological_tag(order, ts_ms)
                subj = card.payload.get("subject")
                text = card_text(card)
                if subj and subj not in {"user", "assistant"} and not _contains(text, subj):
                    text = f"{subj}: {text}"
                pool.append(
                    RerankCandidate(
                        slot_id=f"C{idx}",
                        layer="L1",
                        key=f"card:{card.card_id}",
                        kind=card.kind.value,
                        tag=tag,
                        text=text,
                        base_score=float(meta["score"]),
                    )
                )
            for idx, row in enumerate(l0_stage6_preview[:l0_pool_cap], 1):
                ep = row[0]
                ep_seq = ep_order_map.get(ep.episode_id, 0)
                tag = f"#{ep_seq}" if ep_seq else ""
                pool.append(
                    RerankCandidate(
                        slot_id=f"E{idx}",
                        layer="L0",
                        key=f"ep:{ep.episode_id}",
                        kind="episode",
                        tag=tag,
                        text=ep.display_text,
                        base_score=float(row[1]),
                    )
                )

            rerank_res = self._reranker.rerank(
                query,
                pool,
                intent=intent,
                max_selected=self.config.reranker_max_selected,
            )
            reranker_error = rerank_res.error
            if rerank_res.used_llm and rerank_res.ordered_keys:
                reranker_used = True
                rerank_ordered_keys = tuple(rerank_res.ordered_keys)
                stage6_mode = "hipporag2_ppr_recognition_rerank"
                reranker_selected_count = len(rerank_res.ordered_keys)
                max_l1_sc = max((float(m["score"]) for _, m in l1_hybrid), default=0.0)
                max_l0_sc = max((float(r[1]) for r in l0_stage6_preview), default=0.0)
                unified_max = max(max_l1_sc, max_l0_sc, 1e-4)

                l1_pre_ids = [c.card_id for c, _ in l1_hybrid]
                card_recog: dict[str, float] = {}
                for pos, key in enumerate(rerank_res.ordered_keys, 1):
                    recog_score = unified_max * max(1.05, 2.6 - 0.10 * (pos - 1))
                    rerank_scores[key] = recog_score
                    if key.startswith("card:"):
                        card_recog[key[5:]] = recog_score
                    elif key.startswith("ep:"):
                        recognition_ep_scores[key[3:]] = recog_score

                if card_recog and l1_hybrid:
                    updated_l1 = []
                    for card, meta in l1_hybrid:
                        if card.card_id in card_recog:
                            new_meta = dict(meta)
                            new_meta["score"] = card_recog[card.card_id]
                            updated_l1.append((card, new_meta))
                        else:
                            updated_l1.append((card, meta))
                    updated_l1.sort(
                        key=lambda pair: (
                            -pair[1]["score"],
                            -_timestamp(pair[0].updated_at),
                            pair[0].card_id,
                        )
                    )
                    l1_post_ids = [c.card_id for c, _ in updated_l1]
                    l1_rerank_changes += sum(1 for a, b in zip(l1_pre_ids, l1_post_ids) if a != b)
                    l1_hybrid = updated_l1

        l1_hits: tuple[MemorySearchHit, ...] = ()
        l1_candidates: list[dict] = []
        if limit > 0:
            l1_hits, l1_candidates = self._finalize_l1_recall(
                scope,
                query,
                limit=limit,
                cards=cards,
                excluded=excluded,
                hybrid_ranked=l1_hybrid,
                raw_vector_scores=l1_raw_vec,
            )

        l0_hits: tuple[MemorySearchHit, ...] = ()
        l0_candidates: list[dict] = []
        covered_msg_ids: tuple[str, ...] = ()
        stage6_meta = dict(empty_s6)
        stage6_meta["mode"] = stage6_mode
        if episode_limit > 0 and episode_max_chars > 0 and episodes and (l0_pre or ppr_scores):
            covered_msg_ids = tuple(
                ref.partition(":")[2]
                for h in l1_hits
                for ref in getattr(h, "evidence_refs", ())
                if ref.startswith("message:")
            )
            l0_hits, l0_candidates, stage6_meta = self._finalize_episode_recall(
                episodes,
                l0_pre,
                l0_raw_vec,
                query,
                limit=episode_limit,
                max_chars=episode_max_chars,
                covered_message_ids=covered_msg_ids,
                ppr_scores=ppr_scores,
                ppr_weight_multiplier=intent.ppr_weight_multiplier,
                recognition_scores=recognition_ep_scores or None,
                stage6_mode=stage6_mode,
                extra_stage6={
                    "query_intent": intent.primary_intent,
                    "ppr_bridge_entities": list(bridge_entities),
                    "ppr_expanded_l1": l1_expanded,
                    "reranker_selected": reranker_selected_count,
                    "reranker_error": reranker_error,
                },
            )
            stage6_meta["input_candidates"] = len(l1_hybrid) + len(l0_pre)
            stage6_meta["output_candidates"] = len(l1_hybrid) + len(l0_candidates)
            stage6_meta["rerank_changes"] = int(stage6_meta.get("rerank_changes", 0)) + l1_rerank_changes
        else:
            stage6_meta.update(
                input_candidates=len(l1_hybrid),
                output_candidates=len(l1_hybrid),
                rerank_changes=l1_rerank_changes,
                query_intent=intent.primary_intent,
                ppr_bridge_entities=list(bridge_entities),
                ppr_expanded_l1=l1_expanded,
                ppr_expanded_l0=0,
                reranker_selected=reranker_selected_count,
                reranker_error=reranker_error,
            )

        episode_used_chars = sum(len(hit.content or "") + 64 for hit in l0_hits)
        l1_selected_ids = frozenset(hit.card_id for hit in l1_hits if hit.card_id)
        l0_selected_ids = frozenset(c["episode_id"] for c in l0_candidates if c.get("selected") and c.get("episode_id"))
        recall_funnel, all_cards_inv, all_ep_summary = build_recall_funnel(
            FunnelInputs(
                query=query,
                terms=terms,
                intent=intent,
                is_personal=is_personal,
                all_cards=all_scope_cards,
                all_episodes=all_scope_episodes,
                pinned_card_ids=frozenset(excluded),
                exclude_session_id=exclude_session_id,
                requested_subjects=frozenset(str(s) for s in requested if s),
                allowed_l1_ids=frozenset(c.card_id for c in allowed_l1),
                l1_limit=limit,
                l0_limit=episode_limit,
                episode_max_chars=episode_max_chars,
                rrf_pool_limit=cand_limit,
                l1_pool_cap=l1_pool_cap,
                l0_pool_cap=l0_pool_cap,
                config=self.config,
                l1_bm25_full=l1_diag.get("bm25_full", {}),
                l1_bm25_top=l1_diag.get("bm25_top", {}),
                l0_bm25_full=l0_diag.get("bm25_full", {}),
                l0_bm25_top=l0_diag.get("bm25_top", {}),
                embedding_enabled=self._embedding is not None,
                embedding_model=getattr(self._embedding, "model", None) if self._embedding is not None else None,
                query_vector_available=q_vec is not None,
                l1_has_embedding=l1_diag.get("has_embedding", frozenset()),
                l1_raw_vec=l1_raw_vec,
                l1_vec_full_hits=l1_diag.get("vec_full_hits", frozenset()),
                l1_vec_top=l1_diag.get("vec_top", {}),
                l0_has_embedding=l0_diag.get("has_embedding", frozenset()),
                l0_raw_vec=l0_raw_vec,
                l0_vec_full_hits=l0_diag.get("vec_full_hits", frozenset()),
                l0_vec_top=l0_diag.get("vec_top", {}),
                use_rrf_l1=bool(l1_diag.get("use_rrf", False)),
                use_rrf_l0=bool(l0_diag.get("use_rrf", False)),
                l1_rrf=l1_rrf_map,
                l0_rrf=l0_rrf_map,
                graph_expansion_enabled=self.config.graph_expansion_enabled,
                bridge_entities=bridge_entities,
                ppr_scores=ppr_scores,
                ppr_bridged_l1_ids=frozenset(ppr_bridged_l1_ids),
                ppr_bridged_l0_ids=frozenset(ppr_bridged_l0_ids),
                l1_post_ppr_scores=l1_post_ppr_scores,
                l0_post_ppr_scores=l0_post_ppr_scores,
                stage6_mode=stage6_mode,
                reranker_enabled=bool(self._reranker is not None and self.config.reranker_enabled),
                reranker_used=reranker_used,
                reranker_error=reranker_error,
                rerank_ordered_keys=rerank_ordered_keys,
                rerank_scores=rerank_scores,
                rerank_changes=int(stage6_meta.get("rerank_changes", 0)),
                l1_candidates=l1_candidates,
                l0_candidates=l0_candidates,
                l1_selected_ids=l1_selected_ids,
                l0_selected_ids=l0_selected_ids,
                covered_message_ids=frozenset(covered_msg_ids),
                episode_used_chars=episode_used_chars,
                experience_maturity_enabled=self._experience_config.enabled,
            )
        )
        stage6_meta["recall_funnel"] = recall_funnel
        stage6_meta["all_cards"] = all_cards_inv
        stage6_meta["all_episodes_summary"] = all_ep_summary

        return l1_hits, l1_candidates, l0_hits, l0_candidates, terms, stage6_meta


    def search(self, scope: IdentityScope, query: str, *, source: str = "all",
               kind: str | None = None, limit: int | None = None,
               offset: int = 0, source_message_ids: Iterable[str] | None = None) -> tuple[MemorySearchHit, ...]:
        self._require_scope(scope)
        if source not in {"all", "card", "history", "raw"}:
            raise ValueError("source 必须为 all/card/history/raw")
        if kind not in {None, "profile", "stable_preference", "ongoing_fact", "reusable_experience"}:
            raise ValueError("未知记忆卡片类别")
        limit = self.config.search_limit if limit is None else limit
        limit = max(1, min(limit, self.config.max_search_limit))
        offset = max(0, offset)
        query = query.strip()[:self.config.query_chars]
        if source_message_ids is not None:
            if (not isinstance(source_message_ids, (list, tuple)) or not source_message_ids
                    or len(source_message_ids) > self.config.source_message_limit
                    or any(not isinstance(value, str) or not value or len(value) > self.config.reference_chars
                           for value in source_message_ids)):
                raise ValueError(f"source_message_ids 必须是1到{self.config.source_message_limit}个有效消息ID")
            if source not in {"all", "card"}:
                raise ValueError("来源消息反查只适用于卡片")
            return self._search_cards_by_source(scope, query, tuple(dict.fromkeys(source_message_ids)),
                                                kind, limit, offset)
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
                hits.append(MemorySearchHit(reference=reference, source=page.source,
                    title=(item.payload.get("subject") or card_text(item)[:self.config.title_chars]) if item else reference, snippet=page.content,
                    matched_keywords=(query,), evidence_refs=_evidence_refs(item) if item else (),
                    score=self.config.exact_match_score, created_at=0.0, match_reason="按ID精确命中",
                    kind=item.kind.value if item else None, card_id=item.card_id if item else None,
                    revision=item.revision if item else None))
            self._trace_search(hits, (), offset, limit)
            return tuple(hits[max(offset, 0):max(offset, 0) + max(1, min(limit, self.config.max_search_limit))])
        terms = _terms(query, config=self.config)
        if not terms and not (source in {"all", "card", "history"} and self._embedding is not None and query):
            return ()
        card_hits: list[MemorySearchHit] = []
        other_hits: list[MemorySearchHit] = []
        if source in {"all", "card"}:
            card_hits.extend(self._search_cards(scope, query, terms, kind))
        if source in {"all", "history"} and (terms or (self._embedding is not None and query)):
            other_hits.extend(self._search_messages(scope, terms, query=query))
        if terms and source in {"all", "raw"}:
            other_hits.extend(self._search_tools(scope, terms))
            other_hits.extend(self._search_documents(scope, terms))
        other_hits.sort(key=lambda hit: (-hit.score, -hit.created_at, hit.reference))
        results = [*card_hits, *other_hits]
        self._trace_search(results, terms, offset, limit)
        return tuple(results[max(offset, 0):max(offset, 0) + max(1, min(limit, self.config.max_search_limit))])

    def _trace_search(self, results, terms, offset, limit):
        from agent.core.memory.memory_trace import trace_data
        start=max(0,offset); end=start+max(1,min(limit,self.config.max_search_limit))
        trace_data(terms=list(terms),candidates=[dict(source_ref=hit.reference,
            source_version=str(hit.revision) if hit.revision is not None else None,
            content=hit.content or hit.snippet,content_origin='execution_snapshot' if hit.content else 'search_excerpt',
            rank=index+1,score=hit.score,matched_keywords=list(hit.matched_keywords),
            selected=start<=index<end,exclusion_reason=None if start<=index<end else 'pagination',
            match_reason=hit.match_reason) for index,hit in enumerate(results)])

    def rank_cards(self,scope,query,*,kind=None):
        self._require_scope(scope)
        return tuple(self._search_cards(scope,query,_terms(query, config=self.config),kind))

    def _search_cards_by_source(self,scope,query,identities,kind,limit,offset):
        from .memory_store import query_user_memories
        marks=','.join('?' for _ in identities)
        where="scope_key=? AND status IN ('active','disabled') AND EXISTS (SELECT 1 FROM json_each(source_refs_json) r WHERE json_extract(r.value,'$.source_type')='message' AND json_extract(r.value,'$.source_id') IN ("+marks+"))"
        args=[scope.storage_key,*identities]
        if kind: where+=' AND kind=?';args.append(kind)
        with self.db.read() as conn: cards=query_user_memories(conn,where,tuple(args))
        if query: cards=[c for c,_ in self._index.rank(cards,query)]
        hits=tuple(self._card_hit(card,score=1,query=query) for card in cards)
        self._trace_search(hits,_terms(query, config=self.config),offset,limit)
        return hits[offset:offset+limit]

    def read(self, scope: IdentityScope, reference: str, *, offset: int = 0,
             limit: int | None = None, query: str | None = None) -> MemoryReadPage | None:
        self._require_scope(scope)
        limit = self.config.read_limit if limit is None else limit
        reference = reference.strip()
        prefix, separator, identity = reference.partition(":")
        if prefix not in {"card", "message", "tool", "document", "manual"}:
            references = self._known_references(scope, reference)
            pages = [self.read(scope, ref, offset=offset, limit=limit) for ref in references]
            pages = [page for page in pages if page is not None]
            if len(pages) > 1:
                raise ValueError("ID对应多类记录，请使用明确引用：" + "、".join(p.reference for p in pages))
            if not pages:
                return None
            return self.read(scope, pages[0].reference, offset=offset, limit=limit, query=query) if query else pages[0]
        if not separator or not identity or len(identity) > self.config.reference_chars:
            return None
        context: tuple[dict, ...] = ()
        card_revision = None
        if prefix == "card":
            from agent.core.storage.sqlite.memory_store import read_user_memory
            with self.db.read() as conn:
                item = read_user_memory(conn, identity, scope_key=scope.storage_key)
            if item is None or item.status.value not in ('active','disabled'):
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
                    "ORDER BY seq_id", (row[0], row[1] - 1, row[1] + 1),
                ).fetchall()
            body = row[3]
            context = tuple({"reference": f"message:{mid}", "role": role,
                             "snippet": _excerpt(text, (), limit=self.config.neighbor_snippet_chars)}
                            for mid, role, text in neighbors if mid != identity)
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
            offset = max(offset, offset + match.start() - min(self.config.read_leading_chars, limit // self.config.read_leading_divisor))
        end = min(len(body), offset + limit)
        return MemoryReadPage(reference=reference, source=source, content=body[offset:end],
                              offset=offset, next_offset=end if end < len(body) else None,
                              total_chars=len(body), context=context, card_revision=card_revision)

    def _known_references(self, scope: IdentityScope, identity: str) -> tuple[str, ...]:
        """只按主键定位，不能把ID是否出现在正文中当成存在性判断。"""
        prefix, separator, value = identity.partition(":")
        if separator and prefix in {"card", "message", "tool", "document", "manual"}:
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

    def _cards(self,scope,*,kind=None):
        from .memory_store import query_user_memories
        where="scope_key=? AND status IN ('active','disabled')";args=[scope.storage_key]
        if kind: where+=' AND kind=?';args.append(kind)
        with self.db.read() as conn: return query_user_memories(conn,where,tuple(args))

    def _all_scope_cards(self, scope):
        from .memory_store import query_user_memories
        with self.db.read() as conn:
            return query_user_memories(conn, "scope_key=? ORDER BY card_id ASC", (scope.storage_key,))

    @staticmethod
    def _experience_text(item):
        from agent.core.prompt.renderers import render_card
        return render_card(item)

    def _search_cards(self, scope, query, terms, kind):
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

    def _card_hit(self, item,*,score,query,content=None,reason='BM25关键词与正文匹配'):
        text=card_text(item)
        return MemorySearchHit(reference='card:'+item.card_id,source='card',title=item.payload.get('subject') or text[:self.config.title_chars],
            snippet=_excerpt(text,_terms(query, config=self.config), limit=self.config.snippet_chars, leading_chars=self.config.snippet_leading_chars),matched_keywords=tuple(k for k in item.keywords if _contains(query,k)),
            evidence_refs=card_references(item),score=float(score),created_at=_timestamp(item.updated_at),kind=item.kind.value,
            content=content,match_reason=reason,card_id=item.card_id,revision=item.revision)

    def _search_messages(self, scope, terms, *, query: str = ""):
        hits_by_ref: dict[str, MemorySearchHit] = {}
        search_query = query.strip() or " ".join(terms)
        if search_query and is_personal_scope(scope):
            ep_hits, _, _ = self.recall_episodes_with_trace(
                scope,
                search_query,
                limit=self.config.max_search_limit,
                max_chars=100_000,
                exclude_session_id=None,
            )
            for hit in ep_hits:
                hits_by_ref[hit.reference] = hit
        if terms:
            where = " OR ".join("instr(py_casefold(m.content_text),?)>0" for _ in terms)
            with self.db.read() as conn:
                rows = conn.execute(
                    "SELECT m.message_id,m.role,m.content_text,m.created_at FROM messages m "
                    "JOIN sessions s ON s.session_id=m.session_id WHERE s.scope_key=? "
                    "AND m.role IN ('user','assistant') AND (" + where + ")",
                    (scope.storage_key, *terms),
                ).fetchall()
            for identity, role, content, created_at in rows:
                matches = tuple(term for term in terms if _contains(content, term))
                if not matches:
                    continue
                ref = f"message:{identity}"
                if ref in hits_by_ref:
                    continue
                hits_by_ref[ref] = MemorySearchHit(
                    reference=ref, source="history",
                    title="用户消息" if role == "user" else "助手回复",
                    snippet=_excerpt(content, matches, limit=self.config.snippet_chars, leading_chars=self.config.snippet_leading_chars), read_offset=self._read_offset(content, matches), matched_keywords=matches, evidence_refs=(),
                    score=float(len(matches) * self.config.history_match_weight), created_at=created_at / 1000,
                    match_reason="对话原文命中",
                )
        return list(hits_by_ref.values())

    def _search_tools(self, scope, terms):
        pieces = ("c.error_text", "c.arguments_json", "c.result_json")
        where = " OR ".join(
            "(" + " OR ".join(f"instr(py_casefold(COALESCE({piece},'')),?)>0" for piece in pieces) + ")"
            for _ in terms
        )
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT c.tool_call_id,c.tool_name,c.error_text,c.result_json,c.created_at "
                "FROM tool_calls c JOIN sessions s ON s.session_id=c.session_id WHERE s.scope_key=? "
                "AND c.tool_name NOT LIKE 'memory\\_%' ESCAPE '\\' AND (" + where + ")",
                (scope.storage_key, *[term for term in terms for _ in pieces]),
            ).fetchall()
        hits = []
        for identity, name, error_text, result_json, created_at in rows:
            content = self._tool_content(error_text, result_json)
            matches = tuple(term for term in terms if _contains(content, term))
            if not matches:
                continue
            hits.append(MemorySearchHit(
                reference=f"tool:{identity}", source="raw", title=f"工具输出：{name}",
                snippet=_excerpt(content, matches, limit=self.config.snippet_chars, leading_chars=self.config.snippet_leading_chars), read_offset=self._read_offset(content, matches), matched_keywords=matches, evidence_refs=(),
                score=float(len(matches) * self.config.history_match_weight), created_at=created_at / 1000,
                match_reason="工具原文命中",
            ))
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
        values = [value for layer, key in _allowed_document_scopes(scope) for value in (DOCUMENT_TYPES[layer], key)]
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT document_id,type,path,content_hash,last_loaded_at FROM memory_documents WHERE document_id=? AND (" +
                " OR ".join(clauses) + ")", (identity, *values),
            ).fetchone()
        if not row or not row[2] or row[1] not in DOCUMENT_LAYERS:
            return None
        row = (row[0], DOCUMENT_LAYERS[row[1]], *row[2:])
        return row if self._document_path_allowed(scope, row[1], row[2]) else None

    def _document_path_allowed(self, scope: IdentityScope, layer: str, path: str) -> bool:
        resolved = Path(path).resolve()
        if layer == "user":
            return self.document_root is not None and resolved.is_relative_to(
                self.document_root / scope.storage_key)
        return resolved in self.allowed_document_paths

    def _registered_content(self, scope: IdentityScope, layer: str, path: str,
                            registered_hash: str) -> str | None:
        try:
            return self._documents.read(scope, MemoryLayer(layer), path, persist=False).snapshot.content
        except (OSError, UnicodeError, ValueError):
            return None

    def _search_documents(self, scope, terms):
        clauses = ["(type=? AND scope_key=?)" for _ in _allowed_document_scopes(scope)]
        values = [value for layer, key in _allowed_document_scopes(scope) for value in (DOCUMENT_TYPES[layer], key)]
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT document_id,type,path,content_hash,last_loaded_at FROM memory_documents WHERE " + " OR ".join(clauses),
                tuple(values),
            ).fetchall()
        hits = []
        for identity, kind, path, content_hash, loaded_at in rows:
            layer = DOCUMENT_LAYERS.get(kind)
            if not path or layer is None:
                continue
            if not self._document_path_allowed(scope, layer, path):
                continue
            content = self._registered_content(scope, layer, path, content_hash)
            if content is None:
                continue
            matches = tuple(term for term in terms if _contains(content, term))
            if not matches:
                continue
            hits.append(MemorySearchHit(
                reference=f"document:{identity}", source="raw", title=Path(path).name,
                snippet=_excerpt(content, matches, limit=self.config.snippet_chars, leading_chars=self.config.snippet_leading_chars), read_offset=self._read_offset(content, matches), matched_keywords=matches, evidence_refs=(),
                score=float(len(matches)), created_at=loaded_at / 1000 if loaded_at is not None else 0.0,
                match_reason="已登记 Markdown 命中",
            ))
        return hits
