"""Strict monotonic 8-stage elimination funnel for hierarchical memory auto-recall.

Records exact execution evidence across all 8 retrieval stages without modifying
retrieval ranking or scores:
  1. query_intent        - Query tokenization & intent routing
  2. scope_entity_filter - Scope, card status, L3 pinned dedup & subject isolation
  3. bm25_lexical        - 4-field weighted BM25 lexical recall
  4. vector_semantic     - Dense embedding semantic recall
  5. hybrid_rrf_fusion   - Calibrated weighted RRF fusion
  6. graph_and_rerank    - HippoRAG 2 Entity-Bridge 1-hop PPR & recognition reranker
  7. utility_dedup_topk  - Experience utility calibration, cross-layer dedup & Top-K
  8. context_assembly    - Character budget enforcement & final context injection

Hard monotonic invariant enforced structurally on every run:
  - Always exactly 8 stages (stage_index 1..8)
  - stage[k].input_count == stage[k].passed_count + stage[k].eliminated_count
  - stage[k].input_count == stage[k-1].passed_count for k >= 2
  - Once an item_id is eliminated in stage k, it NEVER appears in stage j > k
  - Every item in stage[8].passed is an item that actually entered final context
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent.core.memory.experience_rendering import card_text
from agent.core.memory.retrieval_terms import _contains, _terms
from agent.types.memory.categories import UserCardKind


STAGE_SPECS: tuple[tuple[int, str, str], ...] = (
    (1, "query_intent", "1. 查询解析与意图路由"),
    (2, "scope_entity_filter", "2. 作用域、状态与主体过滤"),
    (3, "bm25_lexical", "3. 四字段加权 BM25 词法初筛"),
    (4, "vector_semantic", "4. 稠密向量语义召回"),
    (5, "hybrid_rrf_fusion", "5. 校准加权混合 RRF 融合"),
    (6, "graph_and_rerank", "6. 实体桥接 PPR 与识别重排"),
    (7, "utility_dedup_topk", "7. 效用校准、跨层去重与 Top-K 选择"),
    (8, "context_assembly", "8. 预算装配与最终上下文注入"),
)

_PREVIEW_CHARS = 240


def _preview(text: str | None, limit: int = _PREVIEW_CHARS) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def _round_score(value: float | int | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def _empty_scores() -> dict[str, Any]:
    return {
        "bm25_score": None,
        "bm25_rank": None,
        "vector_score": None,
        "vector_rank": None,
        "rrf_score": None,
        "graph_boost": None,
        "ppr_score": None,
        "rerank_score": None,
        "rerank_rank": None,
        "final_score": None,
        "final_rank": None,
    }


@dataclass
class _ItemState:
    item_id: str
    reference: str
    layer: str  # "L1" or "L0"
    kind: str
    subject: str
    attribute: str
    title: str
    content_preview: str
    matched_terms: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    retrieval_mode: str = "none"
    scores: dict[str, Any] = field(default_factory=_empty_scores)
    # Extra metadata for inventory & stage decisions
    card: Any = None
    episode: Any = None
    card_id: str | None = None
    episode_id: str | None = None
    eliminated_at_stage: int | None = None
    eliminated_stage_name: str | None = None
    eliminated_reason: str | None = None

    def to_stage_entry(self, *, status: str, reason: str, stage_index: int) -> dict[str, Any]:
        # Expose scores progressively computed up to stage_index so each stage is truthful.
        s = self.scores
        visible_scores = {
            "bm25_score": s["bm25_score"] if stage_index >= 3 else None,
            "bm25_rank": s["bm25_rank"] if stage_index >= 3 else None,
            "vector_score": s["vector_score"] if stage_index >= 4 else None,
            "vector_rank": s["vector_rank"] if stage_index >= 4 else None,
            "rrf_score": s["rrf_score"] if stage_index >= 5 else None,
            "graph_boost": s["graph_boost"] if stage_index >= 6 else None,
            "ppr_score": s["ppr_score"] if stage_index >= 6 else None,
            "rerank_score": s["rerank_score"] if stage_index >= 6 else None,
            "rerank_rank": s["rerank_rank"] if stage_index >= 6 else None,
            "final_score": s["final_score"] if stage_index >= 7 else None,
            "final_rank": s["final_rank"] if stage_index >= 7 else None,
        }
        return {
            "item_id": self.item_id,
            "reference": self.reference,
            "layer": self.layer,
            "kind": self.kind,
            "subject": self.subject,
            "attribute": self.attribute,
            "title": self.title,
            "content_preview": self.content_preview,
            "status": status,
            "reason": reason,
            "scores": visible_scores,
            "matched_terms": list(self.matched_terms) if stage_index >= 3 else [],
            "matched_keywords": list(self.matched_keywords) if stage_index >= 3 else [],
            "retrieval_mode": self.retrieval_mode if stage_index >= 5 else (
                "bm25" if stage_index >= 3 and s["bm25_rank"] is not None else "none"
            ),
        }


@dataclass(frozen=True)
class FunnelInputs:
    query: str
    terms: tuple[str, ...]
    intent: Any
    is_personal: bool
    all_cards: Sequence[Any]
    all_episodes: Sequence[Any]
    pinned_card_ids: frozenset[str]
    exclude_session_id: str | None
    requested_subjects: frozenset[str]
    allowed_l1_ids: frozenset[str]
    l1_limit: int
    l0_limit: int
    episode_max_chars: int
    rrf_pool_limit: int
    l1_pool_cap: int
    l0_pool_cap: int
    config: Any
    # Stage 3 BM25
    l1_bm25_full: Mapping[str, tuple[int, float]] = field(default_factory=dict)
    l1_bm25_top: Mapping[str, tuple[int, float]] = field(default_factory=dict)
    l0_bm25_full: Mapping[str, tuple[int, float]] = field(default_factory=dict)
    l0_bm25_top: Mapping[str, tuple[int, float]] = field(default_factory=dict)
    # Stage 4 Vector
    embedding_enabled: bool = False
    embedding_model: str | None = None
    query_vector_available: bool = False
    l1_has_embedding: frozenset[str] = frozenset()
    l1_raw_vec: Mapping[str, float] = field(default_factory=dict)
    l1_vec_full_hits: frozenset[str] = frozenset()
    l1_vec_top: Mapping[str, tuple[int, float]] = field(default_factory=dict)
    l0_has_embedding: frozenset[str] = frozenset()
    l0_raw_vec: Mapping[str, float] = field(default_factory=dict)
    l0_vec_full_hits: frozenset[str] = frozenset()
    l0_vec_top: Mapping[str, tuple[int, float]] = field(default_factory=dict)
    # Stage 5 RRF
    use_rrf_l1: bool = False
    use_rrf_l0: bool = False
    l1_rrf: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    l0_rrf: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Stage 6 PPR + Reranker
    graph_expansion_enabled: bool = True
    bridge_entities: tuple[str, ...] = ()
    ppr_scores: Mapping[str, float] = field(default_factory=dict)
    ppr_bridged_l1_ids: frozenset[str] = frozenset()
    ppr_bridged_l0_ids: frozenset[str] = frozenset()
    l1_post_ppr_scores: Mapping[str, float] = field(default_factory=dict)
    l0_post_ppr_scores: Mapping[str, float] = field(default_factory=dict)
    stage6_mode: str = "hipporag2_ppr_intent_fallback"
    reranker_enabled: bool = False
    reranker_used: bool = False
    reranker_error: str | None = None
    rerank_ordered_keys: tuple[str, ...] = ()
    rerank_scores: Mapping[str, float] = field(default_factory=dict)
    rerank_changes: int = 0
    # Stage 7 & 8 Finalization
    l1_candidates: Sequence[Mapping[str, Any]] = ()
    l0_candidates: Sequence[Mapping[str, Any]] = ()
    l1_selected_ids: frozenset[str] = frozenset()
    l0_selected_ids: frozenset[str] = frozenset()
    covered_message_ids: frozenset[str] = frozenset()
    episode_used_chars: int = 0
    experience_maturity_enabled: bool = True


def _build_initial_items(inp: FunnelInputs) -> list[_ItemState]:
    items: list[_ItemState] = []
    l1_cand_map = {str(c.get("card_id")): c for c in inp.l1_candidates if c.get("card_id")}
    l0_cand_map = {str(c.get("episode_id")): c for c in inp.l0_candidates if c.get("episode_id")}
    rerank_rank_map = {key: rank for rank, key in enumerate(inp.rerank_ordered_keys, 1)}

    for card in inp.all_cards:
        cid = card.card_id
        payload = card.payload or {}
        text = card_text(card)
        subj = str(payload.get("subject") or "")
        attr = str(payload.get("attribute") or "")
        title = subj or _preview(text, 40)
        cand = l1_cand_map.get(cid)

        if cand is not None:
            matched_terms = list(cand.get("matched_terms") or ())
            matched_keywords = list(cand.get("matched_keywords") or ())
        else:
            card_terms = set(_terms(" ".join((*card.keywords, *payload.values())), config=inp.config))
            matched_terms = [t for t in inp.terms if t in card_terms]
            matched_keywords = [k for k in card.keywords if inp.query and _contains(inp.query, k)]

        state = _ItemState(
            item_id=f"card:{cid}",
            reference=f"card:{cid}",
            layer="L1",
            kind=card.kind.value,
            subject=subj,
            attribute=attr,
            title=title,
            content_preview=_preview(text),
            matched_terms=matched_terms,
            matched_keywords=matched_keywords,
            card=card,
            card_id=cid,
        )

        # Populate per-stage scores
        bm25_entry = inp.l1_bm25_top.get(cid) or inp.l1_bm25_full.get(cid)
        if bm25_entry is not None:
            state.scores["bm25_rank"] = int(bm25_entry[0])
            state.scores["bm25_score"] = _round_score(bm25_entry[1])

        vec_top = inp.l1_vec_top.get(cid)
        if vec_top is not None:
            state.scores["vector_rank"] = int(vec_top[0])
            state.scores["vector_score"] = _round_score(vec_top[1])
        elif cid in inp.l1_raw_vec:
            state.scores["vector_score"] = _round_score(inp.l1_raw_vec[cid])

        rrf_entry = inp.l1_rrf.get(cid)
        if rrf_entry is not None:
            state.scores["rrf_score"] = _round_score(rrf_entry.get("score"))
            state.retrieval_mode = str(rrf_entry.get("retrieval_mode") or "none")

        ppr_val = float(inp.ppr_scores.get(f"card:{cid}", 0.0))
        if ppr_val > 0.0 or cid in inp.ppr_bridged_l1_ids:
            state.scores["ppr_score"] = _round_score(ppr_val)
        if cid in inp.ppr_bridged_l1_ids:
            state.retrieval_mode = "graph_bridge"
            post_ppr = inp.l1_post_ppr_scores.get(cid)
            state.scores["graph_boost"] = _round_score(post_ppr) if post_ppr is not None else None
        elif cid in inp.l1_post_ppr_scores and rrf_entry is not None:
            delta = float(inp.l1_post_ppr_scores[cid]) - float(rrf_entry.get("score") or 0.0)
            state.scores["graph_boost"] = _round_score(delta)

        rkey = f"card:{cid}"
        if rkey in rerank_rank_map:
            state.scores["rerank_rank"] = rerank_rank_map[rkey]
            state.scores["rerank_score"] = _round_score(inp.rerank_scores.get(rkey))

        if cand is not None:
            if cand.get("score") is not None and (cand.get("rank") is not None or cand.get("selected")):
                state.scores["final_score"] = _round_score(cand.get("score"))
            if cand.get("rank") is not None:
                state.scores["final_rank"] = int(cand["rank"])
            if cand.get("retrieval_mode") and cand["retrieval_mode"] != "none":
                state.retrieval_mode = str(cand["retrieval_mode"])

        items.append(state)

    for ep_idx, ep in enumerate(inp.all_episodes, 1):
        eid = ep.episode_id
        cand = l0_cand_map.get(eid)
        matched_terms = [t for t in inp.terms if _contains(ep.search_text, t)]
        state = _ItemState(
            item_id=f"episode:{eid}",
            reference=f"message:{ep.user_message_id}",
            layer="L0",
            kind="episode",
            subject="",
            attribute="",
            title=f"历史对话原文 #{ep_idx}",
            content_preview=_preview(ep.display_text),
            matched_terms=matched_terms,
            matched_keywords=list(matched_terms),
            episode=ep,
            episode_id=eid,
        )

        bm25_entry = inp.l0_bm25_top.get(eid) or inp.l0_bm25_full.get(eid)
        if bm25_entry is not None:
            state.scores["bm25_rank"] = int(bm25_entry[0])
            state.scores["bm25_score"] = _round_score(bm25_entry[1])

        vec_top = inp.l0_vec_top.get(eid)
        if vec_top is not None:
            state.scores["vector_rank"] = int(vec_top[0])
            state.scores["vector_score"] = _round_score(vec_top[1])
        elif eid in inp.l0_raw_vec:
            state.scores["vector_score"] = _round_score(inp.l0_raw_vec[eid])

        rrf_entry = inp.l0_rrf.get(eid)
        if rrf_entry is not None:
            state.scores["rrf_score"] = _round_score(rrf_entry.get("score"))
            state.retrieval_mode = str(rrf_entry.get("retrieval_mode") or "none")

        ppr_val = float(inp.ppr_scores.get(f"ep:{eid}", 0.0))
        if ppr_val > 0.0 or eid in inp.ppr_bridged_l0_ids:
            state.scores["ppr_score"] = _round_score(ppr_val)
        if eid in inp.ppr_bridged_l0_ids:
            state.retrieval_mode = "graph_bridge"
            post_ppr = inp.l0_post_ppr_scores.get(eid)
            state.scores["graph_boost"] = _round_score(post_ppr) if post_ppr is not None else None
        elif eid in inp.l0_post_ppr_scores and rrf_entry is not None:
            delta = float(inp.l0_post_ppr_scores[eid]) - float(rrf_entry.get("score") or 0.0)
            state.scores["graph_boost"] = _round_score(delta)

        rkey = f"ep:{eid}"
        if rkey in rerank_rank_map:
            state.scores["rerank_rank"] = rerank_rank_map[rkey]
            state.scores["rerank_score"] = _round_score(inp.rerank_scores.get(rkey))

        if cand is not None:
            if cand.get("score") is not None:
                state.scores["final_score"] = _round_score(cand.get("score"))
            if cand.get("rank") is not None:
                state.scores["final_rank"] = int(cand["rank"])
            if cand.get("retrieval_mode") and cand["retrieval_mode"] != "none":
                state.retrieval_mode = str(cand["retrieval_mode"])

        items.append(state)

    return items


def build_recall_funnel(inp: FunnelInputs) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Construct the strict monotonic 8-stage elimination funnel, all_cards inventory, and episode summary."""
    all_items = _build_initial_items(inp)
    l1_cand_map = {str(c.get("card_id")): c for c in inp.l1_candidates if c.get("card_id")}
    l0_cand_map = {str(c.get("episode_id")): c for c in inp.l0_candidates if c.get("episode_id")}
    rerank_key_set = set(inp.rerank_ordered_keys)

    stages: list[dict[str, Any]] = []
    survivors: list[_ItemState] = list(all_items)

    def _run_stage(stage_index: int, metadata: dict[str, Any], classifier) -> None:
        nonlocal survivors
        _, stage_key, title = STAGE_SPECS[stage_index - 1]
        passed_items: list[_ItemState] = []
        passed_entries: list[dict[str, Any]] = []
        eliminated_entries: list[dict[str, Any]] = []

        for item in survivors:
            keep, reason = classifier(item)
            if keep:
                passed_items.append(item)
                passed_entries.append(item.to_stage_entry(status="passed", reason=reason, stage_index=stage_index))
            else:
                item.eliminated_at_stage = stage_index
                item.eliminated_stage_name = title
                item.eliminated_reason = reason
                eliminated_entries.append(
                    item.to_stage_entry(status="eliminated", reason=reason, stage_index=stage_index)
                )

        stages.append(
            {
                "stage_index": stage_index,
                "stage_key": stage_key,
                "title": title,
                "input_count": len(survivors),
                "passed_count": len(passed_entries),
                "eliminated_count": len(eliminated_entries),
                "metadata": metadata,
                "passed": passed_entries,
                "eliminated": eliminated_entries,
            }
        )
        survivors = passed_items

    # Stage 1: Query tokenization & intent routing
    intent = inp.intent
    stage1_meta = {
        "query": inp.query,
        "terms": list(inp.terms),
        "mode": getattr(intent, "primary_intent", "fact_recall"),
        "temporal_cue": bool(getattr(intent, "has_temporal_cue", False)),
        "change_cue": bool(getattr(intent, "has_change_or_reason_cue", False)),
        "wants_list_or_aggregation": bool(getattr(intent, "wants_list_or_aggregation", False)),
        "wants_recommendation_or_ideas": bool(getattr(intent, "wants_recommendation_or_ideas", False)),
        "entity_scoped": bool(inp.requested_subjects),
        "requested_subjects": sorted(inp.requested_subjects),
        "l1_limit": inp.l1_limit,
        "l0_limit": inp.l0_limit,
        "rrf_pool_limit": inp.rrf_pool_limit,
    }

    def _stage1(item: _ItemState) -> tuple[bool, str]:
        if not inp.is_personal:
            return False, "non_personal_scope"
        if not (inp.query or "").strip():
            return False, "empty_query"
        return True, "query_parsed"

    _run_stage(1, stage1_meta, _stage1)

    # Stage 2: Scope, status, L3 pinned dedup & subject isolation
    stage2_meta = {
        "pinned_card_count": len(inp.pinned_card_ids),
        "requested_subjects": sorted(inp.requested_subjects),
        "exclude_session_id": inp.exclude_session_id,
        "l1_limit": inp.l1_limit,
        "l0_limit": inp.l0_limit,
        "episode_max_chars": inp.episode_max_chars,
    }

    def _stage2(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            card = item.card
            if card.status.value == "disabled":
                return False, "disabled_card"
            if card.status.value != "active":
                return False, "inactive_card"
            if card.card_id in inp.pinned_card_ids:
                return False, "pinned_in_l3"
            if inp.l1_limit <= 0:
                return False, "l1_recall_disabled"
            if card.card_id not in inp.allowed_l1_ids:
                return False, "subject_isolation_excluded"
            return True, "scope_and_subject_allowed"
        ep = item.episode
        if inp.exclude_session_id and ep.session_id == inp.exclude_session_id:
            return False, "current_session_episode"
        if inp.l0_limit <= 0 or inp.episode_max_chars <= 0:
            return False, "l0_recall_disabled"
        return True, "scope_allowed"

    _run_stage(2, stage2_meta, _stage2)

    # Stage 3: 4-Field Weighted BM25 lexical recall
    stage3_meta = {
        "vector_channel_enabled": inp.embedding_enabled,
        "rrf_pool_limit": inp.rrf_pool_limit,
        "l1_bm25_hits": len(inp.l1_bm25_top),
        "l0_bm25_hits": len(inp.l0_bm25_top),
        "terms_count": len(inp.terms),
    }

    def _stage3(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            cid = item.card_id or ""
            if cid in inp.l1_bm25_top:
                return True, "bm25_hit"
            if cid in inp.ppr_bridged_l1_ids:
                return True, "entity_bridge_eligible"
            if not inp.embedding_enabled:
                if cid in inp.l1_bm25_full:
                    return False, "bm25_pool_overflow"
                return False, "bm25_no_match"
            if cid in inp.l1_has_embedding:
                return True, "vector_channel_eligible"
            if cid in inp.l1_bm25_full:
                return False, "bm25_pool_overflow"
            return False, "bm25_miss_no_vector"
        eid = item.episode_id or ""
        if eid in inp.l0_bm25_top:
            return True, "bm25_hit"
        if eid in inp.ppr_bridged_l0_ids:
            return True, "entity_bridge_eligible"
        if not inp.embedding_enabled:
            if eid in inp.l0_bm25_full:
                return False, "bm25_pool_overflow"
            return False, "bm25_no_match"
        if eid in inp.l0_has_embedding:
            return True, "vector_channel_eligible"
        if eid in inp.l0_bm25_full:
            return False, "bm25_pool_overflow"
        return False, "bm25_miss_no_vector"

    _run_stage(3, stage3_meta, _stage3)

    # Stage 4: Dense vector semantic recall
    stage4_meta = {
        "embedding_enabled": inp.embedding_enabled,
        "embedding_model": inp.embedding_model,
        "query_vector_available": inp.query_vector_available,
        "vector_min_similarity": inp.config.vector_min_similarity,
        "episode_vector_min_similarity": inp.config.episode_vector_min_similarity,
        "l1_vector_hits": len(inp.l1_vec_top),
        "l0_vector_hits": len(inp.l0_vec_top),
    }

    def _stage4(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            cid = item.card_id or ""
            in_bm25 = cid in inp.l1_bm25_top
            in_vec = cid in inp.l1_vec_top
            if in_bm25 and in_vec:
                return True, "hybrid_bm25_and_vector_hit"
            if in_vec:
                return True, "vector_hit"
            if in_bm25:
                return True, "bm25_hit_carryover"
            if cid in inp.ppr_bridged_l1_ids:
                return True, "entity_bridge_eligible"
            if inp.embedding_enabled and not inp.query_vector_available:
                return False, "vector_timeout_fallback"
            if cid not in inp.l1_has_embedding:
                return False, "no_embedding"
            if cid in inp.l1_vec_full_hits:
                return False, "vector_pool_overflow"
            return False, "vector_below_threshold"
        eid = item.episode_id or ""
        in_bm25 = eid in inp.l0_bm25_top
        in_vec = eid in inp.l0_vec_top
        if in_bm25 and in_vec:
            return True, "hybrid_bm25_and_vector_hit"
        if in_vec:
            return True, "vector_hit"
        if in_bm25:
            return True, "bm25_hit_carryover"
        if eid in inp.ppr_bridged_l0_ids:
            return True, "entity_bridge_eligible"
        if inp.embedding_enabled and not inp.query_vector_available:
            return False, "vector_timeout_fallback"
        if eid not in inp.l0_has_embedding:
            return False, "no_embedding"
        if eid in inp.l0_vec_full_hits:
            return False, "vector_pool_overflow"
        return False, "vector_below_threshold"

    _run_stage(4, stage4_meta, _stage4)

    # Stage 5: Calibrated weighted hybrid RRF fusion
    stage5_meta = {
        "rrf_k": inp.config.rrf_k,
        "use_rrf_l1": inp.use_rrf_l1,
        "use_rrf_l0": inp.use_rrf_l0,
        "rrf_pool_limit": inp.rrf_pool_limit,
        "l1_fused_count": len(inp.l1_rrf),
        "l0_fused_count": len(inp.l0_rrf),
    }

    def _stage5(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            cid = item.card_id or ""
            if cid in inp.l1_rrf:
                return True, "rrf_fused" if inp.use_rrf_l1 else "bm25_only_scored"
            if cid in inp.ppr_bridged_l1_ids:
                return True, "entity_bridge_eligible"
            return False, "rrf_pool_overflow"
        eid = item.episode_id or ""
        if eid in inp.l0_rrf:
            return True, "rrf_fused" if inp.use_rrf_l0 else "bm25_only_scored"
        if eid in inp.ppr_bridged_l0_ids:
            return True, "entity_bridge_eligible"
        return False, "rrf_pool_overflow"

    _run_stage(5, stage5_meta, _stage5)

    # Stage 6: HippoRAG 2 Entity-Bridge 1-hop PPR & Recognition-Memory Reranker
    stage6_meta = {
        "graph_expansion_enabled": inp.graph_expansion_enabled,
        "ppr_bridge_entities": list(inp.bridge_entities),
        "ppr_expanded_l1": len(inp.ppr_bridged_l1_ids),
        "ppr_expanded_l0": len(inp.ppr_bridged_l0_ids),
        "rerank_mode": inp.stage6_mode,
        "reranker_enabled": inp.reranker_enabled,
        "reranker_used": inp.reranker_used,
        "reranker_selected_count": len(inp.rerank_ordered_keys),
        "reranker_error": inp.reranker_error,
        "rerank_changes": inp.rerank_changes,
        "l1_pool_cap": inp.l1_pool_cap,
        "l0_pool_cap": inp.l0_pool_cap,
    }

    def _stage6(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            cid = item.card_id or ""
            rkey = f"card:{cid}"
            if inp.reranker_used:
                if rkey in rerank_key_set:
                    return True, "rerank_selected"
                if cid in inp.l1_selected_ids:
                    return True, "rerank_fallback_fill"
                return False, "rerank_pruned"
            if cid in inp.ppr_bridged_l1_ids:
                return True, "ppr_bridged"
            if float(inp.ppr_scores.get(rkey, 0.0)) > 0.0:
                return True, "ppr_boosted"
            return True, "stage6_passthrough"
        eid = item.episode_id or ""
        rkey = f"ep:{eid}"
        if inp.reranker_used:
            if rkey in rerank_key_set:
                return True, "rerank_selected"
            if eid in inp.l0_selected_ids:
                return True, "rerank_fallback_fill"
            return False, "rerank_pruned"
        if eid in inp.ppr_bridged_l0_ids:
            return True, "ppr_bridged"
        if float(inp.ppr_scores.get(rkey, 0.0)) > 0.0:
            return True, "ppr_boosted"
        return True, "stage6_passthrough"

    _run_stage(6, stage6_meta, _stage6)

    # Stage 7: Utility calibration, cross-layer dedup & Top-K selection
    stage7_meta = {
        "l1_limit": inp.l1_limit,
        "l0_limit": inp.l0_limit,
        "experience_maturity_enabled": inp.experience_maturity_enabled,
        "covered_message_ids_count": len(inp.covered_message_ids),
    }

    def _stage7(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            cid = item.card_id or ""
            if cid in inp.l1_selected_ids:
                return True, "topk_selected"
            return False, "limit_truncated"
        eid = item.episode_id or ""
        cand = l0_cand_map.get(eid)
        if eid in inp.l0_selected_ids:
            return True, "topk_selected"
        if cand is not None:
            excl = cand.get("exclusion_reason")
            if excl == "char_budget":
                # Passed Top-K in Stage 7; eliminated by character budget in Stage 8
                return True, "topk_selected"
            if excl == "duplicate_episode":
                return False, "duplicate_episode"
            if cand.get("covered_by_l1"):
                return False, "covered_by_l1_card"
        return False, "limit_truncated"

    _run_stage(7, stage7_meta, _stage7)

    # Stage 8: Budget assembly & final context injection
    l1_facts_count = sum(
        1
        for item in survivors
        if item.layer == "L1" and item.kind != UserCardKind.REUSABLE_EXPERIENCE.value
    )
    l1_exp_count = sum(
        1
        for item in survivors
        if item.layer == "L1" and item.kind == UserCardKind.REUSABLE_EXPERIENCE.value
    )
    l0_entered_count = sum(
        1 for item in survivors if item.layer == "L0" and item.episode_id in inp.l0_selected_ids
    )
    stage8_meta = {
        "episode_max_chars": inp.episode_max_chars,
        "episode_used_chars": inp.episode_used_chars,
        "l1_facts_count": l1_facts_count,
        "l1_experiences_count": l1_exp_count,
        "l0_episodes_count": l0_entered_count,
        "pinned_preferences_count": len(inp.pinned_card_ids),
        "has_l2_digest": False,
        "l2_digest_chars": 0,
        "documents_count": 0,
    }

    def _stage8(item: _ItemState) -> tuple[bool, str]:
        if item.layer == "L1":
            if item.kind == UserCardKind.REUSABLE_EXPERIENCE.value:
                return True, "entered_memory_experiences"
            return True, "entered_memory_facts"
        eid = item.episode_id or ""
        if eid in inp.l0_selected_ids:
            return True, "entered_memory_episodes"
        return False, "char_budget_exceeded"

    _run_stage(8, stage8_meta, _stage8)

    # Build complete all_cards inventory
    all_cards_inventory: list[dict[str, Any]] = []
    for item in all_items:
        if item.layer != "L1":
            continue
        card = item.card
        cid = card.card_id
        if cid in inp.l1_selected_ids:
            outcome = "entered_context"
            entered = True
            elim_stage = None
            elim_name = None
            elim_reason = None
        elif cid in inp.pinned_card_ids:
            outcome = "pinned_in_l3"
            entered = True
            elim_stage = item.eliminated_at_stage
            elim_name = item.eliminated_stage_name
            elim_reason = item.eliminated_reason
        else:
            outcome = "eliminated"
            entered = False
            elim_stage = item.eliminated_at_stage
            elim_name = item.eliminated_stage_name
            elim_reason = item.eliminated_reason
        all_cards_inventory.append(
            {
                "card_id": cid,
                "reference": item.reference,
                "kind": item.kind,
                "subject": item.subject,
                "attribute": item.attribute,
                "status": card.status.value,
                "revision": card.revision,
                "content_preview": item.content_preview,
                "keywords": list(card.keywords),
                "final_outcome": outcome,
                "entered_context": entered,
                "eliminated_at_stage": elim_stage,
                "eliminated_stage_name": elim_name,
                "eliminated_reason": elim_reason,
                "scores": dict(item.scores),
            }
        )

    # Sort all_cards: entered_context first (by final_rank), then pinned_in_l3, then eliminated (by stage desc)
    outcome_order = {"entered_context": 0, "pinned_in_l3": 1, "eliminated": 2}
    all_cards_inventory.sort(
        key=lambda row: (
            outcome_order.get(row["final_outcome"], 9),
            row["scores"].get("final_rank") if row["scores"].get("final_rank") is not None else 10_000,
            -(row["eliminated_at_stage"] or 0),
            row["card_id"],
        )
    )

    current_session_excluded = sum(
        1
        for ep in inp.all_episodes
        if inp.exclude_session_id and ep.session_id == inp.exclude_session_id
    )
    char_budget_excluded = sum(
        1 for c in inp.l0_candidates if c.get("exclusion_reason") == "char_budget"
    )
    all_episodes_summary = {
        "total_in_scope": len(inp.all_episodes),
        "current_session_excluded": current_session_excluded,
        "eligible_count": len(inp.all_episodes) - current_session_excluded,
        "bm25_matched_count": len(inp.l0_bm25_top),
        "vector_matched_count": len(inp.l0_vec_top),
        "selected_count": len(inp.l0_selected_ids),
        "char_budget_excluded_count": char_budget_excluded,
        "used_chars": inp.episode_used_chars,
        "max_chars": inp.episode_max_chars,
    }

    recall_funnel = {
        "query": inp.query,
        "query_intent": getattr(intent, "primary_intent", "fact_recall"),
        "stage_count": len(stages),
        "summary": {
            "total_input_count": len(all_items),
            "total_cards_count": len(all_cards_inventory),
            "total_episodes_count": len(inp.all_episodes),
            "final_passed_count": stages[-1]["passed_count"],
            "total_eliminated_count": len(all_items) - stages[-1]["passed_count"],
            "l1_entered_count": len(inp.l1_selected_ids),
            "l0_entered_count": len(inp.l0_selected_ids),
            "pinned_in_l3_count": len(inp.pinned_card_ids),
        },
        "stages": stages,
    }
    return recall_funnel, all_cards_inventory, all_episodes_summary


def build_entered_context(
    *,
    documents: Sequence[Any],
    pinned_preferences: Sequence[Any],
    digest: str | None,
    digest_rendered: str | None,
    experience_entries: Sequence[Any],
    recall_funnel: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build structured list of EVERY item entering final context (DOC, L3, L2, L1, L0)."""
    stage8_by_ref: dict[str, Mapping[str, Any]] = {}
    if isinstance(recall_funnel, Mapping):
        stages = recall_funnel.get("stages") or ()
        if stages:
            last_stage = stages[-1]
            for item in last_stage.get("passed") or ():
                ref = item.get("reference")
                if ref:
                    stage8_by_ref[str(ref)] = item

    entered: list[dict[str, Any]] = []
    for doc in documents:
        content = getattr(getattr(doc, "book", None), "content", "")
        if not content or not content.strip():
            continue
        ref = doc.reference or f"file:{doc.book.path}"
        entered.append(
            {
                "reference": ref,
                "layer": "DOC",
                "block": "memory_manual",
                "kind": doc.book.type,
                "title": doc.source,
                "char_count": len(content),
                "content_preview": _preview(content, 300),
                "reason": "loaded_document",
                "retrieval_mode": "static_doc",
                "scores": None,
            }
        )

    for entry in pinned_preferences:
        rendered = entry.render()
        entered.append(
            {
                "reference": entry.reference,
                "card_id": entry.card_id,
                "revision": entry.revision,
                "layer": "L3",
                "block": "memory_preferences",
                "kind": entry.kind,
                "title": entry.reference,
                "char_count": len(rendered),
                "content_preview": _preview(entry.content, 300),
                "reason": "pinned_in_l3",
                "match_reason": entry.match_reason,
                "retrieval_mode": "pinned_l3",
                "scores": {"final_score": 1.0},
            }
        )

    if digest and digest.strip():
        text_for_count = digest_rendered or digest.strip()
        entered.append(
            {
                "reference": "digest:l2",
                "layer": "L2",
                "block": "memory_digest",
                "kind": "memory_digest",
                "title": "L2 长期记忆演进摘要",
                "char_count": len(text_for_count),
                "content_preview": _preview(digest.strip(), 400),
                "reason": "consolidated_digest",
                "retrieval_mode": "digest_l2",
                "scores": None,
            }
        )

    for entry in experience_entries:
        rendered = entry.render()
        is_ep = entry.kind == "episode"
        layer = "L0" if is_ep else "L1"
        block = (
            "memory_episodes"
            if is_ep
            else "memory_experiences"
            if entry.kind == UserCardKind.REUSABLE_EXPERIENCE.value
            else "memory_facts"
        )
        funnel_item = stage8_by_ref.get(entry.reference) or {}
        entered.append(
            {
                "reference": entry.reference,
                "card_id": entry.card_id,
                "revision": entry.revision,
                "layer": layer,
                "block": block,
                "kind": entry.kind,
                "subject": funnel_item.get("subject", ""),
                "attribute": funnel_item.get("attribute", ""),
                "title": funnel_item.get("title") or entry.reference,
                "char_count": len(rendered),
                "content_preview": _preview(entry.content, 300),
                "reason": funnel_item.get("reason") or ("entered_memory_episodes" if is_ep else "entered_memory_facts"),
                "match_reason": entry.match_reason,
                "retrieval_mode": funnel_item.get("retrieval_mode") or "unknown",
                "scores": dict(funnel_item["scores"]) if isinstance(funnel_item.get("scores"), Mapping) else None,
            }
        )
    return entered
