"""memory / retrieval 数据契约。"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class MemorySearchHit:
    reference: str
    source: str  # 来源类别：卡片、对话历史或原文。
    title: str
    snippet: str
    matched_keywords: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    score: float
    created_at: float
    kind: str | None = None
    content: str | None = None  # 自动召回使用的有界正文。
    match_reason: str = ""
    card_id: str | None = None
    revision: int | None = None  # 卡片修订号，供 memory_edit 乐观锁使用。
    read_offset: int = 0  # 原文命中位置附近的字符偏移，可直接传给 memory_read。


@dataclass(frozen=True)
class MemoryReadPage:
    reference: str
    source: str
    content: str
    offset: int
    next_offset: int | None
    total_chars: int
    context: tuple[dict, ...] = ()
    card_revision: int | None = None  # 读取时绑定的版本，只供实际曝光记账使用。


from pydantic import model_validator
from agent.types.config import PolicyConfig, PositiveInt, PositiveFloat, NonNegativeInt


class MemoryRetrievalConfig(PolicyConfig):
    generic_terms: frozenset[str] = frozenset(
        {
            "help",
            "work",
            "problem",
            "question",
            "thing",
            "user",
            "memory",
            "帮助",
            "工作",
            "问题",
            "事情",
            "用户",
            "记忆",
            "内容",
            "以前",
            "怎么",
            "如何",
        }
    )
    stop_terms: frozenset[str] = frozenset(("项目", "之前", "请问", "一下", "怎么", "如何", "进行", "处理"))
    non_ascii_min_chars: PositiveInt = 2
    specific_ascii_min_chars: PositiveInt = 3
    tokenizer_hmm: bool = False
    query_chars: PositiveInt = 512
    search_limit: PositiveInt = 10
    max_search_limit: PositiveInt = 50
    read_limit: PositiveInt = 2000
    max_read_limit: PositiveInt = 4000
    source_message_limit: PositiveInt = 50
    reference_chars: PositiveInt = 256
    title_chars: PositiveInt = 40
    snippet_chars: PositiveInt = 700
    snippet_leading_chars: NonNegativeInt = 80
    neighbor_snippet_chars: PositiveInt = 200
    read_leading_chars: NonNegativeInt = 120
    read_leading_divisor: PositiveInt = 4
    exact_match_score: PositiveFloat = 1_000_000.0
    history_match_weight: PositiveFloat = 2.0
    bm25_cache_size: PositiveInt = 8
    bm25_subject_weight: PositiveFloat = 3.0
    bm25_keyword_weight: PositiveFloat = 2.5
    bm25_attribute_weight: PositiveFloat = 2.0
    bm25_body_weight: PositiveFloat = 1.0
    fusion_method: str = "weighted_rrf"
    rrf_k: PositiveInt = 40
    rrf_candidate_limit: PositiveInt = 30
    bm25_weight: PositiveFloat = 1.0
    vector_weight: PositiveFloat = 1.2
    entity_match_boost: float = 0.12
    rrf_maturity_scale: float = 0.08
    vector_min_similarity: float = 0.48
    query_embedding_timeout_seconds: PositiveFloat = 15.0
    query_embedding_cache_size: NonNegativeInt = 256
    rewrite_mode: str = "rule"
    rerank_model: str = "passthrough"
    chunk_max_chars: PositiveInt = 700
    chunk_overlap_chars: NonNegativeInt = 100
    result_title_chars: PositiveInt = 120
    keyword_chars: PositiveInt = 80
    keyword_limit: PositiveInt = 8
    evidence_ref_chars: PositiveInt = 160
    evidence_ref_limit: PositiveInt = 5

    @model_validator(mode="after")
    def _validate_vector_threshold(self) -> "MemoryRetrievalConfig":
        import math

        if (
            isinstance(self.vector_min_similarity, bool)
            or not math.isfinite(self.vector_min_similarity)
            or not -1.0 <= self.vector_min_similarity <= 1.0
        ):
            raise ValueError("vector_min_similarity 必须是 [-1, 1] 之间的有限实数")
        if self.fusion_method not in {"weighted_rrf", "weighted_score"}:
            raise ValueError("fusion_method 必须为 weighted_rrf 或 weighted_score")
        if self.rewrite_mode not in {"off", "rule", "llm"}:
            raise ValueError("rewrite_mode 必须为 off、rule 或 llm")
        if (
            isinstance(self.entity_match_boost, bool)
            or not math.isfinite(self.entity_match_boost)
            or self.entity_match_boost < 0
        ):
            raise ValueError("entity_match_boost 必须是非负有限实数")
        if (
            isinstance(self.rrf_maturity_scale, bool)
            or not math.isfinite(self.rrf_maturity_scale)
            or not 0.0 <= self.rrf_maturity_scale <= 1.0
        ):
            raise ValueError("rrf_maturity_scale 必须在 [0, 1] 之间")
        return self
