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


from dataclasses import dataclass
from pydantic import Field, model_validator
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
    stop_terms: frozenset[str] = frozenset(
        (
            "项目", "之前", "请问", "一下", "怎么", "如何", "进行", "处理",
            "a", "an", "the", "and", "or", "but", "if", "so", "as", "at", "by", "for",
            "from", "in", "into", "of", "on", "onto", "to", "with", "about", "over",
            "under", "between", "through", "is", "am", "are", "was", "were", "be",
            "been", "being", "have", "has", "had", "do", "does", "did", "doing",
            "will", "would", "shall", "should", "can", "could", "may", "might", "must",
            "i", "me", "my", "myself", "we", "our", "ours", "us", "you", "your", "yours",
            "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their",
            "this", "that", "these", "those", "there", "here", "what", "which", "who",
            "whom", "whose", "where", "when", "why", "how", "not", "no", "nor", "very",
            "too", "just", "also", "only", "own", "same", "than", "then", "some", "any",
            "each", "few", "more", "most", "other", "such", "both", "all", "either",
            "neither", "because", "while", "until", "up", "out", "off", "down",
            "i'm", "i've", "i'd", "i'll", "don't", "doesn't", "didn't", "won't",
            "wouldn't", "couldn't", "shouldn't", "can't", "it's", "that's", "what's",
            "there's", "let's", "get", "got", "make", "made",
        )
    )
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
    snippet_chars: PositiveInt = 260
    snippet_leading_chars: NonNegativeInt = 60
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
    rrf_k: PositiveInt = 20
    rrf_candidate_limit: PositiveInt = 25
    rrf_list_candidate_limit: PositiveInt = 40
    vector_min_similarity: float = 0.28
    episode_vector_min_similarity: float = 0.30
    episode_limit: NonNegativeInt = 6
    episode_max_chars: PositiveInt = 3200
    graph_expansion_enabled: bool = True
    graph_ppr_weight: float = 0.22
    graph_max_seeds: PositiveInt = 10
    graph_max_added: PositiveInt = 10
    reranker_enabled: bool = True
    reranker_min_candidates: PositiveInt = 6
    reranker_max_candidates: PositiveInt = 36
    reranker_max_selected: PositiveInt = 14
    reranker_max_tokens: PositiveInt = 240
    query_embedding_timeout_seconds: PositiveFloat = 15.0
    result_title_chars: PositiveInt = 120
    keyword_chars: PositiveInt = 80
    keyword_limit: PositiveInt = 8
    evidence_ref_chars: PositiveInt = 160
    evidence_ref_limit: PositiveInt = 5

    @model_validator(mode="after")
    def _validate_vector_threshold(self) -> "MemoryRetrievalConfig":
        import math

        for field_name in ("vector_min_similarity", "episode_vector_min_similarity"):
            val = getattr(self, field_name)
            if (
                isinstance(val, bool)
                or not math.isfinite(val)
                or not -1.0 <= val <= 1.0
            ):
                raise ValueError(f"{field_name} 必须是 [-1, 1] 之间的有限实数")
        return self
