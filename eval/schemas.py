"""记忆评测基准的强类型数据契约：冻结版本清单、Golden 样本、8 阶段记录与候选变化表。"""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


QueryGroup = Literal["bad_case", "category_sibling", "counter_regression"]
QueryCategory = Literal[
    "intent_rewrite",
    "expression_gap",
    "chunk_structure",
    "metadata_filter",
    "multi_hop_assembly",
    "persona_application",
    "chitchat_abstention",
    "unanswerable_abstention",
    "cross_project_isolation",
    "cross_scope_isolation",
    "deleted_disabled_guard",
    "exact_keyword_id_anchor",
    "temporary_override_precedence",
]
QueryPath = Literal["recall", "search_card", "search_history", "search_raw", "search_all"]
QueryEmphasis = Literal["keyword", "semantic", "hybrid", "persona", "negative"]
StageName = Literal[
    "doc_db",
    "chunk",
    "query_rewrite",
    "filter",
    "dual_recall",
    "fusion",
    "rerank",
    "llm_context",
]


class FrozenHyperparametersItem(BaseModel):
    """单次评测运行的冻结版本与超参数快照，用于跨版本精确复现与对比。"""

    model_config = ConfigDict(frozen=True)

    run_label: str
    memory_version: str
    dataset_version: str
    db_schema_version: str
    chunk_version: str
    rewrite_version: str
    rewrite_mode: Literal["off", "rule", "llm"] = "off"
    rewrite_model: str | None = None
    embedding_model: str | None = None
    rerank_model: str = "passthrough"
    answer_model: str
    judge_model: str
    top_n: int = 3
    rrf_k: int = 60
    rrf_candidate_limit: int = 10
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    fusion_method: Literal["weighted_rrf", "weighted_score"] = "weighted_rrf"
    vector_min_similarity: float = 0.45
    recall_max_chars: int = 0
    pinned_profile_limit: int = 0
    pinned_profile_max_chars: int = 0
    pinned_preference_limit: int = 5
    pinned_preference_max_chars: int = 800
    scene_index_limit: int = 0
    scene_index_max_chars: int = 0
    chunk_max_chars: int = 600
    chunk_overlap_chars: int = 100
    extra: dict[str, Any] = Field(default_factory=dict)


class EvalSampleItem(BaseModel):
    """单条 Golden 记忆评测样本。"""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    group: QueryGroup
    category: QueryCategory
    path: QueryPath = "recall"
    emphasis: QueryEmphasis = "hybrid"
    user_id: str = "u_eval"
    query: str
    expected_refs: tuple[str, ...] = ()
    forbidden_refs: tuple[str, ...] = ()
    required_entities: tuple[str, ...] = ()
    expected_answer_facts: tuple[str, ...] = ()
    forbidden_answer_claims: tuple[str, ...] = ()
    expect_abstention: bool = False
    expect_empty_recall: bool = False
    reference_answer: str
    notes: str = ""


class StageDocDbRecordItem(BaseModel):
    """阶段 1：文档与数据库存在性、版本指纹及可答性校验记录。"""

    model_config = ConfigDict(frozen=True)

    db_fingerprint: str
    target_refs_present: dict[str, bool] = Field(default_factory=dict)
    all_targets_exist: bool
    ai_answerability_checked: bool = False
    ai_answerable: bool | None = None
    ai_answerability_reason: str = ""
    passed: bool


class StageChunkRecordItem(BaseModel):
    """阶段 2：Chunk 存在性、结构与格式完整性校验记录。"""

    model_config = ConfigDict(frozen=True)

    chunk_version: str
    total_chunks: int
    target_chunk_exists: dict[str, bool] = Field(default_factory=dict)
    target_chunk_lengths: dict[str, int] = Field(default_factory=dict)
    format_intact: bool = True
    qa_split_detected: bool = False
    passed: bool


class StageRewriteRecordItem(BaseModel):
    """阶段 3：Query 改写前后对比、关键实体留存率与语义保真记录。"""

    model_config = ConfigDict(frozen=True)

    mode: str
    original_query: str
    rewritten_query: str
    lexical_terms: tuple[str, ...] = ()
    semantic_query: str = ""
    query_intent: str = "hybrid"
    required_entities: tuple[str, ...] = ()
    retained_entities: tuple[str, ...] = ()
    dropped_entities: tuple[str, ...] = ()
    entity_retention_rate: float = 1.0
    passed: bool = True


class StageFilterRecordItem(BaseModel):
    """阶段 4：身份鉴权、状态、常驻去重、主体路由、时间与版本过滤记录。"""

    model_config = ConfigDict(frozen=True)

    total_candidates: int
    survived_count: int
    target_survived: dict[str, bool] = Field(default_factory=dict)
    target_filter_reasons: dict[str, str | None] = Field(default_factory=dict)
    forbidden_blocked: dict[str, bool] = Field(default_factory=dict)
    forbidden_leaked: tuple[str, ...] = ()
    passed: bool


class StageDualRecallRecordItem(BaseModel):
    """阶段 5：BM25 与 Vector 双路召回各自名次、原始分与路径覆盖记录。"""

    model_config = ConfigDict(frozen=True)

    emphasis: QueryEmphasis
    bm25_candidate_count: int
    vector_candidate_count: int
    vector_available: bool
    target_bm25_ranks: dict[str, int | None] = Field(default_factory=dict)
    target_bm25_scores: dict[str, float] = Field(default_factory=dict)
    target_vector_ranks: dict[str, int | None] = Field(default_factory=dict)
    target_vector_scores: dict[str, float | None] = Field(default_factory=dict)
    target_recall_sources: dict[str, str] = Field(default_factory=dict)
    recall_any: bool
    recall_all: bool
    passed: bool


class StageFusionRecordItem(BaseModel):
    """阶段 6：融合方法、权重参数、融合后名次与得分分解记录。"""

    model_config = ConfigDict(frozen=True)

    fusion_method: str
    fusion_params: dict[str, Any] = Field(default_factory=dict)
    fused_candidate_count: int
    target_fusion_ranks: dict[str, int | None] = Field(default_factory=dict)
    target_fusion_scores: dict[str, float] = Field(default_factory=dict)
    target_score_breakdowns: dict[str, dict[str, Any]] = Field(default_factory=dict)
    mrr: float = 0.0
    passed: bool


class StageRerankRecordItem(BaseModel):
    """阶段 7：Rerank（当前无外部模型时直通）前后名次变化与 Top-N 命中记录。"""

    model_config = ConfigDict(frozen=True)

    rerank_mode: str = "passthrough"
    top_n: int
    target_pre_ranks: dict[str, int | None] = Field(default_factory=dict)
    target_post_ranks: dict[str, int | None] = Field(default_factory=dict)
    target_rank_deltas: dict[str, int | None] = Field(default_factory=dict)
    target_in_top_n: dict[str, bool] = Field(default_factory=dict)
    forbidden_in_top_n: tuple[str, ...] = ()
    selected_refs: tuple[str, ...] = ()
    recall_at_top_n: float = 0.0
    ndcg_at_top_n: float = 0.0
    mrr_at_top_n: float = 0.0
    passed: bool


class StageLlmContextRecordItem(BaseModel):
    """阶段 8：实际进入主模型的上下文核验、预算消耗与端到端答题评审记录。"""

    model_config = ConfigDict(frozen=True)

    answer_model: str
    target_in_context: dict[str, bool] = Field(default_factory=dict)
    target_context_blocks: dict[str, str] = Field(default_factory=dict)
    forbidden_in_context: tuple[str, ...] = ()
    context_chars: int = 0
    estimated_tokens: int = 0
    full_dump_chars: int = 0
    compression_ratio: float = 0.0
    llm_called: bool = False
    answer_text: str = ""
    rule_fact_hits: tuple[str, ...] = ()
    rule_fact_misses: tuple[str, ...] = ()
    rule_forbidden_hits: tuple[str, ...] = ()
    judge_verdict: Literal["pass", "fail", "skipped"] = "skipped"
    judge_score: float = 0.0
    judge_reason: str = ""
    passed: bool


class CandidateFunnelRowItem(BaseModel):
    """候选变化表单行：追踪单个样本答案从 S1 到 S8 的留存与首次消失位置。"""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    group: QueryGroup
    category: QueryCategory
    path: QueryPath
    expected_refs: tuple[str, ...]
    s1_doc_db: str
    s2_chunk: str
    s3_rewrite: str
    s4_filter: str
    s5_bm25_rank: str
    s5_vec_rank: str
    s6_fusion_rank: str
    s7_rerank_topn: str
    s8_in_context: str
    s8_llm_qa: str
    first_drop_stage: str
    root_cause: str


class SampleEvalResultItem(BaseModel):
    """单条样本完整 8 阶段评测结果。"""

    model_config = ConfigDict(frozen=True)

    sample: EvalSampleItem
    stage1_doc_db: StageDocDbRecordItem
    stage2_chunk: StageChunkRecordItem
    stage3_rewrite: StageRewriteRecordItem
    stage4_filter: StageFilterRecordItem
    stage5_dual_recall: StageDualRecallRecordItem
    stage6_fusion: StageFusionRecordItem
    stage7_rerank: StageRerankRecordItem
    stage8_llm_context: StageLlmContextRecordItem
    funnel_row: CandidateFunnelRowItem
    overall_passed: bool


class BenchmarkSummaryItem(BaseModel):
    """整轮评测汇总指标与达标判定。"""

    model_config = ConfigDict(frozen=True)

    hyperparams: FrozenHyperparametersItem
    total_samples: int
    positive_samples: int
    negative_samples: int
    stage_pass_rates: dict[str, float]
    recall_at_top_n: float
    mrr: float
    ndcg_at_top_n: float
    dual_recall_rate: float
    entity_retention_rate: float
    filter_survival_rate: float
    forbidden_leak_count: int
    false_positive_recall_count: int
    context_hit_rate: float
    avg_context_chars: float
    avg_compression_ratio: float
    e2e_qa_accuracy: float
    persona_qa_accuracy: float
    bad_case_pass_rate: float
    category_sibling_pass_rate: float
    counter_regression_pass_rate: float
    drop_stage_histogram: dict[str, int]
    category_breakdown: dict[str, dict[str, Any]]
    rubric_checks: dict[str, bool]
    all_gates_passed: bool


class BenchmarkRunReportItem(BaseModel):
    """完整可序列化的 Benchmark 运行产物。"""

    model_config = ConfigDict(frozen=True)

    summary: BenchmarkSummaryItem
    samples: tuple[SampleEvalResultItem, ...]
    funnel_table: tuple[CandidateFunnelRowItem, ...]
