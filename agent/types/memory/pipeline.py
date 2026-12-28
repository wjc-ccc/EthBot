"""8 阶段分层记忆检索管线的跨模块数据契约（L0-L3 切片、改写、过滤、融合、重排与追踪）。"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class MemoryChunkItem(BaseModel):
    """L0/L1 结构化切片单元：保留标题路径、字符偏移与格式完整性标志。"""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_ref: str
    source_type: Literal["card", "document", "message", "tool"]
    chunk_index: int = Field(ge=0)
    heading_path: tuple[str, ...] = ()
    content: str
    offset: int = Field(default=0, ge=0)
    length: int = Field(default=0, ge=0)
    format_intact: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemorySceneItem(BaseModel):
    """L2 场景/项目聚合视图：按 subject 实时聚合当前有效原子记忆与演化轨迹。"""

    model_config = ConfigDict(frozen=True)

    scene_id: str
    subject: str
    fact_count: int = Field(default=0, ge=0)
    experience_count: int = Field(default=0, ge=0)
    superseded_count: int = Field(default=0, ge=0)
    summary: str
    evolution_note: str = ""
    card_ids: tuple[str, ...] = ()
    updated_at: datetime | None = None

    def render(self) -> str:
        base = (
            f"- [{self.subject}] 事实 {self.fact_count} 条 / 经验 {self.experience_count} 条："
            f"{self.summary}"
        )
        if self.evolution_note:
            base += f"（{self.evolution_note}）"
        return base


class MemoryQueryRewriteItem(BaseModel):
    """阶段 3 Query 改写、意图识别、子查询拆解与实体保护输出项。"""

    model_config = ConfigDict(frozen=True)

    mode: Literal["off", "rule", "llm"] = "off"
    version: str = "memory-rewrite-v2"
    original_query: str
    rewritten_query: str
    lexical_terms: tuple[str, ...] = ()
    semantic_query: str = ""
    sub_queries: tuple[str, ...] = ()
    query_intent: Literal[
        "keyword", "semantic", "hybrid", "multi_hop", "temporal", "evolution", "chitchat"
    ] = "hybrid"
    protected_entities: tuple[str, ...] = ()
    retained_entities: tuple[str, ...] = ()
    dropped_entities: tuple[str, ...] = ()
    mentioned_subjects: tuple[str, ...] = ()
    is_cross_project: bool = False


class MemoryFilterDecisionItem(BaseModel):
    """阶段 4 单条候选的过滤判定与归因明细。"""

    model_config = ConfigDict(frozen=True)

    reference: str
    card_id: str | None = None
    passed: bool
    reason: str | None = None
    checks: dict[str, bool] = Field(default_factory=dict)


class MemoryFusionBreakdownItem(BaseModel):
    """阶段 6 单条候选的融合参数、原始分与名次贡献明细。"""

    model_config = ConfigDict(frozen=True)

    method: str
    params: dict[str, Any] = Field(default_factory=dict)
    bm25_rank: int | None = None
    bm25_score: float = 0.0
    bm25_contribution: float = 0.0
    vector_rank: int | None = None
    vector_score: float | None = None
    vector_contribution: float = 0.0
    entity_boost: float = 0.0
    maturity_multiplier: float = 1.0
    unused_multiplier: float = 1.0
    raw_score: float = 0.0
    final_score: float = 0.0


class MemoryRerankItem(BaseModel):
    """阶段 7 重排前后名次变化记录（无外部 Rerank 模型时为直通模式）。"""

    model_config = ConfigDict(frozen=True)

    reference: str
    pre_rank: int = Field(ge=1)
    post_rank: int = Field(ge=1)
    rank_delta: int = 0
    score: float = 0.0
    rerank_mode: str = "passthrough"


class MemoryRetrievalTrace(BaseModel):
    """单次召回或主动搜索的完整链路追踪对象，直接供观测与 eval 基准复用。"""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    operation: Literal["recall", "search"] = "recall"
    query: str
    rewrite: MemoryQueryRewriteItem
    filter_decisions: tuple[MemoryFilterDecisionItem, ...] = ()
    vector_available: bool = False
    fusion_method: str = "weighted_rrf"
    fusion_params: dict[str, Any] = Field(default_factory=dict)
    rerank_mode: str = "passthrough"
    top_n: int = 5
    candidates: tuple[dict[str, Any], ...] = ()
    selected_refs: tuple[str, ...] = ()
    hits: tuple[Any, ...] = ()
    all_hits: tuple[Any, ...] = ()
