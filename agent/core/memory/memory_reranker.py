"""阶段 7：可插拔 Rerank 协议与默认直通实现。

当前无外部 Rerank 模型时使用 PassThroughReranker：
严格保留阶段 6 融合排序与得分不变（rank_delta=0），同时完整产出重排前后名次审计记录，
便于后续无缝接入 Cross-Encoder / HTTP Reranker 并量化对比前后提升。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from agent.types.memory.pipeline import MemoryRerankItem


class MemoryReranker(Protocol):
    mode: str

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[Any, dict[str, Any]]],
        *,
        top_n: int,
    ) -> tuple[list[tuple[Any, dict[str, Any]]], tuple[MemoryRerankItem, ...]]: ...


class PassThroughReranker:
    """无外接 Rerank 模型时的标准直通实现：保持融合排序与得分不变。"""

    mode = "passthrough"

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[Any, dict[str, Any]]],
        *,
        top_n: int,
    ) -> tuple[list[tuple[Any, dict[str, Any]]], tuple[MemoryRerankItem, ...]]:
        del query, top_n
        reranked: list[tuple[Any, dict[str, Any]]] = []
        records: list[MemoryRerankItem] = []
        for idx, (item, meta) in enumerate(candidates, start=1):
            ref = str(
                meta.get("reference")
                or meta.get("source_ref")
                or (f"card:{item.card_id}" if hasattr(item, "card_id") else str(idx))
            )
            score = float(meta.get("score") or 0.0)
            updated_meta = {
                **meta,
                "pre_rank": idx,
                "post_rank": idx,
                "rank_delta": 0,
                "rerank_mode": self.mode,
                "rerank_score": score,
            }
            reranked.append((item, updated_meta))
            records.append(
                MemoryRerankItem(
                    reference=ref,
                    pre_rank=idx,
                    post_rank=idx,
                    rank_delta=0,
                    score=score,
                    rerank_mode=self.mode,
                )
            )
        return reranked, tuple(records)
