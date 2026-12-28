"""评测标准与达标门槛（对标并超越 TencentDB Agent Memory 公开指标）。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryBenchmarkRubric:
    """记忆评测 8 阶段硬性验收门槛。

    参考标杆：
    - TencentDB Agent Memory: PersonaMem 48%（无记忆）→ 76%（开启记忆，+59% 相对提升），上下文压缩 ~61%
    - EthBot 目标：在 8 阶段可审计约束下，检索 Recall@TopN ≥ 92%，MRR ≥ 0.85，
      全集端到端 QA 准确率 ≥ 90%，个性化（PersonaMem 对应子集）≥ 85%，
      反方向回归护栏 100% 通过（0 跨 scope 泄漏、0 闲聊误召回、0 过期/删除卡注入），
      上下文字符较全量注入压缩 ≥ 50%。
    """

    stage1_doc_db_min: float = 1.0
    stage2_chunk_min: float = 1.0
    stage3_entity_retention_min: float = 0.98
    stage4_filter_survival_min: float = 0.95
    max_forbidden_leaks: int = 0
    max_false_positive_recalls: int = 0
    dual_recall_min: float = 0.94
    recall_at_top_n_min: float = 0.92
    mrr_min: float = 0.85
    ndcg_at_top_n_min: float = 0.85
    context_hit_rate_min: float = 0.92
    avg_compression_ratio_min: float = 0.50
    e2e_qa_accuracy_min: float = 0.90
    persona_qa_accuracy_min: float = 0.85
    counter_regression_pass_min: float = 1.0

    def evaluate_gates(
        self,
        *,
        stage_pass_rates: dict[str, float],
        entity_retention_rate: float,
        filter_survival_rate: float,
        forbidden_leak_count: int,
        false_positive_recall_count: int,
        dual_recall_rate: float,
        recall_at_top_n: float,
        mrr: float,
        ndcg_at_top_n: float,
        context_hit_rate: float,
        avg_compression_ratio: float,
        e2e_qa_accuracy: float,
        persona_qa_accuracy: float,
        counter_regression_pass_rate: float,
        llm_evaluated: bool,
    ) -> dict[str, bool]:
        checks = {
            "s1_doc_db_existence": stage_pass_rates.get("doc_db", 0.0) >= self.stage1_doc_db_min,
            "s2_chunk_integrity": stage_pass_rates.get("chunk", 0.0) >= self.stage2_chunk_min,
            "s3_entity_retention": entity_retention_rate >= self.stage3_entity_retention_min,
            "s4_filter_survival": filter_survival_rate >= self.stage4_filter_survival_min,
            "s4_zero_forbidden_leaks": forbidden_leak_count <= self.max_forbidden_leaks,
            "s4_zero_false_positive_recall": false_positive_recall_count <= self.max_false_positive_recalls,
            "s5_dual_recall": dual_recall_rate >= self.dual_recall_min,
            "s7_recall_at_top_n": recall_at_top_n >= self.recall_at_top_n_min,
            "s7_mrr": mrr >= self.mrr_min,
            "s7_ndcg_at_top_n": ndcg_at_top_n >= self.ndcg_at_top_n_min,
            "s8_context_hit_rate": context_hit_rate >= self.context_hit_rate_min,
            "s8_context_compression": avg_compression_ratio >= self.avg_compression_ratio_min,
            "triad_counter_regression": counter_regression_pass_rate >= self.counter_regression_pass_min,
        }
        if llm_evaluated:
            checks["s8_e2e_qa_accuracy"] = e2e_qa_accuracy >= self.e2e_qa_accuracy_min
            checks["s8_persona_qa_accuracy"] = persona_qa_accuracy >= self.persona_qa_accuracy_min
        return checks


DEFAULT_RUBRIC = MemoryBenchmarkRubric()
