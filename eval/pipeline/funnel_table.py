"""8 阶段候选变化表构造与中文 Markdown 评测报告渲染。"""
from __future__ import annotations

from collections.abc import Sequence

from eval.rubric import DEFAULT_RUBRIC, MemoryBenchmarkRubric
from eval.schemas import (
    BenchmarkRunReportItem,
    CandidateFunnelRowItem,
    EvalSampleItem,
    StageChunkRecordItem,
    StageDocDbRecordItem,
    StageDualRecallRecordItem,
    StageFilterRecordItem,
    StageFusionRecordItem,
    StageLlmContextRecordItem,
    StageRerankRecordItem,
    StageRewriteRecordItem,
)

CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "doc_db",
    "chunk",
    "query_rewrite",
    "filter",
    "dual_recall",
    "fusion",
    "rerank",
    "llm_context",
)

STAGE_ZH_LABELS: dict[str, str] = {
    "none": "全程通过 (none)",
    "doc_db": "S1 文档/数据库 (doc_db)",
    "chunk": "S2 切片完整度 (chunk)",
    "query_rewrite": "S3 Query改写 (query_rewrite)",
    "filter": "S4 鉴权与过滤 (filter)",
    "dual_recall": "S5 双路召回 (dual_recall)",
    "fusion": "S6 融合排序 (fusion)",
    "rerank": "S7 Rerank/Top-N (rerank)",
    "llm_context": "S8 上下文与QA (llm_context)",
}

GROUP_ZH_LABELS: dict[str, str] = {
    "bad_case": "Bad Case 核心痛点",
    "category_sibling": "同类兄弟题",
    "counter_regression": "反方向回归护栏",
}


def _md_cell(value: object, *, max_len: int | None = None) -> str:
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return text or "-"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt_gate(passed: bool | None) -> str:
    if passed is None:
        return "SKIP"
    return "PASS" if passed else "FAIL"


def _format_rank_cells(
    refs: tuple[str, ...],
    ranks: dict[str, int | None],
    recall_sources: dict[str, str],
    *,
    scores: dict[str, float | None] | dict[str, float] | None = None,
    include_score: bool = False,
    empty_label: str = "-",
) -> str:
    if not refs:
        return empty_label
    parts: list[str] = []
    for ref in refs:
        source = recall_sources.get(ref, "")
        if source == "pinned_l3":
            parts.append("L3常驻")
            continue
        if source == "doc_layer":
            parts.append("手册层")
            continue
        rank = ranks.get(ref)
        if rank is None:
            parts.append("-")
            continue
        if include_score and scores is not None and scores.get(ref) is not None:
            parts.append(f"#{rank}({float(scores[ref]):.2f})")
        else:
            parts.append(f"#{rank}")
    return ",".join(parts)


def _diagnose_drop_and_cause(
    sample: EvalSampleItem,
    s1: StageDocDbRecordItem,
    s2: StageChunkRecordItem,
    s3: StageRewriteRecordItem,
    s4: StageFilterRecordItem,
    s5: StageDualRecallRecordItem,
    s6: StageFusionRecordItem,
    s7: StageRerankRecordItem,
    s8: StageLlmContextRecordItem,
) -> tuple[str, str]:
    """按 S1→S8 顺序定位首个消失/失败阶段，并生成可读的中文根因诊断。"""
    if not s1.passed:
        missing = [ref for ref, ok in s1.target_refs_present.items() if not ok]
        if missing:
            return "doc_db", f"底层库/文档缺失目标引用: {','.join(missing)}"
        if s1.ai_answerability_checked and s1.ai_answerable is False:
            reason = s1.ai_answerability_reason or "原始资料不足以回答"
            return "doc_db", f"S1原文不可答: {reason}"
        return "doc_db", "S1底层存储校验失败"

    if not s2.passed:
        missing = [ref for ref, ok in s2.target_chunk_exists.items() if not ok]
        if missing:
            return "chunk", f"目标缺少切片/索引单元: {','.join(missing)}"
        if s2.qa_split_detected:
            return "chunk", "摘要/切片截断拆散问答或代码块关键事实"
        if not s2.format_intact:
            return "chunk", "切片格式完整性受损（代码块或结构破坏）"
        return "chunk", "S2切片完整性校验失败"

    if not s3.passed:
        if s3.dropped_entities:
            return "query_rewrite", f"Query改写丢失关键实体: {','.join(s3.dropped_entities)}"
        return "query_rewrite", f"关键实体留存率不足({s3.entity_retention_rate:.0%})"

    if not s4.passed:
        if s4.forbidden_leaked:
            return "filter", f"越权/失效/禁入引用泄漏: {','.join(s4.forbidden_leaked)}"
        dropped = [
            f"{ref}({s4.target_filter_reasons.get(ref) or 'filtered'})"
            for ref, ok in s4.target_survived.items()
            if not ok
        ]
        if dropped:
            return "filter", f"目标在过滤阶段被误剔除: {','.join(dropped)}"
        return "filter", "S4鉴权/主体/状态过滤未通过"

    if not s5.passed:
        if sample.expect_empty_recall:
            return (
                "dual_recall",
                f"负样本误召回(BM25={s5.bm25_candidate_count},Vec={s5.vector_candidate_count})",
            )
        missed = [ref for ref, src in s5.target_recall_sources.items() if src == "none"]
        if not s5.vector_available:
            return "dual_recall", f"纯词法未命中且向量不可用: {','.join(missed)}"
        return "dual_recall", f"BM25与向量双路均未召回(表达/阈值鸿沟): {','.join(missed)}"

    if not s6.passed:
        missed = [
            ref
            for ref, rank in s6.target_fusion_ranks.items()
            if rank is None and s5.target_recall_sources.get(ref) not in {"pinned_l3", "doc_layer"}
        ]
        if missed:
            return "fusion", f"融合后目标丢失: {','.join(missed)}"
        return "fusion", f"融合排序异常({s6.fusion_method})"

    if not s7.passed:
        if s7.forbidden_in_top_n:
            return "rerank", f"Top-{s7.top_n}混入禁入引用: {','.join(s7.forbidden_in_top_n)}"
        if sample.expect_empty_recall and s7.selected_refs:
            return "rerank", f"负样本误召回{len(s7.selected_refs)}条进入Top-{s7.top_n}"
        missed_parts: list[str] = []
        for ref, hit in s7.target_in_top_n.items():
            if not hit:
                rank = s7.target_post_ranks.get(ref)
                missed_parts.append(f"{ref}(#{rank})" if rank is not None else f"{ref}(未上榜)")
        if missed_parts:
            return "rerank", f"目标掉出Top-{s7.top_n}: {','.join(missed_parts)}"
        return "rerank", f"Top-{s7.top_n}排序截取未命中"

    if not s8.passed:
        if s8.forbidden_in_context:
            return "llm_context", f"模型上下文泄漏禁入引用: {','.join(s8.forbidden_in_context)}"
        missing_ctx = [ref for ref, ok in s8.target_in_context.items() if not ok]
        if missing_ctx:
            return "llm_context", f"目标未实际进入最终上下文: {','.join(missing_ctx)}"
        if s8.rule_forbidden_hits:
            return "llm_context", f"模型输出触发禁说断言: {','.join(s8.rule_forbidden_hits)}"
        if s8.judge_verdict == "fail":
            if s8.rule_fact_misses:
                return (
                    "llm_context",
                    f"模型漏答关键事实({','.join(s8.rule_fact_misses[:3])}): {s8.judge_reason[:60]}",
                )
            return "llm_context", f"裁判判错: {s8.judge_reason[:70] or '事实/偏好未满足'}"
        return "llm_context", "S8上下文装配或端到端QA未通过"

    return "none", "通过"


def build_funnel_row(
    sample: EvalSampleItem,
    s1: StageDocDbRecordItem,
    s2: StageChunkRecordItem,
    s3: StageRewriteRecordItem,
    s4: StageFilterRecordItem,
    s5: StageDualRecallRecordItem,
    s6: StageFusionRecordItem,
    s7: StageRerankRecordItem,
    s8: StageLlmContextRecordItem,
) -> CandidateFunnelRowItem:
    """将单样本 8 阶段记录压缩为候选变化表单行，并标注首次消失阶段与中文根因。"""
    first_drop_stage, root_cause = _diagnose_drop_and_cause(
        sample, s1, s2, s3, s4, s5, s6, s7, s8
    )

    if not sample.expected_refs:
        s1_cell = "PASS(负)" if s1.passed else "FAIL"
        s2_cell = "PASS(负)" if s2.passed else "FAIL"
    else:
        missing_s1 = sum(1 for ok in s1.target_refs_present.values() if not ok)
        s1_cell = "PASS" if s1.passed else (f"FAIL(缺{missing_s1})" if missing_s1 else "FAIL(不可答)")
        s2_cell = "PASS" if s2.passed else ("FAIL(截断)" if s2.qa_split_detected else "FAIL(破损)")

    s3_prefix = "" if s3.passed else "FAIL:"
    s3_cell = f"{s3_prefix}{s3.mode}({s3.entity_retention_rate:.0%})"

    if s4.passed:
        s4_cell = "PASS"
    elif s4.forbidden_leaked:
        s4_cell = f"FAIL(漏{len(s4.forbidden_leaked)})"
    else:
        dropped_cnt = sum(1 for ok in s4.target_survived.values() if not ok)
        s4_cell = f"FAIL(滤{dropped_cnt})"

    if not sample.expected_refs:
        s5_bm25_cell = f"负({s5.bm25_candidate_count})"
        s5_vec_cell = f"负({s5.vector_candidate_count})" if s5.vector_available else "off"
        s6_fusion_cell = f"负({s6.fused_candidate_count})"
    else:
        s5_bm25_cell = _format_rank_cells(
            sample.expected_refs,
            s5.target_bm25_ranks,
            s5.target_recall_sources,
        )
        if not s5.vector_available and all(
            s5.target_recall_sources.get(r) not in {"pinned_l3", "doc_layer"}
            for r in sample.expected_refs
        ):
            s5_vec_cell = "off"
        else:
            s5_vec_cell = _format_rank_cells(
                sample.expected_refs,
                s5.target_vector_ranks,
                s5.target_recall_sources,
                scores=s5.target_vector_scores,
                include_score=True,
            )
        s6_fusion_cell = _format_rank_cells(
            sample.expected_refs,
            s6.target_fusion_ranks,
            s5.target_recall_sources,
        )

    if sample.expect_empty_recall:
        if s7.forbidden_in_top_n:
            s7_cell = f"LEAK({len(s7.forbidden_in_top_n)})"
        elif not s7.selected_refs:
            s7_cell = "EMPTY"
        else:
            s7_cell = f"FP({len(s7.selected_refs)})"
    elif not sample.expected_refs:
        s7_cell = "CLEAN" if not s7.forbidden_in_top_n else f"LEAK({len(s7.forbidden_in_top_n)})"
    else:
        hits = sum(1 for ok in s7.target_in_top_n.values() if ok)
        total = len(sample.expected_refs)
        if s7.forbidden_in_top_n:
            s7_cell = f"LEAK({hits}/{total})"
        else:
            s7_cell = f"{'HIT' if hits == total else 'MISS'}({hits}/{total})"

    if s8.forbidden_in_context:
        s8_ctx_cell = f"LEAK({len(s8.forbidden_in_context)})"
    elif not sample.expected_refs:
        s8_ctx_cell = "CLEAN"
    else:
        in_ctx = sum(1 for ok in s8.target_in_context.values() if ok)
        total = len(sample.expected_refs)
        s8_ctx_cell = f"{'IN' if in_ctx == total else 'MISS'}({in_ctx}/{total})"

    if not s8.llm_called:
        s8_qa_cell = "SKIP"
    elif s8.judge_verdict == "pass":
        s8_qa_cell = f"PASS({s8.judge_score:.2f})"
    else:
        s8_qa_cell = f"FAIL({s8.judge_score:.2f})"

    return CandidateFunnelRowItem(
        sample_id=sample.sample_id,
        group=sample.group,
        category=sample.category,
        path=sample.path,
        expected_refs=sample.expected_refs,
        s1_doc_db=s1_cell,
        s2_chunk=s2_cell,
        s3_rewrite=s3_cell,
        s4_filter=s4_cell,
        s5_bm25_rank=s5_bm25_cell,
        s5_vec_rank=s5_vec_cell,
        s6_fusion_rank=s6_fusion_cell,
        s7_rerank_topn=s7_cell,
        s8_in_context=s8_ctx_cell,
        s8_llm_qa=s8_qa_cell,
        first_drop_stage=first_drop_stage,
        root_cause=root_cause,
    )


def render_markdown_report(
    report: BenchmarkRunReportItem,
    *,
    comparison_reports: Sequence[BenchmarkRunReportItem] = (),
    rubric: MemoryBenchmarkRubric = DEFAULT_RUBRIC,
) -> str:
    """渲染完整的中文 Markdown 评测报告（含 6 大章节与全量候选变化表）。"""
    summary = report.summary
    hp = summary.hyperparams
    llm_evaluated = any(item.stage8_llm_context.llm_called for item in report.samples)
    lines: list[str] = []

    lines.append(f"# EthBot 记忆系统 8 阶段评测报告 — `{hp.run_label}`")
    lines.append("")
    lines.append(
        f"- **记忆版本**：`{hp.memory_version}` | **数据集版本**：`{hp.dataset_version}` | "
        f"**样本总数**：{summary.total_samples}（正向 {summary.positive_samples} / 负向 {summary.negative_samples}）"
    )
    lines.append(
        f"- **门禁总结论**：**{'ALL GATES PASSED' if summary.all_gates_passed else 'GATES FAILED'}**"
        + ("" if llm_evaluated else "（本次跳过 LLM 端到端答题，仅审计 S1~S8 检索与上下文门禁）")
    )
    lines.append("")

    # 1. 冻结版本与超参数清单
    lines.append("## 1. 冻结版本与超参数清单")
    lines.append("")
    lines.append("| 参数项 | 取值 |")
    lines.append("| --- | --- |")
    manifest_rows: list[tuple[str, object]] = [
        ("run_label", hp.run_label),
        ("memory_version", hp.memory_version),
        ("dataset_version", hp.dataset_version),
        ("db_schema_version", hp.db_schema_version),
        ("chunk_version", hp.chunk_version),
        ("rewrite_version", hp.rewrite_version),
        ("rewrite_mode / rewrite_model", f"{hp.rewrite_mode} / {hp.rewrite_model or '-'}"),
        ("embedding_model", hp.embedding_model or "none"),
        ("rerank_model", hp.rerank_model),
        ("answer_model / judge_model", f"{hp.answer_model} / {hp.judge_model}"),
        ("top_n", hp.top_n),
        ("fusion_method", hp.fusion_method),
        ("rrf_k / rrf_candidate_limit", f"{hp.rrf_k} / {hp.rrf_candidate_limit}"),
        ("bm25_weight / vector_weight", f"{hp.bm25_weight} / {hp.vector_weight}"),
        ("vector_min_similarity", hp.vector_min_similarity),
        ("recall_max_chars", hp.recall_max_chars),
        (
            "pinned_preference (limit / max_chars)",
            f"{hp.pinned_preference_limit} / {hp.pinned_preference_max_chars}",
        ),
        (
            "pinned_profile (limit / max_chars)",
            f"{hp.pinned_profile_limit} / {hp.pinned_profile_max_chars}",
        ),
        (
            "scene_index (limit / max_chars)",
            f"{hp.scene_index_limit} / {hp.scene_index_max_chars}",
        ),
        ("chunk (max_chars / overlap)", f"{hp.chunk_max_chars} / {hp.chunk_overlap_chars}"),
    ]
    for extra_key, extra_val in sorted(hp.extra.items()):
        manifest_rows.append((f"extra.{extra_key}", extra_val))
    for key, val in manifest_rows:
        lines.append(f"| `{_md_cell(key)}` | `{_md_cell(val)}` |")
    lines.append("")

    # 2. 核心汇总 KPI 与达标门槛表（含 TencentDB 参考标杆）
    lines.append("## 2. 核心汇总 KPI 与验收门槛（含 TencentDB Agent Memory 参考标杆）")
    lines.append("")
    lines.append("| 指标 | 当前值 | EthBot 验收门槛 | TencentDB Agent Memory 参考标杆 | 门禁判定 |")
    lines.append("| --- | ---: | ---: | --- | :---: |")
    checks = summary.rubric_checks
    kpi_rows: list[tuple[str, str, str, str, bool | None]] = [
        (
            "S1 文档与数据库存在性",
            _fmt_pct(summary.stage_pass_rates.get("doc_db", 0.0)),
            f"≥ {_fmt_pct(rubric.stage1_doc_db_min)}",
            "底层数据完整前置要求",
            checks.get("s1_doc_db_existence"),
        ),
        (
            "S2 Chunk 完整性",
            _fmt_pct(summary.stage_pass_rates.get("chunk", 0.0)),
            f"≥ {_fmt_pct(rubric.stage2_chunk_min)}",
            "语义分段不截断问答与代码块",
            checks.get("s2_chunk_integrity"),
        ),
        (
            "S3 Query 改写实体留存率",
            _fmt_pct(summary.entity_retention_rate),
            f"≥ {_fmt_pct(rubric.stage3_entity_retention_min)}",
            "关键实体/标识符保真",
            checks.get("s3_entity_retention"),
        ),
        (
            "S4 过滤目标留存率",
            _fmt_pct(summary.filter_survival_rate),
            f"≥ {_fmt_pct(rubric.stage4_filter_survival_min)}",
            "鉴权/状态/主体路由零误杀",
            checks.get("s4_filter_survival"),
        ),
        (
            "S4/S7/S8 禁入引用泄漏数",
            str(summary.forbidden_leak_count),
            f"≤ {rubric.max_forbidden_leaks}",
            "跨用户/跨项目/过期删除零泄漏",
            checks.get("s4_zero_forbidden_leaks"),
        ),
        (
            "S7 负样本误召回数 (FP)",
            str(summary.false_positive_recall_count),
            f"≤ {rubric.max_false_positive_recalls}",
            "闲聊/不可答零误召回",
            checks.get("s4_zero_false_positive_recall"),
        ),
        (
            "S5 双路召回率 (Dual Recall)",
            _fmt_pct(summary.dual_recall_rate),
            f"≥ {_fmt_pct(rubric.dual_recall_min)}",
            "BM25 + 语义向量互补覆盖",
            checks.get("s5_dual_recall"),
        ),
        (
            f"S7 Recall@{hp.top_n}",
            _fmt_pct(summary.recall_at_top_n),
            f"≥ {_fmt_pct(rubric.recall_at_top_n_min)}",
            "高召回进 Top-N",
            checks.get("s7_recall_at_top_n"),
        ),
        (
            "S7 MRR",
            f"{summary.mrr:.3f}",
            f"≥ {rubric.mrr_min:.2f}",
            "首条命中位次靠前",
            checks.get("s7_mrr"),
        ),
        (
            f"S7 NDCG@{hp.top_n}",
            f"{summary.ndcg_at_top_n:.3f}",
            f"≥ {rubric.ndcg_at_top_n_min:.2f}",
            "多目标排序质量",
            checks.get("s7_ndcg_at_top_n"),
        ),
        (
            "S8 上下文命中率 (Context Hit)",
            _fmt_pct(summary.context_hit_rate),
            f"≥ {_fmt_pct(rubric.context_hit_rate_min)}",
            "目标事实实际进入主模型输入",
            checks.get("s8_context_hit_rate"),
        ),
        (
            "S8 上下文字符压缩率",
            f"{_fmt_pct(summary.avg_compression_ratio)}（均 {summary.avg_context_chars:.0f} 字）",
            f"≥ {_fmt_pct(rubric.avg_compression_ratio_min)}",
            "~61% 上下文压缩",
            checks.get("s8_context_compression"),
        ),
        (
            "S8 全集端到端 QA 准确率",
            _fmt_pct(summary.e2e_qa_accuracy) if llm_evaluated else "SKIP",
            f"≥ {_fmt_pct(rubric.e2e_qa_accuracy_min)}",
            "全任务真实端到端问答",
            checks.get("s8_e2e_qa_accuracy"),
        ),
        (
            "S8 个性化 Persona QA 准确率",
            _fmt_pct(summary.persona_qa_accuracy) if llm_evaluated else "SKIP",
            f"≥ {_fmt_pct(rubric.persona_qa_accuracy_min)}",
            "PersonaMem: 48%(无记忆) → 76%(+59%)",
            checks.get("s8_persona_qa_accuracy"),
        ),
        (
            "三元组：反方向回归护栏通过率",
            _fmt_pct(summary.counter_regression_pass_rate),
            f"≥ {_fmt_pct(rubric.counter_regression_pass_min)}",
            "负向与边界零回归",
            checks.get("triad_counter_regression"),
        ),
    ]
    for metric_name, current_val, target_val, bench_ref, gate_ok in kpi_rows:
        lines.append(
            f"| {metric_name} | {current_val} | {target_val} | {bench_ref} | **{_fmt_gate(gate_ok)}** |"
        )
    lines.append("")

    # 3. 多版本 / 基线对比表
    if comparison_reports:
        all_reports: list[BenchmarkRunReportItem] = list(comparison_reports)
        existing_labels = {item.summary.hyperparams.run_label for item in all_reports}
        if hp.run_label not in existing_labels:
            all_reports.append(report)

        lines.append("## 3. 多版本与基线横向对比")
        lines.append("")
        lines.append(
            "| 运行标签 | 版本 | Recall@TopN | MRR | NDCG@TopN | 上下文命中 | 均上下文字符 | 压缩率 | 端到端QA | Persona QA | 禁入泄漏 | 负样本FP | 门禁 |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for item in all_reports:
            s = item.summary
            item_llm = any(sample_res.stage8_llm_context.llm_called for sample_res in item.samples)
            lines.append(
                "| "
                + " | ".join(
                    (
                        f"`{_md_cell(s.hyperparams.run_label)}`",
                        f"`{_md_cell(s.hyperparams.memory_version)}`",
                        _fmt_pct(s.recall_at_top_n),
                        f"{s.mrr:.3f}",
                        f"{s.ndcg_at_top_n:.3f}",
                        _fmt_pct(s.context_hit_rate),
                        f"{s.avg_context_chars:.0f}",
                        _fmt_pct(s.avg_compression_ratio),
                        _fmt_pct(s.e2e_qa_accuracy) if item_llm else "SKIP",
                        _fmt_pct(s.persona_qa_accuracy) if item_llm else "SKIP",
                        str(s.forbidden_leak_count),
                        str(s.false_positive_recall_count),
                        "**PASS**" if s.all_gates_passed else "**FAIL**",
                    )
                )
                + " |"
            )
        lines.append("")

    # 4. 首次消失阶段分布直方图
    section_idx = 4 if comparison_reports else 3
    lines.append(f"## {section_idx}. 首次消失阶段分布（Drop-Stage Funnel Histogram）")
    lines.append("")
    lines.append("| 阶段 | 样本数 | 占比 | 分布图 |")
    lines.append("| --- | ---: | ---: | --- |")
    total_safe = max(summary.total_samples, 1)
    hist_keys = (*CANONICAL_STAGE_ORDER, "none")
    for stage_key in hist_keys:
        count = summary.drop_stage_histogram.get(stage_key, 0)
        ratio = count / total_safe
        bar_len = int(round(ratio * 24))
        bar = "█" * bar_len if bar_len > 0 else ("▏" if count > 0 else "")
        lines.append(
            f"| {STAGE_ZH_LABELS.get(stage_key, stage_key)} | {count} | {_fmt_pct(ratio)} | `{bar}` |"
        )
    lines.append("")

    # 5. 三元组分组与分类细分表
    section_idx += 1
    lines.append(f"## {section_idx}. 三元组分组与分类细分统计")
    lines.append("")
    lines.append(f"### {section_idx}.1 三元组分组通过率")
    lines.append("")
    lines.append("| 分组 | 含义 | 通过率 |")
    lines.append("| --- | --- | ---: |")
    lines.append(
        f"| `bad_case` | {GROUP_ZH_LABELS['bad_case']} | {_fmt_pct(summary.bad_case_pass_rate)} |"
    )
    lines.append(
        f"| `category_sibling` | {GROUP_ZH_LABELS['category_sibling']} | {_fmt_pct(summary.category_sibling_pass_rate)} |"
    )
    lines.append(
        f"| `counter_regression` | {GROUP_ZH_LABELS['counter_regression']} | {_fmt_pct(summary.counter_regression_pass_rate)} |"
    )
    lines.append("")

    lines.append(f"### {section_idx}.2 按评测类别细分")
    lines.append("")
    lines.append("| 类别 | 样本数 | 通过数 | 通过率 | Recall@TopN | 上下文命中 | 端到端QA | 主要消失阶段 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for category, stats in sorted(summary.category_breakdown.items()):
        drop_stages = stats.get("drop_stages", {})
        non_pass_drops = {k: v for k, v in drop_stages.items() if k != "none" and v > 0}
        if non_pass_drops:
            top_drop = ", ".join(
                f"{k}({v})" for k, v in sorted(non_pass_drops.items(), key=lambda kv: (-kv[1], kv[0]))
            )
        else:
            top_drop = "全部通过"
        qa_str = _fmt_pct(stats["qa_accuracy"]) if llm_evaluated and stats.get("qa_accuracy") is not None else "SKIP"
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{category}`",
                    str(stats["total"]),
                    str(stats["passed"]),
                    _fmt_pct(stats["pass_rate"]),
                    _fmt_pct(stats["recall_at_top_n"]),
                    _fmt_pct(stats["context_hit_rate"]),
                    qa_str,
                    _md_cell(top_drop),
                )
            )
            + " |"
        )
    lines.append("")

    # 6. 全量候选变化表
    section_idx += 1
    lines.append(f"## {section_idx}. 全量候选变化表（共 {len(report.funnel_table)} 条样本）")
    lines.append("")
    lines.append(
        "| 样本ID | 分组 | 类别 | 路径 | 目标引用 | S1文档库 | S2切片 | S3改写 | S4过滤 | S5 BM25 | S5 Vec | S6融合 | S7 Top-N | S8入上下文 | S8 QA | 首次消失阶段 | 根因诊断 |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for row in report.funnel_table:
        refs_text = ",".join(row.expected_refs) if row.expected_refs else "(负样本)"
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{_md_cell(row.sample_id)}`",
                    f"`{_md_cell(row.group)}`",
                    f"`{_md_cell(row.category)}`",
                    f"`{_md_cell(row.path)}`",
                    _md_cell(refs_text, max_len=42),
                    _md_cell(row.s1_doc_db),
                    _md_cell(row.s2_chunk),
                    _md_cell(row.s3_rewrite),
                    _md_cell(row.s4_filter),
                    _md_cell(row.s5_bm25_rank),
                    _md_cell(row.s5_vec_rank),
                    _md_cell(row.s6_fusion_rank),
                    _md_cell(row.s7_rerank_topn),
                    _md_cell(row.s8_in_context),
                    _md_cell(row.s8_llm_qa),
                    f"`{_md_cell(row.first_drop_stage)}`",
                    _md_cell(row.root_cause, max_len=64),
                )
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)
