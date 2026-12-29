"""Structured JSON & Markdown benchmark report generator for EthBot memory evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Published external reference baselines for direct comparison
TENCENTDB_PERSONAMEM_REF = {
    "source": "TencentDB Agent Memory (PersonaMem-v1 32k)",
    "overall_accuracy": 0.7610,
    "no_memory_overall_accuracy": 0.4785,
    "recall_user_shared_facts_accuracy": 0.7907,
    "no_memory_recall_user_shared_facts_accuracy": 0.2963,
}

LOCOMO_SOTA_REF = [
    {"system": "Mem0 (published)", "overall_judge_acc": 0.669, "notes": "Vector + graph/fact store"},
    {"system": "Mem0+Graph (published)", "overall_judge_acc": 0.684, "notes": "Entity-relation graph"},
    {"system": "Zep / Graphiti (published)", "overall_judge_acc": 0.751, "notes": "Bi-temporal knowledge graph"},
    {"system": "Full-Context Upper Bound (published)", "overall_judge_acc": 0.729, "notes": "Raw 19-session transcript"},
]


def _pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt(value: Any, decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def render_personamem_markdown(
    *,
    memory_run: dict[str, Any] | None,
    no_memory_run: dict[str, Any] | None,
    label: str = "EthBot Memory",
) -> str:
    lines: list[str] = []
    primary = memory_run or no_memory_run or {}
    backend = primary.get("backend") or {}
    lines.append(f"# PersonaMem-v1 Memory Evaluation Report ({primary.get('slice_id', 'unknown')})")
    lines.append("")
    lines.append("## 1. Run Configuration")
    lines.append(f"- **Dataset**: `bowen-upenn/PersonaMem-v1` (32k split, strict ascending `end_index_in_shared_context` no-leakage protocol)")
    lines.append(f"- **Slice**: `{primary.get('slice_id')}` ({primary.get('final_answer', {}).get('total_questions', 0)} questions across {len(primary.get('units', []))} personas)")
    lines.append(f"- **LLM Backend**: `{backend.get('llm_model')}` @ `{backend.get('llm_base_url')}`")
    lines.append(f"- **Embedding Backend**: `{backend.get('embedding_model') or 'DISABLED'}` @ `{backend.get('embedding_base_url') or 'N/A'}`")
    lines.append(f"- **System Preamble Policy**: `session_boundary_only_no_leak` (role=system marks session split only; never injected as user facts)")
    lines.append(f"- **Ingestion Config Hash**: `{primary.get('ingestion_config_hash')}`")
    lines.append("")

    # Overall comparison table
    mem_fa = (memory_run or {}).get("final_answer") or {}
    nomem_fa = (no_memory_run or {}).get("final_answer") or {}
    mem_acc = mem_fa.get("accuracy")
    nomem_acc = nomem_fa.get("accuracy")
    mem_facts = ((mem_fa.get("by_group") or {}).get("recall_user_shared_facts") or {}).get("accuracy")
    nomem_facts = ((nomem_fa.get("by_group") or {}).get("recall_user_shared_facts") or {}).get("accuracy")

    lines.append("## 2. Headline Comparison vs No-Memory & TencentDB Agent Memory")
    lines.append("")
    lines.append("| System | Overall Accuracy | Lift vs No-Memory | `recall_user_shared_facts` | Parse Fails | Avg Answer Latency |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    if no_memory_run:
        lines.append(
            f"| No-Memory Baseline (`{backend.get('llm_model')}`) | {_pct(nomem_acc)} ({nomem_fa.get('correct')}/{nomem_fa.get('total_questions')}) "
            f"| — | {_pct(nomem_facts)} | {nomem_fa.get('parse_failures', 0)} | {_fmt(nomem_fa.get('avg_answer_latency_ms'), 0)} ms |"
        )
    if memory_run:
        lift = (mem_acc - nomem_acc) if (mem_acc is not None and nomem_acc is not None) else None
        lift_str = f"{lift * 100:+.2f} pp" if lift is not None else "N/A"
        lines.append(
            f"| **{label}** | **{_pct(mem_acc)}** ({mem_fa.get('correct')}/{mem_fa.get('total_questions')}) "
            f"| **{lift_str}** | **{_pct(mem_facts)}** | {mem_fa.get('parse_failures', 0)} | {_fmt(mem_fa.get('avg_answer_latency_ms'), 0)} ms |"
        )
    lines.append(
        f"| TencentDB Agent Memory (Published Target) | {_pct(TENCENTDB_PERSONAMEM_REF['overall_accuracy'])} "
        f"| +28.25 pp (vs 47.85% native) | {_pct(TENCENTDB_PERSONAMEM_REF['recall_user_shared_facts_accuracy'])} (vs 29.63% native) | — | — |"
    )
    lines.append("")

    # Breakdown by all 7 question types
    lines.append("## 3. Dimension 3 — Final Answer Breakdown by All 7 Question Types")
    lines.append("")
    all_groups = sorted(
        set((mem_fa.get("by_group") or {}).keys()) | set((nomem_fa.get("by_group") or {}).keys())
    )
    lines.append("| Question Type | Count | No-Memory | EthBot Memory | Lift (pp) |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in all_groups:
        mg = (mem_fa.get("by_group") or {}).get(g)
        ng = (nomem_fa.get("by_group") or {}).get(g)
        cnt = (mg or ng or {}).get("total", 0)
        n_str = f"{_pct(ng['accuracy'])} ({ng['correct']}/{ng['total']})" if ng else "N/A"
        m_str = f"{_pct(mg['accuracy'])} ({mg['correct']}/{mg['total']})" if mg else "N/A"
        if mg and ng:
            diff = (mg["accuracy"] - ng["accuracy"]) * 100
            d_str = f"{diff:+.2f} pp"
        else:
            d_str = "N/A"
        lines.append(f"| `{g}` | {cnt} | {n_str} | {m_str} | {d_str} |")
    lines.append("")

    if memory_run:
        lines.extend(_render_ingestion_and_8stage_sections(memory_run))
        lines.extend(_render_failures_section(memory_run, group_key="question_type"))

    return "\n".join(lines).rstrip() + "\n"


def render_locomo_markdown(
    *,
    memory_run: dict[str, Any] | None,
    no_memory_run: dict[str, Any] | None,
    label: str = "EthBot Memory",
) -> str:
    lines: list[str] = []
    primary = memory_run or no_memory_run or {}
    backend = primary.get("backend") or {}
    lines.append(f"# LoCoMo Memory Evaluation Report ({primary.get('slice_id', 'unknown')})")
    lines.append("")
    lines.append("## 1. Run Configuration")
    lines.append(f"- **Dataset**: `snap-research/locomo` (`locomo10.json`, Categories 1–4)")
    lines.append(f"- **Slice**: `{primary.get('slice_id')}` ({primary.get('final_answer', {}).get('total_questions', 0)} questions)")
    lines.append(f"- **LLM Backend**: `{backend.get('llm_model')}` @ `{backend.get('llm_base_url')}`")
    lines.append(f"- **Embedding Backend**: `{backend.get('embedding_model') or 'DISABLED'}`")
    lines.append(f"- **Ingestion Config Hash**: `{primary.get('ingestion_config_hash')}`")
    lines.append("")

    mem_fa = (memory_run or {}).get("final_answer") or {}
    nomem_fa = (no_memory_run or {}).get("final_answer") or {}
    mem_rec = (memory_run or {}).get("recall_8stage") or {}
    s7 = mem_rec.get("stage7_utility_temporal_rank") or {}
    s8 = mem_rec.get("stage8_context_assembly") or {}
    ing = (memory_run or {}).get("ingestion") or {}

    lines.append("## 2. Headline Comparison & SOTA Reference")
    lines.append("")
    lines.append("| System | LLM-Judge Acc | Token F1 | Ingestion Evid Recall | Recall@3 | Recall@5 | Recall@10 | MRR | Evid in Context |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    if no_memory_run:
        lines.append(
            f"| No-Memory Baseline | {_pct(nomem_fa.get('accuracy'))} | {_fmt(nomem_fa.get('avg_token_f1'), 4)} "
            "| — | — | — | — | — | — |"
        )
    if memory_run:
        lines.append(
            f"| **{label}** | **{_pct(mem_fa.get('accuracy'))}** ({mem_fa.get('correct')}/{mem_fa.get('total_questions')}) "
            f"| **{_fmt(mem_fa.get('avg_token_f1'), 4)}** | {_pct(ing.get('ingestion_evidence_recall'))} "
            f"| {_pct(s7.get('recall_at_3'))} | {_pct(s7.get('recall_at_5'))} | {_pct(s7.get('recall_at_10'))} "
            f"| {_fmt(s7.get('mrr'), 4)} | {_pct(s8.get('evidence_in_final_context_rate'))} |"
        )
    for ref in LOCOMO_SOTA_REF:
        lines.append(
            f"| {ref['system']} | {_pct(ref['overall_judge_acc'])} | — | — | — | — | — | — | {ref['notes']} |"
        )
    lines.append("")

    lines.append("## 3. Dimension 3 — Final Answer Breakdown by LoCoMo Category")
    lines.append("")
    all_groups = sorted(
        set((mem_fa.get("by_group") or {}).keys()) | set((nomem_fa.get("by_group") or {}).keys())
    )
    lines.append("| Category | Count | No-Memory Acc | EthBot Judge Acc | EthBot Token F1 |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in all_groups:
        mg = (mem_fa.get("by_group") or {}).get(g)
        ng = (nomem_fa.get("by_group") or {}).get(g)
        cnt = (mg or ng or {}).get("total", 0)
        n_str = f"{_pct(ng['accuracy'])} ({ng['correct']}/{ng['total']})" if ng else "N/A"
        m_str = f"{_pct(mg['accuracy'])} ({mg['correct']}/{mg['total']})" if mg else "N/A"
        f1_str = _fmt(mg.get("avg_token_f1"), 4) if mg else "N/A"
        lines.append(f"| `{g}` | {cnt} | {n_str} | {m_str} | {f1_str} |")
    lines.append("")

    if memory_run:
        lines.extend(_render_ingestion_and_8stage_sections(memory_run))
        lines.extend(_render_failures_section(memory_run, group_key="category_name"))

    return "\n".join(lines).rstrip() + "\n"


def _render_ingestion_and_8stage_sections(run: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    ing = run.get("ingestion") or {}
    rec = run.get("recall_8stage") or {}

    lines.append("## 4. Dimension 1 — Memory Ingestion & Storage Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Total Sessions / Turns Ingested | {ing.get('total_sessions', 0)} sessions / {ing.get('total_turns_ingested', 0)} turns |")
    lines.append(f"| Extract Jobs (by status) | {ing.get('extract_jobs_total', 0)} (`{ing.get('extract_jobs_by_status', {})}`) |")
    lines.append(f"| Active Cards Total (Disabled) | {ing.get('active_cards_total', 0)} ({ing.get('disabled_cards_total', 0)}) |")
    lines.append(f"| Cards by Kind | `{ing.get('cards_by_kind', {})}` |")
    lines.append(f"| Updated Cards (`revision > 1`) | {ing.get('cards_updated_gt1_rev', 0)} |")
    lines.append(f"| Avg Card Content Length | {_fmt(ing.get('avg_card_chars'), 1)} chars |")
    lines.append(f"| Source Message Coverage Rate | {_pct(ing.get('source_message_coverage_rate'))} ({ing.get('unique_source_messages_referenced', 0)}/{ing.get('total_user_messages', 0)}) |")
    lines.append(f"| Embedding Coverage | {_pct(ing.get('embedding_coverage_rate'))} ({ing.get('cards_with_embeddings', 0)}/{ing.get('active_cards_total', 0)}, model=`{ing.get('embedding_model')}`, dim={ing.get('embedding_dimensions')}) |")
    if "ingestion_evidence_recall" in ing:
        lines.append(
            f"| **Ground-Truth Evidence Extracted (Ingestion Recall)** | **{_pct(ing.get('ingestion_evidence_recall'))}** "
            f"({ing.get('gold_evidence_dia_ids_extracted')}/{ing.get('gold_evidence_dia_ids_total')} gold `dia_id`s) |"
        )
    lines.append(f"| Extraction LLM Tokens (In / Out) | {ing.get('extraction_tokens_in', 0):,} / {ing.get('extraction_tokens_out', 0):,} |")
    lines.append(f"| Ingestion Wall Time | {_fmt(ing.get('total_ingestion_wall_seconds'), 2)} s (cached={ing.get('any_from_cache')}) |")
    lines.append("")

    if rec:
        s1 = rec["stage1_query_analysis"]
        s2 = rec["stage2_scope_entity_filter"]
        s3 = rec["stage3_bm25_lexical"]
        s4 = rec["stage4_vector_semantic"]
        s5 = rec["stage5_hybrid_fusion"]
        s6 = rec["stage6_graph_or_rerank"]
        s7 = rec["stage7_utility_temporal_rank"]
        s8 = rec["stage8_context_assembly"]

        lines.append("## 5. Dimension 2 — 8-Stage Memory Recall Diagnostics")
        lines.append("")
        lines.append("| Stage | Key Metrics |")
        lines.append("|---|---|")
        lines.append(
            f"| **Stage 1: Query Analysis** | avg_terms={_fmt(s1['avg_terms_count'])}, "
            f"temporal_cue_rate={_pct(s1['temporal_cue_query_rate'])}, avg_freeze_latency={_fmt(s1['avg_freeze_latency_ms'], 1)} ms |"
        )
        lines.append(
            f"| **Stage 2: Scope & Entity Filter** | avg_active={_fmt(s2['avg_active_cards_in_scope'], 1)}, "
            f"avg_pinned_excl={_fmt(s2['avg_pinned_excluded'], 1)}, avg_surviving={_fmt(s2['avg_surviving_subject_filter'], 1)}, "
            f"avg_subject_excluded={_fmt(s2['avg_excluded_by_subject_filter'], 1)} |"
        )
        lines.append(
            f"| **Stage 3: BM25 Lexical** | avg_candidates={_fmt(s3['avg_bm25_candidates'], 1)}, "
            f"zero_hit_rate={_pct(s3['zero_bm25_hit_rate'])}, avg_max_score={_fmt(s3['avg_bm25_score_max'], 3)}, "
            f"R@5={_pct(s3['bm25_recall_at_5'])}, R@10={_pct(s3['bm25_recall_at_10'])} |"
        )
        lines.append(
            f"| **Stage 4: Vector Semantic** | active={_pct(s4['vector_active_rate'])}, "
            f"emb_cov={_pct(s4['avg_embedding_coverage_rate'])}, above_thresh={_fmt(s4['avg_vector_above_threshold'], 1)}, "
            f"below_thresh={_fmt(s4['avg_vector_below_threshold'], 1)}, avg_max_cos={_fmt(s4['avg_vector_score_max'], 3)}, "
            f"R@5={_pct(s4['vector_recall_at_5'])}, R@10={_pct(s4['vector_recall_at_10'])} |"
        )
        lines.append(
            f"| **Stage 5: Hybrid Fusion (RRF)** | rrf_active={_pct(s5['rrf_active_rate'])}, "
            f"avg_fused={_fmt(s5['avg_fused_candidates'], 1)}, modes=`{s5['candidate_mode_totals']}`, "
            f"R@5={_pct(s5['fused_recall_at_5'])}, R@10={_pct(s5['fused_recall_at_10'])} |"
        )
        lines.append(
            f"| **Stage 6: Graph / Rerank** | enabled={s6['enabled']}, mode=`{s6['mode']}` |"
        )
        lines.append(
            f"| **Stage 7: Utility & Temporal Rank** | limit={s7['experience_limit']}, "
            f"avg_selected={_fmt(s7['avg_selected_count'], 2)}, avg_limit_truncated={_fmt(s7['avg_limit_truncated_count'], 1)}, "
            f"R@3={_pct(s7['recall_at_3'])}, R@5={_pct(s7['recall_at_5'])}, R@10={_pct(s7['recall_at_10'])}, "
            f"MRR={_fmt(s7['mrr'], 4)}, NDCG@5={_fmt(s7['ndcg_at_5'], 4)} |"
        )
        lines.append(
            f"| **Stage 8: Context Assembly** | avg_pinned={_fmt(s8['avg_pinned_preferences'], 2)}, "
            f"avg_facts={_fmt(s8['avg_recalled_facts'], 2)}, avg_exp={_fmt(s8['avg_recalled_experiences'], 2)}, "
            f"avg_chars={_fmt(s8['avg_total_injected_chars'], 0)} (~{_fmt(s8['avg_approx_injected_tokens'], 0)} tok), "
            f"evid_in_db={_pct(s8['evidence_in_db_rate'])}, evid_in_ctx={_pct(s8['evidence_in_final_context_rate'])}, "
            f"gold_lex_in_ctx={_pct(s8['gold_lexical_in_final_context_rate'])} |"
        )
        lines.append("")
    return lines


def _render_failures_section(run: dict[str, Any], *, group_key: str) -> list[str]:
    lines: list[str] = []
    fa = run.get("final_answer") or {}
    causes = fa.get("failure_cause_counts") or {}
    failures = run.get("top_failures") or []

    lines.append("## 6. Failure Root-Cause Attribution & Sample Failure Cases")
    lines.append("")
    if causes:
        lines.append(f"- **Failure Cause Distribution**: `{causes}`")
        lines.append("")
    for idx, f in enumerate(failures[:10], 1):
        lines.append(
            f"{idx}. **`{f['question_id']}`** (`{f.get(group_key)}`, cause=`{f['root_cause_tag']}`): "
            f"Q: *{f['query'][:120]}* | Expected: `{f['expected']}` | Predicted: `{str(f['predicted'])[:120]}`"
        )
        if f.get("evidence_dia_ids"):
            lines.append(
                f"   - Evidence: `{f['evidence_dia_ids']}`, in_db=`{f.get('evidence_in_db')}`, in_ctx=`{f.get('evidence_in_final_context')}`"
            )
        if f.get("judge_reason"):
            lines.append(f"   - Judge: {f['judge_reason']}")
    lines.append("")
    return lines


def write_report_bundle(
    out_dir: Path,
    *,
    dataset: str,
    memory_run: dict[str, Any] | None,
    no_memory_run: dict[str, Any] | None,
    label: str = "EthBot Memory",
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if memory_run is not None:
        p = out_dir / f"{dataset}_memory.json"
        p.write_text(json.dumps(memory_run, indent=2, ensure_ascii=False), encoding="utf-8")
        written["memory_json"] = p

    if no_memory_run is not None:
        p = out_dir / f"{dataset}_no_memory.json"
        p.write_text(json.dumps(no_memory_run, indent=2, ensure_ascii=False), encoding="utf-8")
        written["no_memory_json"] = p

    if dataset == "personamem":
        md = render_personamem_markdown(
            memory_run=memory_run, no_memory_run=no_memory_run, label=label
        )
    else:
        md = render_locomo_markdown(
            memory_run=memory_run, no_memory_run=no_memory_run, label=label
        )
    md_path = out_dir / f"{dataset}_report.md"
    md_path.write_text(md, encoding="utf-8")
    written["markdown"] = md_path
    return written
