"""4 大公开与自研记忆基准统一运行器（PersonaMem-v1 / LoCoMo-10 / LongMemEval / Triad v1）。"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.benchmarks.auditor import (
    BenchMode,
    evaluate_locomo,
    evaluate_longmemeval,
    evaluate_personamem,
    render_benchmark_markdown,
)
from eval.pipeline.cached_embedding import (
    DEFAULT_EVAL_LLM_MODEL,
    DEFAULT_OPENCODE_BASE_URL,
    build_eval_embedding,
    build_eval_llm,
)
from eval.pipeline.runner import build_hyperparams, run_benchmark, save_report

DEFAULT_BENCH_OUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "benchmarks"


def _render_master_summary(
    *,
    label: str,
    mode: BenchMode,
    reports: dict[str, dict[str, Any]],
    triad_summary: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = [
        f"# EthBot 记忆系统四基准总览报告 — `{label}` (`mode={mode}`)",
        "",
        "| 数据集 | 样本数 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 压缩率 (均字数) | 端到端 QA | TencentDB 参考标杆 | 对比结论 | 主要消失阶段 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
    ]

    for key in ("personamem", "locomo", "longmemeval"):
        rep = reports.get(key)
        if not rep:
            continue
        s = rep["summary"]
        qa = f"{s['qa_accuracy'] * 100:.1f}%" if s["llm_evaluated"] else "SKIP"
        ref = f"{rep['tencent_reference_score'] * 100:.2f}%"
        comp = f"{s['avg_compression_ratio'] * 100:.1f}% ({s['avg_context_chars']:.0f}c)"
        if not s["llm_evaluated"]:
            verdict = "SKIP"
        elif s["beats_tencent"]:
            delta = (s["qa_accuracy"] - rep["tencent_reference_score"]) * 100
            verdict = f"**超越 (+{delta:.1f}pt)**"
        else:
            delta = (s["qa_accuracy"] - rep["tencent_reference_score"]) * 100
            verdict = f"低于 ({delta:.1f}pt)"
        drops = {k: v for k, v in s["drop_stage_histogram"].items() if k != "none" and v > 0}
        top_drop = ", ".join(f"{k}({v})" for k, v in sorted(drops.items(), key=lambda kv: -kv[1])[:3]) or "全部通过"
        lines.append(
            f"| `{rep['display_name']}` | {s['total_samples']} | {s['l1_extraction_coverage'] * 100:.1f}% | "
            f"{s['recall_at_top_n'] * 100:.1f}% | {s['context_hit_rate'] * 100:.1f}% | "
            f"{comp} | **{qa}** | {ref} | {verdict} | {top_drop} |"
        )

    if triad_summary is not None:
        qa = f"{triad_summary['e2e_qa_accuracy'] * 100:.1f}%" if triad_summary.get("llm_evaluated") else "SKIP"
        comp = f"{triad_summary['avg_compression_ratio'] * 100:.1f}% ({triad_summary['avg_context_chars']:.0f}c)"
        verdict = "**15/15 PASS**" if triad_summary.get("all_gates_passed") else "FAIL"
        lines.append(
            f"| `Personal Agent Triad v1 (CN/ACL/Tool)` | {triad_summary['total_samples']} | 100.0% | "
            f"{triad_summary['recall_at_top_n'] * 100:.1f}% | {triad_summary['context_hit_rate'] * 100:.1f}% | "
            f"{comp} | **{qa}** | 76.10% / 61%压缩 | {verdict} | {triad_summary.get('top_drop', '全部通过')} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_benchmark_suite(
    *,
    datasets: Sequence[str] = ("personamem", "locomo", "longmemeval", "triad_v1"),
    label: str = "v1_baseline",
    memory_version: str = "v1",
    mode: BenchMode = "memory",
    offline: bool = False,
    skip_llm: bool = False,
    answer_model_name: str = DEFAULT_EVAL_LLM_MODEL,
    judge_model_name: str = DEFAULT_EVAL_LLM_MODEL,
    base_url: str = DEFAULT_OPENCODE_BASE_URL,
    top_n: int = 8,
    rrf_k: int = 15,
    rrf_candidate_limit: int = 30,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.8,
    fusion_method: str = "weighted_rrf",
    vector_min_similarity: float = 0.46,
    rewrite_mode: str = "rule",
    recall_max_chars: int = 3200,
    pinned_profile_limit: int = 10,
    pinned_profile_max_chars: int = 1500,
    pinned_preference_limit: int = 14,
    pinned_preference_max_chars: int = 1800,
    scene_index_limit: int = 10,
    scene_index_max_chars: int = 800,
    extra: dict[str, Any] | None = None,
    out_dir: Path | str = DEFAULT_BENCH_OUT_DIR,
    max_workers: int = 4,
) -> dict[str, Any]:
    """一键运行多基准 8 阶段评测并落盘分数据集报告与总览对比报告。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    run_llm = not (offline or skip_llm)

    embedding = None
    if mode == "memory":
        embedding = build_eval_embedding(
            offline=offline,
            batch_size=16,
            timeout_seconds=30.0,
            base_url=base_url if not offline else None,
        )
    answer_model = None
    judge_model = None
    if not offline and (run_llm or mode == "memory"):
        answer_model = build_eval_llm(model_name=answer_model_name, base_url=base_url)
        judge_model = (
            answer_model
            if judge_model_name == answer_model_name
            else build_eval_llm(model_name=judge_model_name, base_url=base_url)
        )

    from agent.core.memory.memory_query_rewriter import REWRITE_VERSION

    hp = build_hyperparams(
        run_label=label,
        dataset_version="multi-benchmark-v1",
        memory_version=memory_version,
        chunk_version="memory-chunk-v1",
        rewrite_version=REWRITE_VERSION if rewrite_mode != "off" else "off",
        rewrite_mode=rewrite_mode,  # type: ignore[arg-type]
        embedding_model=getattr(embedding, "model", None) if embedding else None,
        rerank_model="passthrough",
        answer_model=answer_model_name,
        judge_model=judge_model_name,
        top_n=top_n,
        rrf_k=rrf_k,
        rrf_candidate_limit=rrf_candidate_limit,
        bm25_weight=bm25_weight,
        vector_weight=vector_weight,
        fusion_method=fusion_method,  # type: ignore[arg-type]
        vector_min_similarity=vector_min_similarity,
        recall_max_chars=recall_max_chars,
        pinned_profile_limit=pinned_profile_limit,
        pinned_profile_max_chars=pinned_profile_max_chars,
        pinned_preference_limit=pinned_preference_limit,
        pinned_preference_max_chars=pinned_preference_max_chars,
        scene_index_limit=scene_index_limit,
        scene_index_max_chars=scene_index_max_chars,
        chunk_max_chars=700,
        chunk_overlap_chars=100,
        extra=dict(extra or {}),
    )

    reports: dict[str, dict[str, Any]] = {}
    triad_summary: dict[str, Any] | None = None

    evaluators = {
        "personamem": evaluate_personamem,
        "locomo": evaluate_locomo,
        "longmemeval": evaluate_longmemeval,
    }

    for name in datasets:
        if name in evaluators:
            rep = evaluators[name](
                hp=hp,
                mode=mode,
                offline=offline,
                run_llm=run_llm,
                embedding=embedding,
                answer_model=answer_model,
                judge_model=judge_model,
                max_workers=max_workers,
            )
            reports[name] = rep
            stem = f"{label}_{name}"
            (target_dir / f"{stem}.json").write_text(
                json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (target_dir / f"{stem}.md").write_text(
                render_benchmark_markdown(rep), encoding="utf-8"
            )
            s = rep["summary"]
            qa_str = f"{s['qa_accuracy'] * 100:.1f}%" if s["llm_evaluated"] else "SKIP"
            print(
                f"[{label}:{name}] QA={qa_str} (TencentDB={rep['tencent_reference_score']*100:.1f}%) "
                f"| L1Cov={s['l1_extraction_coverage']*100:.1f}% | Recall@{top_n}={s['recall_at_top_n']*100:.1f}% "
                f"| CtxHit={s['context_hit_rate']*100:.1f}% | Compress={s['avg_compression_ratio']*100:.1f}%({s['avg_context_chars']:.0f}c) "
                f"| Drops={ {k:v for k,v in s['drop_stage_histogram'].items() if k!='none' and v>0} }"
            )
        elif name == "triad_v1":
            triad_rep = run_benchmark(
                mode=mode,
                run_label=f"{label}_triad_v1",
                memory_version=memory_version,
                offline=offline,
                skip_llm=skip_llm,
                embedding=embedding,
                answer_model=answer_model,
                judge_model=judge_model,
                top_n=top_n,
                rrf_k=rrf_k,
                rrf_candidate_limit=rrf_candidate_limit,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
                fusion_method=fusion_method,  # type: ignore[arg-type]
                vector_min_similarity=vector_min_similarity,
                rewrite_mode=rewrite_mode,  # type: ignore[arg-type]
                recall_max_chars=recall_max_chars,
                pinned_profile_limit=pinned_profile_limit,
                pinned_profile_max_chars=pinned_profile_max_chars,
                pinned_preference_limit=pinned_preference_limit,
                pinned_preference_max_chars=pinned_preference_max_chars,
                scene_index_limit=scene_index_limit,
                scene_index_max_chars=scene_index_max_chars,
                out_dir=target_dir,
            )
            ts = triad_rep.summary
            llm_eval = any(item.stage8_llm_context.llm_called for item in triad_rep.samples)
            drops = {k: v for k, v in ts.drop_stage_histogram.items() if k != "none" and v > 0}
            triad_summary = {
                "total_samples": ts.total_samples,
                "recall_at_top_n": ts.recall_at_top_n,
                "context_hit_rate": ts.context_hit_rate,
                "avg_context_chars": ts.avg_context_chars,
                "avg_compression_ratio": ts.avg_compression_ratio,
                "e2e_qa_accuracy": ts.e2e_qa_accuracy,
                "persona_qa_accuracy": ts.persona_qa_accuracy,
                "all_gates_passed": ts.all_gates_passed,
                "llm_evaluated": llm_eval,
                "top_drop": ", ".join(f"{k}({v})" for k, v in drops.items()) or "全部通过",
            }
            print(
                f"[{label}:triad_v1] QA={ts.e2e_qa_accuracy*100:.1f}% Persona={ts.persona_qa_accuracy*100:.1f}% "
                f"| Recall@{top_n}={ts.recall_at_top_n*100:.1f}% | Compress={ts.avg_compression_ratio*100:.1f}% "
                f"| Gates={'PASS' if ts.all_gates_passed else 'FAIL'}"
            )

    master_md = _render_master_summary(
        label=label, mode=mode, reports=reports, triad_summary=triad_summary
    )
    (target_dir / f"master_summary_{label}.md").write_text(master_md, encoding="utf-8")
    (target_dir / f"master_summary_{label}.json").write_text(
        json.dumps(
            {"label": label, "mode": mode, "reports": {k: v["summary"] for k, v in reports.items()}, "triad": triad_summary},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"总览报告已保存至: {target_dir / f'master_summary_{label}.md'}")
    return {"reports": reports, "triad": triad_summary}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.benchmarks.runner")
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=("personamem", "locomo", "longmemeval", "triad_v1"),
        default=["personamem", "locomo", "longmemeval", "triad_v1"],
    )
    p.add_argument("--label", type=str, default="v1_baseline")
    p.add_argument("--memory-version", type=str, default="v1")
    p.add_argument("--mode", choices=("memory", "no_memory", "full_dump"), default="memory")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument("--rrf-k", type=int, default=15)
    p.add_argument("--rrf-candidate-limit", type=int, default=30)
    p.add_argument("--bm25-weight", type=float, default=1.0)
    p.add_argument("--vector-weight", type=float, default=1.8)
    p.add_argument("--fusion-method", choices=("weighted_rrf", "weighted_score"), default="weighted_rrf")
    p.add_argument("--vector-min-sim", type=float, default=0.46)
    p.add_argument("--rewrite-mode", choices=("off", "rule", "llm"), default="rule")
    p.add_argument("--recall-max-chars", type=int, default=3200)
    p.add_argument("--pinned-profile-limit", type=int, default=10)
    p.add_argument("--pinned-profile-max-chars", type=int, default=1500)
    p.add_argument("--pinned-preference-limit", type=int, default=14)
    p.add_argument("--pinned-preference-max-chars", type=int, default=1800)
    p.add_argument("--scene-index-limit", type=int, default=10)
    p.add_argument("--scene-index-max-chars", type=int, default=800)
    p.add_argument("--episode-limit", type=int, default=5)
    p.add_argument("--episode-max-chars", type=int, default=3400)
    p.add_argument("--episode-vec-min-sim", type=float, default=0.40)
    p.add_argument("--max-workers", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_BENCH_OUT_DIR)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_benchmark_suite(
        datasets=args.datasets,
        label=args.label,
        memory_version=args.memory_version,
        mode=args.mode,
        offline=args.offline,
        skip_llm=args.skip_llm,
        top_n=args.top_n,
        rrf_k=args.rrf_k,
        rrf_candidate_limit=args.rrf_candidate_limit,
        bm25_weight=args.bm25_weight,
        vector_weight=args.vector_weight,
        fusion_method=args.fusion_method,
        vector_min_similarity=args.vector_min_sim,
        rewrite_mode=args.rewrite_mode,
        recall_max_chars=args.recall_max_chars,
        pinned_profile_limit=args.pinned_profile_limit,
        pinned_profile_max_chars=args.pinned_profile_max_chars,
        pinned_preference_limit=args.pinned_preference_limit,
        pinned_preference_max_chars=args.pinned_preference_max_chars,
        scene_index_limit=args.scene_index_limit,
        scene_index_max_chars=args.scene_index_max_chars,
        extra={
            "episode_limit": args.episode_limit,
            "episode_max_chars": args.episode_max_chars,
            "episode_vector_min_similarity": args.episode_vec_min_sim,
        },
        max_workers=args.max_workers,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
