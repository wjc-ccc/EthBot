"""记忆评测基准 CLI 与编程入口：支持单次评测、三基线对比与超参数网格扫描。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from eval.datasets import (
    DEFAULT_DATASET_PATH,
    LoadedDataset,
    SeededEvalWorld,
    load_dataset,
    seed_eval_world,
)
from eval.pipeline.cached_embedding import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EVAL_LLM_MODEL,
    DEFAULT_OPENCODE_BASE_URL,
    build_eval_embedding,
    build_eval_llm,
)
from eval.pipeline.funnel_table import render_markdown_report
from eval.pipeline.stage_auditor import EvalMode, MemoryEvalAuditor, detect_memory_version
from eval.rubric import DEFAULT_RUBRIC, MemoryBenchmarkRubric
from eval.schemas import BenchmarkRunReportItem, FrozenHyperparametersItem

_SCHEMA_SQL_PATH = (
    Path(__file__).resolve().parents[2]
    / "agent"
    / "core"
    / "storage"
    / "sqlite"
    / "schema.sql"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "reports"

DEFAULT_SWEEP_GRID: tuple[dict[str, Any], ...] = (
    # 对照组 1：关闭 L3 画像与改写，验证单纯 top_n=3 vs 5
    {"top_n": 3, "rrf_k": 60, "rrf_candidate_limit": 10, "vector_min_similarity": 0.45, "bm25_weight": 1.0, "vector_weight": 1.0, "fusion_method": "weighted_rrf", "rewrite_mode": "off", "pinned_profile_limit": 0, "pinned_profile_max_chars": 0, "scene_index_limit": 0, "scene_index_max_chars": 0},
    # 对照组 2：开启 L3/L2 分层，对比 top_n=3 / 5 / 6 / 8（验证“不一定 3 是最好的”）
    {"top_n": 3, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 5, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 6, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 8, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    # 对照组 3：向量相似度阈值扫描（0.42 / 0.45 / 0.50 / 0.54）观察 Recall 与 FP 权衡
    {"top_n": 5, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.42, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 5, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.45, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 5, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.52, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    # 对照组 4：融合方法与 RRF k / 双路权重对比（weighted_rrf k=20/60 vs weighted_score）
    {"top_n": 5, "rrf_k": 20, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.5, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 5, "rrf_k": 60, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.2, "vector_weight": 1.0, "fusion_method": "weighted_rrf", "rewrite_mode": "rule"},
    {"top_n": 5, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_score", "rewrite_mode": "rule"},
    # 对照组 5：改写消融（rewrite_mode=off vs rule）
    {"top_n": 5, "rrf_k": 40, "rrf_candidate_limit": 30, "vector_min_similarity": 0.48, "bm25_weight": 1.0, "vector_weight": 1.2, "fusion_method": "weighted_rrf", "rewrite_mode": "off"},
)


def _compute_db_schema_version() -> str:
    if not _SCHEMA_SQL_PATH.is_file():
        return "unknown"
    digest = hashlib.sha256(_SCHEMA_SQL_PATH.read_bytes()).hexdigest()[:12]
    return f"sqlite-{digest}"


def build_hyperparams(
    *,
    run_label: str,
    dataset_version: str,
    memory_version: str = "v0",
    chunk_version: str = "v0-excerpt-260",
    rewrite_version: str = "off",
    rewrite_mode: Literal["off", "rule", "llm"] = "off",
    rewrite_model: str | None = None,
    embedding_model: str | None = DEFAULT_EMBEDDING_MODEL,
    rerank_model: str = "passthrough",
    answer_model: str = DEFAULT_EVAL_LLM_MODEL,
    judge_model: str = DEFAULT_EVAL_LLM_MODEL,
    top_n: int = 3,
    rrf_k: int = 60,
    rrf_candidate_limit: int = 10,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    fusion_method: Literal["weighted_rrf", "weighted_score"] = "weighted_rrf",
    vector_min_similarity: float = 0.45,
    recall_max_chars: int = 0,
    pinned_profile_limit: int = 0,
    pinned_profile_max_chars: int = 0,
    pinned_preference_limit: int = 5,
    pinned_preference_max_chars: int = 800,
    scene_index_limit: int = 0,
    scene_index_max_chars: int = 0,
    chunk_max_chars: int = 600,
    chunk_overlap_chars: int = 100,
    extra: dict[str, Any] | None = None,
) -> FrozenHyperparametersItem:
    """组装不可变的冻结超参数清单对象。"""
    return FrozenHyperparametersItem(
        run_label=run_label,
        memory_version=memory_version,
        dataset_version=dataset_version,
        db_schema_version=_compute_db_schema_version(),
        chunk_version=chunk_version,
        rewrite_version=rewrite_version,
        rewrite_mode=rewrite_mode,
        rewrite_model=rewrite_model,
        embedding_model=embedding_model,
        rerank_model=rerank_model,
        answer_model=answer_model,
        judge_model=judge_model,
        top_n=top_n,
        rrf_k=rrf_k,
        rrf_candidate_limit=rrf_candidate_limit,
        bm25_weight=bm25_weight,
        vector_weight=vector_weight,
        fusion_method=fusion_method,
        vector_min_similarity=vector_min_similarity,
        recall_max_chars=recall_max_chars,
        pinned_profile_limit=pinned_profile_limit,
        pinned_profile_max_chars=pinned_profile_max_chars,
        pinned_preference_limit=pinned_preference_limit,
        pinned_preference_max_chars=pinned_preference_max_chars,
        scene_index_limit=scene_index_limit,
        scene_index_max_chars=scene_index_max_chars,
        chunk_max_chars=chunk_max_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        extra=dict(extra or {}),
    )


def save_report(
    report: BenchmarkRunReportItem,
    out_dir: Path | str,
    *,
    filename_stem: str | None = None,
    comparison_reports: Sequence[BenchmarkRunReportItem] = (),
    rubric: MemoryBenchmarkRubric = DEFAULT_RUBRIC,
) -> tuple[Path, Path]:
    """将评测报告同时保存为结构化 JSON 与人类可读中文 Markdown 文件。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = filename_stem or report.summary.hyperparams.run_label
    safe_stem = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in stem).strip("_") or "report"
    json_path = target_dir / f"{safe_stem}.json"
    md_path = target_dir / f"{safe_stem}.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_text = render_markdown_report(
        report,
        comparison_reports=comparison_reports,
        rubric=rubric,
    )
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path


def load_report(path: Path | str) -> BenchmarkRunReportItem:
    """从磁盘 JSON 反序列化既有 Benchmark 报告，用于跨版本对比。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return BenchmarkRunReportItem.model_validate(raw)


def _safe_detect_version(
    mode: EvalMode,
    explicit_version: str | None,
    auditor: MemoryEvalAuditor,
) -> str:
    if explicit_version:
        return explicit_version
    if mode == "no_memory":
        return "baseline_no_memory"
    if mode == "full_dump":
        return "baseline_full_dump"
    return detect_memory_version(auditor.retriever)


def run_benchmark(
    *,
    dataset_path: Path | str | None = None,
    dataset: LoadedDataset | None = None,
    world: SeededEvalWorld | None = None,
    mode: EvalMode = "memory",
    run_label: str | None = None,
    memory_version: str | None = None,
    offline: bool = False,
    skip_llm: bool = False,
    check_doc_answerability: bool = False,
    answerability_sample_limit: int | None = 8,
    embedding=None,
    answer_model=None,
    judge_model=None,
    answer_model_name: str = DEFAULT_EVAL_LLM_MODEL,
    judge_model_name: str = DEFAULT_EVAL_LLM_MODEL,
    base_url: str = DEFAULT_OPENCODE_BASE_URL,
    embedding_model_name: str | None = None,
    embedding_timeout_seconds: float = 30.0,
    cache_path: Path | None = None,
    disable_cache: bool = False,
    top_n: int = 3,
    rrf_k: int = 60,
    rrf_candidate_limit: int = 10,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    fusion_method: Literal["weighted_rrf", "weighted_score"] = "weighted_rrf",
    vector_min_similarity: float = 0.45,
    rewrite_mode: Literal["off", "rule", "llm"] = "off",
    rewrite_model: str | None = None,
    rerank_model: str = "passthrough",
    recall_max_chars: int = 0,
    pinned_profile_limit: int = 0,
    pinned_profile_max_chars: int = 0,
    pinned_preference_limit: int = 5,
    pinned_preference_max_chars: int = 800,
    scene_index_limit: int = 0,
    scene_index_max_chars: int = 0,
    chunk_max_chars: int = 600,
    chunk_overlap_chars: int = 100,
    rubric: MemoryBenchmarkRubric = DEFAULT_RUBRIC,
    out_dir: Path | str | None = None,
    comparison_reports: Sequence[BenchmarkRunReportItem] = (),
    retriever=None,
    context_loader=None,
) -> BenchmarkRunReportItem:
    """运行单轮完整 8 阶段记忆评测；支持离线零网络模式与按需落盘报告。"""
    loaded = dataset or load_dataset(dataset_path or DEFAULT_DATASET_PATH)
    effective_skip_llm = skip_llm or offline
    effective_run_llm = not effective_skip_llm

    resolved_embedding = embedding
    if mode == "memory" and resolved_embedding is None:
        resolved_embedding = build_eval_embedding(
            offline=offline,
            cache_path=cache_path,
            timeout_seconds=embedding_timeout_seconds,
            model=embedding_model_name,
            base_url=base_url if not offline else None,
            disable_cache=disable_cache,
        )

    resolved_answer_model = answer_model
    resolved_judge_model = judge_model
    need_llm_client = effective_run_llm or (
        not offline and (check_doc_answerability or rewrite_mode == "llm")
    )
    if need_llm_client and resolved_answer_model is None:
        resolved_answer_model = build_eval_llm(
            model_name=answer_model_name,
            base_url=base_url,
        )
    if effective_run_llm and resolved_judge_model is None:
        if judge_model_name == answer_model_name and resolved_answer_model is not None:
            resolved_judge_model = resolved_answer_model
        else:
            resolved_judge_model = build_eval_llm(
                model_name=judge_model_name,
                base_url=base_url,
            )

    label = run_label or f"ethbot-{mode}" + ("-offline" if offline else "")
    effective_embed_name = (
        getattr(resolved_embedding, "model", None)
        if resolved_embedding is not None
        else None
    )

    tmp_ctx = tempfile.TemporaryDirectory(prefix="ethbot_eval_") if world is None else None
    active_world = world
    try:
        if active_world is None:
            assert tmp_ctx is not None
            active_world = seed_eval_world(loaded, Path(tmp_ctx.name))

        from agent.core.memory.memory_query_rewriter import REWRITE_VERSION

        resolved_mem_ver = memory_version or ("v0" if mode == "memory" else f"baseline_{mode}")
        initial_hp = build_hyperparams(
            run_label=label,
            dataset_version=loaded.dataset_version,
            memory_version=resolved_mem_ver,
            chunk_version="memory-chunk-v1" if resolved_mem_ver not in {"v0", "v1"} else "v0-excerpt-260",
            rewrite_version=REWRITE_VERSION if rewrite_mode != "off" else "off",
            rewrite_mode=rewrite_mode,
            rewrite_model=(answer_model_name if rewrite_mode == "llm" and not rewrite_model else rewrite_model),
            embedding_model=effective_embed_name,
            rerank_model=rerank_model,
            answer_model=answer_model_name,
            judge_model=judge_model_name,
            top_n=top_n,
            rrf_k=rrf_k,
            rrf_candidate_limit=rrf_candidate_limit,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            fusion_method=fusion_method,
            vector_min_similarity=vector_min_similarity,
            recall_max_chars=recall_max_chars,
            pinned_profile_limit=pinned_profile_limit,
            pinned_profile_max_chars=pinned_profile_max_chars,
            pinned_preference_limit=pinned_preference_limit,
            pinned_preference_max_chars=pinned_preference_max_chars,
            scene_index_limit=scene_index_limit,
            scene_index_max_chars=scene_index_max_chars,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
            extra={
                "mode": mode,
                "offline": offline,
                "run_llm": effective_run_llm,
                "check_doc_answerability": check_doc_answerability and not offline,
            },
        )

        auditor = MemoryEvalAuditor(
            active_world,
            initial_hp,
            embedding=resolved_embedding,
            answer_model=resolved_answer_model,
            judge_model=resolved_judge_model,
            mode=mode,
            run_llm=effective_run_llm,
            check_doc_answerability=check_doc_answerability and not offline,
            answerability_sample_limit=answerability_sample_limit,
            rubric=rubric,
            retriever=retriever,
            context_loader=context_loader,
        )

        detected_version = _safe_detect_version(mode, memory_version, auditor)
        if detected_version != initial_hp.memory_version:
            auditor.hyperparams = initial_hp.model_copy(
                update={
                    "memory_version": detected_version,
                    "chunk_version": (
                        "memory-chunk-v1"
                        if detected_version == "vNext"
                        else initial_hp.chunk_version
                    ),
                }
            )

        report = auditor.evaluate_all(loaded.samples)
    finally:
        if tmp_ctx is not None:
            if active_world is not None:
                active_world.close()
            tmp_ctx.cleanup()

    if out_dir is not None:
        save_report(
            report,
            out_dir,
            comparison_reports=comparison_reports,
            rubric=rubric,
        )
    return report


def run_hyperparameter_sweep(
    *,
    dataset_path: Path | str | None = None,
    dataset: LoadedDataset | None = None,
    grid: Sequence[dict[str, Any]] | None = None,
    base_label: str = "ethbot-sweep",
    offline: bool = False,
    skip_llm: bool = True,
    embedding=None,
    answer_model=None,
    judge_model=None,
    answer_model_name: str = DEFAULT_EVAL_LLM_MODEL,
    judge_model_name: str = DEFAULT_EVAL_LLM_MODEL,
    base_url: str = DEFAULT_OPENCODE_BASE_URL,
    embedding_model_name: str | None = None,
    cache_path: Path | None = None,
    disable_cache: bool = False,
    base_kwargs: dict[str, Any] | None = None,
    out_dir: Path | str | None = None,
    rubric: MemoryBenchmarkRubric = DEFAULT_RUBRIC,
) -> list[BenchmarkRunReportItem]:
    """在同一份测试世界与向量缓存上扫描多组检索超参数，并按检索质量排序返回。"""
    loaded = dataset or load_dataset(dataset_path or DEFAULT_DATASET_PATH)
    configs = tuple(grid) if grid is not None else DEFAULT_SWEEP_GRID
    shared_kwargs = dict(base_kwargs or {})

    resolved_embedding = embedding or build_eval_embedding(
        offline=offline,
        cache_path=cache_path,
        model=embedding_model_name,
        base_url=base_url if not offline else None,
        disable_cache=disable_cache,
    )

    reports: list[BenchmarkRunReportItem] = []
    with tempfile.TemporaryDirectory(prefix="ethbot_sweep_") as tmp_dir:
        world = seed_eval_world(loaded, Path(tmp_dir))
        try:
            for idx, params in enumerate(configs, start=1):
                merged = {**shared_kwargs, **params}
                run_label = (
                    f"{base_label}-{idx:02d}"
                    f"-n{merged.get('top_n', 5)}"
                    f"-k{merged.get('rrf_k', 40)}"
                    f"-{str(merged.get('fusion_method', 'weighted_rrf')).replace('weighted_', '')}"
                    f"-rw_{merged.get('rewrite_mode', 'rule')}"
                    f"-sim{merged.get('vector_min_similarity', 0.48):.2f}"
                )
                report = run_benchmark(
                    dataset=loaded,
                    world=world,
                    mode="memory",
                    run_label=run_label,
                    offline=offline,
                    skip_llm=skip_llm,
                    embedding=resolved_embedding,
                    answer_model=answer_model,
                    judge_model=judge_model,
                    answer_model_name=answer_model_name,
                    judge_model_name=judge_model_name,
                    base_url=base_url,
                    rubric=rubric,
                    **merged,
                )
                reports.append(report)
        finally:
            world.close()

    reports.sort(
        key=lambda rep: (
            rep.summary.all_gates_passed,
            -rep.summary.forbidden_leak_count,
            -rep.summary.false_positive_recall_count,
            rep.summary.recall_at_top_n,
            rep.summary.mrr,
            rep.summary.ndcg_at_top_n,
            rep.summary.avg_compression_ratio,
        ),
        reverse=True,
    )

    if out_dir is not None and reports:
        best = reports[0]
        save_report(
            best,
            out_dir,
            filename_stem=f"{base_label}_best",
            comparison_reports=reports,
            rubric=rubric,
        )
    return reports


def _format_cli_summary(report: BenchmarkRunReportItem) -> str:
    s = report.summary
    hp = s.hyperparams
    llm_evaluated = any(item.stage8_llm_context.llm_called for item in report.samples)
    parts = [
        f"[{hp.run_label}] version={hp.memory_version} gates={'PASS' if s.all_gates_passed else 'FAIL'}",
        f"Recall@{hp.top_n}={s.recall_at_top_n:.1%}",
        f"MRR={s.mrr:.3f}",
        f"NDCG={s.ndcg_at_top_n:.3f}",
        f"DualRecall={s.dual_recall_rate:.1%}",
        f"CtxHit={s.context_hit_rate:.1%}",
        f"Compress={s.avg_compression_ratio:.1%}({s.avg_context_chars:.0f}c)",
        f"Leaks={s.forbidden_leak_count}",
        f"FP={s.false_positive_recall_count}",
    ]
    if llm_evaluated:
        parts.append(f"E2E_QA={s.e2e_qa_accuracy:.1%}")
        parts.append(f"Persona_QA={s.persona_qa_accuracy:.1%}")
    return " | ".join(parts)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.pipeline.runner",
        description="EthBot 8 阶段记忆评测基准运行器（支持单次运行、基线对比与超参数网格扫描）",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Golden 数据集 JSON 路径")
    parser.add_argument("--mode", choices=("memory", "no_memory", "full_dump"), default="memory", help="评测模式")
    parser.add_argument("--label", type=str, default=None, help="本次评测运行标签")
    parser.add_argument("--memory-version", type=str, default=None, help="显式指定记忆版本标签（默认自动检测）")
    parser.add_argument("--offline", action="store_true", help="离线冒烟模式：使用确定性离线向量并跳过 LLM 调用")
    parser.add_argument("--skip-llm", action="store_true", help="跳过 S8 LLM 回答与裁判，仅跑检索与上下文审计")
    parser.add_argument("--check-doc-answerability", action="store_true", help="启用阶段 1 原始资料 AI 可答性抽检")
    parser.add_argument("--answerability-limit", type=int, default=8, help="阶段 1 可答性抽检样本上限（0 表示全量正向）")
    parser.add_argument("--answer-model", type=str, default=DEFAULT_EVAL_LLM_MODEL, help="主答题模型名")
    parser.add_argument("--judge-model", type=str, default=DEFAULT_EVAL_LLM_MODEL, help="独立裁判模型名")
    parser.add_argument("--base-url", type=str, default=DEFAULT_OPENCODE_BASE_URL, help="OpenAI 兼容推理端点")
    parser.add_argument("--embedding-model", type=str, default=None, help="向量模型名（默认环境变量或 qwen3-embedding-8b）")
    parser.add_argument("--embedding-timeout", type=float, default=30.0, help="向量请求超时时间（秒）")
    parser.add_argument("--cache-path", type=Path, default=None, help="向量磁盘缓存路径")
    parser.add_argument("--disable-cache", action="store_true", help="禁用向量磁盘缓存")

    # 检索与上下文冻结超参数
    parser.add_argument("--top-n", type=int, default=5, help="召回/搜索 Top-N 上限")
    parser.add_argument("--rrf-k", type=int, default=40, help="RRF 融合平滑常数 k")
    parser.add_argument("--rrf-candidate-limit", type=int, default=30, help="BM25 与向量各自参与融合的候选上限")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="BM25 融合权重")
    parser.add_argument("--vector-weight", type=float, default=1.2, help="Vector 融合权重")
    parser.add_argument("--fusion-method", choices=("weighted_rrf", "weighted_score"), default="weighted_rrf", help="融合方式")
    parser.add_argument("--vector-min-sim", type=float, default=0.48, help="向量最低余弦相似度阈值")
    parser.add_argument("--rewrite-mode", choices=("off", "rule", "llm"), default="rule", help="Query 改写模式")
    parser.add_argument("--rewrite-model", type=str, default=None, help="Query 改写模型（rewrite-mode=llm 时生效）")
    parser.add_argument("--rerank-model", type=str, default="passthrough", help="Rerank 模式或模型名")
    parser.add_argument("--recall-max-chars", type=int, default=2400, help="动态召回注入总字符上限（0 表示不限）")
    parser.add_argument("--pinned-profile-limit", type=int, default=4, help="L3 常驻画像条数上限")
    parser.add_argument("--pinned-profile-max-chars", type=int, default=700, help="L3 常驻画像字符上限")
    parser.add_argument("--pinned-preference-limit", type=int, default=5, help="L3 常驻偏好条数上限")
    parser.add_argument("--pinned-preference-max-chars", type=int, default=800, help="L3 常驻偏好字符上限")
    parser.add_argument("--scene-index-limit", type=int, default=8, help="L2 场景索引条数上限")
    parser.add_argument("--scene-index-max-chars", type=int, default=700, help="L2 场景索引字符上限")
    parser.add_argument("--chunk-max-chars", type=int, default=700, help="文档切片最大字符数")
    parser.add_argument("--chunk-overlap-chars", type=int, default=100, help="文档切片重叠字符数")

    parser.add_argument("--sweep", action="store_true", help="运行超参数网格扫描并输出对比表")
    parser.add_argument(
        "--compare",
        type=Path,
        action="append",
        default=[],
        help="待并排对比的历史报告 JSON 路径（可重复指定）",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="输出报告目录")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    args = _build_arg_parser().parse_args(argv)
    comparison_reports = [load_report(path) for path in args.compare]
    answerability_limit = None if args.answerability_limit <= 0 else args.answerability_limit

    if args.sweep:
        sweep_label = args.label or ("ethbot-sweep-offline" if args.offline else "ethbot-sweep")
        reports = run_hyperparameter_sweep(
            dataset_path=args.dataset,
            base_label=sweep_label,
            offline=args.offline,
            skip_llm=(args.skip_llm or True),
            answer_model_name=args.answer_model,
            judge_model_name=args.judge_model,
            base_url=args.base_url,
            embedding_model_name=args.embedding_model,
            cache_path=args.cache_path,
            disable_cache=args.disable_cache,
            base_kwargs={
                "fusion_method": args.fusion_method,
                "rewrite_mode": args.rewrite_mode,
                "rewrite_model": args.rewrite_model,
                "rerank_model": args.rerank_model,
                "recall_max_chars": args.recall_max_chars,
                "pinned_profile_limit": args.pinned_profile_limit,
                "pinned_profile_max_chars": args.pinned_profile_max_chars,
                "pinned_preference_limit": args.pinned_preference_limit,
                "pinned_preference_max_chars": args.pinned_preference_max_chars,
                "scene_index_limit": args.scene_index_limit,
                "scene_index_max_chars": args.scene_index_max_chars,
                "chunk_max_chars": args.chunk_max_chars,
                "chunk_overlap_chars": args.chunk_overlap_chars,
            },
            out_dir=args.out_dir,
        )
        print(f"=== 超参数扫描完成，共 {len(reports)} 组配置（按综合指标降序） ===")
        for rep in reports:
            print("  " + _format_cli_summary(rep))
        if reports:
            best_json = args.out_dir / f"{sweep_label}_best.json"
            best_md = args.out_dir / f"{sweep_label}_best.md"
            print(f"最优配置报告已保存至: {best_json} 与 {best_md}")
        return 0

    report = run_benchmark(
        dataset_path=args.dataset,
        mode=args.mode,
        run_label=args.label,
        memory_version=args.memory_version,
        offline=args.offline,
        skip_llm=args.skip_llm,
        check_doc_answerability=args.check_doc_answerability,
        answerability_sample_limit=answerability_limit,
        answer_model_name=args.answer_model,
        judge_model_name=args.judge_model,
        base_url=args.base_url,
        embedding_model_name=args.embedding_model,
        embedding_timeout_seconds=args.embedding_timeout,
        cache_path=args.cache_path,
        disable_cache=args.disable_cache,
        top_n=args.top_n,
        rrf_k=args.rrf_k,
        rrf_candidate_limit=args.rrf_candidate_limit,
        bm25_weight=args.bm25_weight,
        vector_weight=args.vector_weight,
        fusion_method=args.fusion_method,
        vector_min_similarity=args.vector_min_sim,
        rewrite_mode=args.rewrite_mode,
        rewrite_model=args.rewrite_model,
        rerank_model=args.rerank_model,
        recall_max_chars=args.recall_max_chars,
        pinned_profile_limit=args.pinned_profile_limit,
        pinned_profile_max_chars=args.pinned_profile_max_chars,
        pinned_preference_limit=args.pinned_preference_limit,
        pinned_preference_max_chars=args.pinned_preference_max_chars,
        scene_index_limit=args.scene_index_limit,
        scene_index_max_chars=args.scene_index_max_chars,
        chunk_max_chars=args.chunk_max_chars,
        chunk_overlap_chars=args.chunk_overlap_chars,
        out_dir=args.out_dir,
        comparison_reports=comparison_reports,
    )
    print(_format_cli_summary(report))
    if args.out_dir is not None:
        stem = "".join(
            ch if (ch.isalnum() or ch in "._-") else "_"
            for ch in report.summary.hyperparams.run_label
        ).strip("_") or "report"
        print(f"报告已保存至: {args.out_dir / (stem + '.json')} 与 {args.out_dir / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
