"""EthBot 8 阶段记忆评测执行管线包。"""
from __future__ import annotations

from eval.pipeline.cached_embedding import (
    DEFAULT_EMBEDDING_CACHE_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EVAL_LLM_MODEL,
    DEFAULT_OPENCODE_BASE_URL,
    CachedEmbeddingService,
    EvalOpenCodeLLM,
    OfflineDeterministicEmbedding,
    build_eval_embedding,
    build_eval_llm,
)
from eval.pipeline.funnel_table import (
    CANONICAL_STAGE_ORDER,
    build_funnel_row,
    render_markdown_report,
)
from eval.pipeline.stage_auditor import (
    EvalMode,
    MemoryEvalAuditor,
    detect_memory_version,
)

_RUNNER_EXPORTS = frozenset(
    {
        "DEFAULT_OUT_DIR",
        "DEFAULT_SWEEP_GRID",
        "build_hyperparams",
        "load_report",
        "run_benchmark",
        "run_hyperparameter_sweep",
        "save_report",
    }
)


def __getattr__(name: str):
    if name in _RUNNER_EXPORTS:
        from eval.pipeline import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CANONICAL_STAGE_ORDER",
    "DEFAULT_EMBEDDING_CACHE_PATH",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_EVAL_LLM_MODEL",
    "DEFAULT_OPENCODE_BASE_URL",
    "DEFAULT_OUT_DIR",
    "DEFAULT_SWEEP_GRID",
    "CachedEmbeddingService",
    "EvalMode",
    "EvalOpenCodeLLM",
    "MemoryEvalAuditor",
    "OfflineDeterministicEmbedding",
    "build_eval_embedding",
    "build_eval_llm",
    "build_funnel_row",
    "build_hyperparams",
    "detect_memory_version",
    "load_report",
    "render_markdown_report",
    "run_benchmark",
    "run_hyperparameter_sweep",
    "save_report",
]
