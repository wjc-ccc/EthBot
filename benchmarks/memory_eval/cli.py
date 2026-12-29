"""CLI entrypoint for EthBot real memory evaluation benchmark.

Example:
    python -m benchmarks.memory_eval.cli \
        --dataset personamem \
        --slice personamem_32k_stratified_v1 \
        --mode both \
        --out /home/antigravity/.cache/ethbot_memory_bench/reports/baseline_main
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from .datasets import DEFAULT_CACHE_ROOT, load_locomo_slice, load_personamem_slice
from .ethbot_harness import DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODEL, EvalBackendConfig, EthBotMemoryHarness
from .report import write_report_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run real EthBot memory evaluation on PersonaMem-v1 and/or LoCoMo."
    )
    parser.add_argument(
        "--dataset",
        choices=("personamem", "locomo", "all"),
        default="personamem",
        help="Benchmark dataset to evaluate.",
    )
    parser.add_argument(
        "--slice",
        default=None,
        help=(
            "Deterministic slice ID. Defaults: "
            "personamem -> personamem_32k_stratified_v1; locomo -> locomo_conv26_stratified_v1."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("memory", "no_memory", "both"),
        default="both",
        help="Evaluation mode: real EthBot memory, no-memory baseline, or both.",
    )
    parser.add_argument("--personas", nargs="*", default=None, help="Optional PersonaMem persona IDs filter.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max questions cap.")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL, help="LLM model name.")
    parser.add_argument("--base-url", default=None, help="Optional LLM OpenAI-compatible base URL.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="Embedding model name.")
    parser.add_argument("--embedding-base-url", default=None, help="Optional embedding base URL.")
    parser.add_argument("--disable-embeddings", action="store_true", help="Run BM25-only (disable embeddings).")
    parser.add_argument("--no-cache", action="store_true", help="Disable SQLite ingestion cache and re-ingest.")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-a-Judge on LoCoMo (Token F1 only).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads.")
    parser.add_argument("--label", default="EthBot Memory (main)", help="Display label in Markdown report.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help="Cache directory for datasets, manifests, and ingested SQLite DBs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_CACHE_ROOT / "reports" / "latest",
        help="Output directory for JSON and Markdown reports.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = EvalBackendConfig(
        model_name=args.model,
        base_url=args.base_url,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
        enable_embeddings=not args.disable_embeddings,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        max_workers=max(1, args.workers),
    )
    harness = EthBotMemoryHarness(cfg)
    print(f"[ethbot_eval] backend={harness.backend_info}", flush=True)
    print(f"[ethbot_eval] ingestion_config_hash={harness.ingestion_config_hash}", flush=True)

    datasets_to_run = ("personamem", "locomo") if args.dataset == "all" else (args.dataset,)
    for ds in datasets_to_run:
        if ds == "personamem":
            slice_id = args.slice or "personamem_32k_stratified_v1"
            bundles = load_personamem_slice(
                slice_id,
                cache_dir=args.cache_dir,
                personas=args.personas,
                limit=args.limit,
            )
            total_q = sum(len(b.questions) for b in bundles)
            print(
                f"[ethbot_eval] PersonaMem slice={slice_id}: {len(bundles)} personas, {total_q} questions",
                flush=True,
            )
            no_mem_run = None
            mem_run = None
            if args.mode in ("no_memory", "both"):
                print("[ethbot_eval] Running PersonaMem NO-MEMORY baseline...", flush=True)
                no_mem_run = harness.evaluate_personamem(bundles, slice_id=slice_id, use_memory=False)
                fa = no_mem_run["final_answer"]
                print(
                    f"[ethbot_eval] PersonaMem NO-MEMORY: {fa['correct']}/{fa['total_questions']} "
                    f"({fa['accuracy']*100:.2f}%) in {no_mem_run['wall_seconds']}s",
                    flush=True,
                )
            if args.mode in ("memory", "both"):
                print("[ethbot_eval] Running PersonaMem ETHBOT MEMORY...", flush=True)
                mem_run = harness.evaluate_personamem(bundles, slice_id=slice_id, use_memory=True)
                fa = mem_run["final_answer"]
                print(
                    f"[ethbot_eval] PersonaMem ETHBOT MEMORY: {fa['correct']}/{fa['total_questions']} "
                    f"({fa['accuracy']*100:.2f}%) in {mem_run['wall_seconds']}s",
                    flush=True,
                )
            written = write_report_bundle(
                args.out,
                dataset="personamem",
                memory_run=mem_run,
                no_memory_run=no_mem_run,
                label=args.label,
            )
            print(f"[ethbot_eval] Wrote PersonaMem report -> {written['markdown']}", flush=True)

        elif ds == "locomo":
            slice_id = args.slice or "locomo_conv26_stratified_v1"
            bundles = load_locomo_slice(
                slice_id,
                cache_dir=args.cache_dir,
                limit=args.limit,
            )
            total_q = sum(len(b.questions) for b in bundles)
            print(
                f"[ethbot_eval] LoCoMo slice={slice_id}: {len(bundles)} conversations, {total_q} questions",
                flush=True,
            )
            no_mem_run = None
            mem_run = None
            if args.mode in ("no_memory", "both"):
                print("[ethbot_eval] Running LoCoMo NO-MEMORY baseline...", flush=True)
                no_mem_run = harness.evaluate_locomo(
                    bundles, slice_id=slice_id, use_memory=False, run_llm_judge=not args.no_judge
                )
                fa = no_mem_run["final_answer"]
                print(
                    f"[ethbot_eval] LoCoMo NO-MEMORY: judge={fa['correct']}/{fa['total_questions']} "
                    f"({fa['accuracy']*100:.2f}%), F1={fa['avg_token_f1']} in {no_mem_run['wall_seconds']}s",
                    flush=True,
                )
            if args.mode in ("memory", "both"):
                print("[ethbot_eval] Running LoCoMo ETHBOT MEMORY...", flush=True)
                mem_run = harness.evaluate_locomo(
                    bundles, slice_id=slice_id, use_memory=True, run_llm_judge=not args.no_judge
                )
                fa = mem_run["final_answer"]
                print(
                    f"[ethbot_eval] LoCoMo ETHBOT MEMORY: judge={fa['correct']}/{fa['total_questions']} "
                    f"({fa['accuracy']*100:.2f}%), F1={fa['avg_token_f1']} in {mem_run['wall_seconds']}s",
                    flush=True,
                )
            written = write_report_bundle(
                args.out,
                dataset="locomo",
                memory_run=mem_run,
                no_memory_run=no_mem_run,
                label=args.label,
            )
            print(f"[ethbot_eval] Wrote LoCoMo report -> {written['markdown']}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
