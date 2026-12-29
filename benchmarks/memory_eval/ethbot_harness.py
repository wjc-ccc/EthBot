"""Real EthBot memory evaluation harness with full ingestion, 8-stage recall instrumentation, and answer eval.

This module invokes EthBot's REAL `RuntimeStorage`, `Memory`, `SqliteSessionStore`,
`MemoryReviewWorker`, `MemoryEmbeddingWorker`, `MemoryContextLoader`, `MemoryRetriever`,
and `DeepSeekModel` — never mocking or bypassing EthBot's memory path during real runs.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any

from agent.core.memory.memory import Memory
from agent.core.memory.memory_embedding import OpenAIEmbedding, cached_embedding
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.retrieval_terms import _entity_match, _terms
from agent.core.model.registry import ModelRegistry
from agent.core.storage.sqlite.memory_store import query_user_memories
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord

from .datasets import (
    DEFAULT_CACHE_ROOT,
    LoCoMoBundle,
    PersonaMemBundle,
    PersonaMemMessage,
)
from .scoring import (
    format_personamem_prompt,
    hit_at_k,
    judge_locomo_answer,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    score_personamem_mcq,
    token_f1,
)

logger = logging.getLogger(__name__)

OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_LLM_MODEL = "deepseek-v4.1-flash"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding-8b"

_TEMPORAL_CUE_RE = re.compile(
    r"\b(when|date|year|month|week|day|yesterday|tomorrow|ago|before|after|during|"
    r"recently|previously|initially|originally|used to|no longer|anymore|latest|current|"
    r"now|update[ds]?|changed?|evolution|history|last|first|since|until|\d{4}|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)

_PERSONAMEM_SYSTEM_BASE = (
    "You are a helpful, personalized AI assistant. Use the user's known facts, preferences, "
    "and preference evolution history (if provided) to select the single most appropriate response. "
    "Always end your reply with <final_answer> followed by the chosen option letter in parentheses, "
    "such as <final_answer> (a)."
)

_LOCOMO_SYSTEM_BASE = (
    "You are a helpful personal memory assistant answering questions about past conversations "
    "between two people. Use the provided memory context carefully, pay close attention to exact "
    "dates, names, and evolving facts, and answer concisely and directly in 1-2 sentences."
)

_INGESTION_SOURCE_FILES = (
    "agent/core/memory/memory_extractor.py",
    "agent/core/memory/memory_batch_reviewer.py",
    "agent/core/memory/memory_validator.py",
    "agent/core/memory/memory_draft_resolver.py",
    "agent/core/memory/memory_claim_evidence.py",
    "agent/core/memory/memory_embedding.py",
    "agent/core/memory/memory_embedding_worker.py",
    "agent/core/memory/memory_consolidator.py",
    "agent/core/memory/commit.py",
    "agent/core/storage/sqlite/memory_episodes.py",
    "agent/core/storage/sqlite/memory_digests.py",
    "agent/core/storage/sqlite/memory_review_committer.py",
    "agent/core/storage/sqlite/schema.sql",
    "agent/types/prompt.py",
    "agent/types/memory/extractor.py",
    "agent/types/memory/validation.py",
    "agent/types/memory/claim_evidence.py",
)


@dataclass(frozen=True)
class EvalBackendConfig:
    model_name: str = DEFAULT_LLM_MODEL
    base_url: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None
    enable_embeddings: bool = True
    temperature: float = 0.0
    answer_max_tokens: int = 512
    cache_dir: Path = DEFAULT_CACHE_ROOT
    use_cache: bool = True
    max_workers: int = 4
    system_preamble_policy: str = "session_boundary_only_no_leak"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def compute_ingestion_config_hash(config: EvalBackendConfig) -> str:
    """Hash ingestion-affecting EthBot code + model/embedding identifiers for safe DB cache reuse."""
    hasher = hashlib.sha256()
    root = _repo_root()
    for rel in _INGESTION_SOURCE_FILES:
        path = root / rel
        hasher.update(rel.encode("utf-8"))
        if path.exists():
            hasher.update(path.read_bytes())
    payload = {
        "model_name": config.model_name,
        "enable_embeddings": config.enable_embeddings,
        "embedding_model": config.embedding_model if config.enable_embeddings else None,
        "system_preamble_policy": config.system_preamble_policy,
        "harness_version": "v1",
    }
    hasher.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()[:12]


def configure_backend_env(config: EvalBackendConfig) -> dict[str, Any]:
    """Configure environment variables safely for OpenCode Go / DeepSeek & Embedding (never logs secrets)."""
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    emb_key = os.getenv("MEMORY_EMBEDDING_API_KEY", "").strip()

    resolved_base_url = config.base_url or os.getenv("DEEPSEEK_BASE_URL", "").strip()
    if not resolved_base_url:
        if config.model_name in {"deepseek-chat", "deepseek-reasoner"}:
            resolved_base_url = "https://api.deepseek.com"
        else:
            resolved_base_url = OPENCODE_GO_BASE_URL
    os.environ["DEEPSEEK_BASE_URL"] = resolved_base_url
    os.environ["MODEL"] = config.model_name

    resolved_emb_url = None
    resolved_emb_model = None
    if config.enable_embeddings and emb_key:
        resolved_emb_url = (
            config.embedding_base_url
            or os.getenv("MEMORY_EMBEDDING_BASE_URL", "").strip()
            or OPENCODE_GO_BASE_URL
        )
        resolved_emb_model = (
            config.embedding_model
            or os.getenv("MEMORY_EMBEDDING_MODEL", "").strip()
            or DEFAULT_EMBEDDING_MODEL
        )
        os.environ["MEMORY_EMBEDDING_BASE_URL"] = resolved_emb_url
        os.environ["MEMORY_EMBEDDING_MODEL"] = resolved_emb_model
    elif not config.enable_embeddings:
        os.environ.pop("MEMORY_EMBEDDING_BASE_URL", None)
        os.environ.pop("MEMORY_EMBEDDING_MODEL", None)

    return {
        "llm_provider": "deepseek_openai_compatible",
        "llm_base_url": resolved_base_url,
        "llm_model": config.model_name,
        "llm_key_present": bool(ds_key),
        "embeddings_enabled_requested": config.enable_embeddings,
        "embedding_base_url": resolved_emb_url,
        "embedding_model": resolved_emb_model,
        "embedding_key_present": bool(emb_key),
    }


def build_deepseek_model(model_name: str, *, base_url: str | None = None):
    """Instantiate EthBot's real DeepSeekModel honoring the resolved base_url without leaking secrets."""
    from openai import OpenAI
    from agent.core.model.deepseek import DeepSeekModel
    from agent.core.model.request_context import USER_AGENT

    resolved_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = DeepSeekModel(model_name=model_name)
    if model.base_url != resolved_url:
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        model.base_url = resolved_url
        model.client = OpenAI(
            api_key=api_key,
            base_url=resolved_url,
            timeout=model.config.openai_timeout_seconds,
            max_retries=model.config.openai_max_retries,
            default_headers={"User-Agent": USER_AGENT},
        )
    return model


def _backup_sqlite(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with sqlite3.connect(str(src_path)) as src, sqlite3.connect(str(tmp_path)) as dst:
        src.backup(dst)
    tmp_path.replace(dst_path)


def _restore_sqlite(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)


def _open_ethbot_memory(
    db_path: Path,
    work_dir: Path,
    model,
    *,
    embedding_override: Any = None,
    disable_embeddings: bool = False,
) -> tuple[RuntimeStorage, Memory]:
    """Instantiate EthBot's real RuntimeStorage and real Memory subsystem."""
    mem_root = work_dir / "memory_docs"
    proj_root = work_dir / "empty_project"
    mem_root.mkdir(parents=True, exist_ok=True)
    proj_root.mkdir(parents=True, exist_ok=True)

    storage = RuntimeStorage.open(db_path)
    registry = ModelRegistry()
    if model is not None:
        registry.register(model, as_default=True)

    saved_env: dict[str, str | None] = {}
    if disable_embeddings:
        for k in ("MEMORY_EMBEDDING_BASE_URL", "MEMORY_EMBEDDING_MODEL", "MEMORY_EMBEDDING_API_KEY"):
            saved_env[k] = os.environ.pop(k, None)
    try:
        memory = Memory(storage, registry, root=mem_root, project_root=proj_root)
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v

    if embedding_override is not None and not disable_embeddings:
        memory._retriever._embedding = embedding_override
        extractor = getattr(getattr(memory._worker, "_reviewer", None), "_extractor", None)
        if extractor is not None and hasattr(extractor, "_embedding"):
            extractor._embedding = embedding_override
        maintenance = [
            step for step in memory._worker._maintenance
            if not isinstance(step, MemoryEmbeddingWorker)
        ]
        maintenance.append(MemoryEmbeddingWorker(storage, embedding=embedding_override))
        memory._worker._maintenance = tuple(maintenance)

    return storage, memory


def _drain_memory_workers(storage: RuntimeStorage, memory: Memory, *, scope: IdentityScope | None = None) -> dict[str, int]:
    """Flush scheduler, drain ALL pending extraction jobs, and embed ALL active cards & L0 episodes."""
    storage.review_scheduler.flush_all()
    extract_batches = 0
    for _ in range(256):
        processed = memory._worker.process_pending()
        extract_batches += processed
        if processed == 0:
            break

    embedded_total = 0
    embedding_errors = 0
    digests_updated = 0
    from agent.core.memory.memory_consolidator import MemoryDigestConsolidator

    for step in memory._worker._maintenance:
        if isinstance(step, MemoryEmbeddingWorker):
            for _ in range(512):
                res = step.run_once(scope=scope)
                embedded_total += res.embedded
                embedding_errors += res.errors
                if res.embedded == 0:
                    break
        elif isinstance(step, MemoryDigestConsolidator):
            res = step.run_once(scope=scope)
            digests_updated += res.updated
    return {
        "extract_batches_processed": extract_batches,
        "cards_embedded_now": embedded_total,
        "embedding_errors": embedding_errors,
        "digests_updated": digests_updated,
    }


def _extract_dia_ids_from_card(card) -> tuple[str, ...]:
    dia_ids: list[str] = []
    for ref in getattr(card, "source_refs", ()):
        if getattr(ref, "source_type", None) == "message":
            sid = str(getattr(ref, "source_id", ""))
            if sid.startswith("dia:"):
                dia_ids.append(sid[4:])
    return tuple(dict.fromkeys(dia_ids))


def collect_ingestion_stats(
    storage: RuntimeStorage,
    memory: Memory,
    scope: IdentityScope,
    *,
    gold_evidence_dia_ids: set[str] | None = None,
    ingestion_wall_seconds: float = 0.0,
    from_cache: bool = False,
) -> dict[str, Any]:
    """Inspect real SQLite tables to compute Dimension 1 (Ingestion & Storage) diagnostics."""
    with storage.db.read() as conn:
        total_sessions = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE scope_key=?", (scope.storage_key,)
        ).fetchone()[0]
        total_turns = conn.execute(
            "SELECT COUNT(*) FROM turns t JOIN sessions s USING(session_id) WHERE s.scope_key=?",
            (scope.storage_key,),
        ).fetchone()[0]
        total_user_msgs = conn.execute(
            "SELECT COUNT(*) FROM messages m JOIN sessions s USING(session_id) "
            "WHERE s.scope_key=? AND m.role='user'",
            (scope.storage_key,),
        ).fetchone()[0]
        job_rows = conn.execute(
            "SELECT status, COUNT(*) FROM memory_jobs WHERE scope_key=? AND job_type='extract' GROUP BY status",
            (scope.storage_key,),
        ).fetchall()
        trace_rows = conn.execute(
            "SELECT run_json FROM memory_runs WHERE scope_key=?",
            (scope.storage_key,),
        ).fetchall()
        cards = query_user_memories(conn, "scope_key=?", (scope.storage_key,))

    job_status_counts = {str(status): int(cnt) for status, cnt in job_rows}
    active_cards = [c for c in cards if c.status.value == "active"]
    disabled_cards = [c for c in cards if c.status.value != "active"]
    cards_by_kind = Counter(c.kind.value for c in active_cards)

    emb_model = getattr(memory._retriever._embedding, "model", None)
    embedded_cards = 0
    emb_dim = None
    if emb_model:
        for c in active_cards:
            vec = cached_embedding(c, emb_model)
            if vec is not None:
                embedded_cards += 1
                emb_dim = len(vec)
    else:
        for c in active_cards:
            if isinstance(c.embedding, dict) and c.embedding.get("vector"):
                embedded_cards += 1
                emb_dim = len(c.embedding["vector"])
                emb_model = c.embedding.get("model")

    unique_msg_refs: set[str] = set()
    extracted_dia_ids: set[str] = set()
    total_card_chars = 0
    total_revisions = 0
    updated_cards = 0
    for c in active_cards:
        total_revisions += c.revision
        if c.revision > 1:
            updated_cards += 1
        content = str(c.payload.get("content") or c.payload.get("action") or "")
        total_card_chars += len(content)
        for ref in c.source_refs:
            if ref.source_type == "message":
                unique_msg_refs.add(ref.source_id)
                if ref.source_id.startswith("dia:"):
                    extracted_dia_ids.add(ref.source_id[4:])

    # Extract LLM token usage recorded in EthBot's memory_runs provider.request steps
    extract_tokens_in = 0
    extract_tokens_out = 0
    for (raw_json,) in trace_rows:
        try:
            run_data = json.loads(raw_json)
            if run_data.get("name") == "embedding.request":
                continue
            for step in run_data.get("steps", []):
                if step.get("name") == "provider.request":
                    usage = (step.get("outputs") or {}).get("usage") or {}
                    extract_tokens_in += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                    extract_tokens_out += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        except Exception:
            continue

    stats: dict[str, Any] = {
        "from_cache": from_cache,
        "ingestion_wall_seconds": round(ingestion_wall_seconds, 3),
        "total_sessions": int(total_sessions),
        "total_turns_ingested": int(total_turns),
        "total_user_messages": int(total_user_msgs),
        "extract_jobs_total": sum(job_status_counts.values()),
        "extract_jobs_by_status": job_status_counts,
        "active_cards_total": len(active_cards),
        "disabled_cards_total": len(disabled_cards),
        "cards_by_kind": dict(cards_by_kind),
        "cards_updated_gt1_rev": updated_cards,
        "avg_card_revision": round(total_revisions / len(active_cards), 3) if active_cards else 0.0,
        "avg_card_chars": round(total_card_chars / len(active_cards), 1) if active_cards else 0.0,
        "cards_with_embeddings": embedded_cards,
        "embedding_coverage_rate": round(embedded_cards / len(active_cards), 4) if active_cards else 0.0,
        "embedding_model": emb_model,
        "embedding_dimensions": emb_dim,
        "unique_source_messages_referenced": len(unique_msg_refs),
        "source_message_coverage_rate": round(len(unique_msg_refs) / total_user_msgs, 4) if total_user_msgs else 0.0,
        "extraction_tokens_in": extract_tokens_in,
        "extraction_tokens_out": extract_tokens_out,
    }
    if gold_evidence_dia_ids is not None:
        non_empty_gold = {d for d in gold_evidence_dia_ids if d}
        hit_gold = non_empty_gold & extracted_dia_ids
        stats["gold_evidence_dia_ids_total"] = len(non_empty_gold)
        stats["gold_evidence_dia_ids_extracted"] = len(hit_gold)
        stats["ingestion_evidence_recall"] = (
            round(len(hit_gold) / len(non_empty_gold), 4) if non_empty_gold else None
        )
    return stats


def instrument_8stage_recall(
    storage: RuntimeStorage,
    memory: Memory,
    scope: IdentityScope,
    *,
    session_id: str,
    query: str,
    gold_evidence_dia_ids: tuple[str, ...] = (),
    gold_answer_text: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run REAL `memory.freeze()` and extract complete 8-Stage Memory Recall diagnostics."""
    t0 = time.perf_counter()
    snapshot = memory.freeze(scope, session_id=session_id, query=query, persist=False)
    freeze_ms = (time.perf_counter() - t0) * 1000.0

    # Inspect all cards in scope for Stage 2 & provenance mapping
    with storage.db.read() as conn:
        all_cards = query_user_memories(
            conn, "scope_key=? AND status IN ('active','disabled')", (scope.storage_key,)
        )
    card_by_id = {c.card_id: c for c in all_cards}
    card_dia_map = {c.card_id: _extract_dia_ids_from_card(c) for c in all_cards}
    active_cards = [c for c in all_cards if c.status.value == "active"]

    # Parse real trace steps recorded inside snapshot.trace_steps
    recall_step = next((s for s in snapshot.trace_steps if s.name == "memory.recall"), None)
    recall_outputs = dict(recall_step.outputs) if recall_step is not None else {}
    terms = list(recall_outputs.get("terms") or _terms(query, config=memory._retriever.config))
    candidates: list[dict[str, Any]] = list(recall_outputs.get("candidates") or [])
    episode_candidates: list[dict[str, Any]] = list(recall_outputs.get("episode_candidates") or [])
    raw_stage6: dict[str, Any] = dict(recall_outputs.get("stage6") or {})

    def _dia_from_msg_id(mid: str) -> tuple[str, ...]:
        s = str(mid or "")
        if s.startswith("message:"):
            s = s[8:]
        if s.startswith("dia:"):
            return (s[4:],)
        return ()

    def _dia_from_ep_cand(cand: dict[str, Any]) -> tuple[str, ...]:
        out: list[str] = []
        for mid in (cand.get("user_message_id"), *(cand.get("source_message_ids") or ())):
            for d in _dia_from_msg_id(str(mid or "")):
                if d not in out:
                    out.append(d)
        return tuple(out)

    # Stage 1: Query Analysis
    temporal_cues = sorted({m.group(0).lower() for m in _TEMPORAL_CUE_RE.finditer(query)})
    matched_subjects = sorted(
        {
            str(c.payload.get("subject"))
            for c in active_cards
            if c.payload.get("subject") and _entity_match(c, query)
        }
    )
    stage1 = {
        "query_chars": len(query),
        "terms_count": len(terms),
        "terms": terms[:20],
        "temporal_cues": temporal_cues,
        "has_temporal_cue": bool(temporal_cues),
        "entity_cues": matched_subjects,
        "freeze_latency_ms": round(freeze_ms, 2),
    }

    # Stage 2: Scope & Entity/Subject Filter
    from agent.core.memory.memory_bm25 import _card_subject_allowed

    pinned_ids = {e.card_id for e in snapshot.pinned_preferences if e.card_id}
    eligible_active = [c for c in active_cards if c.card_id not in pinned_ids]
    req_set = set(matched_subjects)
    surviving = [c for c in eligible_active if _card_subject_allowed(c, req_set)]
    stage2 = {
        "total_cards_in_scope": len(all_cards),
        "active_cards_in_scope": len(active_cards),
        "pinned_excluded_count": len(pinned_ids),
        "eligible_active_cards": len(eligible_active),
        "matched_entity_subjects": matched_subjects,
        "cards_surviving_subject_filter": len(surviving),
        "excluded_by_subject_filter": len(eligible_active) - len(surviving),
    }

    # Stage 3: BM25 Lexical Retrieval (L1 + L0)
    bm25_hits = sorted(
        (c for c in candidates if c.get("bm25_rank") is not None),
        key=lambda c: int(c["bm25_rank"]),
    )
    ep_bm25_hits = sorted(
        (c for c in episode_candidates if c.get("bm25_rank") is not None),
        key=lambda c: int(c["bm25_rank"]),
    )
    bm25_scores = [float(c["bm25_score"]) for c in (*bm25_hits, *ep_bm25_hits)]
    bm25_merged = sorted(
        [
            (float(c["bm25_score"]), card_dia_map.get(c["card_id"], ()))
            for c in bm25_hits
        ]
        + [
            (float(c["bm25_score"]), _dia_from_ep_cand(c))
            for c in ep_bm25_hits
        ],
        key=lambda x: -x[0],
    )
    bm25_evs = [ev for _, ev in bm25_merged]
    stage3 = {
        "bm25_candidate_count": len(bm25_hits) + len(ep_bm25_hits),
        "l1_bm25_candidate_count": len(bm25_hits),
        "l0_bm25_candidate_count": len(ep_bm25_hits),
        "bm25_score_min": round(min(bm25_scores), 4) if bm25_scores else None,
        "bm25_score_max": round(max(bm25_scores), 4) if bm25_scores else None,
        "bm25_top5_card_ids": [c["card_id"] for c in bm25_hits[:5]],
        "bm25_recall_at_5": recall_at_k(bm25_evs, gold_evidence_dia_ids, 5),
        "bm25_recall_at_10": recall_at_k(bm25_evs, gold_evidence_dia_ids, 10),
    }

    # Stage 4: Vector Semantic Retrieval (L1 + L0)
    emb_client = memory._retriever._embedding
    emb_model = getattr(emb_client, "model", None) if emb_client is not None else None
    cached_vec_count = (
        sum(1 for c in eligible_active if emb_model and cached_embedding(c, emb_model) is not None)
        if emb_model
        else 0
    )
    vec_hits = sorted(
        (c for c in candidates if c.get("vector_rank") is not None),
        key=lambda c: int(c["vector_rank"]),
    )
    ep_vec_hits = sorted(
        (c for c in episode_candidates if c.get("vector_rank") is not None),
        key=lambda c: int(c["vector_rank"]),
    )
    vec_scored = [
        float(c["vector_score"])
        for c in (*candidates, *episode_candidates)
        if c.get("vector_score") is not None
    ]
    below_thresh = sum(1 for c in candidates if c.get("exclusion_reason") == "vector_below_threshold")
    vec_merged = sorted(
        [(float(c["vector_score"]), card_dia_map.get(c["card_id"], ())) for c in vec_hits]
        + [(float(c["vector_score"]), _dia_from_ep_cand(c)) for c in ep_vec_hits],
        key=lambda x: -x[0],
    )
    vec_evs = [ev for _, ev in vec_merged]
    stage4 = {
        "vector_active": emb_client is not None,
        "embedding_model": emb_model,
        "cached_embeddings_eligible": cached_vec_count,
        "embedding_coverage_rate": round(cached_vec_count / len(eligible_active), 4) if eligible_active else 0.0,
        "raw_vector_scored_count": len(vec_scored),
        "vector_above_threshold_count": len(vec_hits) + len(ep_vec_hits),
        "l1_vector_above_threshold_count": len(vec_hits),
        "l0_vector_above_threshold_count": len(ep_vec_hits),
        "vector_below_threshold_count": below_thresh,
        "vector_score_min": round(min(vec_scored), 4) if vec_scored else None,
        "vector_score_max": round(max(vec_scored), 4) if vec_scored else None,
        "vector_top5_card_ids": [c["card_id"] for c in vec_hits[:5]],
        "vector_recall_at_5": recall_at_k(vec_evs, gold_evidence_dia_ids, 5),
        "vector_recall_at_10": recall_at_k(vec_evs, gold_evidence_dia_ids, 10),
    }

    # Stage 5: Hybrid Fusion (RRF) across L1 + L0
    mode_counts = Counter(str(c.get("retrieval_mode", "none")) for c in (*candidates, *episode_candidates))
    fused_ranked = sorted(
        (c for c in candidates if c.get("rank") is not None),
        key=lambda c: int(c["rank"]),
    )
    ep_ranked = sorted(
        (c for c in episode_candidates if c.get("rank") is not None),
        key=lambda c: int(c["rank"]),
    )
    fused_merged = sorted(
        [(float(c.get("base_score", 0.0)), card_dia_map.get(c["card_id"], ())) for c in candidates if c.get("base_score", 0.0) > 0.0]
        + [(float(c.get("base_score", 0.0)), _dia_from_ep_cand(c)) for c in episode_candidates if c.get("base_score", 0.0) > 0.0],
        key=lambda x: -x[0],
    )
    fused_evs = [ev for _, ev in fused_merged]
    stage5 = {
        "rrf_active": (len(vec_hits) + len(ep_vec_hits)) > 0,
        "mode_counts": dict(mode_counts),
        "fused_candidate_count": len(fused_merged),
        "fused_recall_at_5": recall_at_k(fused_evs, gold_evidence_dia_ids, 5),
        "fused_recall_at_10": recall_at_k(fused_evs, gold_evidence_dia_ids, 10),
    }

    # Stage 6: Graph Expansion / Reranker / Provenance Dedup
    stage6 = {
        "enabled": bool(raw_stage6.get("enabled", False)),
        "mode": str(raw_stage6.get("mode", "baseline_passthrough")),
        "input_candidates": int(raw_stage6.get("input_candidates", len(fused_merged))),
        "output_candidates": int(raw_stage6.get("output_candidates", len(fused_merged))),
        "rerank_changes": int(raw_stage6.get("rerank_changes", 0)),
    }

    # Stage 7: Utility & Temporal Ranking + Final Top-K Selection (L1 + L0 combined by score)
    maturity_boosted = sum(1 for c in fused_ranked if float(c.get("maturity_multiplier", 1.0)) != 1.0)
    unused_penalized = sum(1 for c in fused_ranked if float(c.get("unused_multiplier", 1.0)) != 1.0)
    limit_truncated = sum(
        1 for c in (*candidates, *episode_candidates) if c.get("exclusion_reason") in {"limit", "char_budget"}
    )
    final_scored_evs = sorted(
        [(float(c.get("score", 0.0)), card_dia_map.get(c["card_id"], ())) for c in fused_ranked]
        + [(float(c.get("score", 0.0)), _dia_from_ep_cand(c)) for c in ep_ranked],
        key=lambda x: -x[0],
    )
    final_evs = [ev for _, ev in final_scored_evs]
    pinned_evs = [card_dia_map.get(e.card_id, ()) for e in snapshot.pinned_preferences if e.card_id]
    combined_evs = [*final_evs, *pinned_evs]
    stage7 = {
        "experience_limit": memory._context._experience_limit,
        "maturity_boosted_count": maturity_boosted,
        "unused_penalized_count": unused_penalized,
        "ranked_candidates_total": len(fused_ranked) + len(ep_ranked),
        "selected_count": len(snapshot.experience_entries),
        "limit_truncated_count": limit_truncated,
        "top3_card_ids": [c["card_id"] for c in fused_ranked[:3]],
        "top5_card_ids": [c["card_id"] for c in fused_ranked[:5]],
        "top10_card_ids": [c["card_id"] for c in fused_ranked[:10]],
        "recall_at_3": recall_at_k(combined_evs, gold_evidence_dia_ids, 3),
        "recall_at_5": recall_at_k(combined_evs, gold_evidence_dia_ids, 5),
        "recall_at_10": recall_at_k(combined_evs, gold_evidence_dia_ids, 10),
        "hit_at_3": hit_at_k(combined_evs, gold_evidence_dia_ids, 3),
        "hit_at_5": hit_at_k(combined_evs, gold_evidence_dia_ids, 5),
        "hit_at_10": hit_at_k(combined_evs, gold_evidence_dia_ids, 10),
        "mrr": mrr_at_k(combined_evs, gold_evidence_dia_ids),
        "ndcg_at_5": ndcg_at_k(combined_evs, gold_evidence_dia_ids, 5),
        "ndcg_at_10": ndcg_at_k(combined_evs, gold_evidence_dia_ids, 10),
    }

    # Stage 8: Context Assembly (exact rendered blocks injected into the LLM prompt)
    rendered_manual = snapshot.render_manual()
    rendered_experience = snapshot.render_experience() or ""
    recalled_facts = [
        e for e in snapshot.experience_entries if e.kind not in {"reusable_experience", "episode"}
    ]
    recalled_experiences = [e for e in snapshot.experience_entries if e.kind == "reusable_experience"]
    recalled_episodes = [e for e in snapshot.experience_entries if e.kind == "episode"]
    total_injected_chars = len(rendered_manual) + len(rendered_experience)

    injected_card_ids = [
        e.card_id for e in (*snapshot.pinned_preferences, *snapshot.experience_entries) if e.card_id
    ]
    injected_dia_ids: set[str] = set()
    for cid in injected_card_ids:
        injected_dia_ids.update(card_dia_map.get(cid, ()))
    for e in recalled_episodes:
        injected_dia_ids.update(_dia_from_msg_id(e.reference))

    evidence_in_context = None
    evidence_coverage_in_context = None
    if gold_evidence_dia_ids:
        gold_set = set(gold_evidence_dia_ids)
        covered = gold_set & injected_dia_ids
        evidence_in_context = len(covered) > 0
        evidence_coverage_in_context = round(len(covered) / len(gold_set), 4)

    gold_lexical_in_context = None
    if gold_answer_text:
        combined_ctx = (rendered_manual + "\n" + rendered_experience).lower()
        gold_lexical_in_context = gold_answer_text.strip().lower() in combined_ctx

    digest_text = getattr(snapshot, "digest", None) or ""
    stage8 = {
        "pinned_preferences_count": len(snapshot.pinned_preferences),
        "has_l2_digest": bool(digest_text.strip()),
        "l2_digest_chars": len(digest_text),
        "recalled_facts_count": len(recalled_facts),
        "recalled_experiences_count": len(recalled_experiences),
        "recalled_episodes_count": len(recalled_episodes),
        "rendered_manual_chars": len(rendered_manual),
        "rendered_experience_chars": len(rendered_experience),
        "total_injected_chars": total_injected_chars,
        "approx_injected_tokens": round(total_injected_chars / 4.0, 1),
        "injected_card_ids": injected_card_ids,
        "injected_dia_ids": sorted(injected_dia_ids),
        "evidence_in_final_context": evidence_in_context,
        "evidence_coverage_in_final_context": evidence_coverage_in_context,
        "gold_lexical_in_final_context": gold_lexical_in_context,
    }

    # Determine whether gold evidence existed in L1 cards and/or L0 episodes
    all_extracted_dias: set[str] = set()
    for c in active_cards:
        all_extracted_dias.update(card_dia_map.get(c.card_id, ()))
    l1_evidence_in_db = bool(set(gold_evidence_dia_ids) & all_extracted_dias) if gold_evidence_dia_ids else None

    all_ep_dias: set[str] = set()
    if gold_evidence_dia_ids:
        with storage.db.read() as conn:
            ep_rows = conn.execute(
                "SELECT user_message_id FROM memory_episodes WHERE scope_key=?",
                (scope.storage_key,),
            ).fetchall()
        for (mid,) in ep_rows:
            all_ep_dias.update(_dia_from_msg_id(mid))
    evidence_in_db = (
        bool(set(gold_evidence_dia_ids) & (all_extracted_dias | all_ep_dias))
        if gold_evidence_dia_ids
        else None
    )

    stages = {
        "stage1_query_analysis": stage1,
        "stage2_scope_entity_filter": stage2,
        "stage3_bm25_lexical": stage3,
        "stage4_vector_semantic": stage4,
        "stage5_hybrid_fusion": stage5,
        "stage6_graph_or_rerank": stage6,
        "stage7_utility_temporal_rank": stage7,
        "stage8_context_assembly": stage8,
        "evidence_in_db": evidence_in_db,
        "l1_evidence_in_db": l1_evidence_in_db,
        "injected_preview": [
            {
                "card_id": e.card_id,
                "reference": e.reference,
                "kind": e.kind,
                "match_reason": e.match_reason,
                "content": e.content[:220],
            }
            for e in (*snapshot.pinned_preferences, *snapshot.experience_entries)
        ],
    }
    return snapshot, stages


def _build_answer_messages(
    *,
    system_base: str,
    user_prompt: str,
    snapshot: Any | None,
) -> list[dict[str, str]]:
    if snapshot is None:
        return [
            {"role": "system", "content": system_base},
            {"role": "user", "content": user_prompt},
        ]
    manual_block = snapshot.render_manual()
    exp_block = snapshot.render_experience()
    system_content = system_base + "\n\n" + manual_block
    user_content = f"{exp_block}\n\n{user_prompt}" if exp_block else user_prompt
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def _ingest_personamem_range(
    storage: RuntimeStorage,
    scope: IdentityScope,
    *,
    persona_id: str,
    shared_context_id: str,
    messages: tuple[PersonaMemMessage, ...],
    start_idx: int,
    end_idx: int,
    session_counter: list[int],
    clock_ms: list[int],
) -> int:
    """Ingest PersonaMem slice `messages[start_idx:end_idx]` into EthBot sessions/turns.

    System preamble messages mark session boundaries ONLY and are NOT ingested as user turns
    (preventing ground-truth persona bio leakage).
    """
    ingested_turns = 0
    idx = start_idx
    ctx_short = shared_context_id[:8]
    while idx < end_idx:
        msg = messages[idx]
        if msg.role == "system":
            session_counter[0] += 1
            idx += 1
            continue
        if msg.role == "user":
            if session_counter[0] == 0:
                session_counter[0] = 1
            session_key = f"pm:{persona_id}:{ctx_short}:s{session_counter[0]}"
            session = storage.sessions.get_or_create(session_key, scope=scope, channel="eval")
            turn_id = f"pm-{persona_id}-{ctx_short}-m{msg.index}"
            clock_ms[0] += 1000
            user_ts = clock_ms[0]
            user_msg = session.add_message(
                Message(
                    message_id=f"pm:{ctx_short}:m{msg.index}",
                    role="user",
                    content_text=msg.clean_content,
                    turn_id=turn_id,
                    created_at=user_ts,
                )
            )
            idx += 1
            # Attach immediately following assistant message(s) before next user/system/end_idx
            while idx < end_idx and messages[idx].role == "assistant":
                asst = messages[idx]
                clock_ms[0] += 500
                session.add_message(
                    Message(
                        message_id=f"pm:{ctx_short}:m{asst.index}",
                        role="assistant",
                        content_text=asst.clean_content,
                        turn_id=turn_id,
                        created_at=clock_ms[0],
                        status="completed",
                    )
                )
                idx += 1
            turn = TurnRecord(
                turn_id=turn_id,
                session_id=session.session_id,
                user_message_id=user_msg.message_id,
                started_at=user_ts,
                finished_at=clock_ms[0] + 100,
                status="completed",
            )
            storage.sessions.commit_turn(session, turn, scope=scope)
            ingested_turns += 1
        else:
            # Leading orphan assistant message (rare) — skip cleanly
            idx += 1
    return ingested_turns


class EthBotMemoryHarness:
    """Orchestrates real EthBot ingestion, 8-stage recall instrumentation, and answer evaluation."""

    def __init__(
        self,
        config: EvalBackendConfig | None = None,
        *,
        model_factory=None,
        embedding_override=None,
    ):
        self.config = config or EvalBackendConfig()
        self._model_factory = model_factory
        self._embedding_override = embedding_override
        self._backend_info = (
            {
                "llm_provider": "custom_factory",
                "llm_base_url": self.config.base_url,
                "llm_model": self.config.model_name,
                "llm_key_present": True,
                "embeddings_enabled_requested": self.config.enable_embeddings,
                "embedding_base_url": self.config.embedding_base_url,
                "embedding_model": getattr(embedding_override, "model", self.config.embedding_model),
                "embedding_key_present": embedding_override is not None,
            }
            if model_factory is not None
            else configure_backend_env(self.config)
        )
        self.ingestion_config_hash = compute_ingestion_config_hash(self.config)

    @property
    def backend_info(self) -> dict[str, Any]:
        return dict(self._backend_info)

    def _make_model(self):
        if self._model_factory is not None:
            return self._model_factory()
        return build_deepseek_model(
            self.config.model_name,
            base_url=self._backend_info.get("llm_base_url"),
        )

    def evaluate_personamem(
        self,
        bundles: list[PersonaMemBundle],
        *,
        slice_id: str,
        use_memory: bool = True,
    ) -> dict[str, Any]:
        """Run PersonaMem-v1 evaluation with strict ascending end_index incremental ingestion."""
        started = time.perf_counter()
        results_lock = threading.Lock()
        all_items: list[dict[str, Any]] = []
        persona_summaries: list[dict[str, Any]] = []

        def _run_persona(bundle: PersonaMemBundle) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            model = self._make_model()
            scope = IdentityScope(
                tenant_id="eval_personamem",
                user_id=f"persona_{bundle.persona_id}_{bundle.shared_context_id[:8]}",
            )
            checkpoints = sorted({q.end_index for q in bundle.questions})
            qs_by_end: dict[int, list] = {}
            for q in bundle.questions:
                qs_by_end.setdefault(q.end_index, []).append(q)

            cache_base = (
                self.config.cache_dir
                / "dbs"
                / "personamem"
                / f"{slice_id}_{self.ingestion_config_hash}"
                / f"persona_{bundle.persona_id}_{bundle.shared_context_id[:8]}"
            )

            persona_items: list[dict[str, Any]] = []
            final_ingestion_stats: dict[str, Any] = {}
            total_ingest_secs = 0.0
            used_cache_all = False

            with tempfile.TemporaryDirectory(prefix=f"ethbot_pm_{bundle.persona_id}_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                db_path = tmp_path / "ethbot.db"

                if use_memory:
                    all_cached = self.config.use_cache and all(
                        (cache_base / f"checkpoint_{end_idx}.db").exists() for end_idx in checkpoints
                    )
                    if all_cached:
                        used_cache_all = True
                        for end_idx in checkpoints:
                            cp_db = cache_base / f"checkpoint_{end_idx}.db"
                            cp_work = tmp_path / f"cp_{end_idx}"
                            cp_copy = cp_work / "ethbot.db"
                            _restore_sqlite(cp_db, cp_copy)
                            storage, memory = _open_ethbot_memory(
                                cp_copy,
                                cp_work,
                                model,
                                embedding_override=self._embedding_override,
                                disable_embeddings=not self.config.enable_embeddings,
                            )
                            for q in qs_by_end[end_idx]:
                                persona_items.append(
                                    self._answer_personamem_question(
                                        model,
                                        q,
                                        storage=storage,
                                        memory=memory,
                                        scope=scope,
                                        use_memory=True,
                                    )
                                )
                            if end_idx == checkpoints[-1]:
                                final_ingestion_stats = collect_ingestion_stats(
                                    storage, memory, scope, ingestion_wall_seconds=0.0, from_cache=True
                                )
                    else:
                        storage, memory = _open_ethbot_memory(
                            db_path,
                            tmp_path,
                            model,
                            embedding_override=self._embedding_override,
                            disable_embeddings=not self.config.enable_embeddings,
                        )
                        prev_end = 0
                        session_counter = [0]
                        clock_ms = [1_700_000_000_000]
                        for end_idx in checkpoints:
                            t_ing = time.perf_counter()
                            _ingest_personamem_range(
                                storage,
                                scope,
                                persona_id=bundle.persona_id,
                                shared_context_id=bundle.shared_context_id,
                                messages=bundle.messages,
                                start_idx=prev_end,
                                end_idx=end_idx,
                                session_counter=session_counter,
                                clock_ms=clock_ms,
                            )
                            _drain_memory_workers(storage, memory, scope=scope)
                            total_ingest_secs += time.perf_counter() - t_ing
                            prev_end = end_idx

                            if self.config.use_cache:
                                _backup_sqlite(db_path, cache_base / f"checkpoint_{end_idx}.db")

                            for q in qs_by_end[end_idx]:
                                persona_items.append(
                                    self._answer_personamem_question(
                                        model,
                                        q,
                                        storage=storage,
                                        memory=memory,
                                        scope=scope,
                                        use_memory=True,
                                    )
                                )
                        final_ingestion_stats = collect_ingestion_stats(
                            storage,
                            memory,
                            scope,
                            ingestion_wall_seconds=total_ingest_secs,
                            from_cache=False,
                        )
                else:
                    # No-memory baseline: exact same LLM, zero memory context
                    for q in bundle.questions:
                        persona_items.append(
                            self._answer_personamem_question(
                                model,
                                q,
                                storage=None,
                                memory=None,
                                scope=scope,
                                use_memory=False,
                            )
                        )

            summary = {
                "persona_id": bundle.persona_id,
                "shared_context_id": bundle.shared_context_id,
                "num_messages": len(bundle.messages),
                "has_system_preamble": bundle.system_preamble is not None,
                "system_preamble_policy": self.config.system_preamble_policy,
                "checkpoints": checkpoints,
                "num_questions": len(persona_items),
                "correct": sum(1 for item in persona_items if item["correct"]),
                "accuracy": round(
                    sum(1 for item in persona_items if item["correct"]) / len(persona_items), 4
                )
                if persona_items
                else 0.0,
                "from_cache": used_cache_all,
                "ingestion": final_ingestion_stats,
            }
            return summary, persona_items

        workers = max(1, min(self.config.max_workers, len(bundles)))
        if workers == 1:
            for b in bundles:
                s, items = _run_persona(b)
                persona_summaries.append(s)
                all_items.extend(items)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_run_persona, b): b.persona_id for b in bundles}
                for fut in as_completed(futs):
                    s, items = fut.result()
                    with results_lock:
                        persona_summaries.append(s)
                        all_items.extend(items)

        persona_summaries.sort(key=lambda x: (int(x["persona_id"]) if x["persona_id"].isdigit() else 10**9, x["shared_context_id"]))
        all_items.sort(key=lambda x: (int(x["persona_id"]) if x["persona_id"].isdigit() else 10**9, x["end_index"], x["question_id"]))

        wall_seconds = round(time.perf_counter() - started, 2)
        return self._aggregate_run_output(
            dataset="personamem_v1_32k",
            slice_id=slice_id,
            mode="ethbot_memory" if use_memory else "no_memory",
            wall_seconds=wall_seconds,
            group_key="question_type",
            items=all_items,
            unit_summaries=persona_summaries,
        )

    def _answer_personamem_question(
        self,
        model,
        q,
        *,
        storage: RuntimeStorage | None,
        memory: Memory | None,
        scope: IdentityScope,
        use_memory: bool,
    ) -> dict[str, Any]:
        recall_diag = None
        snapshot = None
        if use_memory and storage is not None and memory is not None:
            snapshot, recall_diag = instrument_8stage_recall(
                storage,
                memory,
                scope,
                session_id=f"eval:{q.question_id}",
                query=q.user_question,
            )

        user_prompt = format_personamem_prompt(q.user_question, q.options)
        messages = _build_answer_messages(
            system_base=_PERSONAMEM_SYSTEM_BASE,
            user_prompt=user_prompt,
            snapshot=snapshot,
        )
        t0 = time.perf_counter()
        resp = model.chat(
            messages,
            temperature=self.config.temperature,
            max_tokens=self.config.answer_max_tokens,
        )
        answer_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = getattr(resp, "text", "") or ""
        usage = dict(getattr(resp, "usage", None) or {})
        scored = score_personamem_mcq(raw_text, q.correct_answer)

        return {
            "question_id": q.question_id,
            "persona_id": q.persona_id,
            "shared_context_id": q.shared_context_id,
            "end_index": q.end_index,
            "question_type": q.question_type,
            "topic": q.topic,
            "query": q.user_question,
            "expected": scored["expected"],
            "predicted": scored["predicted"],
            "correct": scored["correct"],
            "parse_failed": scored["parse_failed"],
            "raw_response": raw_text[:800],
            "answer_latency_ms": round(answer_ms, 2),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "recall": recall_diag,
        }

    def evaluate_locomo(
        self,
        bundles: list[LoCoMoBundle],
        *,
        slice_id: str,
        use_memory: bool = True,
        run_llm_judge: bool = True,
    ) -> dict[str, Any]:
        """Run LoCoMo evaluation with real EthBot ingestion, 8-stage recall IR metrics, Token F1, and LLM Judge."""
        started = time.perf_counter()
        all_items: list[dict[str, Any]] = []
        conv_summaries: list[dict[str, Any]] = []

        for bundle in bundles:
            model = self._make_model()
            scope = IdentityScope(tenant_id="eval_locomo", user_id=f"locomo_{bundle.sample_id}")
            gold_all_dias = {d for q in bundle.questions for d in q.evidence_dia_ids}

            cache_db = (
                self.config.cache_dir
                / "dbs"
                / "locomo"
                / f"{slice_id}_{self.ingestion_config_hash}"
                / f"{bundle.sample_id}.db"
            )

            with tempfile.TemporaryDirectory(prefix=f"ethbot_locomo_{bundle.sample_id}_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                db_path = tmp_path / "ethbot.db"

                storage = None
                memory = None
                ingestion_stats: dict[str, Any] = {}
                from_cache = False

                if use_memory:
                    if self.config.use_cache and cache_db.exists():
                        _restore_sqlite(cache_db, db_path)
                        storage, memory = _open_ethbot_memory(
                            db_path,
                            tmp_path,
                            model,
                            embedding_override=self._embedding_override,
                            disable_embeddings=not self.config.enable_embeddings,
                        )
                        from_cache = True
                        ingestion_stats = collect_ingestion_stats(
                            storage,
                            memory,
                            scope,
                            gold_evidence_dia_ids=gold_all_dias,
                            ingestion_wall_seconds=0.0,
                            from_cache=True,
                        )
                    else:
                        storage, memory = _open_ethbot_memory(
                            db_path,
                            tmp_path,
                            model,
                            embedding_override=self._embedding_override,
                            disable_embeddings=not self.config.enable_embeddings,
                        )
                        t_ing = time.perf_counter()
                        for sess in bundle.sessions:
                            session = storage.sessions.get_or_create(
                                sess.session_key, scope=scope, channel="eval"
                            )
                            for utt in sess.utterances:
                                turn_id = f"locomo-{bundle.sample_id}-{utt.dia_id}"
                                user_msg = session.add_message(
                                    Message(
                                        message_id=f"dia:{utt.dia_id}",
                                        role="user",
                                        content_text=utt.formatted_text,
                                        turn_id=turn_id,
                                        created_at=utt.timestamp_ms,
                                    )
                                )
                                turn = TurnRecord(
                                    turn_id=turn_id,
                                    session_id=session.session_id,
                                    user_message_id=user_msg.message_id,
                                    started_at=utt.timestamp_ms,
                                    finished_at=utt.timestamp_ms + 100,
                                    status="completed",
                                )
                                storage.sessions.commit_turn(session, turn, scope=scope)
                        _drain_memory_workers(storage, memory, scope=scope)
                        ingest_secs = time.perf_counter() - t_ing
                        if self.config.use_cache:
                            _backup_sqlite(db_path, cache_db)
                        ingestion_stats = collect_ingestion_stats(
                            storage,
                            memory,
                            scope,
                            gold_evidence_dia_ids=gold_all_dias,
                            ingestion_wall_seconds=ingest_secs,
                            from_cache=False,
                        )

                # Answer questions (parallelize LLM calls safely while doing SQLite freeze cleanly)
                def _eval_one(q):
                    local_model = self._make_model() if self.config.max_workers > 1 else model
                    recall_diag = None
                    snapshot = None
                    if use_memory and storage is not None and memory is not None:
                        snapshot, recall_diag = instrument_8stage_recall(
                            storage,
                            memory,
                            scope,
                            session_id=f"eval:{q.question_id}",
                            query=q.question,
                            gold_evidence_dia_ids=q.evidence_dia_ids,
                            gold_answer_text=q.answer,
                        )
                    user_prompt = (
                        f"Conversation participants: {bundle.speaker_a} and {bundle.speaker_b}.\n"
                        f"Question: {q.question}\n"
                        "Answer concisely based on the remembered facts (include specific dates/names if known)."
                    )
                    messages = _build_answer_messages(
                        system_base=_LOCOMO_SYSTEM_BASE,
                        user_prompt=user_prompt,
                        snapshot=snapshot,
                    )
                    t0 = time.perf_counter()
                    resp = local_model.chat(
                        messages,
                        temperature=self.config.temperature,
                        max_tokens=256,
                    )
                    answer_ms = (time.perf_counter() - t0) * 1000.0
                    pred = (getattr(resp, "text", "") or "").strip()
                    usage = dict(getattr(resp, "usage", None) or {})
                    f1 = token_f1(pred, q.answer)

                    judge_res = None
                    if run_llm_judge:
                        judge_res = judge_locomo_answer(
                            local_model,
                            question=q.question,
                            ground_truth=q.answer,
                            prediction=pred,
                        )
                    correct = judge_res["correct"] if judge_res is not None else (f1 >= 0.5)
                    return {
                        "question_id": q.question_id,
                        "sample_id": q.sample_id,
                        "category": q.category,
                        "category_name": q.category_name,
                        "query": q.question,
                        "expected": q.answer,
                        "predicted": pred[:500],
                        "evidence_dia_ids": list(q.evidence_dia_ids),
                        "token_f1": round(f1, 4),
                        "judge_verdict": judge_res["verdict"] if judge_res else None,
                        "judge_reason": judge_res["reason"] if judge_res else None,
                        "correct": correct,
                        "answer_latency_ms": round(answer_ms, 2),
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "recall": recall_diag,
                    }

                conv_items: list[dict[str, Any]] = []
                workers = max(1, min(self.config.max_workers, len(bundle.questions)))
                if workers == 1:
                    for q in bundle.questions:
                        conv_items.append(_eval_one(q))
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(_eval_one, q) for q in bundle.questions]
                        for fut in as_completed(futs):
                            conv_items.append(fut.result())

                conv_items.sort(key=lambda x: x["question_id"])
                all_items.extend(conv_items)
                conv_summaries.append(
                    {
                        "sample_id": bundle.sample_id,
                        "num_sessions": len(bundle.sessions),
                        "num_utterances": sum(len(s.utterances) for s in bundle.sessions),
                        "num_questions": len(conv_items),
                        "correct": sum(1 for item in conv_items if item["correct"]),
                        "judge_accuracy": round(
                            sum(1 for item in conv_items if item["correct"]) / len(conv_items), 4
                        )
                        if conv_items
                        else 0.0,
                        "avg_token_f1": round(
                            sum(item["token_f1"] for item in conv_items) / len(conv_items), 4
                        )
                        if conv_items
                        else 0.0,
                        "from_cache": from_cache,
                        "ingestion": ingestion_stats,
                    }
                )

        wall_seconds = round(time.perf_counter() - started, 2)
        return self._aggregate_run_output(
            dataset="locomo",
            slice_id=slice_id,
            mode="ethbot_memory" if use_memory else "no_memory",
            wall_seconds=wall_seconds,
            group_key="category_name",
            items=all_items,
            unit_summaries=conv_summaries,
        )

    def _aggregate_run_output(
        self,
        *,
        dataset: str,
        slice_id: str,
        mode: str,
        wall_seconds: float,
        group_key: str,
        items: list[dict[str, Any]],
        unit_summaries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        total = len(items)
        correct = sum(1 for item in items if item["correct"])
        overall_acc = round(correct / total, 4) if total else 0.0

        by_group: dict[str, dict[str, Any]] = {}
        grouped_items: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            grouped_items.setdefault(str(item[group_key]), []).append(item)
        for gname, gitems in sorted(grouped_items.items()):
            g_correct = sum(1 for x in gitems if x["correct"])
            entry: dict[str, Any] = {
                "total": len(gitems),
                "correct": g_correct,
                "accuracy": round(g_correct / len(gitems), 4) if gitems else 0.0,
            }
            if "token_f1" in gitems[0]:
                entry["avg_token_f1"] = round(sum(x["token_f1"] for x in gitems) / len(gitems), 4)
            by_group[gname] = entry

        # Aggregate Dimension 1 (Ingestion) across units
        ingestion_agg = _aggregate_ingestion(unit_summaries)
        # Aggregate Dimension 2 (8-Stage Recall) across items
        recall_agg = _aggregate_8stage_recall(items)

        avg_f1 = (
            round(sum(x["token_f1"] for x in items) / total, 4)
            if total and "token_f1" in items[0]
            else None
        )
        parse_failures = sum(1 for x in items if x.get("parse_failed"))
        total_prompt_tokens = sum(int(x.get("prompt_tokens") or 0) for x in items)
        total_completion_tokens = sum(int(x.get("completion_tokens") or 0) for x in items)
        avg_answer_ms = round(sum(float(x.get("answer_latency_ms") or 0) for x in items) / total, 1) if total else 0.0

        # Collect top failure cases with diagnostic root-cause tags
        failures = []
        for item in items:
            if not item["correct"]:
                rc = _classify_failure_cause(item)
                failures.append(
                    {
                        "question_id": item["question_id"],
                        group_key: item[group_key],
                        "query": item["query"][:180],
                        "expected": item["expected"],
                        "predicted": item["predicted"],
                        "root_cause_tag": rc,
                        "judge_reason": item.get("judge_reason"),
                        "evidence_dia_ids": item.get("evidence_dia_ids"),
                        "evidence_in_db": (item.get("recall") or {}).get("evidence_in_db"),
                        "evidence_in_final_context": (
                            ((item.get("recall") or {}).get("stage8_context_assembly") or {}).get(
                                "evidence_in_final_context"
                            )
                        ),
                        "injected_cards": (item.get("recall") or {}).get("injected_preview", [])[:4],
                    }
                )

        failure_cause_counts = dict(Counter(f["root_cause_tag"] for f in failures))

        return {
            "dataset": dataset,
            "slice_id": slice_id,
            "mode": mode,
            "ingestion_config_hash": self.ingestion_config_hash,
            "backend": self.backend_info,
            "wall_seconds": wall_seconds,
            "final_answer": {
                "total_questions": total,
                "correct": correct,
                "accuracy": overall_acc,
                "avg_token_f1": avg_f1,
                "parse_failures": parse_failures,
                "by_group": by_group,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "avg_answer_latency_ms": avg_answer_ms,
                "failure_cause_counts": failure_cause_counts,
            },
            "ingestion": ingestion_agg,
            "recall_8stage": recall_agg,
            "units": unit_summaries,
            "top_failures": failures[:25],
            "items": items,
        }


def _classify_failure_cause(item: dict[str, Any]) -> str:
    if item.get("parse_failed"):
        return "answer_format_parse_fail"
    recall = item.get("recall")
    if not recall:
        return "no_memory_baseline"
    s2 = recall["stage2_scope_entity_filter"]
    s7 = recall["stage7_utility_temporal_rank"]
    s8 = recall["stage8_context_assembly"]
    if s2["active_cards_in_scope"] == 0:
        return "ingestion_zero_cards"
    ev_in_db = recall.get("evidence_in_db")
    ev_in_ctx = s8.get("evidence_in_final_context")
    if ev_in_db is False:
        return "ingestion_evidence_missed"
    if ev_in_db is True and ev_in_ctx is False:
        if (s7.get("hit_at_10") or 0) > 0 and (s7.get("hit_at_3") or 0) == 0:
            return "retrieval_limit_truncation"
        return "retrieval_ranking_miss"
    if s7["selected_count"] == 0 and s8["pinned_preferences_count"] == 0:
        return "retrieval_zero_hits"
    if s7["limit_truncated_count"] > 0 and ev_in_ctx is None:
        return "context_or_limit_or_reasoning"
    return "reasoning_or_missing_fact"


def _mean_non_null(values: list[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def _aggregate_ingestion(unit_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    ings = [u.get("ingestion") for u in unit_summaries if u.get("ingestion")]
    if not ings:
        return {}
    kinds: Counter[str] = Counter()
    job_statuses: Counter[str] = Counter()
    for ing in ings:
        kinds.update(ing.get("cards_by_kind") or {})
        job_statuses.update(ing.get("extract_jobs_by_status") or {})
    total_active = sum(int(i.get("active_cards_total", 0)) for i in ings)
    total_emb = sum(int(i.get("cards_with_embeddings", 0)) for i in ings)
    total_user_msgs = sum(int(i.get("total_user_messages", 0)) for i in ings)
    total_refs = sum(int(i.get("unique_source_messages_referenced", 0)) for i in ings)
    gold_total = sum(int(i.get("gold_evidence_dia_ids_total", 0)) for i in ings)
    gold_hit = sum(int(i.get("gold_evidence_dia_ids_extracted", 0)) for i in ings)
    agg = {
        "units_count": len(ings),
        "any_from_cache": any(i.get("from_cache") for i in ings),
        "total_ingestion_wall_seconds": round(sum(float(i.get("ingestion_wall_seconds", 0.0)) for i in ings), 2),
        "total_sessions": sum(int(i.get("total_sessions", 0)) for i in ings),
        "total_turns_ingested": sum(int(i.get("total_turns_ingested", 0)) for i in ings),
        "total_user_messages": total_user_msgs,
        "extract_jobs_total": sum(int(i.get("extract_jobs_total", 0)) for i in ings),
        "extract_jobs_by_status": dict(job_statuses),
        "active_cards_total": total_active,
        "disabled_cards_total": sum(int(i.get("disabled_cards_total", 0)) for i in ings),
        "cards_by_kind": dict(kinds),
        "cards_updated_gt1_rev": sum(int(i.get("cards_updated_gt1_rev", 0)) for i in ings),
        "avg_card_chars": _mean_non_null([i.get("avg_card_chars") for i in ings]),
        "cards_with_embeddings": total_emb,
        "embedding_coverage_rate": round(total_emb / total_active, 4) if total_active else 0.0,
        "embedding_model": next((i.get("embedding_model") for i in ings if i.get("embedding_model")), None),
        "embedding_dimensions": next((i.get("embedding_dimensions") for i in ings if i.get("embedding_dimensions")), None),
        "unique_source_messages_referenced": total_refs,
        "source_message_coverage_rate": round(total_refs / total_user_msgs, 4) if total_user_msgs else 0.0,
        "extraction_tokens_in": sum(int(i.get("extraction_tokens_in", 0)) for i in ings),
        "extraction_tokens_out": sum(int(i.get("extraction_tokens_out", 0)) for i in ings),
    }
    if gold_total > 0:
        agg["gold_evidence_dia_ids_total"] = gold_total
        agg["gold_evidence_dia_ids_extracted"] = gold_hit
        agg["ingestion_evidence_recall"] = round(gold_hit / gold_total, 4)
    return agg


def _aggregate_8stage_recall(items: list[dict[str, Any]]) -> dict[str, Any]:
    recalls = [x["recall"] for x in items if x.get("recall")]
    if not recalls:
        return {}
    mode_totals: Counter[str] = Counter()
    for r in recalls:
        mode_totals.update(r["stage5_hybrid_fusion"]["mode_counts"])

    return {
        "queries_measured": len(recalls),
        "stage1_query_analysis": {
            "avg_query_chars": _mean_non_null([r["stage1_query_analysis"]["query_chars"] for r in recalls]),
            "avg_terms_count": _mean_non_null([r["stage1_query_analysis"]["terms_count"] for r in recalls]),
            "temporal_cue_query_rate": _mean_non_null(
                [1.0 if r["stage1_query_analysis"]["has_temporal_cue"] else 0.0 for r in recalls]
            ),
            "avg_freeze_latency_ms": _mean_non_null([r["stage1_query_analysis"]["freeze_latency_ms"] for r in recalls]),
        },
        "stage2_scope_entity_filter": {
            "avg_active_cards_in_scope": _mean_non_null([r["stage2_scope_entity_filter"]["active_cards_in_scope"] for r in recalls]),
            "avg_pinned_excluded": _mean_non_null([r["stage2_scope_entity_filter"]["pinned_excluded_count"] for r in recalls]),
            "avg_surviving_subject_filter": _mean_non_null([r["stage2_scope_entity_filter"]["cards_surviving_subject_filter"] for r in recalls]),
            "avg_excluded_by_subject_filter": _mean_non_null([r["stage2_scope_entity_filter"]["excluded_by_subject_filter"] for r in recalls]),
        },
        "stage3_bm25_lexical": {
            "avg_bm25_candidates": _mean_non_null([r["stage3_bm25_lexical"]["bm25_candidate_count"] for r in recalls]),
            "zero_bm25_hit_rate": _mean_non_null(
                [1.0 if r["stage3_bm25_lexical"]["bm25_candidate_count"] == 0 else 0.0 for r in recalls]
            ),
            "avg_bm25_score_max": _mean_non_null([r["stage3_bm25_lexical"]["bm25_score_max"] for r in recalls]),
            "bm25_recall_at_5": _mean_non_null([r["stage3_bm25_lexical"]["bm25_recall_at_5"] for r in recalls]),
            "bm25_recall_at_10": _mean_non_null([r["stage3_bm25_lexical"]["bm25_recall_at_10"] for r in recalls]),
        },
        "stage4_vector_semantic": {
            "vector_active_rate": _mean_non_null(
                [1.0 if r["stage4_vector_semantic"]["vector_active"] else 0.0 for r in recalls]
            ),
            "avg_embedding_coverage_rate": _mean_non_null([r["stage4_vector_semantic"]["embedding_coverage_rate"] for r in recalls]),
            "avg_vector_above_threshold": _mean_non_null([r["stage4_vector_semantic"]["vector_above_threshold_count"] for r in recalls]),
            "avg_vector_below_threshold": _mean_non_null([r["stage4_vector_semantic"]["vector_below_threshold_count"] for r in recalls]),
            "avg_vector_score_max": _mean_non_null([r["stage4_vector_semantic"]["vector_score_max"] for r in recalls]),
            "vector_recall_at_5": _mean_non_null([r["stage4_vector_semantic"]["vector_recall_at_5"] for r in recalls]),
            "vector_recall_at_10": _mean_non_null([r["stage4_vector_semantic"]["vector_recall_at_10"] for r in recalls]),
        },
        "stage5_hybrid_fusion": {
            "rrf_active_rate": _mean_non_null(
                [1.0 if r["stage5_hybrid_fusion"]["rrf_active"] else 0.0 for r in recalls]
            ),
            "candidate_mode_totals": dict(mode_totals),
            "avg_fused_candidates": _mean_non_null([r["stage5_hybrid_fusion"]["fused_candidate_count"] for r in recalls]),
            "fused_recall_at_5": _mean_non_null([r["stage5_hybrid_fusion"]["fused_recall_at_5"] for r in recalls]),
            "fused_recall_at_10": _mean_non_null([r["stage5_hybrid_fusion"]["fused_recall_at_10"] for r in recalls]),
        },
        "stage6_graph_or_rerank": {
            "enabled": any(bool(r["stage6_graph_or_rerank"].get("enabled")) for r in recalls),
            "mode": next(
                (r["stage6_graph_or_rerank"].get("mode") for r in recalls if r["stage6_graph_or_rerank"].get("enabled")),
                recalls[0]["stage6_graph_or_rerank"].get("mode", "baseline_passthrough"),
            ),
            "avg_rerank_changes": _mean_non_null(
                [r["stage6_graph_or_rerank"].get("rerank_changes", 0) for r in recalls]
            ),
        },
        "stage7_utility_temporal_rank": {
            "experience_limit": recalls[0]["stage7_utility_temporal_rank"]["experience_limit"],
            "avg_selected_count": _mean_non_null([r["stage7_utility_temporal_rank"]["selected_count"] for r in recalls]),
            "avg_limit_truncated_count": _mean_non_null([r["stage7_utility_temporal_rank"]["limit_truncated_count"] for r in recalls]),
            "avg_maturity_boosted": _mean_non_null([r["stage7_utility_temporal_rank"]["maturity_boosted_count"] for r in recalls]),
            "avg_unused_penalized": _mean_non_null([r["stage7_utility_temporal_rank"]["unused_penalized_count"] for r in recalls]),
            "recall_at_3": _mean_non_null([r["stage7_utility_temporal_rank"]["recall_at_3"] for r in recalls]),
            "recall_at_5": _mean_non_null([r["stage7_utility_temporal_rank"]["recall_at_5"] for r in recalls]),
            "recall_at_10": _mean_non_null([r["stage7_utility_temporal_rank"]["recall_at_10"] for r in recalls]),
            "hit_at_3": _mean_non_null([r["stage7_utility_temporal_rank"]["hit_at_3"] for r in recalls]),
            "hit_at_5": _mean_non_null([r["stage7_utility_temporal_rank"]["hit_at_5"] for r in recalls]),
            "hit_at_10": _mean_non_null([r["stage7_utility_temporal_rank"]["hit_at_10"] for r in recalls]),
            "mrr": _mean_non_null([r["stage7_utility_temporal_rank"]["mrr"] for r in recalls]),
            "ndcg_at_5": _mean_non_null([r["stage7_utility_temporal_rank"]["ndcg_at_5"] for r in recalls]),
            "ndcg_at_10": _mean_non_null([r["stage7_utility_temporal_rank"]["ndcg_at_10"] for r in recalls]),
        },
        "stage8_context_assembly": {
            "avg_pinned_preferences": _mean_non_null([r["stage8_context_assembly"]["pinned_preferences_count"] for r in recalls]),
            "avg_recalled_facts": _mean_non_null([r["stage8_context_assembly"]["recalled_facts_count"] for r in recalls]),
            "avg_recalled_experiences": _mean_non_null([r["stage8_context_assembly"]["recalled_experiences_count"] for r in recalls]),
            "avg_recalled_episodes": _mean_non_null([r["stage8_context_assembly"].get("recalled_episodes_count", 0) for r in recalls]),
            "avg_total_injected_chars": _mean_non_null([r["stage8_context_assembly"]["total_injected_chars"] for r in recalls]),
            "avg_approx_injected_tokens": _mean_non_null([r["stage8_context_assembly"]["approx_injected_tokens"] for r in recalls]),
            "evidence_in_db_rate": _mean_non_null(
                [1.0 if r.get("evidence_in_db") else (0.0 if r.get("evidence_in_db") is False else None) for r in recalls]
            ),
            "l1_evidence_in_db_rate": _mean_non_null(
                [1.0 if r.get("l1_evidence_in_db") else (0.0 if r.get("l1_evidence_in_db") is False else None) for r in recalls]
            ),
            "evidence_in_final_context_rate": _mean_non_null(
                [
                    1.0 if r["stage8_context_assembly"]["evidence_in_final_context"] else (
                        0.0 if r["stage8_context_assembly"]["evidence_in_final_context"] is False else None
                    )
                    for r in recalls
                ]
            ),
            "evidence_coverage_in_final_context": _mean_non_null(
                [r["stage8_context_assembly"]["evidence_coverage_in_final_context"] for r in recalls]
            ),
            "gold_lexical_in_final_context_rate": _mean_non_null(
                [
                    1.0 if r["stage8_context_assembly"]["gold_lexical_in_final_context"] else (
                        0.0 if r["stage8_context_assembly"]["gold_lexical_in_final_context"] is False else None
                    )
                    for r in recalls
                ]
            ),
        },
    }
