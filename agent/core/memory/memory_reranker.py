"""HippoRAG 2 / MemR3 Stage 6 Lightweight Recognition-Memory Reranker.

Performs one fast, low-token listwise selection/reranking pass over the Top-K
hybrid + PPR L1/L0 candidate pool when a model is attached, with strict JSON
validation and graceful deterministic fallback when offline or on any error.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import re

from .memory_intent import QueryIntent

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"selected\"[^{}]*\}|\{.*?\}", re.DOTALL)
_SLOT_ID_RE = re.compile(r"\b([CE]\d+)\b")

_RERANK_SYSTEM_PROMPT = """You are a Stage 6 Recognition-Memory Filter & Reranker for a personal AI assistant.
Given a user's current message and candidate long-term memories (C* = L1 structured cards, E* = L0 verbatim past turns), select and rank up to {max_selected} most directly useful memory IDs from MOST relevant to LEAST relevant.

Selection Principles:
1. Direct Fact & Answer Precision: Strongly prioritize items that directly answer the user's question or directly connect to what the user just mentioned (exact names, book/song/band titles, items bought, dates, advice given, or prior user-shared facts).
2. Complete Multi-Facet Coverage: When the query asks about multiple activities, items, events, traits, or interests (e.g., "what activities", "what items", "what artists", "what do X like"), select items covering ALL distinct facets/entities rather than repeating one facet.
3. Preference Alignment & Evolution: Prioritize active preferences, preference changes with their concrete reasons, and prior tried/discussed activities relevant to the user's request or analogy.
4. Complementary L0 Verbatim Evidence: Keep L0 episodes (E*) when they contain specific titles, exact quotes, dates, lists, or advice missing from L1 cards.
5. Strict Grounding: Output ONLY valid IDs present in the candidate list.

Return strict JSON ONLY (no explanation): {{"selected": ["C1", "E2", ...]}}"""


@dataclass(frozen=True)
class RerankCandidate:
    slot_id: str
    layer: str  # "L1" or "L0"
    key: str  # "card:<card_id>" or "ep:<episode_id>"
    kind: str
    tag: str
    text: str
    base_score: float


@dataclass(frozen=True)
class RerankResult:
    ordered_keys: tuple[str, ...] = ()
    used_llm: bool = False
    error: str | None = None


def _clean_snippet(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def _parse_selected_ids(raw: str, valid_map: dict[str, str], max_selected: int) -> tuple[str, ...]:
    text = (raw or "").strip()
    if not text:
        return ()
    # Strip markdown code fence if present
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()

    parsed_ids: list[str] = []
    # Attempt strict JSON parse first
    candidates_to_try = [text]
    m = _JSON_BLOCK_RE.search(text)
    if m and m.group(0) != text:
        candidates_to_try.append(m.group(0))

    for snippet in candidates_to_try:
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict) and isinstance(obj.get("selected"), list):
                parsed_ids = [str(x).strip() for x in obj["selected"] if isinstance(x, str)]
                break
            if isinstance(obj, list):
                parsed_ids = [str(x).strip() for x in obj if isinstance(x, str)]
                break
        except (ValueError, TypeError):
            continue

    # Last-resort slot ID extraction if model emitted mildly malformed JSON list
    if not parsed_ids:
        parsed_ids = _SLOT_ID_RE.findall(text)

    ordered_keys: list[str] = []
    seen: set[str] = set()
    for sid in parsed_ids:
        key = valid_map.get(sid)
        if key and key not in seen:
            seen.add(key)
            ordered_keys.append(key)
            if len(ordered_keys) >= max_selected:
                break
    return tuple(ordered_keys)


class MemoryRecognitionReranker:
    """Fast low-token Stage 6 recognition-memory listwise reranker with safe fallback."""

    def __init__(
        self,
        model,
        *,
        max_candidates: int = 28,
        max_selected: int = 14,
        max_tokens: int = 240,
        item_snippet_chars: int = 210,
    ) -> None:
        self._model = model
        self.max_candidates = max_candidates
        self.max_selected = max_selected
        self.max_tokens = max_tokens
        self.item_snippet_chars = item_snippet_chars

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        intent: QueryIntent | None = None,
        max_selected: int | None = None,
    ) -> RerankResult:
        if self._model is None or not query.strip() or not candidates:
            return RerankResult(ordered_keys=(), used_llm=False)

        pool = list(candidates[: self.max_candidates])
        valid_map = {c.slot_id: c.key for c in pool}
        select_cap = min(len(pool), max_selected or self.max_selected)

        intent_label = intent.primary_intent if intent is not None else "fact_recall"
        lines = [
            f"User Message: {_clean_snippet(query, 420)}",
            f"Detected Query Intent: {intent_label}",
            "Candidate Memories:",
        ]
        for c in pool:
            tag_part = f" | {c.tag}" if c.tag else ""
            lines.append(
                f"[{c.slot_id}] ({c.layer}:{c.kind}{tag_part}) {_clean_snippet(c.text, self.item_snippet_chars)}"
            )

        messages = [
            {
                "role": "system",
                "content": _RERANK_SYSTEM_PROMPT.format(max_selected=select_cap),
            },
            {"role": "user", "content": "\n".join(lines)},
        ]
        try:
            resp = self._model.chat(messages, temperature=0.0, max_tokens=self.max_tokens)
            raw = getattr(resp, "text", None)
            if raw is None and isinstance(resp, dict):
                raw = resp.get("text") or resp.get("content")
            ordered = _parse_selected_ids(raw or "", valid_map, select_cap)
            if not ordered:
                return RerankResult(ordered_keys=(), used_llm=False, error="empty_or_invalid_rerank")
            return RerankResult(ordered_keys=ordered, used_llm=True)
        except Exception as exc:
            logger.warning("Stage 6 识别记忆重排失败，已平滑回退确定性图排序：%s", exc)
            return RerankResult(ordered_keys=(), used_llm=False, error=f"{type(exc).__name__}: {exc}")
