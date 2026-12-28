"""L2 Consolidated Persona & Chronological Evolution Digest maintenance worker."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading

from agent.core.memory.experience_rendering import card_text, sanitize_memory_tags
from agent.core.storage.sqlite.memory_digests import (
    chronological_cards_for_digest,
    format_chronological_tag,
    put_memory_digest,
    read_memory_digest,
)
from agent.types.memory.validation import MemoryValidationConfig
from agent.types.prompt import PromptConfig

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_INFLIGHT: set[tuple[str, str]] = set()


@dataclass(frozen=True)
class DigestConsolidationResult:
    updated: int = 0
    skipped: int = 0
    errors: int = 0


class MemoryDigestConsolidator:
    """Incrementally synthesizes an L2 profile & chronological evolution digest per scope."""

    def __init__(
        self,
        storage,
        model,
        *,
        min_cards: int = 3,
        max_digest_chars: int = 3600,
        max_input_cards: int = 240,
        prompt_config: PromptConfig | None = None,
        validation_config: MemoryValidationConfig | None = None,
    ) -> None:
        self.storage = storage
        self._model = model
        self.min_cards = min_cards
        self.max_digest_chars = max_digest_chars
        self.max_input_cards = max_input_cards
        self.prompts = prompt_config or PromptConfig()
        self.validation = validation_config or MemoryValidationConfig()

    def run_once(self, scope=None) -> DigestConsolidationResult:
        if self._model is None:
            return DigestConsolidationResult(skipped=1)
        scope_keys = self._candidate_scopes(scope)
        if not scope_keys:
            return DigestConsolidationResult(skipped=1)

        updated = 0
        errors = 0
        for scope_key in scope_keys:
            key = (str(self.storage.db.path), scope_key)
            with _LOCK:
                if key in _INFLIGHT:
                    continue
                _INFLIGHT.add(key)
            try:
                status = self._consolidate_scope(scope_key)
                if status == "updated":
                    updated += 1
                elif status == "error":
                    errors += 1
            finally:
                with _LOCK:
                    _INFLIGHT.discard(key)
        return DigestConsolidationResult(updated=updated, errors=errors)

    def _candidate_scopes(self, scope) -> list[str]:
        if scope is not None:
            return [scope.storage_key]
        with self.storage.db.read() as conn:
            rows = conn.execute(
                "SELECT DISTINCT scope_key FROM memory_cards WHERE status='active' ORDER BY scope_key"
            ).fetchall()
        return [r[0] for r in rows]

    def _consolidate_scope(self, scope_key: str) -> str:
        with self.storage.db.read() as conn:
            ordered_cards, fingerprint = chronological_cards_for_digest(conn, scope_key)
            existing = read_memory_digest(conn, scope_key)

        active_count = sum(1 for _, _, c in ordered_cards if c.status.value == "active")
        if active_count < self.min_cards or not fingerprint:
            return "skipped"
        if existing is not None and existing.source_fingerprint == fingerprint:
            return "skipped"

        # Keep chronological order (if > max_input_cards, keep earliest + latest to preserve full arcs)
        selected_cards = ordered_cards
        if len(selected_cards) > self.max_input_cards:
            head = self.max_input_cards // 3
            tail = self.max_input_cards - head
            selected_cards = [*ordered_cards[:head], *ordered_cards[-tail:]]

        lines = [
            "Below are the chronologically ordered memory cards (earliest to latest). "
            "Synthesize the compact L2 Personal Profile, Chronological Preference Evolution Timeline, "
            "and Key Facts/Events/Activities Already Explored."
        ]
        if existing is not None and existing.content.strip():
            lines.append("\n## Previous L2 Digest (update & enrich with any new chronological facts/changes)")
            lines.append(existing.content.strip())
        lines.append("\n## Chronological Memory Cards (Earliest -> Latest)")
        for seq_idx, (order, ts_ms, card) in enumerate(selected_cards, 1):
            tag = format_chronological_tag(order, ts_ms) or f"#{seq_idx}"
            subject = card.payload.get("subject") or "user"
            status_mark = " [SUPERSEDED]" if card.status.value == "superseded" else ""
            text = " ".join(card_text(card).split())
            lines.append(f"- [{tag} | {card.kind.value} | {subject}{status_mark}] {text}")

        messages = [
            {"role": "system", "content": self.prompts.memory_digest_prompt},
            {"role": "user", "content": "\n".join(lines)},
        ]
        try:
            resp = self._model.chat(messages, temperature=0.0, max_tokens=1100)
            raw = getattr(resp, "text", None)
            if raw is None and isinstance(resp, dict):
                raw = resp.get("text") or resp.get("content")
            content = (raw or "").strip()
        except Exception as exc:
            logger.warning("L2 记忆摘要整合失败，已保留旧摘要：%s", exc)
            return "error"

        if len(content) < 40:
            return "skipped"
        if any(pat.search(content) for pat in self.validation.sensitive_patterns):
            logger.warning("L2 记忆摘要命中敏感模式，已跳过写入")
            return "skipped"
        content = sanitize_memory_tags(content)
        if len(content) > self.max_digest_chars:
            content = content[: self.max_digest_chars - 1].rstrip() + "…"

        with self.storage.db.write() as conn:
            put_memory_digest(
                conn,
                scope_key,
                content,
                source_card_count=active_count,
                source_fingerprint=fingerprint,
            )
        return "updated"
