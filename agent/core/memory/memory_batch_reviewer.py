"""程序核对当前请求可见片段；不要求模型复述真实 ID 或逐字引文。"""
from __future__ import annotations
import json
import re
from agent.types.memory.claim_evidence import MemoryEvidenceConfig
from agent.types.memory.extraction import MemoryReviewResult, MemoryValidationResult
from agent.types.memory.categories import UserCardKind
from agent.types.memory.scope import scope_of
from .memory_validator import MemoryValidator
from .experience_rendering import experience_content
from .memory_claim_evidence import (
    has_source_overlap,
    unsupported_anchors,
    explicit_source_exclusion,
    unconfirmed_capability_only,
)


class MemoryBatchReviewer:
    def __init__(
        self, extractor, *, validator=None, evidence_config=None
    ):
        self.evidence_config = evidence_config or MemoryEvidenceConfig()
        self._extractor, self._validator = extractor, validator or MemoryValidator()

    def review_batch(self, turns, sessions):
        batch = self._extractor.extract_batch(turns, sessions)
        users = {
            m.message_id: m
            for turn, session in zip(turns, sessions)
            for m in session.messages
            if m.message_id == turn.user_message_id
            and m.role == "user"
            and m.source_type != "system_injected"
        }
        tools = {
            t.tool_call_id: t
            for turn, session in zip(turns, sessions)
            for t in session.tool_calls
            if t.turn_id == turn.turn_id
            and not t.tool_name.startswith("memory_")
        }
        candidates = []
        for proposal in batch.proposals:
            codes = []
            for ref in proposal.source_refs:
                raw = (
                    users[ref.source_id].content_text
                    if ref.source_type == "message" and ref.source_id in users
                    else (
                        tools[ref.source_id].text
                        or tools[ref.source_id].error_text
                        or ""
                        if ref.source_type == "tool_call" and ref.source_id in tools
                        else None
                    )
                )
                if raw is None:
                    codes.append("untrusted_source")
                    continue
                parts = []
                for span in proposal.source_fragments:
                    if (
                        span["source_type"] != ref.source_type
                        or span["source_id"] != ref.source_id
                    ):
                        continue
                    source = (
                        json.dumps(
                            dict(tools[ref.source_id].arguments_json or {}),
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        if span.get("source_field") == "arguments"
                        and ref.source_id in tools
                        else raw
                    )
                    offset, length = span["offset"], span["length"]
                    if offset < 0 or length < 0 or offset + length > len(source):
                        codes.append("invalid_source_span")
                        continue
                    parts.append(source[offset : offset + length])
                if not parts or "\n".join(
                    dict.fromkeys(parts)
                ) != proposal.source_texts.get(ref.source_id):
                    codes.append("source_not_visible")
            support = "\n".join(
                (*proposal.source_texts.values(), proposal.support_text)
            )
            text = (
                experience_content(proposal.payload)
                if proposal.kind is UserCardKind.REUSABLE_EXPERIENCE
                and all(
                    k in proposal.payload
                    for k in ("applicability", "action", "outcome", "limitations")
                )
                else proposal.payload.get("content", "")
            )
            if not has_source_overlap(text, support, config=self.evidence_config):
                codes.append("claim_without_source_overlap")
            unsupported_nums = [
                word
                for word in unsupported_anchors(text, support, config=self.evidence_config)
                if re.fullmatch(r"\d+(?:\.\d+)*", word)
            ]
            if unsupported_nums:
                anchored_years = _turn_anchored_years(proposal, users, turns)
                remaining_nums = [
                    word
                    for word in unsupported_nums
                    if not _is_turn_anchored_calendar_number(word, text, anchored_years)
                ]
                if remaining_nums:
                    codes.append("unsupported_numeric_claim")
            if proposal.kind.value in (
                "profile",
                "stable_preference",
            ) and explicit_source_exclusion(support, config=self.evidence_config):
                codes.append("explicit_source_exclusion")
            if proposal.kind.value == "ongoing_fact" and unconfirmed_capability_only(
                support
            , config=self.evidence_config):
                codes.append("unconfirmed_capability_only")
            validation = (
                MemoryValidationResult(
                    proposal_id=proposal.proposal_id,
                    accepted=False,
                    validation_codes=tuple(codes),
                )
                if codes
                else self._validator.validate(proposal, scope=scope_of(sessions[-1]))
            )
            candidates.append(proposal.model_copy(update=dict(accepted=validation.accepted,
                validation_codes=validation.validation_codes, user_item=validation.user_item)))
        return MemoryReviewResult(
            candidates=tuple(candidates),
            extraction_issues=batch.issues,
            skipped=batch.skipped,
            model_calls=batch.model_calls,
        )


_MIN_CALENDAR_TS_MS = 946_684_800_000  # 2000-01-01T00:00:00Z
_MONTH_NAME_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)


def _turn_anchored_years(proposal, users, turns) -> set[int]:
    from datetime import datetime, timezone

    msg_ids = {
        ref.source_id for ref in proposal.source_refs if ref.source_type == "message"
    }
    timestamps: list[int] = []
    for mid in msg_ids:
        msg = users.get(mid)
        if msg is not None and getattr(msg, "created_at", None):
            timestamps.append(int(msg.created_at))
    for turn in turns:
        if turn.user_message_id in msg_ids and getattr(turn, "started_at", None):
            timestamps.append(int(turn.started_at))
    years: set[int] = set()
    for ts in timestamps:
        ms = ts * 1000 if 946_684_800 <= ts < _MIN_CALENDAR_TS_MS else ts
        if ms >= _MIN_CALENDAR_TS_MS:
            year = datetime.fromtimestamp(ms / 1000.0, timezone.utc).year
            years.update((year - 1, year, year + 1))
    return years


def _is_turn_anchored_calendar_number(word: str, text: str, anchored_years: set[int]) -> bool:
    if not anchored_years or "." in word:
        return False
    try:
        value = int(word)
    except ValueError:
        return False
    if value in anchored_years:
        return True
    if not 1 <= value <= 31:
        return False
    escaped = re.escape(word)
    date_patterns = (
        rf"\b{escaped}(?:st|nd|rd|th)?\s+{_MONTH_NAME_PATTERN}\b",
        rf"\b{_MONTH_NAME_PATTERN}\s+{escaped}(?:st|nd|rd|th)?\b",
        rf"\b(?:19|20)\d{{2}}[-/]{escaped}(?:[-/]\d{{1,2}})?\b",
        rf"\b(?:19|20)\d{{2}}[-/]\d{{1,2}}[-/]{escaped}\b",
        rf"(?:19|20)\d{{2}}年\s*{escaped}月",
        rf"\d{{1,2}}月\s*{escaped}[日号]",
    )
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in date_patterns)

