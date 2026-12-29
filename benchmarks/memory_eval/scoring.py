"""Deterministic scorers, retrieval IR metrics, and LLM-as-a-Judge for PersonaMem-v1 & LoCoMo."""
from __future__ import annotations

from collections import Counter
import json
import math
import re
import string
from typing import Sequence

_FINAL_ANSWER_SPLIT_RE = re.compile(r"<final_answer>", re.IGNORECASE)
_PAREN_OPTION_RE = re.compile(r"\(([a-d])\)", re.IGNORECASE)
_BARE_OPTION_RE = re.compile(r"\b([a-d])\b", re.IGNORECASE)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def format_personamem_prompt(user_question: str, options: Sequence[str]) -> str:
    """Exact official PersonaMem-v1 MCQ prompt format."""
    options_block = "\n".join(options)
    return (
        f"{user_question}\n\n"
        "Find the most appropriate model response and give your final answer "
        "(a), (b), (c), or (d) after the special token <final_answer>.\n\n"
        f"{options_block}"
    )


def parse_personamem_mcq_answer(response_text: str) -> tuple[str | None, list[str]]:
    """Deterministic PersonaMem-v1 MCQ answer parser.

    Rules (matching PersonaMem official runner):
    1. If `<final_answer>` is present, inspect the tail after the last `<final_answer>`.
       Extract `\\(([a-d])\\)`; if none found, fallback to `\\b([a-d])\\b`.
       Valid iff extracted unique option set has size 1.
    2. Fallback if `<final_answer>` is absent (or yields no matches): inspect full response
       for `\\(([a-d])\\)`. Valid iff extracted unique option set has size 1.
    Returns `(normalized_option_or_None, unique_extracted_options)`.
    """
    text = (response_text or "").strip()
    if not text:
        return None, []

    parts = _FINAL_ANSWER_SPLIT_RE.split(text)
    if len(parts) > 1:
        tail = parts[-1].strip()
        paren_matches = sorted({m.lower() for m in _PAREN_OPTION_RE.findall(tail)})
        if paren_matches:
            if len(paren_matches) == 1:
                return f"({paren_matches[0]})", [f"({x})" for x in paren_matches]
            return None, [f"({x})" for x in paren_matches]
        bare_matches = sorted({m.lower() for m in _BARE_OPTION_RE.findall(tail)})
        if bare_matches:
            if len(bare_matches) == 1:
                return f"({bare_matches[0]})", [f"({x})" for x in bare_matches]
            return None, [f"({x})" for x in bare_matches]

    # Full-response singleton fallback
    full_paren = sorted({m.lower() for m in _PAREN_OPTION_RE.findall(text)})
    if len(full_paren) == 1:
        return f"({full_paren[0]})", [f"({full_paren[0]})"]
    return None, [f"({x})" for x in full_paren]


def score_personamem_mcq(response_text: str, correct_answer: str) -> dict:
    expected = correct_answer.strip().lower()
    if len(expected) == 1 and expected in "abcd":
        expected = f"({expected})"
    predicted, candidates = parse_personamem_mcq_answer(response_text)
    return {
        "predicted": predicted,
        "expected": expected,
        "extracted_candidates": candidates,
        "correct": predicted is not None and predicted == expected,
        "parse_failed": predicted is None,
    }


def normalize_answer_tokens(text: str) -> list[str]:
    lowered = (text or "").lower().translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", lowered)
    return [tok for tok in no_articles.split() if tok]


def token_f1(prediction: str, ground_truth: str) -> float:
    """Standard SQuAD / LoCoMo normalized Token F1."""
    pred_tokens = normalize_answer_tokens(prediction)
    gold_tokens = normalize_answer_tokens(ground_truth)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def recall_at_k(ranked_item_evidences: Sequence[Sequence[str]], gold_evidence: Sequence[str], k: int) -> float | None:
    """Fraction of gold evidence IDs covered by the top-k ranked items."""
    gold = set(gold_evidence)
    if not gold:
        return None
    covered: set[str] = set()
    for ev_list in ranked_item_evidences[:k]:
        covered.update(ev_list)
    return len(gold & covered) / len(gold)


def hit_at_k(ranked_item_evidences: Sequence[Sequence[str]], gold_evidence: Sequence[str], k: int) -> float | None:
    """1.0 if at least one gold evidence ID appears in top-k ranked items, else 0.0."""
    gold = set(gold_evidence)
    if not gold:
        return None
    for ev_list in ranked_item_evidences[:k]:
        if gold & set(ev_list):
            return 1.0
    return 0.0


def mrr_at_k(ranked_item_evidences: Sequence[Sequence[str]], gold_evidence: Sequence[str], k: int | None = None) -> float | None:
    """Mean Reciprocal Rank of the first ranked item citing any gold evidence ID."""
    gold = set(gold_evidence)
    if not gold:
        return None
    items = ranked_item_evidences if k is None else ranked_item_evidences[:k]
    for idx, ev_list in enumerate(items, 1):
        if gold & set(ev_list):
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_item_evidences: Sequence[Sequence[str]], gold_evidence: Sequence[str], k: int) -> float | None:
    """Binary-relevance NDCG@K where a retrieved card is relevant if it cites any gold evidence ID."""
    gold = set(gold_evidence)
    if not gold:
        return None
    rels = [1.0 if (gold & set(ev_list)) else 0.0 for ev_list in ranked_item_evidences[:k]]
    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(rels, 1))
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


_LOCOMO_JUDGE_SYSTEM = """You are a strict, fair evaluation judge for a personal memory QA benchmark (LoCoMo).
Given a Question, a Ground Truth Answer, and a Model Answer, decide whether the Model Answer is factually equivalent to or contains the Ground Truth Answer.
- Be generous to equivalent phrasings, minor date format differences (e.g., "May 7, 2023" vs "7 May 2023"), or extra accurate detail.
- Mark WRONG if the model says it does not know, contradicts the ground truth, gives the wrong date/entity, or misses the core fact.
Return STRICT JSON only: {"verdict": "CORRECT" | "WRONG", "reason": "short 1-sentence reason"}."""


def judge_locomo_answer(model, *, question: str, ground_truth: str, prediction: str) -> dict:
    """LLM-as-a-Judge for LoCoMo open-ended QA accuracy."""
    user_msg = (
        f"Question: {question}\n"
        f"Ground Truth Answer: {ground_truth}\n"
        f"Model Answer: {prediction}\n\n"
        "Respond with JSON only."
    )
    resp = model.chat(
        [
            {"role": "system", "content": _LOCOMO_JUDGE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=160,
    )
    raw = (getattr(resp, "text", "") or "").strip()
    cleaned = raw
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    verdict = "WRONG"
    reason = ""
    try:
        parsed = json.loads(cleaned)
        v = str(parsed.get("verdict", "")).strip().upper()
        if v in {"CORRECT", "WRONG"}:
            verdict = v
        reason = str(parsed.get("reason", "")).strip()
    except Exception:
        upper = raw.upper()
        if "CORRECT" in upper and "INCORRECT" not in upper and "WRONG" not in upper:
            verdict = "CORRECT"
        reason = raw[:160]
    return {
        "verdict": verdict,
        "correct": verdict == "CORRECT",
        "reason": reason,
        "usage": dict(getattr(resp, "usage", None) or {}),
    }
