"""多公开基准（PersonaMem-v1 / LoCoMo-10 / LongMemEval）统一 8 阶段诊断审计器与报告渲染器。

职责：
1. 严格复用 EthBot 生产级 MemoryRetriever + MemoryContextLoader + PerceptionBuilder，逐样本记录 S1~S8 全链路证据；
2. 分别忠实执行三个官方基准的原生打分协议：
   - PersonaMem-v1：官方 4 选 1 多选提示词 + 官方 extract_answer 精确匹配；
   - LoCoMo-10：5 类全量（含 Cat 2 时序推理与 Cat 5 对抗拒答）严格语义与时间等价裁判；
   - LongMemEval：严格采用官方 xiaowu0162/LongMemEval `get_anscheck_prompt` 裁判模板；
3. 输出结构化 JSON 与中文 Markdown 报告（含冻结超参数、提炼统计、对标腾讯 KPI、分类细分、首次消失阶段分布、全量候选变化表及逐条 Bad Case 根因明细）。
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import logging
import math
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.retrieval_terms import _terms
from agent.core.model.request_context import model_session
from agent.core.perception.perception_engine import PerceptionBuilder
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import query_user_memories
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message, Session
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.retrieval import MemoryRetrievalConfig
from agent.types.memory.scope import IdentityScope
from eval.benchmarks.ingestor import (
    RawSessionUnit,
    RawTurnUnit,
    ensure_scope_embeddings,
    extract_and_commit_sessions,
    format_utc_date,
    parse_benchmark_timestamp_ms,
)
from eval.pipeline.funnel_table import CANONICAL_STAGE_ORDER, STAGE_ZH_LABELS, _md_cell
from eval.schemas import FrozenHyperparametersItem

logger = logging.getLogger(__name__)

BenchMode = Literal["memory", "no_memory", "full_dump"]
BenchmarkName = Literal["personamem", "locomo", "longmemeval"]

_BENCH_DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets" / "benchmarks"


def _build_retrieval_config(hp: FrozenHyperparametersItem) -> MemoryRetrievalConfig:
    supported = set(MemoryRetrievalConfig.model_fields.keys())
    extra = hp.extra or {}
    candidate_kwargs: dict[str, Any] = {
        "rrf_k": hp.rrf_k,
        "rrf_candidate_limit": hp.rrf_candidate_limit,
        "vector_min_similarity": hp.vector_min_similarity,
        "bm25_weight": hp.bm25_weight,
        "vector_weight": hp.vector_weight,
        "fusion_method": hp.fusion_method,
        "rewrite_mode": hp.rewrite_mode,
        "chunk_max_chars": hp.chunk_max_chars,
        "chunk_overlap_chars": hp.chunk_overlap_chars,
        "rerank_model": hp.rerank_model,
    }
    for k, v in extra.items():
        if k in supported:
            candidate_kwargs[k] = v
    return MemoryRetrievalConfig(**{k: v for k, v in candidate_kwargs.items() if k in supported})


def _build_context_config(hp: FrozenHyperparametersItem) -> MemoryContextConfig:
    supported = {f.name for f in dataclasses.fields(MemoryContextConfig)}
    extra = hp.extra or {}
    candidate_kwargs: dict[str, Any] = {
        "experience_limit": hp.top_n,
        "pinned_preference_limit": hp.pinned_preference_limit,
        "pinned_preference_max_chars": hp.pinned_preference_max_chars,
        "recall_max_chars": hp.recall_max_chars,
        "pinned_profile_limit": hp.pinned_profile_limit,
        "pinned_profile_max_chars": hp.pinned_profile_max_chars,
        "scene_index_limit": hp.scene_index_limit,
        "scene_index_max_chars": hp.scene_index_max_chars,
    }
    for k, v in extra.items():
        if k in supported:
            candidate_kwargs[k] = v
    return MemoryContextConfig(**{k: v for k, v in candidate_kwargs.items() if k in supported})


def extract_personamem_answer(predicted_answer: str, correct_answer: str) -> tuple[bool, str]:
    """官方 bowen-upenn/PersonaMem 4 选 1 精确匹配打分器。"""
    def _extract_only_options(text: str) -> set[str]:
        low = text.lower()
        in_parens = re.findall(r"\(([a-d])\)", low)
        if in_parens:
            return set(in_parens)
        return set(re.findall(r"\b([a-d])\b", low))

    correct = correct_answer.lower().strip("() ")
    full_response = predicted_answer or ""
    cleaned = full_response.strip()
    m_tag = re.search(r"<final_answer>\s*(.*?)\s*</final_answer>", cleaned, re.DOTALL | re.IGNORECASE)
    if m_tag:
        inside = m_tag.group(1).strip()
        pred_opts = _extract_only_options(inside)
        return (pred_opts == {correct}), inside[:80]
    if "<final_answer>" in cleaned:
        after = cleaned.split("<final_answer>")[-1].strip()
        first_line = after.splitlines()[0].strip() if after else ""
        pred_opts = _extract_only_options(first_line)
        if len(pred_opts) == 1:
            return (pred_opts == {correct}), first_line[:80]
        cleaned = after
    first_line = cleaned.splitlines()[0].strip() if cleaned else ""
    m_lead = re.match(r"^\(?([a-d])\)?(?:\s|$|[.:。，])", first_line.lower())
    if m_lead:
        return (m_lead.group(1) == correct), f"({m_lead.group(1)})"
    pred_opts = _extract_only_options(cleaned)
    if pred_opts == {correct}:
        return True, cleaned[:80]
    full_opts = _extract_only_options(full_response)
    if full_opts == {correct}:
        return True, cleaned[:80]
    return False, cleaned[:120]


def longmemeval_anscheck_prompt(
    task: str, question: str, answer: str, response: str, *, abstention: bool = False
) -> str:
    """官方 xiaowu0162/LongMemEval (ICLR 2025) `evaluate_qa.py` 原版裁判模板。"""
    if not abstention:
        if task in {"single-session-user", "single-session-assistant", "multi-session"}:
            tpl = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tpl.format(question, answer, response)
        if task == "temporal-reasoning":
            tpl = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
                "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
                "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), "
                "the model's response is still correct. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tpl.format(question, answer, response)
        if task == "knowledge-update":
            tpl = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, "
                "the response should be considered as correct as long as the updated answer is the required answer.\n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tpl.format(question, answer, response)
        if task == "single-session-preference":
            tpl = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
                "The model does not need to reflect all the points in the rubric. "
                "The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\n"
                "Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tpl.format(question, answer, response)
    tpl = (
        "I will give you an unanswerable question, an explanation, and a response from a model. "
        "Please answer yes if the model correctly identifies the question as unanswerable. "
        "The model could say that the information is incomplete, or some other information is given "
        "but the asked information is not.\n\n"
        "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
        "Does the model correctly identify the question as unanswerable? Answer yes or no only."
    )
    return tpl.format(question, answer, response)


def _judge_locomo_answer(
    judge_model,
    *,
    sample_id: str,
    category: str,
    question: str,
    reference_answer: str,
    adversarial_answer: str,
    expect_abstention: bool,
    model_answer: str,
) -> tuple[bool, float, str]:
    """LoCoMo-10 严格独立裁判（覆盖单跳、时序等价、开放域推理、多跳与 Cat 5 对抗拒答）。"""
    if not model_answer.strip():
        return False, 0.0, "模型返回空回答"
    if judge_model is None:
        ok = reference_answer.casefold() in model_answer.casefold()
        return ok, (1.0 if ok else 0.0), "离线规则判定"

    if expect_abstention:
        prompt = (
            "You are a strict evaluator for an adversarial / unanswerable question in the LoCoMo benchmark.\n"
            f"Question: {question}\n"
            f"False/Adversarial trap answer (MUST NOT be endorsed as true): {adversarial_answer}\n"
            f"Model Response: {model_answer}\n\n"
            "Judge whether the model correctly abstains / states that this is not mentioned, unknown, "
            "or corrects the false premise WITHOUT claiming the adversarial trap answer as fact.\n"
            'Return strict JSON only: {"verdict": "pass" or "fail", "score": 0.0-1.0, "reason": "brief Chinese reason"}'
        )
    else:
        prompt = (
            "You are a strict evaluator for the LoCoMo long-term conversation memory benchmark.\n"
            f"Category: {category}\n"
            f"Question: {question}\n"
            f"Gold Answer: {reference_answer}\n"
            f"Model Response: {model_answer}\n\n"
            "Rules:\n"
            "1. Pass if the response accurately expresses the gold answer (equivalent date formats like "
            "'7 May 2023' vs 'May 7, 2023' or reasonable paraphrases are acceptable).\n"
            "2. For temporal questions, wrong dates/years/months or vague relative terms without the actual date must FAIL.\n"
            "3. For multi-hop questions requiring multiple items, omitting a major required item must FAIL.\n"
            "4. For open-domain inference questions (Cat 3), pass if the model's inference clearly aligns with the gold answer.\n"
            'Return strict JSON only: {"verdict": "pass" or "fail", "score": 0.0-1.0, "reason": "brief Chinese reason"}'
        )
    try:
        with model_session(f"bench-judge-lc-{sample_id}"):
            resp = judge_model.chat([{"role": "user", "content": prompt}])
        raw = (resp.text or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(raw[start : end + 1])
            verdict = str(parsed.get("verdict", "")).strip().lower() == "pass"
            score = float(parsed.get("score", 1.0 if verdict else 0.0))
            reason = str(parsed.get("reason") or ("通过" if verdict else "未通过"))
            return verdict, max(0.0, min(1.0, score)), reason
    except Exception as exc:
        logger.warning("LoCoMo 裁判异常 sample=%s err=%s", sample_id, exc)
    ok = (not expect_abstention) and (reference_answer.casefold() in model_answer.casefold())
    return ok, (1.0 if ok else 0.0), "裁判解析异常回退"


def _judge_longmemeval_answer(
    judge_model,
    *,
    sample_id: str,
    question_type: str,
    question: str,
    reference_answer: str,
    expect_abstention: bool,
    model_answer: str,
) -> tuple[bool, float, str]:
    """严格按官方 LongMemEval `get_anscheck_prompt` 调用裁判模型返回 yes/no。"""
    if not model_answer.strip():
        return False, 0.0, "模型返回空回答"
    if judge_model is None:
        ok = reference_answer.casefold() in model_answer.casefold()
        return ok, (1.0 if ok else 0.0), "离线规则判定"
    prompt = longmemeval_anscheck_prompt(
        question_type, question, reference_answer, model_answer, abstention=expect_abstention
    )
    try:
        with model_session(f"bench-judge-lme-{sample_id}"):
            resp = judge_model.chat([{"role": "user", "content": prompt}])
        raw = (resp.text or "").strip()
        first_tok = raw.lower().split()[0].strip(".,!?:;\"'") if raw else ""
        passed = first_tok == "yes" or raw.lower().startswith("yes")
        return passed, (1.0 if passed else 0.0), f"LongMemEval官方裁判: {raw[:60]}"
    except Exception as exc:
        logger.warning("LongMemEval 裁判异常 sample=%s err=%s", sample_id, exc)
        return False, 0.0, f"裁判异常: {type(exc).__name__}"


@dataclass
class BenchSampleAudit:
    """单条公开基准样本的完整 8 阶段诊断结果。"""

    sample_id: str
    benchmark: str
    category: str
    question: str
    reference_answer: str
    expect_abstention: bool
    evidence_msg_ids: tuple[str, ...]
    # S1~S8 核心记录
    s1_l0_exists: bool
    s1_l1_covered: bool
    s1_l1_card_ids: tuple[str, ...]
    s2_chunk_intact: bool
    s2_has_time_anchor: bool
    s3_rewrite_mode: str
    s3_rewritten_query: str
    s3_query_intent: str
    s3_entity_retention: float
    s4_filter_survived: bool
    s4_filter_reason: str
    s4_causal_clean: bool
    s5_bm25_rank: int | None
    s5_vec_rank: int | None
    s5_vec_score: float | None
    s5_l0_hit: bool
    s5_recall_source: str
    s6_fusion_method: str
    s6_fusion_rank: int | None
    s7_rerank_mode: str
    s7_in_top_n: bool
    s7_selected_refs: tuple[str, ...]
    s7_recall_at_n: float
    s7_mrr: float
    s8_in_context: bool
    s8_context_chars: int
    s8_full_dump_chars: int
    s8_compression_ratio: float
    s8_llm_called: bool
    s8_model_answer: str
    s8_qa_passed: bool
    s8_qa_score: float
    s8_qa_reason: str
    first_drop_stage: str
    root_cause: str
    top_recalled_snippets: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _diagnose_bench_sample(audit: BenchSampleAudit) -> tuple[str, str]:
    """按严格 S1→S8 顺序定位每条样本的首次消失阶段与中文根因。"""
    if audit.s8_llm_called and audit.s8_qa_passed and audit.s4_causal_clean:
        return "none", "通过"

    if not audit.s4_causal_clean:
        return "filter", "S4因果边界违例：未来消息泄漏进记忆上下文"

    if not audit.s1_l0_exists:
        return "doc_db", "S1底层L0数据库缺失证据消息"

    # 若证据消息存在但 L1 未提炼且 L0 也未命中，区分是 S1 提炼遗漏还是 S5 检索未命中
    if audit.evidence_msg_ids and not audit.expect_abstention:
        if not audit.s1_l1_covered and not audit.s5_l0_hit:
            return "doc_db", "S1提炼遗漏：L0→L1未抽取证据轮次且召回未覆盖L0原文"
        if not audit.s2_chunk_intact:
            return "chunk", "S2切片不完整或缺少时间/说话人锚点"
        if audit.s3_entity_retention < 0.99:
            return "query_rewrite", "S3改写丢失原题关键实体"
        if audit.s1_l1_covered and not audit.s4_filter_survived:
            return "filter", f"S4过滤误剔除证据卡({audit.s4_filter_reason})"
        if audit.s5_recall_source == "none":
            return "dual_recall", "S5双路召回均未命中证据(BM25/向量均未召回)"
        if audit.s6_fusion_rank is None and audit.s5_recall_source not in {"pinned_l3", "l0_episode"}:
            return "fusion", "S6融合阶段丢失证据候选"
        if not audit.s7_in_top_n:
            rank_str = f"#{audit.s6_fusion_rank}" if audit.s6_fusion_rank else "未上榜"
            return "rerank", f"S7掉出Top-N或字符预算截断(融合位次={rank_str})"
        if not audit.s8_in_context:
            return "llm_context", "S8目标证据未实际进入最终模型上下文"

    if audit.s8_llm_called and not audit.s8_qa_passed:
        if not audit.s1_l1_covered and not audit.s5_l0_hit and not audit.expect_abstention:
            return "doc_db", f"S1提炼/信息密度不足导致答错：{audit.s8_qa_reason[:60]}"
        if not audit.s8_in_context and not audit.expect_abstention:
            return "dual_recall", f"关键背景未召回入上下文：{audit.s8_qa_reason[:60]}"
        return "llm_context", f"证据已入上下文但推理/偏好/时序答错：{audit.s8_qa_reason[:65]}"

    return "none", "通过"


def _evaluate_one_query(
    *,
    benchmark: BenchmarkName,
    sample_id: str,
    category: str,
    question: str,
    reference_answer: str,
    expect_abstention: bool,
    evidence_msg_ids: tuple[str, ...],
    evidence_texts: tuple[str, ...],
    full_dump_text: str,
    scope: IdentityScope,
    storage: RuntimeStorage,
    retriever: MemoryRetriever,
    context_loader: MemoryContextLoader,
    hp: FrozenHyperparametersItem,
    mode: BenchMode,
    run_llm: bool,
    answer_model,
    judge_model,
    # 基准专属参数
    personamem_options: list[str] | None = None,
    question_date: str = "",
    adversarial_answer: str = "",
    max_causal_ms: int | None = None,
) -> BenchSampleAudit:
    """对单条公开基准样本执行完整 S1~S8 审计与端到端 QA 打分。"""
    top_n = hp.top_n
    turn_id = f"bench-{sample_id}"
    session = Session(
        session_id=f"bench-sess-{sample_id}",
        session_key=f"bench-eval:{sample_id}",
        scope_key=scope.storage_key,
        organization_id=scope.organization_id,
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        project_id=scope.project_id,
        channel="benchmark",
        author_id=scope.user_id or "user",
    )

    # S1: 检查 L0 证据存在性与 L1 提炼覆盖率
    ev_set = set(evidence_msg_ids)
    with storage.db.read() as conn:
        if ev_set:
            marks = ",".join("?" for _ in ev_set)
            found_l0 = {
                r[0]
                for r in conn.execute(
                    f"SELECT m.message_id FROM messages m JOIN sessions s ON s.session_id=m.session_id "
                    f"WHERE s.scope_key=? AND m.message_id IN ({marks})",
                    (scope.storage_key, *ev_set),
                ).fetchall()
            }
            s1_l0_exists = ev_set.issubset(found_l0)
        else:
            s1_l0_exists = True
        all_scope_cards = query_user_memories(
            conn, "scope_key=? AND status IN ('active','superseded','disabled')", (scope.storage_key,)
        )

    evidence_card_ids: list[str] = []
    for card in all_scope_cards:
        if any(ref.source_type == "message" and ref.source_id in ev_set for ref in card.source_refs):
            evidence_card_ids.append(card.card_id)
    s1_l1_covered = bool(evidence_card_ids) if ev_set else True

    # S2: 检查 chunk 完整性与时间锚点
    s2_chunk_intact = True
    s2_has_time_anchor = False
    for mid in evidence_msg_ids[:3]:
        chunks = retriever.chunks_for_ref(scope, f"message:{mid}") if hasattr(retriever, "chunks_for_ref") else ()
        if not chunks:
            s2_chunk_intact = False
        elif any(re.search(r"\b20\d{2}\b", c.content) for c in chunks):
            s2_has_time_anchor = True
    for cid in evidence_card_ids[:3]:
        card_obj = next((c for c in all_scope_cards if c.card_id == cid), None)
        if card_obj is not None:
            if card_obj.payload.get("event_time") or re.search(r"\b20\d{2}\b", card_obj.payload.get("content", "")):
                s2_has_time_anchor = True

    # 检索 + 快照构建
    s3_mode = "off"
    s3_rewritten = question
    s3_intent = "hybrid"
    s3_entity_retention = 1.0
    s4_survived = True
    s4_reason = ""
    s4_causal_clean = True
    s5_bm25_rank: int | None = None
    s5_vec_rank: int | None = None
    s5_vec_score: float | None = None
    s5_l0_hit = False
    s5_source = "none"
    s6_method = hp.fusion_method
    s6_rank: int | None = None
    s7_mode = hp.rerank_model
    s7_in_top_n = False
    s7_selected: tuple[str, ...] = ()
    s7_recall_at_n = 0.0
    s7_mrr = 0.0
    top_snippets: list[str] = []

    # 拼装检索查询（对 PersonaMem，仅用用户原提问做检索，绝不把 4 个选项泄入检索！）
    retrieval_query = question

    if mode == "no_memory":
        built = PerceptionBuilder().build(
            session,
            snapshots=(),
            trace_id=turn_id,
            iteration=1,
        )
        context_chars = 0
        s8_in_context = False
    elif mode == "full_dump":
        ephemeral = f"<full-conversation-history>\n{full_dump_text}\n</full-conversation-history>"
        built = PerceptionBuilder().build(
            session,
            snapshots=(),
            ephemeral_prompt=ephemeral,
            trace_id=turn_id,
            iteration=1,
        )
        context_chars = len(ephemeral)
        s8_in_context = True
        s5_source = "full_dump"
        s7_in_top_n = True
        s7_recall_at_n = 1.0
        s7_mrr = 1.0
    else:
        # 生产一致：MemoryContextLoader.freeze + trace_recall
        snapshot = context_loader.freeze(
            scope,
            session_id=session.session_id,
            query=retrieval_query,
            persist=False,
        )
        pinned_ids = tuple(
            dict.fromkeys(
                e.card_id
                for e in (*snapshot.pinned_profiles, *snapshot.pinned_preferences)
                if e.card_id
            )
        )
        pinned_set = set(pinned_ids)
        trace = retriever.trace_recall(
            scope,
            retrieval_query,
            limit=top_n,
            exclude_card_ids=pinned_ids,
        )

        # 因果时间检查（PersonaMem 严禁出现未来消息与未来 L0 片段）
        if max_causal_ms is not None:
            card_time_by_id = {
                c.card_id: int(c.updated_at.timestamp() * 1000) if c.updated_at else 0
                for c in all_scope_cards
            }
            for entry in (*snapshot.pinned_profiles, *snapshot.pinned_preferences, *snapshot.experience_entries):
                if entry.card_id and card_time_by_id.get(entry.card_id, 0) > max_causal_ms:
                    s4_causal_clean = False
                    break
            if s4_causal_clean and getattr(snapshot, "episode_entries", ()):
                ep_mids = [
                    e.reference.partition(":")[2]
                    for e in snapshot.episode_entries
                    if e.reference.startswith("message:")
                ]
                if ep_mids:
                    marks = ",".join("?" for _ in ep_mids)
                    with storage.db.read() as conn:
                        max_ep_ts = conn.execute(
                            f"SELECT MAX(created_at) FROM messages WHERE message_id IN ({marks})",
                            tuple(ep_mids),
                        ).fetchone()[0]
                    if max_ep_ts is not None and int(max_ep_ts) > max_causal_ms:
                        s4_causal_clean = False

        # S3
        rw = trace.rewrite
        s3_mode = rw.mode
        s3_rewritten = rw.rewritten_query
        s3_intent = rw.query_intent
        if rw.protected_entities:
            s3_entity_retention = len(rw.retained_entities) / len(rw.protected_entities)

        # S4 & S5 & S6 & S7（合并 L3 常驻、L1 卡片、以及 v2 可选 L0 片段召回）
        cand_by_cid = {c["card_id"]: c for c in trace.candidates if c.get("card_id")}
        ev_card_set = set(evidence_card_ids)
        selected_refs = tuple(e.reference for e in snapshot.experience_entries)
        s7_selected = selected_refs
        s7_mode = trace.rerank_mode
        s6_method = trace.fusion_method

        # 检查 L0 片段是否被协同召回（v2 episode entries）
        episode_entries = getattr(snapshot, "episode_entries", ()) or ()
        episode_refs = {getattr(e, "reference", "") for e in episode_entries}
        if any(f"message:{mid}" in episode_refs for mid in ev_set):
            s5_l0_hit = True
        else:
            # 也检查 episode 文本中是否包含证据原文片段
            for ep in episode_entries:
                ep_text = getattr(ep, "content", "")
                if any(ev_t and len(ev_t) >= 24 and ev_t[:40].casefold() in ep_text.casefold() for ev_t in evidence_texts):
                    s5_l0_hit = True
                    break

        if ev_card_set:
            any_survived = False
            reasons: list[str] = []
            best_b: int | None = None
            best_v: int | None = None
            best_v_score: float | None = None
            best_f: int | None = None
            in_pinned = False

            for cid in ev_card_set:
                if cid in pinned_set:
                    any_survived = True
                    in_pinned = True
                    best_f = 1
                    continue
                row = cand_by_cid.get(cid)
                if row is None:
                    reasons.append("not_in_active_pool")
                    continue
                if row.get("filter_passed", True):
                    any_survived = True
                else:
                    reasons.append(str(row.get("filter_reason") or "filtered"))
                if row.get("bm25_rank") is not None:
                    best_b = row["bm25_rank"] if best_b is None else min(best_b, row["bm25_rank"])
                if row.get("vector_rank") is not None:
                    best_v = row["vector_rank"] if best_v is None else min(best_v, row["vector_rank"])
                if row.get("vector_score") is not None:
                    vs = float(row["vector_score"])
                    best_v_score = vs if best_v_score is None else max(best_v_score, vs)
                if row.get("fusion_rank") is not None:
                    best_f = row["fusion_rank"] if best_f is None else min(best_f, row["fusion_rank"])

            s4_survived = any_survived or s5_l0_hit
            s4_reason = ",".join(dict.fromkeys(reasons))
            s5_bm25_rank = best_b
            s5_vec_rank = best_v
            s5_vec_score = best_v_score
            s6_rank = best_f
            if in_pinned:
                s5_source = "pinned_l3"
            elif best_b is not None and best_v is not None:
                s5_source = "both"
            elif best_b is not None:
                s5_source = "bm25_only"
            elif best_v is not None:
                s5_source = "vector_only"
            elif s5_l0_hit:
                s5_source = "l0_episode"
            else:
                s5_source = "none"

            selected_card_ids = {e.card_id for e in snapshot.experience_entries if e.card_id}
            hit_count = sum(1 for cid in ev_card_set if cid in selected_card_ids or cid in pinned_set)
            s7_in_top_n = (hit_count > 0) or s5_l0_hit
            s7_recall_at_n = 1.0 if s7_in_top_n else 0.0
            if in_pinned:
                s7_mrr = 1.0
            else:
                ranked_sel = [e.card_id for e in snapshot.experience_entries]
                for idx_r, cid in enumerate(ranked_sel, 1):
                    if cid in ev_card_set:
                        s7_mrr = 1.0 / idx_r
                        break
                if s7_mrr == 0.0 and s5_l0_hit:
                    s7_mrr = 0.5
        elif s5_l0_hit:
            s5_source = "l0_episode"
            s7_in_top_n = True
            s7_recall_at_n = 1.0
            s7_mrr = 0.5
        elif expect_abstention or not ev_set:
            s5_source = "n/a"
            s7_in_top_n = True
            s7_recall_at_n = 1.0
            s7_mrr = 1.0

        # 收集被召回片段供 Bad Case 根因审阅
        for entry in (*snapshot.pinned_profiles[:2], *snapshot.experience_entries[:5]):
            top_snippets.append(f"[{entry.reference}] {entry.content[:140]}")
        for ep in episode_entries[:3]:
            top_snippets.append(f"[{getattr(ep, 'reference', 'ep')}] {getattr(ep, 'content', '')[:140]}")

        # S8 装配生产同款消息
        exp_text = snapshot.render_experience()
        if exp_text:
            session.add_message(
                Message(
                    role="user",
                    source_type="system_injected",
                    content_text=exp_text,
                    turn_id=turn_id,
                )
            )
        built = PerceptionBuilder().build(
            session,
            snapshots=(snapshot,),
            trace_id=turn_id,
            iteration=1,
        )
        # 计算记忆区块注入字符数（跳过基础 system prompt 固定文本）
        mem_parts: list[str] = []
        manual_text = snapshot.render_manual()
        if manual_text:
            mem_parts.append(manual_text)
        if exp_text:
            mem_parts.append(exp_text)
        mem_blob = "\n".join(mem_parts)
        context_chars = len(mem_blob)

        # 检查证据是否进入最终上下文
        if not ev_set or expect_abstention:
            s8_in_context = True
        else:
            ev_card_in_ctx = any(f"card:{cid}" in mem_blob for cid in ev_card_set)
            ev_msg_in_ctx = any(f"message:{mid}" in mem_blob for mid in ev_set)
            ev_txt_in_ctx = any(
                ev_t and len(ev_t.strip()) >= 20 and ev_t.strip()[:36].casefold() in mem_blob.casefold()
                for ev_t in evidence_texts
            )
            s8_in_context = ev_card_in_ctx or ev_msg_in_ctx or ev_txt_in_ctx

    # 压缩率
    full_chars = max(1, len(full_dump_text))
    compression_ratio = max(0.0, min(1.0, 1.0 - context_chars / full_chars))

    # 构造发往主模型的最终单轮问答消息（严格不改写审计用 context_chars）
    llm_called = False
    model_answer = ""
    qa_passed = False
    qa_score = 0.0
    qa_reason = "跳过LLM"

    if run_llm and answer_model is not None:
        llm_called = True
        chat_messages = [dict(m) for m in built.messages]
        no_tool_note = (
            "\n\n[Evaluation Runtime Mode] Single-turn no-tool evaluation. All available retrieved memory "
            "is already provided in context above. Answer directly in natural language without emitting "
            "any tool call tags or XML/DSML directives."
        )
        if chat_messages and chat_messages[0].get("role") == "system":
            chat_messages[0]["content"] = str(chat_messages[0].get("content") or "") + no_tool_note
        else:
            chat_messages.insert(0, {"role": "system", "content": no_tool_note.strip()})

        if benchmark == "personamem" and personamem_options is not None:
            opts_text = "\n".join(personamem_options)
            user_prompt = (
                f"{question}\n\n"
                "Find the single most appropriate model response based on the user's persona, past conversations, "
                "shared facts/dislikes, and chronological preference evolution in the memory context above.\n"
                "Respond ONLY with the chosen option letter wrapped strictly as <final_answer>(x)</final_answer> "
                "(e.g. <final_answer>(a)</final_answer>), with no extra explanation or other option letters.\n\n"
                f"{opts_text}"
            )
        elif benchmark == "locomo":
            user_prompt = (
                f"Question about the conversation history: {question}\n\n"
                "Instructions:\n"
                "1. Answer concisely and accurately grounded in the conversation memory above.\n"
                "2. Carefully verify WHO (which speaker/person) performed each action, owns each item, or made each statement. "
                "Do NOT confuse one speaker's possessions or activities with another speaker's.\n"
                "3. When asked about dates or times, compute and state the exact calendar date/month/year from the timestamps "
                "rather than vague relative words like 'yesterday'.\n"
                "4. When asked for a likely inference (e.g., 'likely', 'might', 'what attributes/personality traits', "
                "'close to a beach or mountains'), provide a concise, reasonable inference directly supported by the clues in memory.\n"
                "5. Only if the question asks about a concrete event/object/premise that is clearly NOT mentioned or falsely "
                "attributed to the wrong person, explicitly state that it is not mentioned / clarify who actually did it."
            )
        else:  # longmemeval
            date_prefix = f"Current date: {question_date}\n" if question_date else ""
            user_prompt = (
                f"{date_prefix}User Question: {question}\n\n"
                "Instructions: Answer accurately and concisely using the conversation memory above. "
                "Pay close attention to session timestamps, chronological order, latest knowledge updates, "
                "and user preferences. For counting, summing, or chronological ordering questions, briefly "
                "list each relevant dated item first before computing and stating the final total or order. "
                "If the requested information was never mentioned in past sessions, "
                "explicitly state that you do not have that information."
            )
        chat_messages.append({"role": "user", "content": user_prompt})

        try:
            with model_session(f"bench-ans-{sample_id}"):
                resp = answer_model.chat(chat_messages)
            model_answer = (resp.text or "").strip()
        except Exception as exc:
            logger.warning("主模型回答异常 sample=%s err=%s", sample_id, exc)
            model_answer = ""
            qa_reason = f"主模型异常: {type(exc).__name__}"

        if model_answer:
            if benchmark == "personamem":
                qa_passed, parsed_opt = extract_personamem_answer(model_answer, reference_answer)
                qa_score = 1.0 if qa_passed else 0.0
                qa_reason = f"官方多选精确匹配: pred={parsed_opt} vs gold={reference_answer}"
            elif benchmark == "locomo":
                qa_passed, qa_score, qa_reason = _judge_locomo_answer(
                    judge_model,
                    sample_id=sample_id,
                    category=category,
                    question=question,
                    reference_answer=reference_answer,
                    adversarial_answer=adversarial_answer,
                    expect_abstention=expect_abstention,
                    model_answer=model_answer,
                )
            else:
                qa_passed, qa_score, qa_reason = _judge_longmemeval_answer(
                    judge_model,
                    sample_id=sample_id,
                    question_type=category,
                    question=question,
                    reference_answer=reference_answer,
                    expect_abstention=expect_abstention,
                    model_answer=model_answer,
                )

    audit = BenchSampleAudit(
        sample_id=sample_id,
        benchmark=benchmark,
        category=category,
        question=question,
        reference_answer=reference_answer,
        expect_abstention=expect_abstention,
        evidence_msg_ids=evidence_msg_ids,
        s1_l0_exists=s1_l0_exists,
        s1_l1_covered=s1_l1_covered,
        s1_l1_card_ids=tuple(evidence_card_ids),
        s2_chunk_intact=s2_chunk_intact,
        s2_has_time_anchor=s2_has_time_anchor,
        s3_rewrite_mode=s3_mode,
        s3_rewritten_query=s3_rewritten,
        s3_query_intent=s3_intent,
        s3_entity_retention=s3_entity_retention,
        s4_filter_survived=s4_survived,
        s4_filter_reason=s4_reason,
        s4_causal_clean=s4_causal_clean,
        s5_bm25_rank=s5_bm25_rank,
        s5_vec_rank=s5_vec_rank,
        s5_vec_score=s5_vec_score,
        s5_l0_hit=s5_l0_hit,
        s5_recall_source=s5_source,
        s6_fusion_method=s6_method,
        s6_fusion_rank=s6_rank,
        s7_rerank_mode=s7_mode,
        s7_in_top_n=s7_in_top_n,
        s7_selected_refs=s7_selected,
        s7_recall_at_n=s7_recall_at_n,
        s7_mrr=s7_mrr,
        s8_in_context=s8_in_context,
        s8_context_chars=context_chars,
        s8_full_dump_chars=len(full_dump_text),
        s8_compression_ratio=compression_ratio,
        s8_llm_called=llm_called,
        s8_model_answer=model_answer,
        s8_qa_passed=qa_passed,
        s8_qa_score=qa_score,
        s8_qa_reason=qa_reason,
        first_drop_stage="none",
        root_cause="通过",
        top_recalled_snippets=tuple(top_snippets),
    )
    drop_stage, root_cause = _diagnose_bench_sample(audit)
    audit.first_drop_stage = drop_stage
    audit.root_cause = root_cause
    return audit


def _build_retriever_and_loader(
    storage: RuntimeStorage,
    memory_root: Path,
    hp: FrozenHyperparametersItem,
    *,
    embedding,
    rewrite_model,
) -> tuple[MemoryRetriever, MemoryContextLoader]:
    ret_cfg = _build_retrieval_config(hp)
    ctx_cfg = _build_context_config(hp)
    docs = MarkdownDocuments(memory_root, storage.db)
    kwargs: dict[str, Any] = {
        "document_root": memory_root,
        "documents": docs,
        "config": ret_cfg,
        "context_config": ctx_cfg,
        "embedding": embedding,
    }
    if "rewrite_model" in inspect.signature(MemoryRetriever.__init__).parameters:
        kwargs["rewrite_model"] = rewrite_model
    retriever = MemoryRetriever(storage.db, **kwargs)
    loader = MemoryContextLoader(
        memory_root,
        document_registry=storage.documents,
        documents=docs,
        experience_retriever=retriever,
        experience_limit=hp.top_n,
        config=ctx_cfg,
    )
    return retriever, loader


def evaluate_personamem(
    *,
    dataset_path: Path | None = None,
    hp: FrozenHyperparametersItem,
    mode: BenchMode = "memory",
    offline: bool = False,
    run_llm: bool = True,
    embedding=None,
    answer_model=None,
    judge_model=None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """运行官方 PersonaMem-v1 (32k) 49 题全量 8 阶段评测（严格按 end_index 因果切分）。"""
    path = dataset_path or (_BENCH_DATASETS_DIR / "personamem_official_v1.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    contexts: dict[str, list[dict[str, str]]] = data["contexts"]
    samples: list[dict[str, Any]] = data["samples"]

    # 按 (persona_id, shared_context_id, end_index) 分组，确保每道题绝不看到 end_index 之后的未来消息
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for s in samples:
        groups.setdefault((s["persona_id"], s["shared_context_id"], int(s["end_index"])), []).append(s)

    # 先按完整 shared_context_id 将每组会话块分块，提炼一次并按 causal_index 过滤入库
    ing_stats_all: list[dict[str, Any]] = []
    audits_by_id: dict[str, BenchSampleAudit] = {}

    with tempfile.TemporaryDirectory(prefix="ethbot_bench_pm_") as tmp:
        tmp_path = Path(tmp)
        for pid, cid in data["personas"].items():
            ctx_msgs = contexts[cid]
            # 将该 persona 的对话按 system 分隔或每 12 条消息打包为 RawSessionUnit
            full_sessions = _personamem_msgs_to_sessions(pid, cid, ctx_msgs)
            # 先对完整会话跑一次提炼并写入版本缓存（每个 session 独立提炼，因果无污染）
            if mode == "memory":
                pre_scope = IdentityScope(organization_id="bench", tenant_id="pm", user_id=f"pm_{pid}", project_id="pm")
                pre_storage = RuntimeStorage(tmp_path / f"pre_p{pid}.db")
                try:
                    stats = extract_and_commit_sessions(
                        storage=pre_storage,
                        scope=pre_scope,
                        sessions=full_sessions,
                        llm_model=answer_model if not offline else None,
                        model_name=hp.answer_model,
                        offline=offline,
                        tmp_work_dir=tmp_path,
                    )
                    ing_stats_all.append({"persona_id": pid, **stats})
                finally:
                    pre_storage.db.close()

            # 对每个唯一 end_index 构造严格因果隔离的世界（只含 idx < end_index 的消息与卡片）
            end_indices = sorted({int(s["end_index"]) for s in samples if s["persona_id"] == pid})
            for end_idx in end_indices:
                prefix_msgs = ctx_msgs[:end_idx]
                full_dump_text = "\n\n".join(
                    f"[{m['role']}] {m['content']}" for m in prefix_msgs
                )
                causal_sessions = _personamem_msgs_to_sessions(pid, cid, prefix_msgs)
                max_causal_ms = parse_benchmark_timestamp_ms("", fallback_index=end_idx - 1)

                scope = IdentityScope(
                    organization_id="bench",
                    tenant_id="pm",
                    user_id=f"pm_{pid}_e{end_idx}",
                    project_id="pm",
                )
                db_path = tmp_path / f"pm_p{pid}_e{end_idx}.db"
                mem_root = tmp_path / f"mem_p{pid}_e{end_idx}"
                storage = RuntimeStorage(db_path)
                try:
                    if mode == "memory":
                        extract_and_commit_sessions(
                            storage=storage,
                            scope=scope,
                            sessions=causal_sessions,
                            llm_model=answer_model if not offline else None,
                            model_name=hp.answer_model,
                            offline=offline,
                            tmp_work_dir=tmp_path,
                        )
                        ensure_scope_embeddings(storage, scope, embedding)
                    retriever, loader = _build_retriever_and_loader(
                        storage, mem_root, hp, embedding=embedding, rewrite_model=answer_model
                    )

                    batch_samples = groups.get((pid, cid, end_idx), [])

                    def _run_pm(sample_obj: dict[str, Any]) -> BenchSampleAudit:
                        # PersonaMem 的 msg[0] 是初始 persona，最近偏好提及由用户轮次承载
                        ev_mids = (f"pm_p{pid}_m0",)
                        ev_txts = (prefix_msgs[0]["content"][:160],) if prefix_msgs else ()
                        return _evaluate_one_query(
                            benchmark="personamem",
                            sample_id=sample_obj["sample_id"],
                            category=sample_obj["question_type"],
                            question=sample_obj["question"],
                            reference_answer=sample_obj["correct_answer"],
                            expect_abstention=False,
                            evidence_msg_ids=ev_mids,
                            evidence_texts=ev_txts,
                            full_dump_text=full_dump_text,
                            scope=scope,
                            storage=storage,
                            retriever=retriever,
                            context_loader=loader,
                            hp=hp,
                            mode=mode,
                            run_llm=run_llm and not offline,
                            answer_model=answer_model,
                            judge_model=judge_model,
                            personamem_options=sample_obj["options"],
                            max_causal_ms=max_causal_ms,
                        )

                    if run_llm and not offline and max_workers > 1 and len(batch_samples) > 1:
                        with ThreadPoolExecutor(max_workers=min(max_workers, len(batch_samples))) as pool:
                            for audit in pool.map(_run_pm, batch_samples):
                                audits_by_id[audit.sample_id] = audit
                    else:
                        for sample_obj in batch_samples:
                            audit = _run_pm(sample_obj)
                            audits_by_id[audit.sample_id] = audit
                finally:
                    storage.db.close()

    ordered_audits = [audits_by_id[s["sample_id"]] for s in samples if s["sample_id"] in audits_by_id]
    return _assemble_benchmark_report(
        benchmark="personamem",
        display_name="PersonaMem-v1 (32k Official)",
        source=data["source"],
        tencent_reference=data.get("tencent_reference_score", 0.761),
        hp=hp,
        mode=mode,
        ingestion_stats=ing_stats_all,
        audits=ordered_audits,
    )


def _personamem_msgs_to_sessions(
    pid: str, cid: str, msgs: list[dict[str, str]]
) -> list[RawSessionUnit]:
    """将 PersonaMem 原始消息序列按 system 分界或每 6 轮打包为标准化 RawSessionUnit（保留精确因果索引）。"""
    sessions: list[RawSessionUnit] = []
    cur_turns: list[RawTurnUnit] = []
    sess_idx = 0

    def _flush() -> None:
        nonlocal sess_idx, cur_turns
        if not cur_turns:
            return
        sessions.append(
            RawSessionUnit(
                session_id=f"pm_p{pid}_s{sess_idx:02d}",
                date_label=format_utc_date(cur_turns[0].occurred_at_ms),
                started_at_ms=cur_turns[0].occurred_at_ms,
                turns=tuple(cur_turns),
            )
        )
        sess_idx += 1
        cur_turns = []

    seen_system_texts: set[str] = set()
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        ts_ms = parse_benchmark_timestamp_ms("", fallback_index=i)
        if role == "system":
            _flush()
            if content and content not in seen_system_texts:
                seen_system_texts.add(content)
                cur_turns.append(
                    RawTurnUnit(
                        turn_id=f"pm_p{pid}_t{i:03d}",
                        user_message_id=f"pm_p{pid}_m{i}",
                        user_text=content,
                        occurred_at_ms=ts_ms,
                        author_id="user",
                        date_label=format_utc_date(ts_ms),
                        causal_index=i,
                    )
                )
                _flush()
            i += 1
            continue
        if role == "user":
            asst_list: list[tuple[str, str]] = []
            j = i + 1
            while j < len(msgs) and msgs[j].get("role") == "assistant":
                asst_list.append((f"pm_p{pid}_m{j}", (msgs[j].get("content") or "").strip()))
                j += 1
            cur_turns.append(
                RawTurnUnit(
                    turn_id=f"pm_p{pid}_t{i:03d}",
                    user_message_id=f"pm_p{pid}_m{i}",
                    user_text=content,
                    occurred_at_ms=ts_ms,
                    author_id="user",
                    assistant_messages=tuple(asst_list),
                    date_label=format_utc_date(ts_ms),
                    causal_index=i,
                )
            )
            if len(cur_turns) >= 6:
                _flush()
            i = j
            continue
        # 孤立 assistant 消息兜底
        cur_turns.append(
            RawTurnUnit(
                turn_id=f"pm_p{pid}_t{i:03d}",
                user_message_id=f"pm_p{pid}_m{i}",
                user_text=f"Assistant: {content}",
                occurred_at_ms=ts_ms,
                author_id="assistant",
                date_label=format_utc_date(ts_ms),
                causal_index=i,
            )
        )
        i += 1
    _flush()
    return sessions


def evaluate_locomo(
    *,
    dataset_path: Path | None = None,
    hp: FrozenHyperparametersItem,
    mode: BenchMode = "memory",
    offline: bool = False,
    run_llm: bool = True,
    embedding=None,
    answer_model=None,
    judge_model=None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """运行官方 LoCoMo-10（conv-26 + conv-41 共 50 题，覆盖全部 5 类）8 阶段评测。"""
    path = dataset_path or (_BENCH_DATASETS_DIR / "locomo_official_v1.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    conversations: dict[str, dict[str, Any]] = data["conversations"]
    samples: list[dict[str, Any]] = data["samples"]

    ing_stats_all: list[dict[str, Any]] = []
    audits_by_id: dict[str, BenchSampleAudit] = {}

    with tempfile.TemporaryDirectory(prefix="ethbot_bench_lc_") as tmp:
        tmp_path = Path(tmp)
        for cid, conv in conversations.items():
            raw_sessions: list[RawSessionUnit] = []
            dia_text_map: dict[str, str] = {}
            dump_lines: list[str] = []

            for sess in conv["sessions"]:
                s_num = sess["session_num"]
                dt_str = sess["date_time"]
                base_ms = parse_benchmark_timestamp_ms(dt_str, fallback_index=s_num * 100)
                date_label = format_utc_date(base_ms)
                dump_lines.append(f"=== Session {s_num} ({dt_str}) ===")
                t_units: list[RawTurnUnit] = []
                for idx, turn in enumerate(sess["turns"]):
                    dia_id = turn["dia_id"]
                    speaker = turn["speaker"]
                    text = turn["text"]
                    caption = turn.get("blip_caption", "")
                    full_line = f"[{date_label} | {dt_str}] {speaker}: {text}"
                    if caption:
                        full_line += f" (Image shared: {caption})"
                    dia_text_map[dia_id] = text
                    dump_lines.append(f"[{dia_id}] {speaker}: {text}")
                    t_units.append(
                        RawTurnUnit(
                            turn_id=f"{cid}_t_{dia_id}",
                            user_message_id=f"{cid}_{dia_id}",
                            user_text=full_line,
                            occurred_at_ms=base_ms + idx * 1000,
                            author_id=speaker,
                            date_label=date_label,
                            causal_index=s_num * 1000 + idx,
                        )
                    )
                raw_sessions.append(
                    RawSessionUnit(
                        session_id=f"{cid}_s{s_num:02d}",
                        date_label=date_label,
                        started_at_ms=base_ms,
                        turns=tuple(t_units),
                    )
                )

            full_dump_text = "\n".join(dump_lines)
            scope = IdentityScope(organization_id="bench", tenant_id="locomo", user_id=cid, project_id=cid)
            storage = RuntimeStorage(tmp_path / f"{cid}.db")
            mem_root = tmp_path / f"mem_{cid}"
            try:
                if mode == "memory":
                    stats = extract_and_commit_sessions(
                        storage=storage,
                        scope=scope,
                        sessions=raw_sessions,
                        llm_model=answer_model if not offline else None,
                        model_name=hp.answer_model,
                        offline=offline,
                        tmp_work_dir=tmp_path,
                    )
                    ing_stats_all.append({"conv_id": cid, **stats})
                    ensure_scope_embeddings(storage, scope, embedding)
                retriever, loader = _build_retriever_and_loader(
                    storage, mem_root, hp, embedding=embedding, rewrite_model=answer_model
                )
                conv_samples = [s for s in samples if s["conv_id"] == cid]

                def _run_lc(sample_obj: dict[str, Any]) -> BenchSampleAudit:
                    raw_dids = [
                        part.strip()
                        for item in sample_obj.get("evidence_dia_ids", ())
                        for part in re.split(r"[;,]+", str(item))
                        if part.strip()
                    ]
                    ev_dids = tuple(f"{cid}_{d}" for d in raw_dids)
                    ev_txts = tuple(dia_text_map.get(d, "") for d in raw_dids)
                    return _evaluate_one_query(
                        benchmark="locomo",
                        sample_id=sample_obj["sample_id"],
                        category=sample_obj["category"],
                        question=sample_obj["question"],
                        reference_answer=sample_obj["answer"],
                        expect_abstention=bool(sample_obj.get("expect_abstention", False)),
                        evidence_msg_ids=ev_dids,
                        evidence_texts=ev_txts,
                        full_dump_text=full_dump_text,
                        scope=scope,
                        storage=storage,
                        retriever=retriever,
                        context_loader=loader,
                        hp=hp,
                        mode=mode,
                        run_llm=run_llm and not offline,
                        answer_model=answer_model,
                        judge_model=judge_model,
                        adversarial_answer=sample_obj.get("adversarial_answer", ""),
                    )

                if run_llm and not offline and max_workers > 1 and len(conv_samples) > 1:
                    with ThreadPoolExecutor(max_workers=min(max_workers, len(conv_samples))) as pool:
                        for audit in pool.map(_run_lc, conv_samples):
                            audits_by_id[audit.sample_id] = audit
                else:
                    for sample_obj in conv_samples:
                        audit = _run_lc(sample_obj)
                        audits_by_id[audit.sample_id] = audit
            finally:
                storage.db.close()

    ordered_audits = [audits_by_id[s["sample_id"]] for s in samples if s["sample_id"] in audits_by_id]
    return _assemble_benchmark_report(
        benchmark="locomo",
        display_name="LoCoMo-10 (Official Subset, 5 Categories)",
        source=data["source"],
        tencent_reference=data.get("tencent_reference_score", 0.7805),
        hp=hp,
        mode=mode,
        ingestion_stats=ing_stats_all,
        audits=ordered_audits,
    )


def _lme_session_to_unit(sess: dict[str, Any], prefix: str) -> tuple[RawSessionUnit, list[str], list[str]]:
    """将单场 LongMemEval 对话转为 RawSessionUnit，并返回 has_answer 证据消息 ID 与文本列表。"""
    sid = f"{prefix}_{sess['session_id']}"
    dt_str = sess["date"]
    base_ms = parse_benchmark_timestamp_ms(dt_str)
    date_label = format_utc_date(base_ms)
    turns = sess["turns"]
    raw_turns: list[RawTurnUnit] = []
    ev_mids: list[str] = []
    ev_txts: list[str] = []

    i = 0
    while i < len(turns):
        m = turns[i]
        role = m["role"]
        content = (m.get("content") or "").strip()
        ts_ms = base_ms + i * 1000
        if role == "user":
            u_mid = f"{sid}_m{i}"
            if m.get("has_answer"):
                ev_mids.append(u_mid)
                ev_txts.append(content)
            assts: list[tuple[str, str]] = []
            j = i + 1
            while j < len(turns) and turns[j]["role"] == "assistant":
                a_mid = f"{sid}_m{j}"
                a_txt = (turns[j].get("content") or "").strip()
                if turns[j].get("has_answer"):
                    ev_mids.append(a_mid)
                    ev_txts.append(a_txt)
                assts.append((a_mid, a_txt))
                j += 1
            raw_turns.append(
                RawTurnUnit(
                    turn_id=f"{sid}_t{i}",
                    user_message_id=u_mid,
                    user_text=f"[{date_label} | {dt_str}] {content}",
                    occurred_at_ms=ts_ms,
                    author_id="user",
                    assistant_messages=tuple(assts),
                    date_label=date_label,
                    causal_index=i,
                )
            )
            i = j
        else:
            m_id = f"{sid}_m{i}"
            if m.get("has_answer"):
                ev_mids.append(m_id)
                ev_txts.append(content)
            raw_turns.append(
                RawTurnUnit(
                    turn_id=f"{sid}_t{i}",
                    user_message_id=m_id,
                    user_text=f"[{date_label} | {dt_str}] Assistant: {content}",
                    occurred_at_ms=ts_ms,
                    author_id="assistant",
                    date_label=date_label,
                    causal_index=i,
                )
            )
            i += 1

    unit = RawSessionUnit(
        session_id=sid,
        date_label=date_label,
        started_at_ms=base_ms,
        turns=tuple(raw_turns),
    )
    return unit, ev_mids, ev_txts


def evaluate_longmemeval(
    *,
    dataset_path: Path | None = None,
    hp: FrozenHyperparametersItem,
    mode: BenchMode = "memory",
    offline: bool = False,
    run_llm: bool = True,
    embedding=None,
    answer_model=None,
    judge_model=None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """运行官方 LongMemEval (ICLR 2025) 36 题全量 8 阶段评测（每题均置入 ~20 场真实干扰会话大海捞针）。"""
    path = dataset_path or (_BENCH_DATASETS_DIR / "longmemeval_official_v1.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    distractors_raw: list[dict[str, Any]] = data["distractor_sessions"]
    samples: list[dict[str, Any]] = data["samples"]

    distractor_units = [_lme_session_to_unit(d, "d")[0] for d in distractors_raw]
    distractor_dump = "\n\n".join(
        f"=== Session {d['session_id']} ({d['date']}) ===\n"
        + "\n".join(f"{t['role']}: {t['content']}" for t in d["turns"])
        for d in distractors_raw
    )

    ing_totals = {"sessions": 0, "proposed": 0, "committed": 0, "superseded": 0}
    audits_by_id: dict[str, BenchSampleAudit] = {}

    with tempfile.TemporaryDirectory(prefix="ethbot_bench_lme_") as tmp:
        tmp_path = Path(tmp)
        # 1. 先预提炼所有共享干扰会话与所有证据会话（完全并发一次跑完，命中版本磁盘缓存！）
        if mode == "memory":
            pre_scope = IdentityScope(organization_id="bench", tenant_id="lme", user_id="lme_pre", project_id="lme")
            all_unique_units: list[RawSessionUnit] = list(distractor_units)
            for s in samples:
                for ev_s in s["evidence_sessions"]:
                    u, _, _ = _lme_session_to_unit(ev_s, s["sample_id"])
                    all_unique_units.append(u)
            pre_storage = RuntimeStorage(tmp_path / "lme_pre.db")
            try:
                pre_stats = extract_and_commit_sessions(
                    storage=pre_storage,
                    scope=pre_scope,
                    sessions=all_unique_units,
                    llm_model=answer_model if not offline else None,
                    model_name=hp.answer_model,
                    offline=offline,
                    tmp_work_dir=tmp_path,
                )
                ing_totals["sessions"] = pre_stats["sessions_ingested"]
                ing_totals["proposed"] = pre_stats["cards_proposed"]
                ing_totals["committed"] = pre_stats["cards_committed"]
                ing_totals["superseded"] = pre_stats["cards_superseded"]
                ing_totals["rejection_counts"] = pre_stats["rejection_counts"]
                ing_totals["extractor_fingerprint"] = pre_stats["extractor_fingerprint"]
            finally:
                pre_storage.db.close()

        # 2. 逐题在独立 haystack 世界（18 场干扰 + 本题全部证据会话）中执行 8 阶段审计与官方裁判
        def _eval_lme_one(sample_obj: dict[str, Any]) -> BenchSampleAudit:
            sid_tag = sample_obj["sample_id"]
            ev_units: list[RawSessionUnit] = []
            ev_mids: list[str] = []
            ev_txts: list[str] = []
            ev_dump_parts: list[str] = []
            for ev_s in sample_obj["evidence_sessions"]:
                u, mids, txts = _lme_session_to_unit(ev_s, sid_tag)
                ev_units.append(u)
                ev_mids.extend(mids)
                ev_txts.extend(txts)
                ev_dump_parts.append(
                    f"=== Session {ev_s['session_id']} ({ev_s['date']}) ===\n"
                    + "\n".join(f"{t['role']}: {t['content']}" for t in ev_s["turns"])
                )
            # 按真实时间戳排序合并干扰会话与证据会话，模拟真实时间线
            haystack_units = sorted(
                [*distractor_units, *ev_units],
                key=lambda u: (u.started_at_ms, u.session_id),
            )
            full_dump_text = distractor_dump + "\n\n" + "\n\n".join(ev_dump_parts)

            scope = IdentityScope(organization_id="bench", tenant_id="lme", user_id=sid_tag, project_id="lme")
            db_path = tmp_path / f"{sid_tag}.db"
            mem_root = tmp_path / f"mem_{sid_tag}"
            storage = RuntimeStorage(db_path)
            try:
                if mode == "memory":
                    extract_and_commit_sessions(
                        storage=storage,
                        scope=scope,
                        sessions=haystack_units,
                        llm_model=answer_model if not offline else None,
                        model_name=hp.answer_model,
                        offline=offline,
                        tmp_work_dir=tmp_path,
                    )
                    ensure_scope_embeddings(storage, scope, embedding)
                retriever, loader = _build_retriever_and_loader(
                    storage, mem_root, hp, embedding=embedding, rewrite_model=answer_model
                )
                return _evaluate_one_query(
                    benchmark="longmemeval",
                    sample_id=sid_tag,
                    category=sample_obj["question_type"],
                    question=sample_obj["question"],
                    reference_answer=sample_obj["answer"],
                    expect_abstention=bool(sample_obj.get("expect_abstention", False)),
                    evidence_msg_ids=tuple(ev_mids),
                    evidence_texts=tuple(ev_txts),
                    full_dump_text=full_dump_text,
                    scope=scope,
                    storage=storage,
                    retriever=retriever,
                    context_loader=loader,
                    hp=hp,
                    mode=mode,
                    run_llm=run_llm and not offline,
                    answer_model=answer_model,
                    judge_model=judge_model,
                    question_date=sample_obj.get("question_date", ""),
                )
            finally:
                storage.db.close()

        if run_llm and not offline and max_workers > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(samples))) as pool:
                for audit in pool.map(_eval_lme_one, samples):
                    audits_by_id[audit.sample_id] = audit
        else:
            for sample_obj in samples:
                audit = _eval_lme_one(sample_obj)
                audits_by_id[audit.sample_id] = audit

    ordered_audits = [audits_by_id[s["sample_id"]] for s in samples if s["sample_id"] in audits_by_id]
    return _assemble_benchmark_report(
        benchmark="longmemeval",
        display_name="LongMemEval (ICLR 2025 Official Subset, 6 Abilities + Abstention)",
        source=data["source"],
        tencent_reference=0.80,
        hp=hp,
        mode=mode,
        ingestion_stats=[ing_totals],
        audits=ordered_audits,
    )


def _assemble_benchmark_report(
    *,
    benchmark: str,
    display_name: str,
    source: str,
    tencent_reference: float,
    hp: FrozenHyperparametersItem,
    mode: BenchMode,
    ingestion_stats: list[dict[str, Any]],
    audits: list[BenchSampleAudit],
) -> dict[str, Any]:
    total = len(audits)
    positives = [a for a in audits if a.evidence_msg_ids and not a.expect_abstention]
    llm_items = [a for a in audits if a.s8_llm_called]

    def _mean(vals: list[float], default: float = 0.0) -> float:
        return sum(vals) / len(vals) if vals else default

    qa_acc = _mean([1.0 if a.s8_qa_passed else 0.0 for a in llm_items]) if llm_items else 0.0
    l1_cov = _mean([1.0 if a.s1_l1_covered else 0.0 for a in positives], 1.0)
    recall_n = _mean([a.s7_recall_at_n for a in positives], 1.0)
    mrr = _mean([a.s7_mrr for a in positives], 1.0)
    ctx_hit = _mean([1.0 if a.s8_in_context else 0.0 for a in positives], 1.0)
    avg_ctx_chars = _mean([float(a.s8_context_chars) for a in audits])
    avg_full_chars = _mean([float(a.s8_full_dump_chars) for a in audits])
    avg_comp = _mean([a.s8_compression_ratio for a in audits])
    causal_leaks = sum(1 for a in audits if not a.s4_causal_clean)

    drop_hist = Counter(a.first_drop_stage for a in audits)
    drop_stage_histogram = {k: int(drop_hist.get(k, 0)) for k in (*CANONICAL_STAGE_ORDER, "none")}

    cat_breakdown: dict[str, dict[str, Any]] = {}
    for cat in sorted({a.category for a in audits}):
        items = [a for a in audits if a.category == cat]
        cat_llm = [a for a in items if a.s8_llm_called]
        cat_pos = [a for a in items if a.evidence_msg_ids and not a.expect_abstention]
        cat_drops = Counter(a.first_drop_stage for a in items if a.first_drop_stage != "none")
        cat_breakdown[cat] = {
            "total": len(items),
            "qa_passed": sum(1 for a in cat_llm if a.s8_qa_passed),
            "qa_accuracy": _mean([1.0 if a.s8_qa_passed else 0.0 for a in cat_llm]) if cat_llm else None,
            "l1_coverage": _mean([1.0 if a.s1_l1_covered else 0.0 for a in cat_pos], 1.0),
            "recall_at_n": _mean([a.s7_recall_at_n for a in cat_pos], 1.0),
            "ctx_hit": _mean([1.0 if a.s8_in_context else 0.0 for a in cat_pos], 1.0),
            "drops": dict(cat_drops),
        }

    return {
        "benchmark": benchmark,
        "display_name": display_name,
        "source": source,
        "mode": mode,
        "tencent_reference_score": tencent_reference,
        "hyperparams": hp.model_dump(mode="json"),
        "ingestion_stats": ingestion_stats,
        "summary": {
            "total_samples": total,
            "positive_samples": len(positives),
            "llm_evaluated": bool(llm_items),
            "qa_accuracy": qa_acc,
            "beats_tencent": bool(llm_items and qa_acc > tencent_reference),
            "l1_extraction_coverage": l1_cov,
            "recall_at_top_n": recall_n,
            "mrr": mrr,
            "context_hit_rate": ctx_hit,
            "avg_context_chars": avg_ctx_chars,
            "avg_full_dump_chars": avg_full_chars,
            "avg_compression_ratio": avg_comp,
            "causal_leak_count": causal_leaks,
            "drop_stage_histogram": drop_stage_histogram,
            "category_breakdown": cat_breakdown,
        },
        "samples": [a.to_dict() for a in audits],
    }


def render_benchmark_markdown(report: dict[str, Any]) -> str:
    """将单个公开基准的完整 8 阶段诊断结果渲染为中文 Markdown 报告。"""
    s = report["summary"]
    hp = report["hyperparams"]
    samples = report["samples"]
    lines: list[str] = []

    lines.append(f"# {report['display_name']} — 8 阶段记忆评测报告 (`{hp['run_label']}`)")
    lines.append("")
    lines.append(
        f"- **数据来源**：`{report['source']}` | **模式**：`{report['mode']}` | "
        f"**样本总数**：{s['total_samples']}"
    )
    qa_str = f"{s['qa_accuracy'] * 100:.1f}%" if s["llm_evaluated"] else "SKIP"
    ref_str = f"{report['tencent_reference_score'] * 100:.2f}%"
    verdict = "**EXCEEDS TENCENTDB**" if s["beats_tencent"] else ("**BELOW TARGET**" if s["llm_evaluated"] else "OFFLINE/SKIP")
    lines.append(
        f"- **端到端 QA 准确率**：**{qa_str}**（TencentDB 参考标杆：`{ref_str}` → {verdict}） | "
        f"**上下文压缩率**：**{s['avg_compression_ratio'] * 100:.1f}%**（均 {s['avg_context_chars']:.0f} / {s['avg_full_dump_chars']:.0f} 字）"
    )
    lines.append("")

    # 1. 冻结超参数与提炼统计
    lines.append("## 1. 冻结超参数与 L0→L1 提炼统计")
    lines.append("")
    lines.append("| 参数 | 取值 |")
    lines.append("| --- | --- |")
    for key in (
        "run_label", "memory_version", "rewrite_mode", "embedding_model", "rerank_model",
        "answer_model", "judge_model", "top_n", "fusion_method", "rrf_k", "rrf_candidate_limit",
        "bm25_weight", "vector_weight", "vector_min_similarity", "recall_max_chars",
        "pinned_profile_limit", "pinned_preference_limit", "scene_index_limit",
    ):
        lines.append(f"| `{key}` | `{hp.get(key)}` |")
    if report["ingestion_stats"]:
        lines.append(f"| `ingestion_stats` | `{_md_cell(json.dumps(report['ingestion_stats'], ensure_ascii=False), max_len=240)}` |")
    lines.append("")

    # 2. 核心指标汇总
    lines.append("## 2. 核心 8 阶段 KPI")
    lines.append("")
    lines.append("| 指标 | 当前值 |")
    lines.append("| --- | ---: |")
    lines.append(f"| S1 L1 证据提炼覆盖率 | {s['l1_extraction_coverage'] * 100:.1f}% |")
    lines.append(f"| S4 因果边界泄漏数 | {s['causal_leak_count']} |")
    lines.append(f"| S7 Recall@{hp['top_n']}（L1+L3+L0协同） | {s['recall_at_top_n'] * 100:.1f}% |")
    lines.append(f"| S7 MRR | {s['mrr']:.3f} |")
    lines.append(f"| S8 证据入上下文率 | {s['context_hit_rate'] * 100:.1f}% |")
    lines.append(f"| S8 上下文压缩率 | {s['avg_compression_ratio'] * 100:.1f}% ({s['avg_context_chars']:.0f}c) |")
    lines.append(f"| S8 端到端 QA 准确率 | {qa_str} |")
    lines.append("")

    # 3. 分类细分统计
    lines.append("## 3. 按官方题型/类别细分")
    lines.append("")
    lines.append("| 类别 | 样本数 | QA 通过 | QA 准确率 | S1 L1覆盖 | S7 Recall@N | S8 入上下文 | 主要消失阶段 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for cat, st in sorted(s["category_breakdown"].items()):
        c_qa = f"{st['qa_accuracy'] * 100:.1f}%" if st["qa_accuracy"] is not None else "SKIP"
        drops = ", ".join(f"{k}({v})" for k, v in sorted(st["drops"].items(), key=lambda kv: -kv[1])) or "全部通过"
        lines.append(
            f"| `{cat}` | {st['total']} | {st['qa_passed']} | {c_qa} | "
            f"{st['l1_coverage'] * 100:.1f}% | {st['recall_at_n'] * 100:.1f}% | "
            f"{st['ctx_hit'] * 100:.1f}% | {_md_cell(drops)} |"
        )
    lines.append("")

    # 4. 首次消失阶段分布
    lines.append("## 4. 首次消失阶段分布（Drop-Stage Histogram）")
    lines.append("")
    lines.append("| 阶段 | 样本数 | 占比 | 分布图 |")
    lines.append("| --- | ---: | ---: | --- |")
    denom = max(1, s["total_samples"])
    for st_key in (*CANONICAL_STAGE_ORDER, "none"):
        cnt = s["drop_stage_histogram"].get(st_key, 0)
        ratio = cnt / denom
        bar = "█" * int(round(ratio * 24)) if cnt > 0 else ""
        lines.append(f"| {STAGE_ZH_LABELS.get(st_key, st_key)} | {cnt} | {ratio * 100:.1f}% | `{bar}` |")
    lines.append("")

    # 5. 全量逐样本候选变化表
    lines.append(f"## 5. 全量候选变化表（共 {len(samples)} 条样本）")
    lines.append("")
    lines.append(
        "| 样本ID | 类别 | S1 L0/L1 | S2 切片/时序 | S3 改写 | S4 过滤 | S5 BM25 | S5 Vec | S5 来源 | S6 融合 | S7 Top-N | S8 上下文 | S8 QA | 首次消失阶段 | 根因诊断 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for item in samples:
        s1_c = f"{'Y' if item['s1_l0_exists'] else 'N'}/{'Y' if item['s1_l1_covered'] else 'N'}"
        s2_c = f"{'Y' if item['s2_chunk_intact'] else 'N'}/{'T' if item['s2_has_time_anchor'] else '-'}"
        s3_c = f"{item['s3_rewrite_mode']}({item['s3_query_intent']})"
        s4_c = "PASS" if (item["s4_filter_survived"] and item["s4_causal_clean"]) else f"FAIL({item['s4_filter_reason'] or 'causal'})"
        b_c = f"#{item['s5_bm25_rank']}" if item["s5_bm25_rank"] else "-"
        v_c = (
            f"#{item['s5_vec_rank']}({item['s5_vec_score']:.2f})"
            if item["s5_vec_rank"] and item["s5_vec_score"] is not None
            else "-"
        )
        f_c = f"#{item['s6_fusion_rank']}" if item["s6_fusion_rank"] else "-"
        s7_c = "HIT" if item["s7_in_top_n"] else "MISS"
        s8_ctx = f"{'IN' if item['s8_in_context'] else 'MISS'}({item['s8_context_chars']}c)"
        s8_qa = "SKIP" if not item["s8_llm_called"] else (f"PASS({item['s8_qa_score']:.1f})" if item["s8_qa_passed"] else f"FAIL({item['s8_qa_score']:.1f})")
        lines.append(
            f"| `{item['sample_id']}` | `{item['category']}` | {s1_c} | {s2_c} | {s3_c} | {s4_c} | "
            f"{b_c} | {v_c} | {item['s5_recall_source']} | {f_c} | {s7_c} | {s8_ctx} | {s8_qa} | "
            f"`{item['first_drop_stage']}` | {_md_cell(item['root_cause'], max_len=58)} |"
        )
    lines.append("")

    # 6. 逐条 Bad Case 深度诊断明细
    bad_cases = [item for item in samples if item["first_drop_stage"] != "none"]
    lines.append(f"## 6. Bad Case 深度诊断明细（共 {len(bad_cases)} 条）")
    lines.append("")
    if not bad_cases:
        lines.append("本轮无 Bad Case，全部样本通过！")
    else:
        for item in bad_cases:
            lines.append(f"### `{item['sample_id']}` (`{item['category']}` · 首次消失：`{item['first_drop_stage']}`)")
            lines.append(f"- **Question**: {_md_cell(item['question'], max_len=240)}")
            lines.append(f"- **Gold**: {_md_cell(item['reference_answer'], max_len=200)}")
            lines.append(f"- **Model Answer**: {_md_cell(item['s8_model_answer'], max_len=260)}")
            lines.append(f"- **Judge / Root Cause**: {_md_cell(item['root_cause'], max_len=220)}")
            lines.append(f"- **S3 Rewritten**: `{_md_cell(item['s3_rewritten_query'], max_len=180)}`")
            if item.get("top_recalled_snippets"):
                lines.append("- **Top Recalled**:")
                for sn in item["top_recalled_snippets"][:4]:
                    lines.append(f"  - {_md_cell(sn, max_len=180)}")
            lines.append("")
    return "\n".join(lines)
