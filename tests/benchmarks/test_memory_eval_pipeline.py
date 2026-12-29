"""Offline unit & integration tests for the EthBot memory evaluation pipeline.

All tests run completely offline in seconds with synthetic datasets, mocked LLM/embedding
clients, and REAL EthBot SQLite RuntimeStorage + Memory + MemoryReviewWorker + MemoryRetriever.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.memory_eval.datasets import (
    LoCoMoBundle,
    LoCoMoQuestion,
    LoCoMoSession,
    LoCoMoUtterance,
    PersonaMemBundle,
    PersonaMemMessage,
    PersonaMemQuestion,
    load_locomo_slice,
    load_personamem_slice,
)
from benchmarks.memory_eval.ethbot_harness import EvalBackendConfig, EthBotMemoryHarness
from benchmarks.memory_eval.report import (
    render_locomo_markdown,
    render_personamem_markdown,
    write_report_bundle,
)
from benchmarks.memory_eval.scoring import (
    format_personamem_prompt,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    parse_personamem_mcq_answer,
    recall_at_k,
    score_personamem_mcq,
    token_f1,
)
from tests.prompt_fakes import decode_memory_input, memory_output


# ---- Scoring unit tests ----

def test_personamem_mcq_parser_strict_rules():
    assert parse_personamem_mcq_answer("Reasoning...\n<final_answer> (c)") == ("(c)", ["(c)"])
    assert parse_personamem_mcq_answer("Choice: <FINAL_ANSWER> B") == ("(b)", ["(b)"])
    # Multiple conflicting answers after <final_answer> must fail parsing
    assert parse_personamem_mcq_answer("<final_answer> either (a) or (b)") == (None, ["(a)", "(b)"])
    # Fallback without <final_answer> succeeds ONLY on singleton (x)
    assert parse_personamem_mcq_answer("The best option is (d).") == ("(d)", ["(d)"])
    assert parse_personamem_mcq_answer("Compare (a) and (d).") == (None, ["(a)", "(d)"])

    scored = score_personamem_mcq("Done.\n<final_answer> (a)", "(a)")
    assert scored["correct"] is True
    assert scored["parse_failed"] is False


def test_ir_and_token_f1_metrics():
    assert token_f1("The charity race raised awareness for mental health.", "mental health") > 0.3
    assert token_f1("Adoption agencies", "adoption agencies!") == 1.0
    assert token_f1("", "something") == 0.0

    ranked = [["D1:1"], ["D2:8"], ["D3:1"]]
    assert recall_at_k(ranked, ["D2:8", "D4:9"], 1) == 0.0
    assert recall_at_k(ranked, ["D2:8", "D4:9"], 3) == 0.5
    assert hit_at_k(ranked, ["D2:8"], 2) == 1.0
    assert mrr_at_k(ranked, ["D2:8"]) == 0.5
    assert ndcg_at_k(ranked, ["D2:8"], 5) == pytest.approx(1.0 / 1.5849625, rel=1e-3)


def test_format_personamem_prompt_contains_special_token():
    prompt = format_personamem_prompt("What coffee do I like?", ["(a) Tea", "(b) Oat latte"])
    assert "<final_answer>" in prompt
    assert "(a) Tea" in prompt and "(b) Oat latte" in prompt


# ---- Dataset loader & no-leakage tests ----

def test_load_personamem_and_locomo_from_fixtures(tmp_path: Path):
    q_csv = tmp_path / "questions_32k.csv"
    c_jsonl = tmp_path / "shared_contexts_32k.jsonl"
    cid = "ea6147f6dc11130b410e00146e314d9370b7fff04f994639c4a3d46ce1255e64"

    with q_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "persona_id", "question_id", "question_type", "topic",
                "context_length_in_tokens", "context_length_in_letters",
                "distance_to_ref_in_blocks", "distance_to_ref_in_tokens",
                "num_irrelevant_tokens", "distance_to_ref_proportion_in_context",
                "user_question_or_message", "correct_answer", "all_options",
                "shared_context_id", "end_index_in_shared_context",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "persona_id": "4", "question_id": "q2", "question_type": "recall_user_shared_facts",
            "topic": "coffee", "context_length_in_tokens": "100", "context_length_in_letters": "500",
            "distance_to_ref_in_blocks": "1", "distance_to_ref_in_tokens": "50",
            "num_irrelevant_tokens": "0", "distance_to_ref_proportion_in_context": "50%",
            "user_question_or_message": "User: Recommend a drink.", "correct_answer": "(b)",
            "all_options": repr(["(a) Espresso", "(b) Matcha latte", "(c) Cola", "(d) Water"]),
            "shared_context_id": cid, "end_index_in_shared_context": "5",
        })
        writer.writerow({
            "persona_id": "4", "question_id": "q1", "question_type": "track_full_preference_evolution",
            "topic": "coffee", "context_length_in_tokens": "50", "context_length_in_letters": "250",
            "distance_to_ref_in_blocks": "1", "distance_to_ref_in_tokens": "20",
            "num_irrelevant_tokens": "0", "distance_to_ref_proportion_in_context": "40%",
            "user_question_or_message": "User: What did I drink earlier?", "correct_answer": "(a)",
            "all_options": repr(["(a) Oat latte", "(b) Matcha latte", "(c) Cola", "(d) Water"]),
            "shared_context_id": cid, "end_index_in_shared_context": "3",
        })

    msgs = [
        {"role": "system", "content": "Current user persona: Secret bio"},
        {"role": "user", "content": "User: I love drinking oat latte every morning."},
        {"role": "assistant", "content": "Assistant: Oat latte is great!"},
        {"role": "user", "content": "User: Actually I switched to matcha latte this month."},
        {"role": "assistant", "content": "Assistant: Enjoy the matcha!"},
    ]
    c_jsonl.write_text(json.dumps({cid: msgs}) + "\n", encoding="utf-8")

    bundles = load_personamem_slice(
        "personamem_32k_stratified_v1",
        questions_path=q_csv,
        contexts_path=c_jsonl,
        write_manifest=False,
    )
    assert len(bundles) == 1
    # Must be sorted ascending by end_index (3 before 5)
    assert [q.question_id for q in bundles[0].questions] == ["q1", "q2"]
    assert bundles[0].questions[0].user_question == "What did I drink earlier?"

    locomo_json = tmp_path / "locomo10.json"
    locomo_json.write_text(
        json.dumps([
            {
                "sample_id": "conv-26",
                "conversation": {
                    "speaker_a": "Caroline",
                    "speaker_b": "Melanie",
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                    "session_1": [
                        {"speaker": "Caroline", "dia_id": "D1:1", "text": "I went to the LGBTQ support group yesterday!"},
                        {"speaker": "Melanie", "dia_id": "D1:2", "text": "That sounds wonderful!"},
                    ],
                },
                "qa": [
                    {"question": "When did Caroline go to the LGBTQ support group?", "answer": "7 May 2023", "evidence": ["D1:1"], "category": 2},
                    {"question": "Adversarial ignored", "evidence": ["D1:1"], "category": 5},
                ],
            }
        ]),
        encoding="utf-8",
    )
    lbundles = load_locomo_slice("locomo_conv26_stratified_v1", locomo_path=locomo_json, write_manifest=False)
    assert len(lbundles) == 1
    assert len(lbundles[0].questions) == 1
    assert lbundles[0].questions[0].category_name == "temporal"
    assert lbundles[0].questions[0].evidence_dia_ids == ("D1:1",)


# ---- Fake LLM & Embedding for real EthBot integration test ----

class _FakeEvalModel:
    name = "deepseek"
    model_name = "fake-eval-model"

    def __init__(self):
        self.calls: list[dict] = []

    def chat(self, messages, **kwargs):
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""
        self.calls.append({"system": system, "user": user})

        # 1. EthBot MemoryExtractor call
        if "长期记忆提炼器" in system:
            parsed = decode_memory_input(user)
            cards = []
            for src in parsed.get("sources", []):
                text = src["user_text"]
                if "oat latte" in text.lower():
                    cards.append({
                        "kind": "stable_preference",
                        "subject": "user",
                        "attribute": "coffee_drink",
                        "content": "User loves drinking oat latte every morning.",
                        "keywords": ["oat latte", "coffee", "morning"],
                        "source_turn_refs": [src["turn_id"]],
                    })
                elif "matcha latte" in text.lower():
                    cards.append({
                        "kind": "ongoing_fact",
                        "subject": "drinks",
                        "attribute": "latest_drink",
                        "content": "User switched from oat latte to matcha latte this month.",
                        "keywords": ["matcha latte", "switched", "drink"],
                        "source_turn_refs": [src["turn_id"]],
                    })
                elif "support group" in text.lower():
                    cards.append({
                        "kind": "ongoing_fact",
                        "subject": "Caroline",
                        "attribute": "support_group_visit",
                        "content": "Caroline went to the LGBTQ support group on 7 May 2023.",
                        "keywords": ["Caroline", "LGBTQ", "support group", "May 2023"],
                        "source_turn_refs": [src["turn_id"]],
                    })
            return SimpleNamespace(
                text=memory_output(cards, ensure_ascii=False),
                usage={"prompt_tokens": 120, "completion_tokens": 45},
            )

        # 2. LoCoMo Judge call
        if "evaluation judge" in system.lower():
            model_ans_line = next(
                (line for line in user.splitlines() if line.startswith("Model Answer:")),
                "",
            )
            verdict = "CORRECT" if "7 may 2023" in model_ans_line.lower() else "WRONG"
            return SimpleNamespace(
                text=json.dumps({"verdict": verdict, "reason": "matched date"}),
                usage={"prompt_tokens": 60, "completion_tokens": 15},
            )

        # 3. PersonaMem MCQ answer call
        if "<final_answer>" in user:
            mem_only = system + "\n" + (user.split("</memory-")[0] if "<memory-" in user else "")
            mem_low = mem_only.lower()
            if "matcha latte" in mem_low and "recommend" in user.lower():
                ans = "(b)"
            elif "oat latte" in mem_low and "earlier" in user.lower() and "matcha latte" not in mem_low:
                ans = "(a)"
            else:
                ans = "(d)"
            return SimpleNamespace(
                text=f"Based on memory: <final_answer> {ans}",
                usage={"prompt_tokens": 200, "completion_tokens": 20},
            )

        # 4. LoCoMo QA answer call
        mem_only = system + "\n" + (user.split("</memory-")[0] if "<memory-" in user else "")
        if "7 may 2023" in mem_only.lower():
            return SimpleNamespace(
                text="Caroline went to the LGBTQ support group on 7 May 2023.",
                usage={"prompt_tokens": 180, "completion_tokens": 18},
            )
        return SimpleNamespace(text="I do not know.", usage={"prompt_tokens": 100, "completion_tokens": 6})


class _FakeEmbedding:
    model = "fake-embed-v1"
    dimensions = 4

    def embed_batch(self, texts):
        vecs = []
        for t in texts:
            low = t.lower()
            v = [
                1.0 if ("oat" in low or "coffee" in low or "earlier" in low) else 0.1,
                1.0 if ("matcha" in low or "drink" in low or "recommend" in low) else 0.1,
                1.0 if ("support" in low or "caroline" in low or "lgbtq" in low) else 0.1,
                0.2,
            ]
            vecs.append(tuple(v))
        return tuple(vecs)


def test_real_ethbot_harness_personamem_incremental_no_leakage_and_report(tmp_path: Path):
    bundle = PersonaMemBundle(
        persona_id="4",
        shared_context_id="ea6147f6dc11130b",
        system_preamble="Current user persona: Secret bio",
        messages=(
            PersonaMemMessage(0, "system", "Current user persona: Secret bio", "Current user persona: Secret bio"),
            PersonaMemMessage(1, "user", "User: I love drinking oat latte every morning.", "I love drinking oat latte every morning."),
            PersonaMemMessage(2, "assistant", "Assistant: Nice!", "Nice!"),
            PersonaMemMessage(3, "user", "User: Actually I switched to matcha latte this month.", "Actually I switched to matcha latte this month."),
            PersonaMemMessage(4, "assistant", "Assistant: Enjoy!", "Enjoy!"),
        ),
        questions=(
            PersonaMemQuestion(
                question_id="q1", persona_id="4", shared_context_id="ea6147f6dc11130b",
                end_index=3, question_type="track_full_preference_evolution", topic="coffee",
                user_question="What did I drink earlier?",
                options=("(a) Oat latte", "(b) Matcha latte", "(c) Cola", "(d) Water"),
                correct_answer="(a)", context_length_tokens=50, distance_to_ref_tokens=10,
            ),
            PersonaMemQuestion(
                question_id="q2", persona_id="4", shared_context_id="ea6147f6dc11130b",
                end_index=5, question_type="recall_user_shared_facts", topic="coffee",
                user_question="Recommend a drink for me.",
                options=("(a) Espresso", "(b) Matcha latte", "(c) Cola", "(d) Water"),
                correct_answer="(b)", context_length_tokens=100, distance_to_ref_tokens=10,
            ),
        ),
    )
    cfg = EvalBackendConfig(
        model_name="fake-eval-model",
        enable_embeddings=True,
        cache_dir=tmp_path / "cache",
        use_cache=True,
        max_workers=1,
    )
    harness = EthBotMemoryHarness(cfg, model_factory=_FakeEvalModel, embedding_override=_FakeEmbedding())

    nomem = harness.evaluate_personamem([bundle], slice_id="test_slice", use_memory=False)
    assert nomem["final_answer"]["correct"] == 0

    mem = harness.evaluate_personamem([bundle], slice_id="test_slice", use_memory=True)
    # q1 sees ONLY oat latte (no future matcha leak -> predicts (a)!)
    # q2 sees matcha latte after incremental ingestion -> predicts (b)!
    assert mem["final_answer"]["correct"] == 2
    assert mem["final_answer"]["accuracy"] == 1.0
    assert mem["ingestion"]["active_cards_total"] == 2
    assert mem["ingestion"]["embedding_coverage_rate"] == 1.0
    assert mem["recall_8stage"]["stage4_vector_semantic"]["vector_active_rate"] == 1.0

    # Verify DB cache reuse works cleanly on second run
    mem_cached = harness.evaluate_personamem([bundle], slice_id="test_slice", use_memory=True)
    assert mem_cached["final_answer"]["correct"] == 2
    assert mem_cached["ingestion"]["any_from_cache"] is True

    written = write_report_bundle(
        tmp_path / "reports", dataset="personamem", memory_run=mem, no_memory_run=nomem
    )
    md = written["markdown"].read_text(encoding="utf-8")
    assert "TencentDB Agent Memory" in md
    assert "Stage 4: Vector Semantic" in md
    assert "recall_user_shared_facts" in md


def test_real_ethbot_harness_locomo_evidence_ir_metrics_and_report(tmp_path: Path):
    bundle = LoCoMoBundle(
        sample_id="conv-26",
        speaker_a="Caroline",
        speaker_b="Melanie",
        sessions=(
            LoCoMoSession(
                session_index=1,
                session_key="locomo:conv-26:session_1",
                date_time="1:56 pm on 8 May, 2023",
                timestamp_ms=1683554160000,
                utterances=(
                    LoCoMoUtterance(
                        dia_id="D1:1",
                        session_index=1,
                        session_date_time="1:56 pm on 8 May, 2023",
                        timestamp_ms=1683554160000,
                        speaker="Caroline",
                        text="I went to the LGBTQ support group yesterday on 7 May 2023!",
                    ),
                ),
            ),
        ),
        questions=(
            LoCoMoQuestion(
                question_id="conv-26:q0000",
                sample_id="conv-26",
                category=2,
                category_name="temporal",
                question="When did Caroline go to the LGBTQ support group?",
                answer="7 May 2023",
                evidence_dia_ids=("D1:1",),
            ),
        ),
    )
    cfg = EvalBackendConfig(
        model_name="fake-eval-model",
        enable_embeddings=True,
        cache_dir=tmp_path / "cache",
        use_cache=False,
        max_workers=1,
    )
    harness = EthBotMemoryHarness(cfg, model_factory=_FakeEvalModel, embedding_override=_FakeEmbedding())

    nomem = harness.evaluate_locomo([bundle], slice_id="locomo_test", use_memory=False)
    assert nomem["final_answer"]["correct"] == 0

    mem = harness.evaluate_locomo([bundle], slice_id="locomo_test", use_memory=True)
    assert mem["final_answer"]["correct"] == 1
    assert mem["ingestion"]["ingestion_evidence_recall"] == 1.0
    assert mem["recall_8stage"]["stage7_utility_temporal_rank"]["recall_at_3"] == 1.0
    assert mem["recall_8stage"]["stage7_utility_temporal_rank"]["mrr"] == 1.0
    assert mem["recall_8stage"]["stage8_context_assembly"]["evidence_in_final_context_rate"] == 1.0

    md = render_locomo_markdown(memory_run=mem, no_memory_run=nomem)
    assert "LoCoMo Memory Evaluation Report" in md
    assert "Ground-Truth Evidence Extracted" in md


def test_personamem_heldout_v1_slice_disjoint_and_deterministic(tmp_path: Path):
    from benchmarks.memory_eval.datasets import (
        PERSONAMEM_HELDOUT_V1_CONTEXTS,
        PERSONAMEM_STRATIFIED_V1_CONTEXTS,
    )

    primary_personas = {pid for pid, _ in PERSONAMEM_STRATIFIED_V1_CONTEXTS}
    heldout_personas = {pid for pid, _ in PERSONAMEM_HELDOUT_V1_CONTEXTS}
    assert len(PERSONAMEM_HELDOUT_V1_CONTEXTS) == 5
    assert primary_personas.isdisjoint(heldout_personas)

    q_csv = tmp_path / "questions_32k.csv"
    c_jsonl = tmp_path / "shared_contexts_32k.jsonl"
    p_id, cid = PERSONAMEM_HELDOUT_V1_CONTEXTS[0]
    p_prim, cid_prim = PERSONAMEM_STRATIFIED_V1_CONTEXTS[0]

    with q_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "persona_id", "question_id", "question_type", "topic",
                "context_length_in_tokens", "context_length_in_letters",
                "distance_to_ref_in_blocks", "distance_to_ref_in_tokens",
                "num_irrelevant_tokens", "distance_to_ref_proportion_in_context",
                "user_question_or_message", "correct_answer", "all_options",
                "shared_context_id", "end_index_in_shared_context",
            ],
        )
        writer.writeheader()
        for pid, c_id, qid, end_idx in (
            (p_prim, cid_prim, "q-prim", "3"),
            (p_id, cid, "q-held-late", "5"),
            (p_id, cid, "q-held-early", "3"),
        ):
            writer.writerow({
                "persona_id": pid, "question_id": qid, "question_type": "recall_user_shared_facts",
                "topic": "hobby", "context_length_in_tokens": "100", "context_length_in_letters": "400",
                "distance_to_ref_in_blocks": "1", "distance_to_ref_in_tokens": "30",
                "num_irrelevant_tokens": "0", "distance_to_ref_proportion_in_context": "30%",
                "user_question_or_message": "User: I went hiking yesterday.", "correct_answer": "(a)",
                "all_options": repr(["(a) Trails", "(b) Swimming", "(c) Cooking", "(d) Generic"]),
                "shared_context_id": c_id, "end_index_in_shared_context": end_idx,
            })

    msgs = [
        {"role": "system", "content": "Bio preamble"},
        {"role": "user", "content": "User: I enjoy hiking local trails."},
        {"role": "assistant", "content": "Assistant: Sounds great!"},
        {"role": "user", "content": "User: I bought new hiking boots."},
        {"role": "assistant", "content": "Assistant: Nice boots!"},
    ]
    with c_jsonl.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({cid: msgs}) + "\n")
        fh.write(json.dumps({cid_prim: msgs}) + "\n")

    bundles = load_personamem_slice(
        "personamem_32k_heldout_v1",
        questions_path=q_csv,
        contexts_path=c_jsonl,
        write_manifest=False,
    )
    assert len(bundles) == 1
    assert bundles[0].persona_id == p_id
    assert [q.question_id for q in bundles[0].questions] == ["q-held-early", "q-held-late"]
    assert [q.end_index for q in bundles[0].questions] == [3, 5]

