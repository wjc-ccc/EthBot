"""Tests for strict monotonic 8-stage Memory Recall Funnel, all_cards inventory, entered_context, and embedding worker timestamp preservation."""
from __future__ import annotations

from datetime import datetime, timezone

from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.memory_reranker import MemoryRecognitionReranker
from agent.core.memory.memory_scope import ensure_scope_dir
from agent.core.memory.memory_trace import MemoryTurnTrace
from agent.core.storage.sqlite.memory_digests import put_memory_digest
from agent.core.storage.sqlite.memory_episodes import backfill_episodes, put_episode_embedding
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import put_user_memory
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.memory.items import UserMemoryItem
from agent.types.memory.retrieval import MemoryRetrievalConfig
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord
from agent.types.model import ModelResponse


class _FakeEmbedding:
    model = "fake-embed-v1"
    dimensions = 4

    def __init__(self, vectors_by_text: dict[str, list[float]], default: list[float] | None = None):
        self._map = vectors_by_text
        self._default = default or [1.0, 0.0, 0.0, 0.0]

    def embed_batch(self, texts):
        out = []
        for t in texts:
            matched = None
            for needle, vec in self._map.items():
                if needle in t:
                    matched = vec
                    break
            out.append(list(matched if matched is not None else self._default))
        return out


class _ScriptedRerankModel:
    name = "fake-reranker"

    def __init__(self, response_json: str):
        self._response = response_json

    def chat(self, messages, **kwargs):
        return ModelResponse(text=self._response)


def assert_strict_8stage_funnel_invariants(funnel: dict, expected_entered_refs: set[str] | None = None) -> None:
    assert funnel is not None
    assert funnel["stage_count"] == 8
    stages = funnel["stages"]
    assert len(stages) == 8
    assert [s["stage_index"] for s in stages] == [1, 2, 3, 4, 5, 6, 7, 8]

    eliminated_so_far: set[str] = set()
    prev_passed_ids: set[str] | None = None

    for stage in stages:
        passed = stage["passed"]
        eliminated = stage["eliminated"]
        assert stage["passed_count"] == len(passed)
        assert stage["eliminated_count"] == len(eliminated)
        assert stage["input_count"] == stage["passed_count"] + stage["eliminated_count"]

        passed_ids = {item["item_id"] for item in passed}
        eliminated_ids = {item["item_id"] for item in eliminated}
        assert passed_ids.isdisjoint(eliminated_ids), f"Overlap at stage {stage['stage_index']}"

        current_ids = passed_ids | eliminated_ids
        assert len(current_ids) == stage["input_count"]
        assert current_ids.isdisjoint(eliminated_so_far), (
            f"Eliminated item resurrected at stage {stage['stage_index']}: {current_ids & eliminated_so_far}"
        )

        if prev_passed_ids is not None:
            assert stage["input_count"] == len(prev_passed_ids)
            assert current_ids == prev_passed_ids

        eliminated_so_far |= eliminated_ids
        prev_passed_ids = passed_ids

    if expected_entered_refs is not None:
        stage8_refs = {item["reference"] for item in stages[7]["passed"]}
        assert stage8_refs == expected_entered_refs


def _make_card(
    card_id: str,
    scope: IdentityScope,
    *,
    kind: UserCardKind = UserCardKind.ONGOING_FACT,
    subject: str = "user",
    attribute: str = "note",
    value: str = "",
    keywords: tuple[str, ...] = (),
    status: UserCardStatus = UserCardStatus.ACTIVE,
    embedding: list[float] | None = None,
    updated_at: datetime | None = None,
    source_refs: tuple = (),
) -> UserMemoryItem:
    from agent.types.memory.items import make_slot_key
    attr = attribute if attribute != "note" else f"note_{card_id}"
    return UserMemoryItem(
        card_id=card_id,
        scope_key=scope.storage_key,
        kind=kind,
        slot_key=make_slot_key(kind, subject, attr),
        payload={"subject": subject, "attribute": attr, "content": value},
        keywords=keywords,
        source_refs=source_refs,
        status=status,
        revision=1,
        updated_at=updated_at or datetime(2026, 1, 1, tzinfo=timezone.utc),
        embedding={"model": "fake-embed-v1", "vector": embedding} if embedding is not None else None,
    )


def test_8stage_funnel_full_hierarchical_with_ppr_vector_rerank_and_budget(tmp_path):
    db_path = tmp_path / "agent.db"
    mem_root = tmp_path / "memory"
    storage = RuntimeStorage.open(db_path)
    scope = IdentityScope(scope_kind="user", user_id="u-funnel")

    # Write static user MEMORY.md document
    scope_dir = ensure_scope_dir(mem_root, scope)
    (scope_dir / "MEMORY.md").write_text("# User Manual\n始终保持简洁准确。\n", encoding="utf-8")

    # Write L2 digest
    with storage.db.write() as conn:
        put_memory_digest(
            conn,
            scope.storage_key,
            "用户长期跟踪 Alice 的量子光学实验，最近从激光校准转向低温探测。",
            source_card_count=6,
            source_fingerprint="fp-funnel-1",
        )

    # Seed historical session episodes + current session episode
    past_session = storage.sessions.get_or_create("s:past", scope=scope, channel="frontier", author_id="u-funnel")
    m1 = Message(role="user", content_text="Alice yesterday calibrated the cryostat mirror for quantum optics.", turn_id="t-past-1")
    a1 = Message(role="assistant", content_text="Noted Alice's cryostat mirror calibration.", turn_id="t-past-1")
    past_session.add_message(m1)
    past_session.add_message(a1)
    storage.sessions.commit_turn(
        past_session,
        TurnRecord(turn_id="t-past-1", session_id=past_session.session_id, user_message_id=m1.message_id, started_at=1000, finished_at=1001, status="completed"),
        scope=scope,
    )

    m2 = Message(role="user", content_text="Alice also logged a very long cryostat telemetry report: " + ("quantum " * 45), turn_id="t-past-2")
    a2 = Message(role="assistant", content_text="Stored the long telemetry report.", turn_id="t-past-2")
    past_session.add_message(m2)
    past_session.add_message(a2)
    storage.sessions.commit_turn(
        past_session,
        TurnRecord(turn_id="t-past-2", session_id=past_session.session_id, user_message_id=m2.message_id, started_at=2000, finished_at=2001, status="completed"),
        scope=scope,
    )

    cur_session = storage.sessions.get_or_create("s:cur", scope=scope, channel="frontier", author_id="u-funnel")
    m_cur = Message(role="user", content_text="Alice quantum cryostat current turn question", turn_id="t-cur-1")
    cur_session.add_message(m_cur)
    storage.sessions.commit_turn(
        cur_session,
        TurnRecord(turn_id="t-cur-1", session_id=cur_session.session_id, user_message_id=m_cur.message_id, started_at=3000, finished_at=3001, status="completed"),
        scope=scope,
    )

    with storage.db.write() as conn:
        backfill_episodes(conn, scope_key=scope.storage_key)
        put_episode_embedding(
            conn, "t-past-1", scope_key=scope.storage_key,
            expected_search_text=conn.execute("SELECT search_text FROM memory_episodes WHERE episode_id='t-past-1'").fetchone()[0],
            model="fake-embed-v1", vector=[0.95, 0.31, 0.0, 0.0],
        )
        put_episode_embedding(
            conn, "t-past-2", scope_key=scope.storage_key,
            expected_search_text=conn.execute("SELECT search_text FROM memory_episodes WHERE episode_id='t-past-2'").fetchone()[0],
            model="fake-embed-v1", vector=[0.92, 0.39, 0.0, 0.0],
        )

    # Seed cards covering EVERY elimination path across stages 2..7
    cards = [
        # L3 pinned preference -> Stage 2 pinned_in_l3
        _make_card("c-pinned", scope, kind=UserCardKind.STABLE_PREFERENCE, subject="user", attribute="style",
                   value="Prefers concise bullet summaries.", keywords=("concise", "style")),
        # Disabled card -> Stage 2 disabled_card
        _make_card("c-disabled", scope, subject="Alice", attribute="old_lab",
                   value="Alice used to work in room 101.", keywords=("Alice", "quantum"),
                   status=UserCardStatus.DISABLED, embedding=[0.9, 0.1, 0.0, 0.0]),
        # Subject-isolated card (Bob when query asks about Alice) -> Stage 2 subject_isolation_excluded
        _make_card("c-bob", scope, subject="Bob", attribute="hobby",
                   value="Bob builds wooden sailboats.", keywords=("Bob", "sailboats"),
                   embedding=[0.9, 0.1, 0.0, 0.0]),
        # No BM25 & no embedding -> Stage 3 bm25_miss_no_vector
        _make_card("c-no-match-no-vec", scope, subject="user", attribute="lunch",
                   value="Ate ramen noodles on Tuesday.", keywords=("ramen",), embedding=None),
        # No BM25 & orthogonal vector -> Stage 4 vector_below_threshold
        _make_card("c-low-vec", scope, subject="user", attribute="weather",
                   value="Sunny sky in spring.", keywords=("sunny",), embedding=[0.0, 0.0, 0.0, 1.0]),
        # Hybrid BM25 + Vector seed cards (Alice + quantum + cryostat)
        _make_card("c-seed-1", scope, subject="Alice", attribute="cryostat",
                   value="Alice maintains the helium cryostat optics bench in lab B.",
                   keywords=("Alice", "cryostat", "quantum", "helium"),
                   embedding=[1.0, 0.0, 0.0, 0.0]),
        _make_card("c-seed-2", scope, subject="Alice", attribute="laser",
                   value="Alice aligns the quantum laser interferometer weekly.",
                   keywords=("Alice", "quantum", "interferometer"),
                   embedding=[0.96, 0.28, 0.0, 0.0]),
        _make_card("c-seed-3", scope, subject="Alice", attribute="detector",
                   value="Alice tested a superconducting quantum detector.",
                   keywords=("Alice", "quantum", "detector"),
                   embedding=[0.90, 0.43, 0.0, 0.0]),
        # Extra matching card to be pruned by reranker (Stage 6) or Top-K (Stage 7)
        _make_card("c-extra-4", scope, subject="Alice", attribute="notes",
                   value="Alice keeps quantum optics notebooks in drawer 4.",
                   keywords=("Alice", "quantum", "notebooks"),
                   embedding=[0.85, 0.52, 0.0, 0.0]),
        # 1-hop Entity-Bridge PPR neighbor: shares "helium" & "interferometer" with seeds, no direct "cryostat" query hit,
        # embedding just below vector_min_similarity (0.28) but above bridge_min_cos (~0.18)
        _make_card("c-bridge", scope, subject="Alice", attribute="supplier",
                   value="Helium gas cylinder supplier delivers to lab B for the interferometer.",
                   keywords=("helium", "interferometer", "supplier"),
                   embedding=[0.24, 0.97, 0.0, 0.0]),
    ]
    with storage.db.write() as conn:
        for c in cards:
            put_user_memory(conn, c)

    fake_embedding = _FakeEmbedding({"quantum": [1.0, 0.0, 0.0, 0.0]})
    # Reranker selects C1, C2, C3, E1, E2 — pruning C4/C5 at Stage 6!
    reranker = MemoryRecognitionReranker(
        _ScriptedRerankModel('{"selected": ["C1", "C2", "C3", "E1", "E2"]}'),
        max_candidates=20,
        max_selected=10,
    )
    retrieval_cfg = MemoryRetrievalConfig(
        reranker_enabled=True,
        reranker_min_candidates=4,
        vector_min_similarity=0.28,
        episode_vector_min_similarity=0.30,
    )
    # Tight l1_limit=2 (so 3rd reranked card gets eliminated at Stage 7 limit_truncated)
    # Tight episode_max_chars=260 (so 2nd long episode gets eliminated at Stage 8 char_budget_exceeded)
    context_cfg = MemoryContextConfig(
        experience_limit=2,
        episode_limit=2,
        episode_max_chars=260,
    )
    retriever = MemoryRetriever(
        storage.db,
        document_root=mem_root,
        config=retrieval_cfg,
        context_config=context_cfg,
        embedding=fake_embedding,
        reranker=reranker,
    )
    loader = MemoryContextLoader(
        root=mem_root,
        document_registry=storage.documents,
        experience_retriever=retriever,
        config=context_cfg,
    )

    turn_trace = MemoryTurnTrace(scope_key=scope.storage_key, session_id=cur_session.session_id)
    turn_trace.bind("t-cur-1", m_cur)
    with turn_trace.activate():
        snapshot = loader.freeze(scope, session_id=cur_session.session_id, query="What is Alice doing with the quantum cryostat?")
        req_messages = [
            {"role": "system", "content": snapshot.render_manual()},
            {"role": "user", "content": snapshot.render_experience() or ""},
        ]
        step_id = turn_trace.request(
            req_messages, iteration=1, attempt=1, snapshot=snapshot, session=cur_session, included_message_ids=(),
        )
        turn_trace.request_finished(step_id)

    run = turn_trace.finish(status="succeeded")
    steps_by_name = {s.name: s for s in run.steps}

    # Verify memory.digest step traced
    assert "memory.digest" in steps_by_name
    assert steps_by_name["memory.digest"].outputs["has_digest"] is True
    assert steps_by_name["memory.digest"].outputs["source_ref"] == "digest:l2"

    # Verify model.request explicitly itemizes digest:l2
    req_injections = steps_by_name["model.request"].outputs["injections"]
    assert any(inj["source_ref"] == "digest:l2" and inj["reason"] == "l2_digest" for inj in req_injections)

    # Verify 8-stage funnel strict invariants
    recall_outputs = steps_by_name["memory.recall"].outputs
    funnel = recall_outputs["recall_funnel"]
    expected_dynamic_refs = {entry.reference for entry in snapshot.experience_entries}
    assert_strict_8stage_funnel_invariants(funnel, expected_entered_refs=expected_dynamic_refs)

    stages = {s["stage_index"]: s for s in funnel["stages"]}
    # Stage 2 eliminations: pinned, disabled, Bob subject isolation, current session episode
    s2_reasons = {it["item_id"]: it["reason"] for it in stages[2]["eliminated"]}
    assert s2_reasons["card:c-pinned"] == "pinned_in_l3"
    assert s2_reasons["card:c-disabled"] == "disabled_card"
    assert s2_reasons["card:c-bob"] == "subject_isolation_excluded"
    assert s2_reasons["episode:t-cur-1"] == "current_session_episode"

    # Stage 3 elimination: no BM25 and no embedding
    s3_reasons = {it["item_id"]: it["reason"] for it in stages[3]["eliminated"]}
    assert s3_reasons["card:c-no-match-no-vec"] == "bm25_miss_no_vector"

    # Stage 4 elimination: vector below threshold
    s4_reasons = {it["item_id"]: it["reason"] for it in stages[4]["eliminated"]}
    assert s4_reasons["card:c-low-vec"] == "vector_below_threshold"

    # Stage 6 reranker pruned at least one non-selected item
    assert stages[6]["metadata"]["reranker_used"] is True
    assert any(it["reason"] == "rerank_pruned" for it in stages[6]["eliminated"])

    # Stage 7 Top-K truncation eliminated the 3rd reranked L1 card
    assert any(it["reason"] == "limit_truncated" for it in stages[7]["eliminated"])

    # Stage 8 char budget eliminated the oversized 2nd episode
    s8_elim_reasons = {it["item_id"]: it["reason"] for it in stages[8]["eliminated"]}
    assert s8_elim_reasons.get("episode:t-past-2") == "char_budget_exceeded"

    # Verify all_cards inventory has EVERY card in scope with accurate outcome & elimination stage
    all_cards = recall_outputs["all_cards"]
    assert len(all_cards) == len(cards)
    by_cid = {c["card_id"]: c for c in all_cards}
    assert by_cid["c-pinned"]["final_outcome"] == "pinned_in_l3"
    assert by_cid["c-pinned"]["entered_context"] is True
    assert by_cid["c-disabled"]["final_outcome"] == "eliminated"
    assert by_cid["c-disabled"]["eliminated_at_stage"] == 2
    assert by_cid["c-disabled"]["eliminated_reason"] == "disabled_card"
    assert by_cid["c-low-vec"]["eliminated_at_stage"] == 4
    assert by_cid["c-low-vec"]["eliminated_reason"] == "vector_below_threshold"
    entered_cids = {c["card_id"] for c in all_cards if c["final_outcome"] == "entered_context"}
    assert len(entered_cids) == 2

    # Verify entered_context includes DOC + L3 + L2 + L1 + L0
    entered_context = steps_by_name["memory.freeze"].outputs["entered_context"]
    entered_layers = {item["layer"] for item in entered_context}
    assert {"DOC", "L3", "L2", "L1", "L0"}.issubset(entered_layers)
    assert any(item["reference"] == "digest:l2" for item in entered_context)


def test_8stage_funnel_bm25_only_fallback(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "bm25.db")
    scope = IdentityScope(scope_kind="user", user_id="u-bm25")
    with storage.db.write() as conn:
        put_user_memory(
            conn,
            _make_card("c-hit", scope, attribute="deployment", value="Docker compose deployment checklist", keywords=("docker", "compose")),
        )
        put_user_memory(
            conn,
            _make_card("c-miss", scope, attribute="gardening", value="Gardening tips for tomatoes", keywords=("tomatoes",)),
        )

    retriever = MemoryRetriever(storage.db, embedding=None, reranker=None)
    l1_hits, _, l0_hits, _, _, s6 = retriever.recall_hierarchical(scope, "docker compose")
    funnel = s6["recall_funnel"]
    expected = {h.reference for h in (*l1_hits, *l0_hits)}
    assert_strict_8stage_funnel_invariants(funnel, expected_entered_refs=expected)

    stages = {s["stage_index"]: s for s in funnel["stages"]}
    s3_elim = {it["item_id"]: it["reason"] for it in stages[3]["eliminated"]}
    assert s3_elim["card:c-miss"] == "bm25_no_match"
    assert stages[4]["eliminated_count"] == 0
    assert {it["reference"] for it in stages[8]["passed"]} == {"card:c-hit"}


def test_8stage_funnel_empty_query_eliminates_all_at_stage1(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "empty.db")
    scope = IdentityScope(scope_kind="user", user_id="u-empty")
    with storage.db.write() as conn:
        put_user_memory(
            conn,
            _make_card("c-pref", scope, kind=UserCardKind.STABLE_PREFERENCE, subject="user", value="Always reply in Chinese."),
        )
        put_user_memory(conn, _make_card("c-fact", scope, value="Works in Shanghai."))

    retriever = MemoryRetriever(storage.db, embedding=None, reranker=None)
    loader = MemoryContextLoader(root=tmp_path / "mem", experience_retriever=retriever)
    snapshot = loader.freeze(scope, session_id="s1", query="   ", persist=False)

    recall_step = next(s for s in snapshot.trace_steps if s.name == "memory.recall")
    funnel = recall_step.outputs["recall_funnel"]
    assert_strict_8stage_funnel_invariants(funnel, expected_entered_refs=set())
    stages = funnel["stages"]
    assert stages[0]["input_count"] == 2
    assert stages[0]["passed_count"] == 0
    assert stages[0]["eliminated_count"] == 2
    assert all(it["reason"] == "empty_query" for it in stages[0]["eliminated"])
    for st in stages[1:]:
        assert st["input_count"] == 0 and st["passed_count"] == 0 and st["eliminated_count"] == 0

    all_cards = {c["card_id"]: c for c in recall_step.outputs["all_cards"]}
    assert all_cards["c-pref"]["final_outcome"] == "pinned_in_l3"
    assert all_cards["c-pref"]["entered_context"] is True
    assert all_cards["c-fact"]["final_outcome"] == "eliminated"
    assert all_cards["c-fact"]["eliminated_at_stage"] == 1
    assert all_cards["c-fact"]["eliminated_reason"] == "empty_query"


def test_embedding_worker_preserves_updated_at(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "embed.db")
    scope = IdentityScope(scope_kind="user", user_id="u-embed")
    original_ts = datetime(2025, 3, 10, 8, 30, 0, tzinfo=timezone.utc)
    card = _make_card("c-ts", scope, value="Prefers dark mode editor", updated_at=original_ts)
    with storage.db.write() as conn:
        put_user_memory(conn, card, now=original_ts)

    worker = MemoryEmbeddingWorker(
        storage,
        embedding=_FakeEmbedding({"dark mode": [0.5, 0.5, 0.5, 0.5]}),
        config=MemoryExperienceConfig(enabled=True),
    )
    res = worker.run_once(scope=scope)
    assert res.embedded == 1

    refreshed = storage.memory.get("c-ts", scope_key=scope.storage_key)
    assert refreshed is not None
    assert refreshed.embedding is not None
    assert refreshed.embedding["model"] == "fake-embed-v1"
    assert refreshed.updated_at == original_ts
