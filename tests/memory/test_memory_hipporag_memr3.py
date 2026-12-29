"""Unit and integration tests for HippoRAG 2 Entity-Bridge PPR, 4-field BM25, and Assistant-Aware L2 Consolidation."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from agent.core.memory.memory_bm25 import MemoryBM25
from agent.core.memory.memory_consolidator import MemoryDigestConsolidator
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_graph import EntityBridgeGraph
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_digests import (
    chronological_l0_l1_timeline,
    extract_assistant_highlights,
)
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import put_user_memory
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message
from agent.types.memory.categories import UserCardKind
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.review_scheduler import MemoryScheduleConfig
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord


def _card(
    scope: IdentityScope,
    *,
    card_id: str,
    subject: str,
    attribute: str,
    content: str,
    keywords: tuple[str, ...] = (),
    kind: UserCardKind = UserCardKind.ONGOING_FACT,
    source_msg: str = "m1",
) -> UserMemoryItem:
    return UserMemoryItem(
        card_id=card_id,
        scope_key=scope.storage_key,
        kind=kind,
        slot_key=make_slot_key(kind, subject, attribute),
        payload={"subject": subject, "attribute": attribute, "content": content},
        keywords=keywords,
        source_refs=(CardSourceRefItem(source_type="message", source_id=source_msg),),
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )


def _commit_turn(storage, scope, session_key, turn_id, user_text, *, assistant_text="", ts_ms=1_700_000_000_000):
    session = storage.sessions.get_or_create(session_key, scope=scope, channel="eval")
    u = session.add_message(
        Message(
            message_id=f"m-u-{turn_id}",
            role="user",
            content_text=user_text,
            turn_id=turn_id,
            created_at=ts_ms,
        )
    )
    if assistant_text:
        session.add_message(
            Message(
                message_id=f"m-a-{turn_id}",
                role="assistant",
                content_text=assistant_text,
                turn_id=turn_id,
                created_at=ts_ms + 500,
                status="completed",
            )
        )
    turn = TurnRecord(
        turn_id=turn_id,
        session_id=session.session_id,
        user_message_id=u.message_id,
        started_at=ts_ms,
        finished_at=ts_ms + 600,
        status="completed",
    )
    storage.sessions.commit_turn(session, turn, scope=scope)
    return session, turn, u


def test_four_field_weighted_bm25_field_priority():
    scope = IdentityScope(tenant_id="cli", user_id="u1")
    bm25 = MemoryBM25()
    c_body = _card(
        scope,
        card_id="c-body",
        subject="user",
        attribute="general_note",
        content="Briefly glanced at Origami folding once in a café.",
        keywords=("cafe",),
    )
    c_attr = _card(
        scope,
        card_id="c-attr",
        subject="user",
        attribute="origami_club",
        content="Weekly craft session every Tuesday evening.",
        keywords=("craft",),
    )
    c_kw = _card(
        scope,
        card_id="c-kw",
        subject="user",
        attribute="hobby",
        content="Enjoys folding paper cranes on weekends.",
        keywords=("Origami", "paper"),
    )
    c_subj = _card(
        scope,
        card_id="c-subj",
        subject="Origami",
        attribute="schedule",
        content="Meets every Thursday at the studio.",
        keywords=("studio",),
    )

    ranked = bm25.rank((c_body, c_attr, c_kw, c_subj), "Origami")
    ordered_ids = [c.card_id for c, _ in ranked]
    assert ordered_ids[0] == "c-subj"
    assert ordered_ids.index("c-kw") < ordered_ids.index("c-body")
    assert ordered_ids.index("c-attr") < ordered_ids.index("c-body")


def test_hipporag2_entity_bridge_ppr_and_hub_dampening(tmp_path):
    storage = RuntimeStorage.open(
        tmp_path / "ppr.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope = IdentityScope(tenant_id="cli", user_id="u1")

    # Seed card directly matches "Matt Patterson concert"
    c_seed = _card(
        scope,
        card_id="c-seed",
        subject="Melanie",
        attribute="concert_august",
        content="Melanie saw Matt Patterson perform live at the Riverside amphitheater.",
        keywords=("Melanie", "Matt Patterson", "amphitheater", "live music"),
        source_msg="m-u-t1",
    )
    # 1-hop bridge card has ZERO overlap with "Matt Patterson", connected via rare bridge "amphitheater" & "live music"
    c_bridge = _card(
        scope,
        card_id="c-bridge",
        subject="Melanie",
        attribute="concert_summer",
        content="Summer Sounds played an unforgettable set at the Riverside amphitheater with live music.",
        keywords=("Melanie", "Summer Sounds", "amphitheater", "live music"),
        source_msg="m-u-t2",
    )
    # Unrelated noise cards sharing only the high-DF hub "Melanie"
    noise = [
        _card(
            scope,
            card_id=f"c-noise-{i}",
            subject="Melanie",
            attribute=f"chore_{i}",
            content=f"Melanie bought groceries item {i} at the corner store.",
            keywords=("Melanie", "groceries"),
            source_msg=f"m-n-{i}",
        )
        for i in range(12)
    ]
    # Cross-project card that must remain isolated
    c_other_proj = _card(
        scope,
        card_id="c-helios",
        subject="Helios",
        attribute="amphitheater_event",
        content="Helios team hosted a live music hackathon at the Riverside amphitheater.",
        keywords=("Helios", "amphitheater", "live music"),
        source_msg="m-h-1",
    )
    with storage.db.write() as conn:
        for c in (c_seed, c_bridge, *noise, c_other_proj):
            put_user_memory(conn, c)

    # Verify hub dampening suppresses corpus-wide "melanie" relative to rare bridge "amphitheater"
    graph = EntityBridgeGraph.from_memories(cards=(c_seed, c_bridge, *noise))
    assert graph.hub_weight("amphitheater") > graph.hub_weight("melanie")

    retriever = MemoryRetriever(storage.db, memory_jobs=storage.memory_jobs)
    loader = MemoryContextLoader(
        tmp_path / "memory",
        documents=MarkdownDocuments(tmp_path / "memory", storage.db),
        experience_retriever=retriever,
    )
    snap = loader.freeze(scope, session_id="s-new", query="Did Melanie see Matt Patterson?")
    recalled_ids = [e.card_id for e in snap.experience_entries if e.card_id]
    assert "c-seed" in recalled_ids
    # 1-hop Entity-Bridge PPR pulls in c-bridge ("Summer Sounds") cleanly!
    assert "c-bridge" in recalled_ids
    # Cross-project card Helios must NOT leak when querying Melanie!
    assert "c-helios" not in recalled_ids


def test_assistant_aware_l0_l2_consolidation_preserves_prior_suggestions(tmp_path):
    storage = RuntimeStorage.open(
        tmp_path / "asst_l2.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope = IdentityScope(tenant_id="cli", user_id="u1")

    _commit_turn(
        storage,
        scope,
        "s1",
        "t1",
        "I want to explore psychological theories about love and emotions.",
        assistant_text=(
            "That sounds wonderful! You could explore Attachment Theory for adult relationships, "
            "the Triangular Theory of Love, or Love Languages as starting frameworks."
        ),
        ts_ms=1_700_000_001_000,
    )
    _commit_turn(
        storage,
        scope,
        "s1",
        "t2",
        "I also listen to financial podcasts on my commute.",
        assistant_text="Great habit! Consider trying The Investment Journey Podcast for deeper risk analysis.",
        ts_ms=1_700_000_002_000,
    )
    _commit_turn(
        storage,
        scope,
        "s1",
        "t3",
        "I prefer relaxed weekend hikes.",
        assistant_text="Nice!",
        ts_ms=1_700_000_003_000,
    )

    # Even when ALL user turns are already covered by L1 cards, assistant suggestions must still enter L2 timeline!
    cards = [
        _card(
            scope,
            card_id="c1",
            subject="user",
            attribute="psychology_interest",
            content="User wants to explore psychological theories about love and emotions.",
            keywords=("psychology", "love"),
            source_msg="m-u-t1",
        ),
        _card(
            scope,
            card_id="c2",
            subject="user",
            attribute="commute_podcasts",
            content="User listens to financial podcasts on their commute.",
            keywords=("podcasts", "finance"),
            source_msg="m-u-t2",
        ),
        _card(
            scope,
            card_id="c3",
            subject="user",
            attribute="hiking",
            content="User prefers relaxed weekend hikes.",
            keywords=("hikes",),
            source_msg="m-u-t3",
        ),
    ]
    with storage.db.write() as conn:
        for c in cards:
            put_user_memory(conn, c)
        timeline, active_count, _ = chronological_l0_l1_timeline(conn, scope.storage_key)

    assert active_count == 3
    joined = "\n".join(item["text"] for item in timeline)
    assert "Attachment Theory" in joined
    assert "Triangular Theory of Love" in joined
    assert "Investment Journey Podcast" in joined
    # Pure short pleasantry ("Nice!") should not add noise
    assert not any(item["kind"] == "assistant_reply" and "Nice!" in item["text"] for item in timeline)

    # Verify extract_assistant_highlights strips filler lead-in
    hl = extract_assistant_highlights(
        "That sounds wonderful! You should consider joining a local book club or trying indie literary magazines."
    )
    assert not hl.startswith("That sounds wonderful")
    assert "local book club" in hl

    # Verify consolidator passes assistant highlights into model prompt
    prompts_seen: list[str] = []

    class _Model:
        def chat(self, messages, **kwargs):
            prompts_seen.append(messages[-1]["content"])
            return SimpleNamespace(
                text=(
                    "### 1. Core Profile\n- Interested in psychology, finance, hiking.\n\n"
                    "### 2. Evolution\n- Stable.\n\n"
                    "### 3. Inventory & Prior Suggestions\n- Prior suggestions: Attachment Theory, Triangular Theory of Love, Investment Journey Podcast."
                )
            )

    res = MemoryDigestConsolidator(storage, _Model(), min_cards=3).run_once(scope)
    assert res.updated == 1
    assert "Attachment Theory" in prompts_seen[0]


def test_memr3_stage1_query_intent_classification():
    from agent.core.memory.memory_intent import analyze_query_intent

    i_list = analyze_query_intent("What activities has Melanie done with her family?")
    assert i_list.primary_intent == "multi_hop_list"
    assert i_list.ppr_weight_multiplier > 1.0
    assert i_list.l1_pool_limit >= 22

    i_traits = analyze_query_intent("What personality traits might Melanie say Caroline has?")
    assert i_traits.primary_intent == "multi_hop_list"
    assert i_traits.l0_pool_limit >= 14

    i_evo = analyze_query_intent("Why did I discontinue my weekly newsletter?")
    assert i_evo.primary_intent == "evolution_or_reason"
    assert i_evo.has_change_or_reason_cue is True

    i_rec = analyze_query_intent("Can you suggest a thought-provoking podcast for my commute?")
    assert i_rec.primary_intent == "recommendation_or_ideation"
    assert i_rec.preference_boost > 1.0

    i_fact = analyze_query_intent("I attended a salsa dancing class recently.")
    assert i_fact.primary_intent == "fact_recall"


def test_stage6_recognition_memory_reranker_promotion_and_fallback(tmp_path):
    from agent.core.memory.memory_reranker import MemoryRecognitionReranker
    from agent.types.memory.retrieval import MemoryRetrievalConfig

    storage = RuntimeStorage.open(
        tmp_path / "rerank.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope = IdentityScope(tenant_id="cli", user_id="u1")

    # Populate 7 active cards + 2 episodes so pool >= reranker_min_candidates
    cards = [
        _card(
            scope,
            card_id=f"c-noise-{i}",
            subject="Caroline",
            attribute=f"adoption_note_{i}",
            content=f"Caroline thought about adoption step {i} and felt excited about adoption.",
            keywords=("Caroline", "adoption"),
            source_msg=f"m-n-{i}",
        )
        for i in range(1, 7)
    ]
    c_target = _card(
        scope,
        card_id="c-book",
        subject="Caroline",
        attribute="book_note",
        content="Caroline mentioned reading a book about adoption journeys.",
        keywords=("Caroline", "adoption", "book"),
        source_msg="m-u-t1",
    )
    with storage.db.write() as conn:
        for c in (*cards, c_target):
            put_user_memory(conn, c)

    _commit_turn(
        storage,
        scope,
        "s1",
        "t1",
        "Caroline: Do your research, find an adoption agency or lawyer, gather documents, and prepare emotionally.",
        ts_ms=1_700_000_001_000,
    )
    _commit_turn(
        storage,
        scope,
        "s1",
        "t2",
        "Caroline: I am so happy to start adoption soon!",
        ts_ms=1_700_000_002_000,
    )

    class _MockRerankModel:
        def chat(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            # Pick the E* episode (#1) that contains "agency or lawyer" + C* card (#2) with "book"
            ep_ids = []
            card_ids = []
            for line in prompt.splitlines():
                if line.startswith("[E") and "agency or lawyer" in line:
                    ep_ids.append(line.split("]", 1)[0][1:])
                elif line.startswith("[C") and "book" in line:
                    card_ids.append(line.split("]", 1)[0][1:])
            # Include a bogus ID to verify strict grounding drops invented IDs
            chosen = [*ep_ids, *card_ids, "C999"]
            return SimpleNamespace(text='```json\n{"selected": ' + str(chosen).replace("'", '"') + "}\n```")

    reranker = MemoryRecognitionReranker(_MockRerankModel())
    retriever = MemoryRetriever(
        storage.db,
        memory_jobs=storage.memory_jobs,
        config=MemoryRetrievalConfig(reranker_min_candidates=4),
        reranker=reranker,
    )
    l1_hits, l1_cands, l0_hits, l0_cands, _, s6 = retriever.recall_hierarchical(
        scope,
        "What advice does Caroline give for getting started with adoption?",
        limit=4,
        episode_limit=2,
        exclude_session_id="s-now",
    )
    assert s6["mode"] == "hipporag2_ppr_recognition_rerank"
    assert s6["reranker_selected"] == 2
    assert l1_hits[0].card_id == "c-book"
    assert l0_hits[0].reference == "message:m-u-t1"
    # Verify unified score puts the reranker's #1 pick (E* episode) at the very top overall
    top_l0 = next(c for c in l0_cands if c["user_message_id"] == "m-u-t1")
    top_l1 = next(c for c in l1_cands if c["card_id"] == "c-book")
    assert top_l0["score"] > top_l1["score"]

    # Verify graceful fallback when reranker LLM raises an error
    class _FailingModel:
        def chat(self, messages, **kwargs):
            raise RuntimeError("reranker timeout")

    fallback_retriever = MemoryRetriever(
        storage.db,
        memory_jobs=storage.memory_jobs,
        config=MemoryRetrievalConfig(reranker_min_candidates=4),
        reranker=MemoryRecognitionReranker(_FailingModel()),
    )
    fb_l1, _, fb_l0, _, _, fb_s6 = fallback_retriever.recall_hierarchical(
        scope,
        "What advice does Caroline give for getting started with adoption?",
        limit=4,
        episode_limit=2,
        exclude_session_id="s-now",
    )
    assert fb_s6["mode"] == "hipporag2_ppr_intent_fallback"
    assert "RuntimeError" in (fb_s6["reranker_error"] or "")
    assert len(fb_l1) > 0 and len(fb_l0) > 0


def test_memory_snapshot_personalization_principle_gating():
    from agent.types.memory.snapshot import ExperienceEntry, MemorySnapshot

    scope = IdentityScope(tenant_id="cli", user_id="u1")
    empty_snap = MemorySnapshot(scope=scope, session_id="s1", built_at=0.0)
    assert "Personalization Principle" not in empty_snap.render_manual()

    digest_snap = MemorySnapshot(
        scope=scope,
        session_id="s1",
        built_at=0.0,
        digest="### 1. Core Profile\n- Enjoys indie cinema.",
    )
    manual_with_digest = digest_snap.render_manual()
    assert "Personalization Principle" in manual_with_digest
    assert "<memory-digest>" in manual_with_digest

    pinned_snap = MemorySnapshot(
        scope=scope,
        session_id="s1",
        built_at=0.0,
        pinned_preferences=(
            ExperienceEntry(
                reference="card:c1",
                match_reason="常驻全局偏好",
                content="Prefers concise explanations.",
                kind="stable_preference",
                card_id="c1",
                revision=1,
            ),
        ),
    )
    assert "Personalization Principle" in pinned_snap.render_manual()


def test_entity_scoped_query_widens_stage6_recognition_pool(tmp_path):
    from agent.core.memory.memory_reranker import MemoryRecognitionReranker
    from agent.types.memory.retrieval import MemoryRetrievalConfig

    storage = RuntimeStorage.open(
        tmp_path / "entity_pool.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope = IdentityScope(tenant_id="cli", user_id="u1")
    with storage.db.write() as conn:
        for i in range(1, 22):
            put_user_memory(
                conn,
                _card(
                    scope,
                    card_id=f"c-mel-{i}",
                    subject="Melanie",
                    attribute=f"trip_{i}",
                    content=f"Melanie enjoyed outdoor trip {i} with her family and kids.",
                    keywords=("Melanie", "family", "outdoor"),
                    source_msg=f"m-mel-{i}",
                ),
            )
        for i in range(1, 22):
            put_user_memory(
                conn,
                _card(
                    scope,
                    card_id=f"c-usr-{i}",
                    subject="user",
                    attribute=f"hobby_{i}",
                    content=f"User enjoyed outdoor hobby {i} on weekends.",
                    keywords=("outdoor", "hobby"),
                    source_msg=f"m-usr-{i}",
                ),
            )

    seen_l1_counts: list[int] = []

    class _CountingRerankerModel:
        def chat(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            l1_slots = [ln for ln in prompt.splitlines() if ln.startswith("[C")]
            seen_l1_counts.append(len(l1_slots))
            return SimpleNamespace(text='{"selected": ["C1", "C2"]}')

    retriever = MemoryRetriever(
        storage.db,
        memory_jobs=storage.memory_jobs,
        config=MemoryRetrievalConfig(reranker_min_candidates=4),
        reranker=MemoryRecognitionReranker(_CountingRerankerModel()),
    )

    # Named-entity scoped fact_recall widens Stage 6 L1 pool to 20
    retriever.recall_hierarchical(
        scope,
        "Tell me about Melanie's outdoor family trips.",
        limit=8,
        episode_limit=6,
        exclude_session_id="s-now",
    )
    # Unscoped user-self fact_recall keeps tight Stage 6 L1 pool of 14
    retriever.recall_hierarchical(
        scope,
        "I enjoyed an outdoor hobby recently.",
        limit=8,
        episode_limit=6,
        exclude_session_id="s-now",
    )
    assert seen_l1_counts == [20, 14]



