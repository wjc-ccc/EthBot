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
