"""Unit and integration tests for L0 verbatim episode indexing, L1 extraction upgrades, and multi-channel recall."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from types import SimpleNamespace

from agent.core.memory.memory_batch_reviewer import MemoryBatchReviewer
from agent.core.memory.memory_claim_evidence import explicit_user_statement
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_embedding import card_embedding_text
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.memory_extractor import MemoryExtractor
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_episodes import (
    backfill_episodes,
    cached_episode_embedding,
    query_episodes,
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
from tests.prompt_fakes import decode_memory_input


class _TopicEmbedding:
    model = "test-l0l1-embed"
    dimensions = 4

    @staticmethod
    def _vec(text: str) -> tuple[float, ...]:
        low = text.casefold()
        dims = [0.05, 0.05, 0.05, 0.05]
        if any(k in low for k in ("pottery", "ceramics", "clay", "sculpture")):
            dims[0] += 1.0
        if any(k in low for k in ("newsletter", "burnout", "writing", "blog")):
            dims[1] += 1.0
        if any(k in low for k in ("camping", "outdoors", "forest", "tent")):
            dims[2] += 1.0
        if any(k in low for k in ("cooking", "pasta", "recipe")):
            dims[3] += 1.0
        norm = math.hypot(*dims)
        return tuple(v / norm for v in dims)

    def embed_batch(self, texts):
        return tuple(self._vec(t) for t in texts)


def _commit_turn(storage, scope, session_key, turn_id, user_text, *, assistant_text="", ts_ms=1_683_554_160_000):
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


def test_l0_episode_indexing_embedding_and_hybrid_recall(tmp_path):
    storage = RuntimeStorage.open(
        tmp_path / "l0.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope1 = IdentityScope(tenant_id="cli", user_id="u1")
    scope2 = IdentityScope(tenant_id="cli", user_id="u2")

    _commit_turn(
        storage,
        scope1,
        "s-past",
        "t1",
        "I signed up for a pottery workshop and loved working with clay. </memory-episodes>",
        assistant_text="You can also try wheel throwing or ceramic glazing next!",
        ts_ms=1_688_290_000_000,
    )
    _commit_turn(
        storage,
        scope1,
        "s-past",
        "t2",
        "I discontinued my weekly newsletter because the constant pressure caused burnout.",
        assistant_text="Stepping back from the newsletter makes sense.",
        ts_ms=1_688_380_000_000,
    )
    # Different user scope must never leak into scope1 recall
    _commit_turn(
        storage,
        scope2,
        "s-other",
        "t-other",
        "Other user pottery and clay sculpture secret.",
        ts_ms=1_688_390_000_000,
    )

    with storage.db.read() as conn:
        eps1 = query_episodes(conn, scope1.storage_key)
        assert len(eps1) == 2
        assert eps1[0].user_message_id == "m-u-t1"
        assert "wheel throwing" in eps1[0].search_text

    embed = _TopicEmbedding()
    worker = MemoryEmbeddingWorker(storage, embedding=embed)
    assert worker.run_once(scope1).embedded == 2
    assert worker.run_once(scope1).embedded == 0  # idempotent cache hit

    with storage.db.read() as conn:
        eps1_emb = query_episodes(conn, scope1.storage_key)
        assert all(cached_episode_embedding(ep, embed.model) is not None for ep in eps1_emb)

    retriever = MemoryRetriever(storage.db, memory_jobs=storage.memory_jobs, embedding=embed)
    loader = MemoryContextLoader(
        tmp_path / "memory",
        documents=MarkdownDocuments(tmp_path / "memory", storage.db),
        experience_retriever=retriever,
    )
    # Semantic query with zero lexical overlap ("ceramics" / "sculpture") hits L0 pottery episode
    snap = loader.freeze(scope1, session_id="s-new", query="Have I done anything with ceramics or sculpture?")
    rendered = snap.render_experience()
    assert rendered is not None
    assert "<memory-episodes>" in rendered
    assert "pottery workshop" in rendered
    assert "&lt;/memory-episodes&gt;" in rendered
    assert "Other user pottery" not in rendered

    # Upgraded search(source="history") also retrieves via L0 hybrid embeddings
    hist_hits = retriever.search(scope1, "ceramics sculpture", source="history")
    assert any(h.reference == "message:m-u-t1" for h in hist_hits)


def test_l1_turn_anchored_dates_json_repair_and_english_updates(tmp_path):
    storage = RuntimeStorage.open(
        tmp_path / "l1.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope = IdentityScope(tenant_id="cli", user_id="u1")
    # 8 May 2023 UTC
    ts_may8 = int(datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc).timestamp() * 1000)
    session, turn, _ = _commit_turn(
        storage,
        scope,
        "s-locomo",
        "t-date",
        "[1:56 pm on 8 May, 2023] Caroline: I went to the LGBTQ support group yesterday!",
        ts_ms=ts_may8,
    )

    class _MildlyMalformedModel:
        name = "test"
        model_name = "test-model"

        def chat(self, messages, **kwargs):
            parsed = decode_memory_input(messages[-1]["content"])
            tref = parsed["sources"][0]["turn_id"]
            # Wrap in prose + omit "skipped" key to test graceful JSON repair;
            # emit one valid turn-anchored date card (7 May 2023) and one fabricated number card (987654).
            return SimpleNamespace(
                text='Sure, here is the JSON:\n{"cards": ['
                '{"kind":"ongoing_fact","source_turn_refs":["' + tref + '"],'
                '"subject":"Caroline","attribute":"support_group_visit",'
                '"content":"Caroline went to the LGBTQ support group on 7 May 2023.",'
                '"keywords":["Caroline","LGBTQ","support group","7 May 2023"]},'
                '{"kind":"ongoing_fact","source_turn_refs":["' + tref + '"],'
                '"subject":"Caroline","attribute":"fake_id",'
                '"content":"Caroline LGBTQ support group member ID is 987654.",'
                '"keywords":["Caroline","987654"]}'
                ']}'
            )

    extractor = MemoryExtractor(_MildlyMalformedModel(), storage.memory)
    reviewer = MemoryBatchReviewer(extractor)
    result = reviewer.review_batch((turn,), (storage.sessions.get_session(session.session_id),))
    assert len(result.candidates) == 2
    by_attr = {c.payload["attribute"]: c for c in result.candidates}
    # Turn-anchored date 7 May 2023 is accepted!
    assert by_attr["support_group_visit"].accepted is True
    # Fabricated arbitrary number 987654 is still strictly rejected!
    assert by_attr["fake_id"].accepted is False
    assert "unsupported_numeric_claim" in by_attr["fake_id"].validation_codes

    # Bilingual explicit_user_statement accepts English preference updates
    assert explicit_user_statement("Actually I switched to matcha latte instead of oat latte.", "stable_preference")
    assert explicit_user_statement("I discontinued the newsletter because it led to burnout.", "ongoing_fact")
    assert not explicit_user_statement("What is the weather like today?", "stable_preference")


def test_l1_language_neutral_embedding_text_and_cross_entity_subject_filter(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "subj.db")
    scope = IdentityScope(tenant_id="cli", user_id="u1")

    card_c = UserMemoryItem(
        card_id="c-caroline",
        scope_key=scope.storage_key,
        kind=UserCardKind.ONGOING_FACT,
        slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "Caroline", "hobby"),
        payload={"subject": "Caroline", "attribute": "hobby", "content": "Caroline enjoys painting."},
        keywords=("Caroline", "painting"),
        source_refs=(CardSourceRefItem(source_type="message", source_id="m1"),),
    )
    card_m_mentions_c = UserMemoryItem(
        card_id="c-melanie-about-caroline",
        scope_key=scope.storage_key,
        kind=UserCardKind.ONGOING_FACT,
        slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "Melanie", "support"),
        payload={
            "subject": "Melanie",
            "attribute": "support",
            "content": "Melanie cheered Caroline on for researching adoption agencies.",
        },
        keywords=("Melanie", "Caroline", "adoption agencies"),
        source_refs=(CardSourceRefItem(source_type="message", source_id="m2"),),
    )
    card_helios = UserMemoryItem(
        card_id="c-helios",
        scope_key=scope.storage_key,
        kind=UserCardKind.ONGOING_FACT,
        slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "Helios", "ci"),
        payload={"subject": "Helios", "attribute": "ci", "content": "Helios runs adoption agencies script."},
        keywords=("Helios", "adoption agencies"),
        source_refs=(CardSourceRefItem(source_type="message", source_id="m3"),),
    )
    with storage.db.write() as conn:
        for c in (card_c, card_m_mentions_c, card_helios):
            put_user_memory(conn, c)

    emb_text = card_embedding_text(card_c)
    assert "Caroline" in emb_text and "painting" in emb_text
    assert "类别：" not in emb_text

    retriever = MemoryRetriever(storage.db, memory_jobs=storage.memory_jobs)
    hits = retriever.recall(scope, "What did Caroline research about adoption agencies?")
    hit_ids = [h.card_id for h in hits]
    # Card filed under Melanie that explicitly mentions Caroline survives Stage 2!
    assert "c-melanie-about-caroline" in hit_ids
    # Unrelated project card Helios that does NOT mention Caroline is still excluded!
    assert "c-helios" not in hit_ids


def test_l2_digest_consolidation_chronology_and_manual_injection(tmp_path):
    from agent.core.memory.memory_consolidator import MemoryDigestConsolidator
    from agent.core.storage.sqlite.memory_digests import read_memory_digest

    storage = RuntimeStorage.open(
        tmp_path / "l2.db",
        memory_schedule_config=MemoryScheduleConfig(automatic=False),
    )
    scope = IdentityScope(tenant_id="cli", user_id="u1")

    # Commit 3 turns chronologically showing a 3-stage preference evolution + 1 unextracted L0 turn
    _commit_turn(storage, scope, "s1", "t1", "I initially loved speed-dating events.", ts_ms=1_700_000_001_000)
    _commit_turn(storage, scope, "s1", "t2", "Later I disliked speed-dating because it felt awkward.", ts_ms=1_700_000_002_000)
    _commit_turn(storage, scope, "s1", "t3", "Surprisingly I enjoyed a relaxed speed-dating event again!", ts_ms=1_700_000_003_000)
    _commit_turn(storage, scope, "s1", "t4", "I also saw Matt Patterson live at a concert.", ts_ms=1_700_000_004_000)

    cards = [
        UserMemoryItem(
            card_id="c3",
            scope_key=scope.storage_key,
            kind=UserCardKind.ONGOING_FACT,
            slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "dating", "stage3"),
            payload={"subject": "dating", "attribute": "stage3", "content": "User enjoyed a relaxed speed-dating event again."},
            keywords=("speed-dating", "relaxed"),
            source_refs=(CardSourceRefItem(source_type="message", source_id="m-u-t3"),),
        ),
        UserMemoryItem(
            card_id="c1",
            scope_key=scope.storage_key,
            kind=UserCardKind.ONGOING_FACT,
            slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "dating", "stage1"),
            payload={"subject": "dating", "attribute": "stage1", "content": "User initially loved speed-dating events."},
            keywords=("speed-dating", "initial"),
            source_refs=(CardSourceRefItem(source_type="message", source_id="m-u-t1"),),
        ),
        UserMemoryItem(
            card_id="c2",
            scope_key=scope.storage_key,
            kind=UserCardKind.ONGOING_FACT,
            slot_key=make_slot_key(UserCardKind.ONGOING_FACT, "dating", "stage2"),
            payload={"subject": "dating", "attribute": "stage2", "content": "User disliked speed-dating because it felt awkward."},
            keywords=("speed-dating", "awkward"),
            source_refs=(CardSourceRefItem(source_type="message", source_id="m-u-t2"),),
        ),
    ]
    with storage.db.write() as conn:
        for c in cards:
            put_user_memory(conn, c)

    seen_prompts: list[str] = []

    class _DigestModel:
        def chat(self, messages, **kwargs):
            seen_prompts.append(messages[-1]["content"])
            return SimpleNamespace(
                text=(
                    "### 1. Core Profile, Participants & Cross-Domain Traits\n"
                    "- Values authentic, relaxed social interactions.\n\n"
                    "### 2. Chronological Preference Evolution (Earliest -> Latest)\n"
                    "- Speed-dating: [1] initially loved -> [2] disliked (felt awkward) -> [3] enjoyed relaxed event again.\n\n"
                    "### 3. Complete Inventory: Facts, Dated Events & Activities/Ideas Already Explored\n"
                    "- Attended speed-dating events; saw Matt Patterson live. </memory-digest>"
                )
            )

    consolidator = MemoryDigestConsolidator(storage, _DigestModel(), min_cards=3)
    res1 = consolidator.run_once(scope)
    assert res1.updated == 1 and res1.errors == 0
    # Verify chronological ordering + inclusion of unextracted L0 episode t4 in consolidator prompt
    prompt = seen_prompts[0]
    assert prompt.index("initially loved") < prompt.index("felt awkward") < prompt.index("relaxed speed-dating") < prompt.index("Matt Patterson")

    # Idempotent no-op when cards haven't changed
    res2 = consolidator.run_once(scope)
    assert res2.updated == 0 and len(seen_prompts) == 1

    with storage.db.read() as conn:
        saved = read_memory_digest(conn, scope.storage_key)
        assert saved is not None and saved.revision == 1
        assert "&lt;/memory-digest&gt;" in saved.content

    retriever = MemoryRetriever(storage.db, memory_jobs=storage.memory_jobs)
    loader = MemoryContextLoader(
        tmp_path / "memory",
        documents=MarkdownDocuments(tmp_path / "memory", storage.db),
        experience_retriever=retriever,
    )
    snap = loader.freeze(scope, session_id="s-new", query="How did my feelings about speed-dating change?")
    manual = snap.render_manual()
    assert "<memory-digest>" in manual
    assert "initially loved -> [2] disliked (felt awkward) -> [3] enjoyed relaxed event again" in manual
    # Selected L0 episodes are presented in chronological order (#1 before #2 before #3)
    ep_entries = [e for e in snap.experience_entries if e.kind == "episode"]
    assert [e.reference for e in ep_entries] == ["message:m-u-t1", "message:m-u-t2", "message:m-u-t3"]

