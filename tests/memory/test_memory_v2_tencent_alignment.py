"""v2 记忆系统（对标 TencentDB Agent Memory）与 4 基准评测套件离线回归测试。"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from agent.core.memory.memory_batch_reviewer import MemoryBatchReviewer
from agent.core.memory.memory_claim_evidence import unsupported_anchors
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.memory_query_rewriter import REWRITE_VERSION, MemoryQueryRewriter
from agent.core.memory.retrieval_terms import _english_stem, _terms
from agent.core.prompt.renderers import render_card, render_card_compact
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import put_user_memory, read_user_memory
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message, Session
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.extraction import (
    MemoryExtractionBatch,
    MemoryProposal,
)
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.retrieval import MemoryRetrievalConfig
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord
from eval.benchmarks.auditor import extract_personamem_answer
from eval.pipeline.cached_embedding import (
    CachedEmbeddingService,
    OfflineDeterministicEmbedding,
)


def _card(
    scope: IdentityScope,
    *,
    card_id: str,
    kind: UserCardKind,
    subject: str = "user",
    attribute: str | None = None,
    content: str = "",
    keywords: tuple[str, ...] = ("kw",),
    status: UserCardStatus = UserCardStatus.ACTIVE,
    revision: int = 1,
    updated_at: datetime | None = None,
    source_msg_id: str | None = None,
) -> UserMemoryItem:
    attr = attribute or card_id
    return UserMemoryItem(
        card_id=card_id,
        scope_key=scope.storage_key,
        kind=kind,
        status=status,
        revision=revision,
        slot_key=make_slot_key(kind, subject, attr),
        payload={"subject": subject, "attribute": attr, "content": content},
        keywords=keywords,
        source_refs=(
            CardSourceRefItem(source_type="message", source_id=source_msg_id or f"m-{card_id}"),
        ),
        updated_at=updated_at or datetime(2025, 1, 15, tzinfo=timezone.utc),
    )


def test_embedding_worker_preserves_historical_updated_at(tmp_path: Path):
    """后台缓存向量不得覆盖卡片历史时间戳（防止多会话时序错乱）。"""
    storage = RuntimeStorage(tmp_path / "agent.db")
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")
    historical_ts = datetime(2023, 5, 7, 14, 30, tzinfo=timezone.utc)
    card = _card(
        scope,
        card_id="fact_hist",
        kind=UserCardKind.ONGOING_FACT,
        subject="Caroline",
        attribute="support_group",
        content="[2023-05-07] Caroline attended an LGBTQ support group.",
        keywords=("Caroline", "LGBTQ", "support group"),
        updated_at=historical_ts,
    )
    with storage.db.write() as conn:
        put_user_memory(conn, card, now=historical_ts)

    worker = MemoryEmbeddingWorker(storage, embedding=OfflineDeterministicEmbedding())
    result = worker.run_once(scope)
    assert result.embedded == 1
    assert result.errors == 0

    with storage.db.read() as conn:
        stored = read_user_memory(conn, "fact_hist")
    assert stored is not None
    assert stored.embedding is not None
    assert stored.updated_at == historical_ts


def test_bilingual_stopwords_english_stemming_and_identifier_preservation():
    """英文停用词过滤、轻量保守词干还原与技术路径/错误码保护。"""
    assert _english_stem("painted") == "paint"
    assert _english_stem("agencies") == "agency"
    assert _english_stem("comedians") == "comedian"
    assert _english_stem("running") == "run"
    assert _english_stem("ERR_504") is None
    assert _english_stem("v3") is None

    terms = _terms("What did Caroline painted for agencies in artifacts/weekly ERR_SQLITE_BUSY?")
    assert "what" not in terms
    assert "did" not in terms
    assert "for" not in terms
    assert "caroline" in terms
    assert "paint" in terms
    assert "agency" in terms
    assert "artifacts/weekly" in terms
    assert "err_sqlite_busy" in terms


def test_claim_evidence_english_numbers_and_resolved_dates_reject_fabricated_numbers():
    """支持英文数词与轮次时间戳换算日期，同时继续拦截凭空捏造的数字。"""
    assert unsupported_anchors(
        "user ran 10 miles on their 2nd trip.",
        "I ran ten miles on my second trip.",
    ) == ()

    # 2023-05-08 对话中说 yesterday -> 换算为 2023-05-07 放行
    assert (
        unsupported_anchors(
            "[2023-05-07] Caroline attended a support group on 2023-05-07.",
            "Caroline: I attended a support group yesterday.",
            allowed_date_numbers=frozenset({"2023", "05", "5", "07", "7", "08", "8"}),
        )
        == ()
    )

    # 非日期的伪造数字仍必须拦截
    missing = unsupported_anchors(
        "[2023-05-07] Budget was 987654 dollars.",
        "We discussed the plan yesterday.",
        allowed_date_numbers=frozenset({"2023", "05", "5", "07", "7", "08", "8"}),
    )
    assert "987654" in missing

    # MemoryBatchReviewer 端到端集成校验
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")
    session = Session(
        session_id="s1",
        scope_key=scope.storage_key,
        organization_id=scope.organization_id,
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        project_id=scope.project_id,
    )
    msg_ts = datetime(2023, 5, 8, 12, 0, tzinfo=timezone.utc)
    ts_ms = int(msg_ts.timestamp() * 1000)
    user_msg = Message(
        message_id="m1",
        role="user",
        content_text="Yesterday I ran ten miles with the dog.",
        turn_id="t1",
        created_at=ts_ms,
    )
    session.add_message(user_msg)
    turn = TurnRecord(
        turn_id="t1",
        session_id="s1",
        user_message_id="m1",
        started_at=ts_ms,
        finished_at=ts_ms + 10,
        status="completed",
    )

    ok_prop = MemoryProposal(
        proposal_id="p_ok",
        kind=UserCardKind.ONGOING_FACT,
        payload={
            "subject": "user",
            "attribute": "running_event",
            "content": "[2023-05-07] The user ran 10 miles with the dog on 2023-05-07.",
        },
        keywords=("ran", "miles", "dog"),
        source_refs=(CardSourceRefItem(source_type="message", source_id="m1"),),
        source_fragments=({"source_type": "message", "source_id": "m1", "offset": 0, "length": len(user_msg.content_text)},),
        source_texts={"m1": user_msg.content_text},
    )
    bad_prop = MemoryProposal(
        proposal_id="p_bad",
        kind=UserCardKind.ONGOING_FACT,
        payload={
            "subject": "user",
            "attribute": "fake_code",
            "content": "[2023-05-07] The user ran 987654 miles with the dog.",
        },
        keywords=("ran", "miles"),
        source_refs=(CardSourceRefItem(source_type="message", source_id="m1"),),
        source_fragments=({"source_type": "message", "source_id": "m1", "offset": 0, "length": len(user_msg.content_text)},),
        source_texts={"m1": user_msg.content_text},
    )
    fake_extractor = SimpleNamespace(
        extract_batch=lambda turns, sessions: MemoryExtractionBatch(
            proposals=(ok_prop, bad_prop),
            skipped=(),
        )
    )
    reviewed = MemoryBatchReviewer(fake_extractor).review_batch([turn], [session])
    accepted = [c for c in reviewed.candidates if c.accepted]
    rejected = [c for c in reviewed.candidates if not c.accepted]
    assert len(accepted) == 1
    assert accepted[0].payload["attribute"] == "running_event"
    assert len(rejected) == 1
    assert "unsupported_numeric_claim" in rejected[0].validation_codes


def test_query_rewriter_v2_intents_subqueries_and_entity_guard():
    """v2 改写器支持 temporal / evolution / multi_hop 意图识别、子查询拆解与实体留存。"""
    rewriter = MemoryQueryRewriter(mode="rule")

    t_res = rewriter.rewrite(
        "When did Caroline attend the LGBTQ support group?",
        known_subjects=("Caroline", "Melanie"),
    )
    assert t_res.version == REWRITE_VERSION
    assert t_res.query_intent == "temporal"
    assert "Caroline" in t_res.protected_entities
    assert t_res.dropped_entities == ()

    e_res = rewriter.rewrite(
        "Why did I stop drinking espresso and switch to matcha?",
        known_subjects=("user",),
    )
    assert e_res.query_intent == "evolution"

    m_res = rewriter.rewrite(
        "Compare Atlas and Helios backup policies",
        known_subjects=("Atlas", "Helios"),
    )
    assert m_res.query_intent == "multi_hop"
    assert m_res.is_cross_project is True
    assert set(m_res.mentioned_subjects) == {"Atlas", "Helios"}
    assert len(m_res.sub_queries) >= 2


def test_stage4_temporal_and_evolution_superseded_visibility_with_normal_isolation(tmp_path: Path):
    """常规查询严格隔离 superseded 卡；temporal/evolution 查询允许回溯并显式标注 [历史已更替]。"""
    storage = RuntimeStorage(tmp_path / "agent.db")
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")
    embedder = OfflineDeterministicEmbedding()

    old_museum = _card(
        scope,
        card_id="museum_v1",
        kind=UserCardKind.ONGOING_FACT,
        subject="user",
        attribute="museum_visit",
        content="[2023-01-22] Visited Museum of Contemporary Art lecture series.",
        keywords=("Museum", "Contemporary", "Art", "2023-01-22"),
        status=UserCardStatus.SUPERSEDED,
        revision=1,
        updated_at=datetime(2023, 1, 22, tzinfo=timezone.utc),
    )
    new_museum = _card(
        scope,
        card_id="museum_v2",
        kind=UserCardKind.ONGOING_FACT,
        subject="user",
        attribute="museum_visit",
        content="[2023-03-04] Visited Natural History Museum dinosaur exhibit.",
        keywords=("Museum", "Natural", "History", "2023-03-04"),
        status=UserCardStatus.ACTIVE,
        revision=2,
        updated_at=datetime(2023, 3, 4, tzinfo=timezone.utc),
    )
    with storage.db.write() as conn:
        put_user_memory(conn, old_museum, now=old_museum.updated_at)
        put_user_memory(conn, new_museum, now=new_museum.updated_at)
    MemoryEmbeddingWorker(storage, embedding=embedder).run_once(scope)

    retriever = MemoryRetriever(
        storage.db,
        embedding=embedder,
        config=MemoryRetrievalConfig(vector_min_similarity=0.25),
    )

    # 常规查询：superseded 卡严格拦截
    normal_trace = retriever.trace_recall(scope, "Tell me about my recent museum visit", limit=5)
    assert "card:museum_v1" not in normal_trace.selected_refs
    assert "card:museum_v2" in normal_trace.selected_refs

    # temporal 时间线查询：允许 superseded 历史卡参与排序并标注 [历史已更替]
    temporal_trace = retriever.trace_recall(
        scope, "What is the order of the museums I visited from earliest to latest?", limit=5
    )
    assert temporal_trace.rewrite.query_intent == "temporal"
    assert "card:museum_v1" in temporal_trace.selected_refs
    assert "card:museum_v2" in temporal_trace.selected_refs
    old_hit = next(h for h in temporal_trace.hits if h.reference == "card:museum_v1")
    assert "历史已更替" in old_hit.content


def test_stage5_subject_stripped_bm25_prevents_speaker_name_noise(tmp_path: Path):
    """Stage 4 主体路由后，Stage 5a 剥离已过滤主体名，防止同人名无关卡片压制真正相关卡片。"""
    storage = RuntimeStorage(tmp_path / "agent.db")
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")

    with storage.db.write() as conn:
        for idx in range(8):
            put_user_memory(
                conn,
                _card(
                    scope,
                    card_id=f"c_noise_{idx}",
                    kind=UserCardKind.ONGOING_FACT,
                    subject="Caroline",
                    attribute=f"hobby_{idx}",
                    content=f"Caroline Caroline Caroline talked about routine chores item {idx}.",
                    keywords=("Caroline", "routine"),
                ),
            )
        put_user_memory(
            conn,
            _card(
                scope,
                card_id="c_sunrise",
                kind=UserCardKind.ONGOING_FACT,
                subject="Caroline",
                attribute="painting",
                content="[2023-06-09] Caroline painted a sunrise over a calm lake last year.",
                keywords=("Caroline", "painted", "sunrise", "lake"),
            ),
        )

    # 纯 BM25 验证（不依赖向量）
    retriever = MemoryRetriever(storage.db, embedding=None)
    trace = retriever.trace_recall(scope, "What did Caroline paint?", limit=3)
    assert trace.selected_refs[0] == "card:c_sunrise"


def test_l3_compact_rendering_evolution_trail_and_l2_scene_drilldown(tmp_path: Path):
    """L3 紧凑卡片保留演化轨迹，L2 场景索引标注更替次数并支持 scene:<subject> 下钻读取。"""
    storage = RuntimeStorage(tmp_path / "agent.db")
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")

    old_pref = _card(
        scope,
        card_id="pref_coffee_v1",
        kind=UserCardKind.STABLE_PREFERENCE,
        subject="user",
        attribute="drink_pref",
        content="Prefers double espresso in the morning.",
        keywords=("espresso", "coffee"),
        status=UserCardStatus.SUPERSEDED,
        revision=1,
        updated_at=datetime(2024, 1, 10, tzinfo=timezone.utc),
    )
    new_pref = _card(
        scope,
        card_id="pref_coffee_v2",
        kind=UserCardKind.STABLE_PREFERENCE,
        subject="user",
        attribute="drink_pref",
        content="Switched to oat milk matcha latte due to acid reflux from espresso.",
        keywords=("matcha", "oat milk", "espresso"),
        status=UserCardStatus.ACTIVE,
        revision=2,
        updated_at=datetime(2024, 6, 10, tzinfo=timezone.utc),
    )
    atlas_fact = _card(
        scope,
        card_id="fact_atlas_port",
        kind=UserCardKind.ONGOING_FACT,
        subject="Atlas",
        attribute="port",
        content="Atlas API listens on port 8080 with X-Tenant-Scope header.",
        keywords=("Atlas", "8080", "X-Tenant-Scope"),
    )
    with storage.db.write() as conn:
        put_user_memory(conn, old_pref, now=old_pref.updated_at)
        put_user_memory(conn, new_pref, now=new_pref.updated_at)
        put_user_memory(conn, atlas_fact, now=atlas_fact.updated_at)

    compact_rendered = render_card_compact(new_pref, superseded_contents=(old_pref.payload["content"],))
    assert "Previously" in compact_rendered or "演化前" in compact_rendered
    assert "double espresso" in compact_rendered
    assert "历史已更替" in render_card(old_pref)

    retriever = MemoryRetriever(storage.db)
    loader = MemoryContextLoader(
        tmp_path,
        experience_retriever=retriever,
        config=MemoryContextConfig(),
    )
    snapshot = loader.freeze(scope, session_id="s_l3", query="Suggest a morning drink", persist=False)
    manual_text = snapshot.render_manual()
    assert "<memory-preferences>" in manual_text
    assert "matcha" in manual_text
    assert "double espresso" in manual_text
    assert "<memory-scenes>" in manual_text

    page = retriever.read(scope, "scene:Atlas")
    assert "8080" in page.content
    assert "fact_atlas_port" in page.content


def test_l0_collaborative_episodes_dual_window_diversity_chronology_and_guards(tmp_path: Path):
    """L0 协同对话召回：长回复预算双窗不截断、跨会话防垄断、时间线正序、闲聊与跨用户零泄漏。"""
    storage = RuntimeStorage(tmp_path / "agent.db")
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")
    other_scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u2", project_id="p1")
    embedder = OfflineDeterministicEmbedding()

    def _add_turn(sess: Session, target_scope: IdentityScope, *, u_id: str, u_text: str, a_id: str | None = None, a_text: str | None = None, turn_id: str, ts_ms: int) -> None:
        sess.add_message(Message(message_id=u_id, role="user", content_text=u_text, turn_id=turn_id, created_at=ts_ms))
        if a_id and a_text:
            sess.add_message(Message(message_id=a_id, role="assistant", content_text=a_text, turn_id=turn_id, created_at=ts_ms + 1000))
        storage.sessions.commit_turn(
            sess,
            TurnRecord(
                turn_id=turn_id,
                session_id=sess.session_id,
                user_message_id=u_id,
                started_at=ts_ms,
                finished_at=ts_ms + 2000,
                status="completed",
            ),
            scope=target_scope,
        )

    # 1. 长助手回复（2600 字，标题在前、Budget: $2,000 在后段）
    s_plan = storage.sessions.get_or_create("sess_plan", scope=scope, channel="cli")
    long_plan = (
        "Sure, here is the detailed influencer marketing campaign plan for DHL Wellness Retreats.\n\n"
        + ("Objective and influencer outreach tactics for wellness lifestyle blogs and social channels. " * 22)
        + "\n\nBudget:\n* Influencer marketing: $2,000\n\nTimeline:\n* May 1st - May 31st\n"
    )
    t_plan = int(datetime(2023, 5, 25, 10, 0, tzinfo=timezone.utc).timestamp() * 1000)
    _add_turn(
        s_plan,
        scope,
        u_id="m_plan_u",
        u_text="Draft a DHL Wellness Retreats influencer plan.",
        a_id="m_plan_a",
        a_text=long_plan,
        turn_id="tp1",
        ts_ms=t_plan,
    )

    # 2. 跨会话多跳：Session 1 有 4 轮提及 Jimmy Choo heels ($200)，Session 2 有 1 轮提及 retail $500
    s_s1 = storage.sessions.get_or_create("sess_heels_1", scope=scope, channel="cli")
    t_s1 = int(datetime(2023, 5, 20, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    for idx in range(4):
        _add_turn(
            s_s1,
            scope,
            u_id=f"m_h1_{idx}",
            u_text=f"Turn {idx}: I bought Jimmy Choo heels at the outlet mall for $200 for my outfit.",
            turn_id=f"th1_{idx}",
            ts_ms=t_s1 + idx * 5000,
        )

    s_s2 = storage.sessions.get_or_create("sess_heels_2", scope=scope, channel="cli")
    t_s2 = int(datetime(2023, 5, 27, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    _add_turn(
        s_s2,
        scope,
        u_id="m_h2_0",
        u_text="Designer shoes like Jimmy Choo heels originally retailed for $500 at department stores.",
        turn_id="th2_0",
        ts_ms=t_s2,
    )

    # 3. 跨用户隐私隔离对照消息
    s_other = storage.sessions.get_or_create("sess_other", scope=other_scope, channel="cli")
    _add_turn(
        s_other,
        other_scope,
        u_id="m_other_secret",
        u_text="Secret DHL Wellness Retreats budget for other tenant is $99,999.",
        turn_id="to1",
        ts_ms=t_plan,
    )

    retriever = MemoryRetriever(
        storage.db,
        embedding=embedder,
        config=MemoryRetrievalConfig(episode_vector_min_similarity=0.20, episode_snippet_chars=700),
        context_config=MemoryContextConfig(episode_limit=4, episode_max_chars=3200),
    )

    # 长回复预算双窗校验：同时保留标题与 $2,000，且不泄漏 other_scope 的 $99,999
    plan_hits = retriever.recall_episodes(
        scope,
        "How much was allocated for influencer marketing in the DHL Wellness Retreats campaign plan?",
    )
    assert plan_hits
    plan_blob = "\n".join(h.content for h in plan_hits)
    assert "$2,000" in plan_blob
    assert "$99,999" not in plan_blob

    # 跨会话防垄断校验：Session 1 最多占 Pass-1 的 2 槽，Session 2 ($500) 必须入选
    heels_hits = retriever.recall_episodes(
        scope,
        "How much did I save on the Jimmy Choo heels?",
        limit=3,
    )
    heels_blob = "\n".join(h.content for h in heels_hits)
    assert "$200" in heels_blob
    assert "$500" in heels_blob

    # 时间线查询按时间正序（5-20 在 5-27 之前）
    chrono_hits = retriever.recall_episodes(
        scope,
        "When did I mention Jimmy Choo heels from earliest to latest?",
        limit=4,
    )
    ts_list = [h.created_at for h in chrono_hits]
    assert ts_list == sorted(ts_list)

    # 闲聊零误召回
    assert retriever.recall_episodes(scope, "你好！") == ()


def test_cached_embedding_sqlite_blob_persistence_and_reload(tmp_path: Path):
    """SQLite float32 二进制缓存落盘后二次加载应 100% 命中缓存且零远程调用。"""
    cache_db = tmp_path / "emb_cache.db"
    inner = OfflineDeterministicEmbedding(dimensions=64)
    svc1 = CachedEmbeddingService(inner, cache_path=cache_db, batch_size=2)
    texts = ["Caroline painted a sunrise", "Atlas port 8080", "Matcha oat latte"]
    vecs1 = svc1.embed_batch(texts)
    assert len(vecs1) == 3
    assert svc1.cache_misses == 3
    assert svc1.remote_calls == 2

    svc2 = CachedEmbeddingService(inner, cache_path=cache_db, batch_size=2)
    vecs2 = svc2.embed_batch(texts)
    assert svc2.cache_hits == 3
    assert svc2.cache_misses == 0
    assert svc2.remote_calls == 0
    for v1, v2 in zip(vecs1, vecs2):
        assert len(v1) == len(v2) == 64
        assert all(abs(a - b) < 1e-5 for a, b in zip(v1, v2))


def test_personamem_answer_parser_and_materialized_benchmarks_integrity():
    """PersonaMem 官方 4 选 1 解析边界用例 + 3 大官方基准物化文件结构完整性校验。"""
    import json

    assert extract_personamem_answer("<final_answer>(c)</final_answer>", "(c)")[0] is True
    assert extract_personamem_answer("<final_answer>(b)</final_answer>\n\n(a) foo\n(b) bar", "(b)")[0] is True
    assert extract_personamem_answer("(d) This option matches best.", "(d)")[0] is True
    assert extract_personamem_answer("<final_answer>(a)</final_answer>", "(c)")[0] is False

    bench_dir = Path(__file__).resolve().parents[2] / "eval" / "datasets" / "benchmarks"
    pm = json.loads((bench_dir / "personamem_official_v1.json").read_text(encoding="utf-8"))
    lc = json.loads((bench_dir / "locomo_official_v1.json").read_text(encoding="utf-8"))
    lme = json.loads((bench_dir / "longmemeval_official_v1.json").read_text(encoding="utf-8"))

    assert len(pm["samples"]) == 49
    assert len({q["question_type"] for q in pm["samples"]}) == 7
    assert len(lc["samples"]) == 50
    assert len({q["category"] for q in lc["samples"]}) == 5
    assert len(lme["samples"]) == 36
    assert len({s["question_type"] for s in lme["samples"]}) == 6
