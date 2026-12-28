"""分层记忆管线（L0-L3、8 阶段可追踪检索）与离线评测基准回归测试。"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from agent.core.memory.memory_chunker import CHUNK_VERSION, MemoryChunker, outline_markdown
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.memory_query_rewriter import REWRITE_VERSION, MemoryQueryRewriter
from agent.core.memory.memory_reranker import PassThroughReranker
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import put_user_memory
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message, Session, ToolCall
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.retrieval import MemoryRetrievalConfig
from agent.types.memory.scope import IdentityScope
from agent.types.model import ModelResponse
from eval.pipeline.cached_embedding import OfflineDeterministicEmbedding
from eval.pipeline.funnel_table import render_markdown_report
from eval.pipeline.runner import run_benchmark, run_hyperparameter_sweep


def _make_card(
    scope: IdentityScope,
    *,
    card_id: str,
    kind: UserCardKind,
    subject: str | None = None,
    attribute: str | None = None,
    content: str | None = None,
    keywords: tuple[str, ...] = ("k",),
    payload: dict | None = None,
    status: UserCardStatus = UserCardStatus.ACTIVE,
    helpful_count: int = 0,
    judge_count: int = 0,
) -> UserMemoryItem:
    if payload is None:
        if kind is UserCardKind.REUSABLE_EXPERIENCE:
            payload = {
                "applicability": "通用排查场景",
                "action": "执行对应检查脚本",
                "outcome": "定位完成",
                "limitations": "仅验证一次",
                "outcome_status": "success",
            }
            if subject:
                payload["subject"] = subject
        else:
            payload = {
                "subject": subject or "user",
                "attribute": attribute or card_id,
                "content": content or "",
            }
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    slot_key = (
        None
        if kind is UserCardKind.REUSABLE_EXPERIENCE
        else make_slot_key(kind, str(payload.get("subject") or ""), str(payload.get("attribute") or ""))
    )
    return UserMemoryItem(
        card_id=card_id,
        scope_key=scope.storage_key,
        kind=kind,
        status=status,
        slot_key=slot_key,
        payload=payload,
        keywords=keywords,
        source_refs=(CardSourceRefItem(source_type="message", source_id=f"m-{card_id}"),),
        used_count=max(judge_count, helpful_count),
        judge_count=judge_count,
        effective_count=helpful_count,
        helpful_count=helpful_count,
        updated_at=now,
    )


def test_memory_chunker_preserves_qa_tables_code_blocks_and_exact_offsets():
    md = (
        "# 运维手册\n\n"
        "## 1. 服务配置表\n\n"
        "| 服务 | 端口 | 超时 |\n"
        "| --- | --- | --- |\n"
        "| Atlas | 8080 | 15s |\n"
        "| Helios | 9090 | 30s |\n\n"
        "## 2. 常见故障问答\n\n"
        "### Q2: 如何中止卡死的索引重建？\n"
        "执行以下 SQL 安全取消后台进程：\n"
        "```sql\n"
        "-- # 注意不要用 terminate\n"
        "SELECT pg_cancel_backend(pid) FROM pg_stat_activity WHERE query LIKE 'CREATE INDEX%';\n"
        "```\n"
        "确认返回 true 后观察锁释放。\n"
    )
    chunker = MemoryChunker(max_chars=260, overlap_chars=40)
    chunks = chunker.chunk_markdown("document:runbook", md, title="RUNBOOK.md")
    assert chunker.version == CHUNK_VERSION
    assert len(chunks) >= 3

    table_chunk = next(c for c in chunks if "| Atlas | 8080 | 15s |" in c.content)
    assert "| Helios | 9090 | 30s |" in table_chunk.content
    assert table_chunk.format_intact is True

    qa_chunk = next(c for c in chunks if "pg_cancel_backend" in c.content)
    assert "Q2: 如何中止卡死的索引重建？" in qa_chunk.content
    assert qa_chunk.content.count("```") == 2
    assert qa_chunk.format_intact is True
    assert md[qa_chunk.offset :].startswith("### Q2:")

    outline = outline_markdown(md, title="RUNBOOK.md", reference="document:runbook", max_chars=400)
    assert "RUNBOOK.md" in outline
    assert "Q2: 如何中止卡死的索引重建？" in outline
    assert len(outline) <= 460


def test_query_rewriter_modes_entity_guard_and_llm_fallback():
    rewriter_off = MemoryQueryRewriter(mode="off")
    off_res = rewriter_off.rewrite("Atlas 的 /v3/memory/query 返回 504 怎么处理？", known_subjects=("Atlas", "Helios"))
    assert off_res.version == REWRITE_VERSION
    assert off_res.mode == "off"
    assert off_res.rewritten_query == off_res.original_query
    assert "Atlas" in off_res.protected_entities
    assert "/v3/memory/query" in off_res.protected_entities

    # 精确引用绝不被改写
    exact_res = MemoryQueryRewriter(mode="rule").rewrite("card:fact_atlas_api", known_subjects=("Atlas",))
    assert exact_res.rewritten_query == "card:fact_atlas_api"
    assert exact_res.query_intent == "keyword"

    # 跨项目对比自动识别
    cross_res = MemoryQueryRewriter(mode="rule").rewrite(
        "对比一下 Atlas 和 Helios 的数据库架构差异",
        known_subjects=("Atlas", "Helios", "Nebula"),
    )
    assert cross_res.is_cross_project is True
    assert set(cross_res.mentioned_subjects) == {"Atlas", "Helios"}

    # LLM 改写故意丢掉受保护实体时，实体护栏必须强制补回
    dropping_model = SimpleNamespace(
        name="fake-llm",
        chat=lambda messages, **kwargs: ModelResponse(
            text='{"rewritten_query": "如何排查接口超时错误", "semantic_query": "接口超时排障", "lexical_terms": ["超时"], "query_intent": "hybrid", "is_cross_project": false}'
        ),
    )
    llm_rewriter = MemoryQueryRewriter(mode="llm", model=dropping_model)
    guarded = llm_rewriter.rewrite(
        "Atlas 的 /v3/memory/query 报错 ERR_GW_504 怎么办？",
        known_subjects=("Atlas", "Helios"),
    )
    assert guarded.mode == "llm"
    assert guarded.dropped_entities == ()
    for entity in ("Atlas", "/v3/memory/query", "ERR_GW_504"):
        assert entity in guarded.rewritten_query

    # LLM 调用异常时平滑降级为 rule，不阻塞检索
    broken_model = SimpleNamespace(
        name="broken-llm",
        chat=lambda messages, **kwargs: (_ for _ in ()).throw(RuntimeError("network_down")),
    )
    fallback = MemoryQueryRewriter(mode="llm", model=broken_model).rewrite(
        "SQLite 并发写报错锁库怎么修",
        known_subjects=("Atlas",),
    )
    assert fallback.mode == "rule"
    assert "WAL" in fallback.rewritten_query


def test_passthrough_reranker_keeps_ranks_and_scores_unchanged():
    reranker = PassThroughReranker()
    candidates = [
        (SimpleNamespace(card_id="c1"), {"reference": "card:c1", "score": 0.92}),
        (SimpleNamespace(card_id="c2"), {"reference": "card:c2", "score": 0.61}),
    ]
    reranked, items = reranker.rerank("测试查询", candidates, top_n=2)
    assert [m["reference"] for _, m in reranked] == ["card:c1", "card:c2"]
    assert all(m["pre_rank"] == m["post_rank"] and m["rank_delta"] == 0 for _, m in reranked)
    assert all(item.rerank_mode == "passthrough" and item.rank_delta == 0 for item in items)


def test_layered_context_l2_l3_doc_outline_and_bounded_maturity(tmp_path: Path):
    storage = RuntimeStorage(tmp_path / "agent.db")
    scope = IdentityScope(organization_id="org", tenant_id="t1", user_id="u1", project_id="p1")
    embedder = OfflineDeterministicEmbedding()

    # 写入 L3 画像、L3 偏好、L1 事实与高成熟度经验卡，验证经验成熟度不会碾压 #1 事实卡
    cards = [
        _make_card(
            scope,
            card_id="prof_role",
            kind=UserCardKind.PROFILE,
            subject="user",
            attribute="role",
            content="用户是分布式存储与 Agent 平台架构师。",
            keywords=("架构师", "存储"),
        ),
        _make_card(
            scope,
            card_id="pref_lang",
            kind=UserCardKind.STABLE_PREFERENCE,
            subject="user",
            attribute="language",
            content="默认使用简体中文回答，先列高风险点。",
            keywords=("简体中文", "风险点"),
        ),
        _make_card(
            scope,
            card_id="fact_atlas_api",
            kind=UserCardKind.ONGOING_FACT,
            subject="Atlas",
            attribute="api_endpoint",
            content="Atlas 生产检索接口已升级为 /v3/memory/query，请求头需携带 X-Tenant-Scope。",
            keywords=("Atlas", "/v3/memory/query", "X-Tenant-Scope"),
        ),
        _make_card(
            scope,
            card_id="fact_helios_db",
            kind=UserCardKind.ONGOING_FACT,
            subject="Helios",
            attribute="database",
            content="Helios 使用 PostgreSQL 16 + pgvector HNSW 索引。",
            keywords=("Helios", "PostgreSQL", "pgvector"),
        ),
        _make_card(
            scope,
            card_id="exp_atlas_general",
            kind=UserCardKind.REUSABLE_EXPERIENCE,
            subject="Atlas",
            keywords=("Atlas", "发布", "接口"),
            payload={
                "subject": "Atlas",
                "applicability": "Atlas 接口变更发布前巡检时",
                "action": "先跑灰度流量回放再切流",
                "outcome": "降低接口回归风险",
                "limitations": "仅限灰度环境",
                "outcome_status": "success",
            },
            helpful_count=20,
            judge_count=20,
        ),
    ]
    with storage.db.write() as conn:
        for card in cards:
            put_user_memory(conn, card)

    # 创建超长项目文档，验证冻结上下文自动降级为大纲而非全文灌注
    long_doc = tmp_path / "RUNBOOK.md"
    long_body = "# 项目运行手册\n\n" + "\n\n".join(
        f"## 章节 {i}\n" + ("这是详细运维说明与步骤记录。" * 18) for i in range(1, 9)
    )
    long_doc.write_text(long_body, encoding="utf-8")

    # 补充 L0 工具输出，验证 chunk_bm25 精准检索与偏移返回
    from agent.core.storage.sqlite.execution_store import (
        insert_message,
        insert_tool_call,
        insert_turn,
    )
    from agent.core.storage.sqlite.session_store import SqliteSessionStore
    from agent.types.memory.source import TurnRecord

    session = Session(
        session_id="s-eval",
        session_key="eval:1",
        scope_key=scope.storage_key,
        organization_id=scope.organization_id,
        tenant_id=scope.tenant_id,
        user_id=scope.user_id,
        project_id=scope.project_id,
        channel="eval",
        author_id="u1",
    )
    msg = Message(message_id="m-oom-1", session_id="s-eval", role="user", content_text="查看容器 OOM 日志", author_id="u1", turn_id="t1", seq_id=0)
    turn = TurnRecord(
        turn_id="t1",
        session_id="s-eval",
        sequence_no=0,
        status="completed",
        started_at=1000,
        finished_at=2000,
        user_message_id="m-oom-1",
    )
    tc = ToolCall(
        tool_call_id="tc-oom-1",
        session_id="s-eval",
        turn_id="t1",
        tool_name="bash",
        status="success",
        arguments_json={"cmd": "kubectl describe pod"},
        result_json={
            "stdout": (
                "Pod: atlas-indexer-0\n"
                "Last State: Terminated\n"
                "Reason: OOMKilled\n"
                "Exit Code: 137\n"
                "Fix: limits.memory=4Gi\n"
            )
        },
    )
    with storage.db.write() as conn:
        SqliteSessionStore._upsert_session(conn, session, scope)
        insert_turn(conn, turn, scope_key=scope.storage_key)
        insert_message(conn, msg)
        insert_tool_call(conn, tc)

    # 为卡片补齐离线向量
    MemoryEmbeddingWorker(
        storage,
        embedding=embedder,
        config=MemoryExperienceConfig(embedding_batch_size=16),
    ).run_once(scope=scope)

    docs = MarkdownDocuments(tmp_path / "mem", storage.db, project_paths=(long_doc,))
    ctx_cfg = MemoryContextConfig(
        experience_limit=5,
        recall_max_chars=2400,
        pinned_profile_limit=4,
        pinned_profile_max_chars=700,
        pinned_preference_limit=5,
        pinned_preference_max_chars=800,
        scene_index_limit=8,
        scene_index_max_chars=700,
        inline_project_doc_max_chars=500,
    )
    ret_cfg = MemoryRetrievalConfig(
        fusion_method="weighted_rrf",
        rrf_k=40,
        rrf_maturity_scale=0.08,
        vector_min_similarity=0.35,
        rewrite_mode="rule",
    )
    retriever = MemoryRetriever(
        storage.db,
        document_root=tmp_path / "mem",
        allowed_document_paths=(long_doc,),
        documents=docs,
        config=ret_cfg,
        context_config=ctx_cfg,
        embedding=embedder,
    )
    loader = MemoryContextLoader(
        tmp_path / "mem",
        project_paths=(long_doc,),
        document_registry=storage.documents,
        documents=docs,
        experience_retriever=retriever,
        config=ctx_cfg,
    )

    snapshot = loader.freeze(scope, session_id="s-eval", query="Atlas 生产检索接口路径和鉴权请求头是什么？", persist=True)
    manual = snapshot.render_manual()
    assert "<memory-persona>" in manual
    assert "架构师" in manual
    assert "<memory-preferences>" in manual
    assert "<memory-scenes>" in manual
    # L2 场景摘要不应泄露原始 card:xxx 引用
    scene_block = manual.split("<memory-scenes>", 1)[1].split("</memory-scenes>", 1)[0]
    assert "card:" not in scene_block
    assert "Atlas" in scene_block and "Helios" in scene_block
    # 超长项目文档被大纲化，显著压缩上下文长度
    assert "文档索引：RUNBOOK.md" in manual
    assert len(manual) < len(long_body)

    # 阶段 3~7 完整追踪：Atlas 精确事实卡应排第 1，且 Helios 卡在单项目路由中被隔离
    trace = retriever.trace_recall(
        scope,
        "Atlas 生产检索接口 /v3/memory/query 和请求头是什么？",
        limit=5,
        exclude_card_ids=("prof_role", "pref_lang"),
    )
    assert trace.selected_refs
    assert trace.selected_refs[0] == "card:fact_atlas_api"
    assert "card:fact_helios_db" not in trace.selected_refs
    helios_decision = next(d for d in trace.filter_decisions if d.card_id == "fact_helios_db")
    assert helios_decision.passed is False
    assert helios_decision.reason and "subject_filtered" in helios_decision.reason

    # 跨项目对比查询同时放行 Atlas 和 Helios
    cross_trace = retriever.trace_recall(
        scope,
        "对比一下 Atlas 和 Helios 的接口与数据库配置",
        limit=5,
        exclude_card_ids=("prof_role", "pref_lang"),
    )
    assert "card:fact_atlas_api" in cross_trace.selected_refs
    assert "card:fact_helios_db" in cross_trace.selected_refs

    # 验证 weighted_score 融合路径与查询向量 LRU 缓存生效
    calls_before = []
    orig_embed = embedder.embed_batch

    def _counting_embed(texts):
        calls_before.append(list(texts))
        return orig_embed(texts)

    embedder.embed_batch = _counting_embed  # type: ignore[method-assign]
    score_retriever = MemoryRetriever(
        storage.db,
        document_root=tmp_path / "mem",
        allowed_document_paths=(long_doc,),
        documents=docs,
        config=ret_cfg.model_copy(update={"fusion_method": "weighted_score"}),
        context_config=ctx_cfg,
        embedding=embedder,
    )
    t1 = score_retriever.trace_recall(scope, "Atlas /v3/memory/query", limit=3, exclude_card_ids=("prof_role", "pref_lang"))
    first_call_count = len(calls_before)
    t2 = score_retriever.trace_recall(scope, "Atlas /v3/memory/query", limit=3, exclude_card_ids=("prof_role", "pref_lang"))
    assert t1.fusion_method == "weighted_score"
    assert t2.selected_refs == t1.selected_refs
    assert len(calls_before) == first_call_count  # 二次同 query 完全命中内存 LRU 缓存

    # 验证 L0 工具输出结构化 chunk 搜索
    search_trace = retriever.trace_search(scope, "OOMKilled 退出码 137", source="raw", limit=3)
    assert any(h.reference == "tool:tc-oom-1" for h in search_trace.hits)
    storage.db.close()


def test_eval_benchmark_offline_smoke_and_sweep(tmp_path: Path):
    """验证 eval 基准与超参数扫描可在纯离线零网络模式下完整运行并生成报告。"""
    report = run_benchmark(
        mode="memory",
        run_label="offline-smoke",
        offline=True,
        disable_cache=True,
        top_n=5,
        rrf_k=40,
        rrf_candidate_limit=30,
        vector_min_similarity=0.48,
        bm25_weight=1.0,
        vector_weight=1.2,
        fusion_method="weighted_rrf",
        rewrite_mode="rule",
        recall_max_chars=2400,
        pinned_profile_limit=4,
        pinned_profile_max_chars=700,
        pinned_preference_limit=5,
        pinned_preference_max_chars=800,
        scene_index_limit=8,
        scene_index_max_chars=700,
        out_dir=tmp_path,
    )
    assert report.summary.hyperparams.memory_version == "vNext"
    assert report.summary.total_samples == 36
    assert len(report.funnel_table) == 36
    assert report.summary.stage_pass_rates["doc_db"] == 1.0
    assert report.summary.stage_pass_rates["chunk"] == 1.0
    assert report.summary.entity_retention_rate == 1.0
    assert report.summary.forbidden_leak_count == 0
    assert (tmp_path / "offline-smoke.json").is_file()
    assert (tmp_path / "offline-smoke.md").is_file()

    md = render_markdown_report(report)
    assert "全量候选变化表" in md
    assert "冻结版本与超参数清单" in md

    mini_grid = (
        {"top_n": 3, "rrf_k": 40, "vector_min_similarity": 0.48, "rewrite_mode": "rule"},
        {"top_n": 5, "rrf_k": 40, "vector_min_similarity": 0.48, "rewrite_mode": "rule"},
    )
    sweep_reports = run_hyperparameter_sweep(
        grid=mini_grid,
        base_label="offline-sweep",
        offline=True,
        disable_cache=True,
        base_kwargs={
            "recall_max_chars": 2400,
            "pinned_profile_limit": 4,
            "pinned_profile_max_chars": 700,
            "pinned_preference_limit": 5,
            "pinned_preference_max_chars": 800,
            "scene_index_limit": 8,
            "scene_index_max_chars": 700,
        },
        out_dir=tmp_path,
    )
    assert len(sweep_reports) == 2
    assert (tmp_path / "offline-sweep_best.json").is_file()
    assert (tmp_path / "offline-sweep_best.md").is_file()
