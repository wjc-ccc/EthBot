"""P3 回归测试：OpenCode 请求头与密钥同源复用、全卡向量缓存与 BM25+Vector RRF 混合检索。"""
from __future__ import annotations

from datetime import datetime, timezone
import math

import pytest

from agent.core.memory.memory_embedding import (
    ArkEmbedding,
    MemoryEmbeddingError,
    OpenAIEmbedding,
    build_embedding_from_env,
    card_embedding_text,
    cosine_similarity,
)
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.model.request_context import USER_AGENT, model_session
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.memory_store import put_user_memory
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.memory.categories import UserCardKind, UserCardStatus
from agent.types.memory.items import CardSourceRefItem, UserMemoryItem, make_slot_key
from agent.types.memory.retrieval import MemoryRetrievalConfig
from agent.types.memory.scope import IdentityScope


class _FakeHttpResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeHttpClient:
    def __init__(self, vectors_by_count=None):
        self.requests: list[dict] = []
        self._vectors_by_count = vectors_by_count

    def post(self, url, *, headers=None, json=None, timeout=None):
        self.requests.append({"url": url, "headers": dict(headers or {}), "json": json, "timeout": timeout})
        inputs = json.get("input", [])
        if isinstance(inputs, list):
            data = []
            for idx, _ in enumerate(inputs):
                vec = [1.0, 0.0, 0.0]
                if self._vectors_by_count:
                    vec = self._vectors_by_count(idx, inputs[idx])
                data.append({"index": idx, "embedding": vec})
            return _FakeHttpResponse({"data": data, "usage": {"prompt_tokens": len(inputs) * 4}})
        return _FakeHttpResponse({"data": {"embedding": [1.0, 0.0, 0.0]}})


class _DeterministicSemanticEmbedding:
    """离线语义替身：按主题槽位生成确定性单位向量，支持模拟超时/异常。"""

    def __init__(self, *, model: str = "qwen3-embedding-8b", fail: bool = False):
        self.model = model
        self.fail = fail
        self.dimensions = 4
        self.calls: list[list[str]] = []

    @staticmethod
    def _vec(text: str) -> tuple[float, ...]:
        lowered = text.casefold()
        # 4 个语义维：[Windows/pytest/单元检测, 数据库/职业, 周报/邮件, 美食/闲聊]
        dims = [0.05, 0.05, 0.05, 0.05]
        if any(k in lowered for k in ("windows", "微软桌面", "pytest", "单元检测", "自动校验", "虚拟环境")):
            dims[0] += 1.0
        if any(k in lowered for k in ("数据库", "db", "工程师", "职业", "profile")):
            dims[1] += 1.0
        if any(k in lowered for k in ("周报", "邮件", "截止", "周四", "atlas")):
            dims[2] += 1.0
        if any(k in lowered for k in ("吃什么", "晚饭", "火锅")):
            dims[3] += 1.0
        norm = math.hypot(*dims)
        return tuple(v / norm for v in dims)

    def embed_batch(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise MemoryEmbeddingError("timeout")
        return tuple(self._vec(t) for t in texts)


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
) -> UserMemoryItem:
    if payload is None:
        if kind is UserCardKind.REUSABLE_EXPERIENCE:
            payload = {
                "applicability": "Windows 环境运行 pytest 失败时",
                "action": "改用项目虚拟环境执行 pytest",
                "outcome": "12 passed",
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
    slot_key = (
        None
        if kind is UserCardKind.REUSABLE_EXPERIENCE
        else make_slot_key(kind, payload["subject"], payload["attribute"])
    )
    return UserMemoryItem(
        card_id=card_id,
        scope_key=scope.storage_key,
        kind=kind,
        slot_key=slot_key,
        payload=payload,
        keywords=keywords,
        source_refs=(CardSourceRefItem(source_type="message", source_id=f"m-{card_id}"),),
        status=status,
        revision=1,
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )


def test_p3_opencode_headers_and_strict_credential_reuse():
    client = _FakeHttpClient()
    # 1. OpenCode 端点自动附带 User-Agent 和 x-opencode-session
    service = build_embedding_from_env(
        environ={
            "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai/inference/go/openai/v1/",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-opencode-shared",
        },
        client=client,
        timeout_seconds=3.0,
    )
    assert isinstance(service, OpenAIEmbedding)
    assert not isinstance(service, ArkEmbedding)
    assert service.timeout_seconds == 3.0
    with model_session("sess-xyz-123"):
        vecs = service.embed_batch(["hello"])
    assert len(vecs) == 1
    req = client.requests[0]
    assert req["url"] == "https://opencode.ai/inference/go/openai/v1/embeddings"
    assert req["headers"]["User-Agent"] == USER_AGENT
    assert req["headers"]["x-opencode-session"] == "sess-xyz-123"
    assert req["headers"]["Authorization"] == "Bearer sk-opencode-shared"
    assert req["timeout"] == 3.0

    # 2. 显式 MEMORY_EMBEDDING_API_KEY 优先，覆盖复用
    explicit = build_embedding_from_env(
        environ={
            "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "MEMORY_EMBEDDING_API_KEY": "sk-explicit",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-a",
            "ANTHROPIC_BASE_URL": "https://opencode.ai/inference/go/anthropic",
            "ANTHROPIC_API_KEY": "sk-b",
        },
        client=client,
    )
    assert explicit is not None

    # 3. 多个 OpenCode Go 主模型密钥冲突且未显式指定时拒绝
    with pytest.raises(MemoryEmbeddingError):
        build_embedding_from_env(
            environ={
                "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
                "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
                "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
                "DEEPSEEK_API_KEY": "sk-a",
                "ANTHROPIC_BASE_URL": "https://opencode.ai/inference/go/anthropic",
                "ANTHROPIC_API_KEY": "sk-b",
            },
            client=client,
        )

    # 4. 拒绝混淆域名、非 HTTPS、异常路径、非同源主模型复用
    bad_envs = [
        # 混淆域名
        {
            "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai.evil.test/inference/go/openai/v1",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-opencode",
        },
        # HTTP 明文
        {
            "MEMORY_EMBEDDING_BASE_URL": "http://opencode.ai/inference/go/openai/v1",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-opencode",
        },
        # userinfo 注入
        {
            "MEMORY_EMBEDDING_BASE_URL": "https://user:pass@opencode.ai/inference/go/openai/v1",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-opencode",
        },
        # 路径穿越
        {
            "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai/inference/go/../openai/v1",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-opencode",
        },
        # 主模型不在 /inference/go/ 下
        {
            "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "MEMORY_EMBEDDING_MODEL": "qwen3-embedding-8b",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "DEEPSEEK_API_KEY": "sk-deepseek",
        },
        # 缺少 MODEL
        {
            "MEMORY_EMBEDDING_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "DEEPSEEK_API_KEY": "sk-opencode",
        },
    ]
    for env in bad_envs:
        assert build_embedding_from_env(environ=env, client=client) is None

    # 5. 方舟端点解析识别
    ark = build_embedding_from_env(
        environ={
            "MEMORY_EMBEDDING_BASE_URL": "https://ark.cn-beijing.volces.com/api/plan/v3",
            "MEMORY_EMBEDDING_API_KEY": "sk-ark",
            "MEMORY_EMBEDDING_MODEL": "doubao-embedding-vision",
        },
        client=client,
    )
    assert isinstance(ark, ArkEmbedding)
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-6


def test_p3_all_four_kinds_cached_invalidated_on_update_and_scope_isolated(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "p3_embed.db")
    scope1 = IdentityScope(tenant_id="cli", user_id="u1")
    scope2 = IdentityScope(tenant_id="cli", user_id="u2")

    cards = [
        _make_card(scope1, card_id="k-prof", kind=UserCardKind.PROFILE, subject="user", attribute="job", content="数据库工程师", keywords=("数据库",)),
        _make_card(scope1, card_id="k-pref", kind=UserCardKind.STABLE_PREFERENCE, subject="user", attribute="lang", content="默认简体中文", keywords=("中文",)),
        _make_card(scope1, card_id="k-fact", kind=UserCardKind.ONGOING_FACT, subject="Atlas", attribute="due", content="Atlas 周报周四发", keywords=("Atlas", "周报")),
        _make_card(scope1, card_id="k-exp", kind=UserCardKind.REUSABLE_EXPERIENCE, subject="Helios", keywords=("Helios", "pytest")),
        _make_card(scope1, card_id="k-dis", kind=UserCardKind.ONGOING_FACT, subject="Atlas", attribute="old", content="禁用卡", keywords=("Atlas",), status=UserCardStatus.DISABLED),
        _make_card(scope2, card_id="k-s2", kind=UserCardKind.PROFILE, subject="user", attribute="job", content="另一用户", keywords=("用户",)),
    ]
    with storage.db.write() as conn:
        for card in cards:
            put_user_memory(conn, card)

    embed = _DeterministicSemanticEmbedding()
    worker = MemoryEmbeddingWorker(storage, embedding=embed)

    # 前两次 run_once 严格按单 scope 分开处理（一次处理 scope1 的 4 张，另一次处理 scope2 的 1 张），绝不混入 disabled
    res1 = worker.run_once()
    res2 = worker.run_once()
    assert res1.errors == 0 and res2.errors == 0
    assert sorted([res1.embedded, res2.embedded]) == [1, 4]
    assert sorted([len(call) for call in embed.calls]) == [1, 4]
    assert storage.memory.get("k-dis").embedding is None
    assert storage.memory.get("k-s2").embedding is not None
    for cid in ("k-prof", "k-pref", "k-fact", "k-exp"):
        assert storage.memory.get(cid).embedding is not None

    # 再次运行命中缓存不发网络请求
    calls_before = len(embed.calls)
    res3 = worker.run_once()
    assert res3.embedded == 0 and len(embed.calls) == calls_before

    # 更新卡片内容后 embedding 失效清空并重新计算
    existing = storage.memory.get("k-fact")
    assert "Atlas" in card_embedding_text(existing)
    with storage.db.write() as conn:
        updated = put_user_memory(
            conn,
            existing.model_copy(update={"payload": {**existing.payload, "content": "Atlas 周报改为周五发"}}),
            expected_revision=existing.revision,
        )
    assert updated.embedding is None and updated.revision == 2
    res4 = worker.run_once(scope1)
    assert res4.embedded == 1
    assert storage.memory.get("k-fact").embedding is not None


def test_p3_hybrid_rrf_semantic_recall_threshold_isolation_paging_and_fallback(tmp_path):
    storage = RuntimeStorage.open(tmp_path / "p3_rrf.db")
    scope = IdentityScope(tenant_id="cli", user_id="u1")

    exp_win = _make_card(
        scope,
        card_id="c-win",
        kind=UserCardKind.REUSABLE_EXPERIENCE,
        subject="Helios",
        keywords=("Windows", "pytest", "虚拟环境"),
    )
    fact_atlas = _make_card(
        scope,
        card_id="c-atlas",
        kind=UserCardKind.ONGOING_FACT,
        subject="Atlas",
        attribute="weekly",
        content="Atlas 项目周报截止时间为周四 18:00，需附运行日志。",
        keywords=("Atlas", "周报", "周四"),
    )
    fact_atlas_kw_only = _make_card(
        scope,
        card_id="c-atlas-kw",
        kind=UserCardKind.ONGOING_FACT,
        subject="Atlas",
        attribute="format",
        content="Atlas 邮件标题需要包含周报编号。",
        keywords=("Atlas", "周报"),
    )
    with storage.db.write() as conn:
        for card in (exp_win, fact_atlas, fact_atlas_kw_only):
            put_user_memory(conn, card)

    embed = _DeterministicSemanticEmbedding()
    worker = MemoryEmbeddingWorker(storage, embedding=embed)
    assert worker.run_once(scope).embedded == 3

    # 给 c-atlas-kw 故意换成一个与周报和闲聊都正交的向量，模拟“仅 BM25 命中” vs c-atlas“BM25+Vector 双路命中”
    with storage.db.write() as conn:
        kw_card = storage.memory.get("c-atlas-kw")
        put_user_memory(
            conn,
            kw_card.model_copy(update={"embedding": {"model": embed.model, "vector": [0.0, 1.0, 0.0, 0.0]}}),
            expected_revision=kw_card.revision,
        )

    retriever = MemoryRetriever(
        storage.db,
        memory_jobs=storage.memory_jobs,
        embedding=embed,
        config=MemoryRetrievalConfig(vector_min_similarity=0.45, rewrite_mode="off"),
    )

    # 1. 零词面重合纯语义命中：自动召回 + memory_search(source="card") 共用混合内核
    hits_sem = retriever.recall(scope, "微软桌面电脑怎么跑自动校验？")
    assert [h.card_id for h in hits_sem] == ["c-win"]
    explained_sem = retriever.explain_recall(scope, "微软桌面电脑怎么跑自动校验？")
    row_win = next(c for c in explained_sem["candidates"] if c["card_id"] == "c-win")
    assert row_win["retrieval_mode"] == "vector"
    assert row_win["vector_rank"] == 1 and row_win["vector_score"] >= 0.45

    search_sem = retriever.search(scope, "微软桌面电脑怎么跑自动校验？", source="card")
    assert [h.card_id for h in search_sem] == ["c-win"]

    # 2. 双路 RRF 高于单路（c-atlas 双路命中 > c-atlas-kw 仅 BM25 命中）
    explained_rrf = retriever.explain_recall(scope, "Atlas 周报截止时间")
    assert explained_rrf["selected_ids"][0] == "c-atlas"
    by_id = {c["card_id"]: c for c in explained_rrf["candidates"]}
    assert by_id["c-atlas"]["retrieval_mode"] == "hybrid"
    assert by_id["c-atlas"]["score"] > by_id["c-atlas-kw"]["score"]

    # 3. 跨项目主体隔离拦截：查 Atlas 时，即使加上“微软桌面单元检测”，Helios 卡也不得绕过主体隔离
    hits_iso = retriever.recall(scope, "Atlas 项目如何在微软桌面系统执行单元检测？")
    assert "c-win" not in [h.card_id for h in hits_iso]

    # 4. 无词面命中且向量相似度 < 0.45 时按需召回为空
    explained_chat = retriever.explain_recall(scope, "今晚吃什么？")
    assert explained_chat["selected_ids"] == []
    assert any(c["exclusion_reason"] == "vector_below_threshold" for c in explained_chat["candidates"])

    # 5. 向量超时/异常平滑降级纯 BM25
    failing_retriever = MemoryRetriever(
        storage.db,
        memory_jobs=storage.memory_jobs,
        embedding=_DeterministicSemanticEmbedding(fail=True),
    )
    hits_fallback = failing_retriever.recall(scope, "Atlas 周报")
    assert any(h.card_id == "c-atlas" for h in hits_fallback)

    # 6. 主动搜索分页稳定且第 11 条之后仍可访问
    with storage.db.write() as conn:
        for i in range(1, 14):
            c = _make_card(
                scope,
                card_id=f"c-page-{i:02d}",
                kind=UserCardKind.ONGOING_FACT,
                subject="Pagination",
                attribute=f"item_{i}",
                content=f"Pagination 分页测试条目 {i}",
                keywords=("Pagination", "分页测试"),
            )
            put_user_memory(conn, c)
    worker.run_once(scope)
    page1 = retriever.search(scope, "Pagination 分页测试", source="card", limit=10, offset=0)
    page2 = retriever.search(scope, "Pagination 分页测试", source="card", limit=10, offset=10)
    assert len(page1) == 10
    assert len(page2) == 3
    assert set(h.card_id for h in page1).isdisjoint(h.card_id for h in page2)
