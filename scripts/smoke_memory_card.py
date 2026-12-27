"""EthBot 记忆卡片一键 7 项效果探针（临时 SQLite；支持离线确定性模式与可选 --live-embedding 模式）。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.core.agent_loop_trace import AgentLoopTrace
from agent.core.event_bus import EventBus
from agent.core.gateway.session_key import build_session_key
from agent.core.memory.memory import Memory
from agent.core.memory.memory_batch_reviewer import MemoryBatchReviewer
from agent.core.memory.memory_context_loader import MemoryContextLoader
from agent.core.memory.memory_embedding import (
    MemoryEmbeddingError,
    build_embedding_from_env,
    cached_embedding,
)
from agent.core.memory.memory_embedding_worker import MemoryEmbeddingWorker
from agent.core.memory.memory_extractor import MemoryExtractor
from agent.core.memory.memory_review_worker import MemoryReviewWorker
from agent.core.perception.perception_engine import PerceptionBuilder
from agent.core.perception.perception_trace import PerceptionTrace
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.core.tools.module import Tools
from agent.types.agent_loop import LoopConfig
from agent.types.channel import InboundEvent, SessionSource
from agent.types.conversation import Message, ToolCall
from agent.types.memory.review_scheduler import MemoryScheduleConfig
from agent.types.memory.review_worker import MemoryReviewConfig
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord
from agent.types.model import ModelResponse
from agent.types.perception.anchor import AnchorConfig
from agent.types.perception.engine import PerceptionConfig
from tests.prompt_fakes import decode_memory_input, memory_output


@dataclass(frozen=True)
class ProbeOutcome:
    index: int
    name: str
    passed: bool
    detail: str


class _OfflineSemanticEmbedding:
    """离线 0 费用确定性语义向量替身，按正交主题维生成单位向量。"""

    def __init__(self, model: str = "offline-qwen3-embedding-8b"):
        self.model = model
        self.dimensions = 6

    @staticmethod
    def _embed_text(text: str) -> tuple[float, ...]:
        lowered = text.casefold()
        vec = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if any(k in lowered for k in ("数据库工程师", "职业", "database", "profile")):
            vec[0] += 1.0
        if any(k in lowered for k in ("简体中文", "回答", "偏好", "language")):
            vec[1] += 1.0
        if any(k in lowered for k in ("atlas", "周报", "周四", "周三", "邮件", "截止")):
            vec[2] += 1.0
        if any(k in lowered for k in ("windows", "微软桌面", "pytest", "单元检测", "虚拟环境", "helios")):
            vec[3] += 1.0
        if any(k in lowered for k in ("今晚吃什么", "晚饭", "菜谱")):
            vec[4] += 1.0
        if sum(vec) == 0.0:
            vec[5] = 1.0
        norm = math.hypot(*vec)
        return tuple(v / norm for v in vec)

    def embed_batch(self, texts):
        return tuple(self._embed_text(t) for t in texts)


class _ScriptedExtractorModel:
    """读取真实渲染后的提取输入，按合成素材内容输出合法 JSON 候选卡。"""

    name = "offline-extractor"
    model_name = "scripted-v1"

    def chat(self, messages, **kwargs):
        parsed = decode_memory_input(messages[-1]["content"])
        cards = []
        existing = parsed["existing_cards"]
        for src in parsed["sources"]:
            text = src["user_text"]
            tref = src["turn_id"]
            if "数据库工程师" in text:
                cards.append(
                    {
                        "kind": "profile",
                        "subject": "user",
                        "attribute": "occupation",
                        "content": "用户职业是数据库工程师。",
                        "keywords": ["职业", "数据库工程师"],
                        "source_turn_refs": [tref],
                    }
                )
            elif "默认用简体中文回答" in text:
                cards.append(
                    {
                        "kind": "stable_preference",
                        "subject": "user",
                        "attribute": "response_language",
                        "content": "以后默认用简体中文回答。",
                        "keywords": ["简体中文", "回答语言"],
                        "source_turn_refs": [tref],
                    }
                )
            elif "明确更正" in text and "周四18:00" in text:
                target = next(
                    (c for c in existing if c["kind"] == "ongoing_fact" and c["payload"].get("subject") == "Atlas"),
                    None,
                )
                card = {
                    "kind": "ongoing_fact",
                    "content": "Atlas 项目状态邮件截止时间已更正为周四18:00。",
                    "keywords": ["Atlas", "状态邮件", "周四18:00"],
                    "source_turn_refs": [tref],
                }
                if target:
                    card["update_card_ref"] = target["card_ref"]
                else:
                    card.update(subject="Atlas", attribute="deadline")
                cards.append(card)
            elif "Atlas" in text and "周三18:00" in text:
                cards.append(
                    {
                        "kind": "ongoing_fact",
                        "subject": "Atlas",
                        "attribute": "deadline",
                        "content": "Atlas 项目状态邮件截止时间为周三18:00。",
                        "keywords": ["Atlas", "状态邮件", "周三18:00"],
                        "source_turn_refs": [tref],
                    }
                )
            elif "Windows" in text and "pytest" in text:
                cards.append(
                    {
                        "kind": "reusable_experience",
                        "subject": "Helios",
                        "applicability": "Windows 环境下运行 Helios 项目 pytest 报缺少模块时",
                        "action": "改用 Helios 项目虚拟环境解释器执行 pytest",
                        "outcome": "12 passed，导入错误消失",
                        "limitations": "仅在当前 Windows 机器验证一次，不得修改全局 Python 依赖",
                        "outcome_status": "success",
                        "keywords": ["Helios", "Windows", "pytest", "虚拟环境"],
                        "source_turn_refs": [tref],
                    }
                )
        return SimpleNamespace(text=memory_output(cards, ensure_ascii=False))


class _FakeClock:
    def __init__(self, start_sec: float | None = None):
        self.now_sec = float(time.time() + 10.0 if start_sec is None else start_sec)

    def __call__(self) -> float:
        return self.now_sec

    @property
    def ms(self) -> int:
        return int(self.now_sec * 1000)

    def advance(self, seconds: float) -> None:
        self.now_sec += seconds


def _commit_source_turn(
    storage: RuntimeStorage,
    scope: IdentityScope,
    session_key: str,
    turn_id: str,
    user_text: str,
    *,
    clock: _FakeClock,
    tool_output_text: str | None = None,
):
    session = storage.sessions.get_or_create(session_key, scope=scope, channel="smoke")
    user = session.add_message(
        Message(
            message_id=f"msg-u-{turn_id}",
            role="user",
            content_text=user_text,
            turn_id=turn_id,
            created_at=clock.ms,
        )
    )
    if tool_output_text is not None:
        call = ToolCall(
            tool_call_id=f"tc-{turn_id}",
            session_id=session.session_id,
            turn_id=turn_id,
            tool_name="project_tests",
            status="success",
            arguments_json={"interpreter": "project_venv"},
            result_json={"text": tool_output_text},
            created_at=clock.ms + 1,
            finished_at=clock.ms + 2,
        )
        session.tool_calls.append(call)
        session.add_message(
            Message(
                message_id=f"msg-t-{turn_id}",
                role="tool",
                content_text=tool_output_text,
                turn_id=turn_id,
                tool_call_id=call.tool_call_id,
                created_at=clock.ms + 2,
            )
        )
    session.add_message(
        Message(
            message_id=f"msg-a-{turn_id}",
            role="assistant",
            content_text="已记录。",
            turn_id=turn_id,
            created_at=clock.ms + 3,
        )
    )
    turn = TurnRecord(
        turn_id=turn_id,
        session_id=session.session_id,
        user_message_id=user.message_id,
        started_at=clock.ms,
        finished_at=clock.ms + 4,
        status="completed",
    )
    storage.sessions.commit_turn(session, turn, scope=scope)
    return session, turn


def _run_probes(live_embedding: bool) -> list[ProbeOutcome]:
    outcomes: list[ProbeOutcome] = []
    if live_embedding:
        try:
            embedding = build_embedding_from_env(timeout_seconds=15.0)
        except MemoryEmbeddingError as exc:
            return [ProbeOutcome(0, "live-embedding-config", False, f"配置冲突: {exc}")]
        if embedding is None:
            return [
                ProbeOutcome(
                    0,
                    "live-embedding-config",
                    False,
                    "未检测到可用的 Embedding 环境变量（需要 MEMORY_EMBEDDING_BASE_URL、MEMORY_EMBEDDING_MODEL 及有效密钥）",
                )
            ]
    else:
        embedding = _OfflineSemanticEmbedding()

    with tempfile.TemporaryDirectory(prefix="ethbot-smoke-", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        clock = _FakeClock()
        storage = RuntimeStorage.open(
            root / "smoke.db",
            memory_schedule_config=MemoryScheduleConfig(batch_turns=5, idle_seconds=60.0),
        )
        scope = IdentityScope(tenant_id="cli", user_id="smoke-user")

        extractor = MemoryExtractor(_ScriptedExtractorModel(), storage.memory)
        reviewer = MemoryBatchReviewer(extractor)
        embed_worker = MemoryEmbeddingWorker(storage, embedding=embedding)
        worker = MemoryReviewWorker(
            storage,
            reviewer,
            storage.review_committer,
            maintenance=(embed_worker,),
            clock=clock,
        )

        # 全链路写入 5 条合成来源（覆盖 4 类卡片 + 1 次项目更正）
        _commit_source_turn(storage, scope, "src-prof", "src-1", "你好，我的职业是数据库工程师，平时负责核心库稳定性。", clock=clock)
        clock.advance(1.0)
        _commit_source_turn(storage, scope, "src-pref", "src-2", "请记住，以后默认用简体中文回答我的问题。", clock=clock)
        clock.advance(1.0)
        _commit_source_turn(storage, scope, "src-fact", "src-3", "Atlas 项目状态邮件截止时间为周三18:00。", clock=clock)
        clock.advance(1.0)
        _commit_source_turn(
            storage,
            scope,
            "src-exp",
            "src-4",
            "在 Windows 环境下运行 Helios 项目 pytest 报缺少模块，改用 Helios 项目虚拟环境执行 pytest 后 12 passed，仅在当前 Windows 机器验证一次。",
            tool_output_text="12 passed，导入错误消失，使用 Helios 项目虚拟环境，未修改全局 Python 依赖。",
            clock=clock,
        )
        assert worker.process_pending() >= 4

        # 在同一个 Atlas 会话继续提交明确更正轮次（第 2 轮需空闲或显式刷新，测试 60s 空闲）
        clock.advance(1.0)
        _commit_source_turn(
            storage,
            scope,
            "src-fact",
            "src-5",
            "明确更正：Atlas 项目状态邮件截止时间改为周四18:00，替代之前的周三18:00。",
            clock=clock,
        )
        clock.advance(61.0)
        assert worker.process_pending() >= 1

        # 补跑向量维护，确保四类 active 卡都有同模型向量缓存
        while embed_worker.run_once(scope).embedded > 0:
            pass
        active_cards = storage.memory.search(scope, "", limit=50, statuses=("active",))
        superseded_cards = storage.memory.search(scope, "", limit=50, statuses=("superseded",))
        all_cached = bool(active_cards) and all(
            cached_embedding(card, embedding.model) is not None for card in active_cards
        )
        if not all_cached:
            return [
                ProbeOutcome(
                    0,
                    "embedding-cache",
                    False,
                    f"四类 active 卡未能全部生成同模型向量缓存（active={len(active_cards)}）",
                )
            ]

        # 构造共享生产 MemoryRetriever + MemoryContextLoader + 真实 Agent 捕获请求
        retriever = MemoryRetriever(
            storage.db,
            memory_jobs=storage.memory_jobs,
            embedding=embedding,
        )
        manuals = MarkdownDocuments(root / "manuals", storage.db)
        loader = MemoryContextLoader(
            root / "manuals", documents=manuals, experience_retriever=retriever
        )

        # 验证真实端到端：新会话冻结 -> Agent 构建请求 -> 捕获发给模型的真实 messages
        captured_messages: list[list[dict]] = []

        class _CaptureAnswerModel:
            name = "offline-answer"
            model_name = "capture-v1"

            def chat(self, messages, tools=None, **kwargs):
                captured_messages.append(messages)
                return ModelResponse(text="是的，你的职业是数据库工程师。")

        from agent.core.agent import Agent

        answer_model = _CaptureAnswerModel()
        memory = Memory(
            storage,
            SimpleNamespace(get=lambda: answer_model),
            root=root / "manuals",
            project_root=root,
        )
        memory._retriever = retriever
        memory._context = loader
        trace = AgentLoopTrace(EventBus(), PerceptionTrace())
        tools = Tools(trace=trace)
        tools.load(memory)
        tools.prepare()
        agent = Agent(
            answer_model,
            perception=PerceptionBuilder(
                trace=trace.perception,
                config=PerceptionConfig(anchor_config=AnchorConfig(enabled=False)),
            ),
            tools=tools,
            skills=None,
            trace=trace,
            store=storage.sessions,
            memory=memory,
            config=LoopConfig(max_iterations=4, model_retries=0),
        )
        try:
            src_info = SessionSource(channel="cli", user_id=scope.user_id)
            turn_res = agent.run_turn(
                build_session_key(src_info),
                InboundEvent(text="我的职业是数据库工程师吗？", source=src_info),
            )
        finally:
            tools.stop()

        # 探针 1：profile 身份卡自动召回 + 全链路审核/来源/真实请求核查
        profile_cards = [c for c in active_cards if c.kind.value == "profile"]
        sent_text = json.dumps(captured_messages[0], ensure_ascii=False) if captured_messages else ""
        extract_jobs = storage.memory_jobs.list(job_type="extract", status="completed")
        p1_ok = (
            turn_res.completed
            and bool(profile_cards)
            and bool(profile_cards[0].source_refs)
            and bool(extract_jobs)
            and f"card:{profile_cards[0].card_id}" in sent_text
            and "<memory-facts>" in sent_text
            and "数据库工程师" in sent_text
        )
        outcomes.append(
            ProbeOutcome(
                1,
                "profile 身份卡全链路提取与自动召回",
                p1_ok,
                f"cards={len(active_cards)}, jobs={len(extract_jobs)}, profile_id={profile_cards[0].card_id if profile_cards else None}",
            )
        )

        # 探针 2：stable_preference 跨语种迁移（纯英文提问命中中文常驻偏好，且不重复占按需区）
        snap_en = loader.freeze(scope, session_id="probe-en", query="Explain how Python asyncio works.")
        manual_en = snap_en.render_manual()
        pinned_ids_en = {e.card_id for e in snap_en.pinned_preferences}
        recall_ids_en = {e.card_id for e in snap_en.experience_entries}
        p2_ok = (
            "<memory-preferences>" in manual_en
            and "以后默认用简体中文回答" in manual_en
            and len(snap_en.pinned_preferences) == 1
            and pinned_ids_en.isdisjoint(recall_ids_en)
        )
        outcomes.append(
            ProbeOutcome(
                2,
                "stable_preference 跨语种常驻迁移",
                p2_ok,
                f"pinned={len(snap_en.pinned_preferences)}, on_demand={len(snap_en.experience_entries)}",
            )
        )

        # 探针 3：ongoing_fact 项目事实召回与更正覆盖（周四命中，周三不残留）
        snap_atlas = loader.freeze(scope, session_id="probe-atlas", query="Atlas 项目状态邮件最新截止时间是什么？")
        atlas_block = snap_atlas.render_experience() or ""
        p3_ok = (
            "<memory-facts>" in atlas_block
            and "周四18:00" in atlas_block
            and "周三18:00" not in atlas_block
            and len(superseded_cards) >= 1
        )
        outcomes.append(
            ProbeOutcome(
                3,
                "ongoing_fact 项目事实召回与更正覆盖",
                p3_ok,
                f"selected={[e.card_id for e in snap_atlas.experience_entries]}, superseded={len(superseded_cards)}",
            )
        )

        # 探针 4：reusable_experience 经验卡自动召回与独立 <memory-experiences> 渲染
        snap_exp = loader.freeze(scope, session_id="probe-exp", query="Helios 项目 Windows pytest 报错怎么处理？")
        exp_block = snap_exp.render_experience() or ""
        p4_ok = (
            "<memory-experiences>" in exp_block
            and "项目虚拟环境" in exp_block
            and "验证一次" in exp_block
        )
        outcomes.append(
            ProbeOutcome(
                4,
                "reusable_experience 经验卡自动召回与独立渲染",
                p4_ok,
                f"selected={[e.card_id for e in snap_exp.experience_entries]}",
            )
        )

        # 探针 5：同义改写语义召回（展示 BM25/Vector/RRF 明细）
        sem_query = "如何在微软桌面系统执行单元检测？"
        explained_sem = retriever.explain_recall(scope, sem_query)
        exp_ids = {c.card_id for c in active_cards if c.kind.value == "reusable_experience"}
        sem_row = next((c for c in explained_sem["candidates"] if c["card_id"] in exp_ids), None)
        p5_ok = (
            sem_row is not None
            and sem_row["selected"] is True
            and sem_row["vector_rank"] is not None
            and sem_row["vector_score"] is not None
            and sem_row["vector_score"] >= retriever.config.vector_min_similarity
            and sem_row["retrieval_mode"] in {"vector", "hybrid"}
        )
        detail5 = (
            f"mode={sem_row['retrieval_mode']}, bm25={sem_row['bm25_score']:.4f}(r={sem_row['bm25_rank']}), "
            f"vec={sem_row['vector_score']:.4f}(r={sem_row['vector_rank']}), rrf={sem_row['score']:.5f}"
            if sem_row and sem_row["vector_score"] is not None
            else f"未通过向量召回: {sem_row}"
        )
        outcomes.append(ProbeOutcome(5, "同义改写语义召回与 RRF 融合", p5_ok, detail5))

        # 探针 6：无关闲聊按需区为空，已常驻偏好仍在
        snap_chat = loader.freeze(scope, session_id="probe-chat", query="今晚吃什么？")
        p6_ok = (
            snap_chat.render_experience() is None
            and "<memory-preferences>" in snap_chat.render_manual()
            and "以后默认用简体中文回答" in snap_chat.render_manual()
        )
        outcomes.append(
            ProbeOutcome(
                6,
                "无关闲聊按需区为空且常驻偏好保留",
                p6_ok,
                f"on_demand={len(snap_chat.experience_entries)}, pinned={len(snap_chat.pinned_preferences)}",
            )
        )

        # 探针 7：双会话交替写入、成功批次预热至稳态、空闲提前收尾、失败重试
        p7_ok, p7_detail = _probe_p1_schedule(root / "sched.db")
        outcomes.append(ProbeOutcome(7, "双会话隔离、预热稳态、空闲收尾与失败重试", p7_ok, p7_detail))

    return outcomes


def _probe_p1_schedule(db_path: Path) -> tuple[bool, str]:
    clock = _FakeClock()
    storage = RuntimeStorage.open(
        db_path,
        memory_schedule_config=MemoryScheduleConfig(batch_turns=5, idle_seconds=60.0),
    )
    scope = IdentityScope(tenant_id="cli", user_id="sched-user")
    fail_once = {"done": False}

    class _FlakyModel:
        def chat(self, messages, **kwargs):
            if not fail_once["done"]:
                fail_once["done"] = True
                raise RuntimeError("transient error")
            return SimpleNamespace(text=memory_output([], ensure_ascii=False))

    worker = MemoryReviewWorker(
        storage,
        MemoryBatchReviewer(MemoryExtractor(_FlakyModel(), storage.memory)),
        storage.review_committer,
        clock=clock,
        review_config=MemoryReviewConfig(backoff_seconds=5.0, max_attempts=3),
    )

    # 会话 A：第 1 轮先失败重试，期间第 2、3 轮不重复排队；重试成功后立刻处理第 2、3 轮
    _commit_source_turn(storage, scope, "sess-a", "a1", "A 第 1 轮", clock=clock)
    clock.advance(1.0)
    _commit_source_turn(storage, scope, "sess-a", "a2", "A 第 2 轮记住改成", clock=clock)
    clock.advance(1.0)
    _commit_source_turn(storage, scope, "sess-a", "a3", "A 第 3 轮", clock=clock)
    worker.process_pending()  # 首次失败
    clock.advance(6.0)
    assert worker.process_pending() == 2  # 重试 a1 成功 + 立刻处理 [a2, a3]

    # 继续给 A 写到第 17 轮（前面已消费 1 + 2 = 3 轮，接下来应按 4、5、5 触发）
    for idx in range(4, 18):
        clock.advance(1.0)
        _commit_source_turn(storage, scope, "sess-a", f"a{idx}", f"A 第 {idx} 轮", clock=clock)
        worker.process_pending()

    # 会话 B：第 1 轮后第 2 轮含关键词不提前触发，60s 空闲触发
    clock.advance(1.0)
    _commit_source_turn(storage, scope, "sess-b", "b1", "B 第 1 轮", clock=clock)
    worker.process_pending()
    clock.advance(1.0)
    _commit_source_turn(storage, scope, "sess-b", "b2", "请记住改成 B2", clock=clock)
    clock.advance(59.0)
    before_idle = len(storage.memory_jobs.list(job_type="extract", status="completed"))
    worker.process_pending()
    still_waiting = len(storage.memory_jobs.list(job_type="extract", status="completed")) == before_idle
    clock.advance(2.0)
    worker.process_pending()

    jobs = storage.memory_jobs.list(job_type="extract", status="completed")
    sess_a = storage.sessions.find("sess-a")
    sess_b = storage.sessions.find("sess-b")
    a_batches = [len(j.input["turn_ids"]) for j in jobs if j.input.get("session_id") == sess_a.session_id]
    b_batches = [
        (len(j.input["turn_ids"]), j.input.get("trigger"))
        for j in jobs
        if j.input.get("session_id") == sess_b.session_id
    ]
    ok = (
        a_batches == [1, 2, 4, 5, 5]
        and still_waiting
        and b_batches == [(1, "cadence"), (1, "idle")]
    )
    return ok, f"A_batches={a_batches}, B_batches={b_batches}, idle_guarded={still_waiting}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live-embedding",
        action="store_true",
        help="使用环境变量中配置的真实 Embedding 服务（如 OpenCode Go qwen3-embedding-8b）运行 7 项合成探针",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    outcomes = _run_probes(live_embedding=args.live_embedding)
    elapsed = time.perf_counter() - started
    mode = "live-embedding" if args.live_embedding else "offline"
    print(f"[smoke_memory_card] mode={mode} elapsed={elapsed:.2f}s")
    for item in outcomes:
        tag = "PASS" if item.passed else "FAIL"
        print(f"  [{tag}] #{item.index} {item.name} -> {item.detail}")
    passed_count = sum(1 for item in outcomes if item.passed)
    print(f"[smoke_memory_card] summary: {passed_count}/{len(outcomes)} passed")
    return 0 if len(outcomes) == 7 and all(item.passed for item in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
