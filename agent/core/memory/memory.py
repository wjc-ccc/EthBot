"""记忆模块：冻结上下文、公开工具、记录曝光，并拥有后台和事务写入流程。"""
from __future__ import annotations
import logging
from pathlib import Path
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.core.storage.sqlite.memory_retrieval import MemoryRetriever
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.memory.retrieval import MemoryRetrievalConfig
from agent.types.memory.review_worker import MemoryReviewConfig
from agent.types.memory.experience import MemoryExperienceConfig, experience_model_key
from .memory_batch_reviewer import MemoryBatchReviewer
from .memory_context_loader import MemoryContextLoader
from .memory_embedding import MemoryEmbeddingError, build_embedding_from_env
from .memory_extractor import MemoryExtractor
from .memory_review_worker import MemoryReviewWorker
from .memory_validator import MemoryValidator
from .commit import MemoryTurnCommitter

logger = logging.getLogger(__name__)


class Memory:
    def __init__(self, storage, model_registry, *, root: Path, project_root: Path, event_bus=None):
        from .edit import MemoryEditor
        from .tools import MemorySearchTool, MemoryReadTool, MemoryEditTool

        self._storage = storage
        self._event_bus = event_bus
        experience_config = MemoryExperienceConfig()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)

        # 对话开始时读记忆，模型需要更多内容时再通过工具查询或编辑。
        self._setup_context(root, Path(project_root), experience_config, model_registry=model_registry)
        self._editor = MemoryEditor(storage.memory, self._documents)
        self._tools = (MemorySearchTool(self), MemoryReadTool(self), MemoryEditTool(self))

        # 本轮写入由会话事务负责，提炼历史对话由后台线程负责。
        self._committer = MemoryTurnCommitter(
            jobs=storage.memory_jobs, scheduler=storage.review_scheduler, card_mutator=storage.card_mutations,
        )
        self._worker = self._build_worker(model_registry, experience_config)
        storage.sessions.attach_memory_committer(self)

    def _setup_context(
        self,
        root: Path,
        project_root: Path,
        experience_config: MemoryExperienceConfig,
        *,
        model_registry=None,
    ):
        """自动召回和手动查询使用同一套文档与检索范围。"""
        storage = self._storage
        context_cfg = MemoryContextConfig()
        project_books = tuple(
            path for name in context_cfg.project_filenames if (path := project_root / name).exists()
        )
        policy_paths = tuple(root / name for name in context_cfg.policy_filenames)
        self._documents = MarkdownDocuments(
            root, storage.db, policy_paths=policy_paths, project_paths=project_books,
        )
        retrieval_cfg = MemoryRetrievalConfig()
        query_embedding = None
        try:
            query_embedding = build_embedding_from_env(
                config=experience_config,
                timeout_seconds=retrieval_cfg.query_embedding_timeout_seconds,
            )
        except MemoryEmbeddingError as exc:
            logger.warning("在线查询向量服务配置不可用，已降级纯 BM25：%s", exc)
        reranker = None
        if retrieval_cfg.reranker_enabled and model_registry is not None:
            try:
                rerank_model = model_registry.get()
            except Exception:
                rerank_model = None
            if rerank_model is not None:
                from .memory_reranker import MemoryRecognitionReranker

                reranker = MemoryRecognitionReranker(
                    rerank_model,
                    max_candidates=retrieval_cfg.reranker_max_candidates,
                    max_selected=retrieval_cfg.reranker_max_selected,
                    max_tokens=retrieval_cfg.reranker_max_tokens,
                )
        self._retriever = MemoryRetriever(
            storage.db, document_root=root, documents=self._documents,
            allowed_document_paths=(*policy_paths, *project_books),
            experience_config=experience_config, config=retrieval_cfg, context_config=context_cfg,
            memory_jobs=storage.memory_jobs, embedding=query_embedding, reranker=reranker,
        )
        self._context = MemoryContextLoader(
            root=root, document_registry=storage.documents, documents=self._documents,
            experience_retriever=self._retriever, config=context_cfg,
        )

    def _build_worker(self, model_registry, experience_config: MemoryExperienceConfig) -> MemoryReviewWorker:
        """提炼对话生成记忆卡片，按已有配置启用经验复盘和向量计算。"""
        storage = self._storage
        try:
            memory_model = model_registry.get()
        except Exception:
            memory_model = None
        review = MemoryReviewConfig()
        maintenance = []
        embedding = None
        if experience_config.enabled:
            from agent.core.provider import build_experience_judge
            from .memory_reflection import MemoryReflection
            from .memory_embedding_worker import MemoryEmbeddingWorker

            if memory_model is not None:
                storage.memory_jobs.activate_model(experience_model_key(memory_model))
            judge = build_experience_judge(experience_config)
            try:
                embedding = build_embedding_from_env(config=experience_config)
            except MemoryEmbeddingError as exc:
                logger.warning("后台卡片向量服务配置不可用，已跳过向量缓存：%s", exc)
            if judge is not None and memory_model is not None:
                maintenance.append(MemoryReflection(storage, judge, experience_config, review_config=review))
            if embedding is not None:
                maintenance.append(MemoryEmbeddingWorker(storage, embedding=embedding, config=experience_config))
        if memory_model is not None:
            from .memory_consolidator import MemoryDigestConsolidator
            maintenance.append(MemoryDigestConsolidator(storage, memory_model))

        extractor = MemoryExtractor(memory_model, storage.memory, embedding=embedding)
        reviewer = MemoryBatchReviewer(extractor, validator=MemoryValidator())
        return MemoryReviewWorker(
            storage,
            reviewer,
            storage.review_committer,
            maintenance=maintenance,
            review_config=review,
            on_extract_committed=self._publish_extract_completed,
        )

    def _publish_extract_completed(self, job, summary: dict) -> None:
        if self._event_bus is None:
            return
        from agent.types.events import LoopEvent

        turn_ids = list(job.input.get("turn_ids") or [])
        card_ids = list(summary.get("card_ids") or [])
        self._event_bus.publish(
            LoopEvent(
                type="memory_extraction_completed",
                turn_id=str(turn_ids[-1]) if turn_ids else "",
                session_id=str(job.input.get("session_id") or ""),
                data={
                    "job_id": job.job_id,
                    "scope_key": job.scope_key,
                    "turn_ids": turn_ids,
                    "card_ids": card_ids,
                    "card_count": len(card_ids),
                    "replaced_count": len(summary.get("replaced") or []),
                    "rejected_count": len(summary.get("rejected") or []),
                    "skipped_count": int(summary.get("skipped") or 0),
                },
            )
        )

    def notify_worker(self) -> None:
        """唤醒后台记忆工作线程（如删卡后尽快重建 L2 摘要或处理新任务）。"""
        self._worker.notify()

    def trigger_extract(self, scope, *, session_id: str | None = None) -> dict:
        """手动冲刷当前作用域或指定会话的待提取轮次，并唤醒后台提取线程。"""
        with self._storage.db.write() as conn:
            if session_id:
                pending_before = conn.execute(
                    "SELECT COUNT(*) FROM turns t JOIN sessions s USING(session_id) "
                    "WHERE s.scope_key=? AND t.session_id=? AND t.memory_pending=1",
                    (scope.storage_key, session_id),
                ).fetchone()[0]
                job = self._storage.review_scheduler.flush_session(
                    conn,
                    scope.storage_key,
                    session_id,
                    trigger_type="manual",
                    allow_in_flight=True,
                    require_threshold=False,
                    max_turns=self._storage.review_scheduler.config.batch_turns,
                    drain_all=True,
                )
            else:
                pending_before = conn.execute(
                    "SELECT COUNT(*) FROM turns t JOIN sessions s USING(session_id) "
                    "WHERE s.scope_key=? AND t.memory_pending=1",
                    (scope.storage_key,),
                ).fetchone()[0]
                job = self._storage.review_scheduler.flush_scope(
                    conn,
                    scope.storage_key,
                    trigger_type="manual",
                )
        self._worker.notify()
        return {
            "enqueued": job is not None,
            "job_id": job.job_id if job is not None else None,
            "pending_turns_before": int(pending_before),
        }

    def freeze(self, scope, *, session_id, query="", persist=True):
        return self._context.freeze(scope, session_id=session_id, query=query, persist=persist)

    def get_tools(self):
        return self._tools

    def search(self, scope, query, **options):
        return self._retriever.search(scope, query, **options)

    def read(self, scope, reference, **options):
        return self._retriever.read(scope, reference, **options)

    def edit(self, arguments, *, context):
        return self._editor.execute(arguments, context=context)

    def activity(self, scope, *, running, session_id=None):
        self._storage.review_scheduler.activity(scope.storage_key, running=running, session_id=session_id)

    def record_exposure(self, invocation, session, snapshot, perception_result, *,
                        iteration, model):
        """成功请求才暂存曝光；自动经验和手动读卡共用唯一去重记录。"""
        scope = invocation.memory_scope
        if scope is None or session.session_id != invocation.session_id:
            return
        source = next((message for message in session.messages
            if message.message_id == invocation.source_message_id and message.role == "user"), None)
        if source is None:
            return
        model_key = experience_model_key(model)
        after_seq = max((message.seq_id for message in session.messages), default=-1)
        exposures = source.memory_exposures

        def stage(card_id, revision, content):
            identity = (card_id, revision, model_key)
            if any((item["card_id"], item["card_revision"], item["model_key"]) == identity for item in exposures):
                return
            exposures.append(dict(card_id=card_id, card_revision=revision, model_key=model_key,
                card_content=content, context=dict(first_iteration=iteration, after_seq=after_seq)))

        included_experience = set(perception_result.included_experience_ids)
        current_experience_visible = any(message.message_id in included_experience
            and message.turn_id == invocation.turn_id for message in session.messages)
        if (snapshot is not None and snapshot.scope.storage_key == scope.storage_key
                and snapshot.session_id == session.session_id and current_experience_visible):
            for entry in snapshot.experience_entries:
                if entry.kind == "reusable_experience" and entry.card_id and entry.revision:
                    stage(entry.card_id, entry.revision, entry.render())
        visible = {(message.get("tool_call_id"), message.get("content"))
                   for message in perception_result.messages if message.get("role") == "tool"
                   and isinstance(message.get("content"), str)}
        for call in session.tool_calls:
            if (call.turn_id != invocation.turn_id or not call.ok or call.tool_name != "memory_read"
                    or not call.readback_reference or not call.readback_reference.startswith("card:")):
                continue
            data = call.result_json or {}
            revision = data.get("card_revision")
            if (isinstance(revision, bool) or not isinstance(revision, int) or revision < 1
                    or data.get("reference") != call.readback_reference):
                continue
            text = call.text
            if text and (call.protocol_id, text) in visible:
                card_id = call.readback_reference.partition(":")[2]
                card = self._storage.memory.get(card_id, scope_key=scope.storage_key)
                if card is not None and card.kind.value == "reusable_experience":
                    stage(card_id, revision, text)

    def apply_turn(self, conn, session, turn, *, scope):
        self._committer.apply_turn(conn, session, turn, scope=scope)

    def on_session_reset(self, conn, session, *, scope):
        self._committer.on_session_reset(conn, session, scope=scope)

    def after_commit(self, turn):
        self._worker.notify()

    def on_session_end(self, session):
        self._worker.notify()

    def start(self):
        self._worker.start()

    def stop(self, timeout=30):
        self._storage.review_scheduler.flush_all()
        self._worker.stop(timeout=timeout)
        self._worker.process_pending()
