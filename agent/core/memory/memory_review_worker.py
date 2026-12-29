"""复用一个后台轮询，消费提取任务并在空闲阶段执行 reflection。"""
from __future__ import annotations
import logging
import threading
import time
from agent.types.memory.review_worker import MemoryReviewConfig

logger = logging.getLogger(__name__)


class MemoryReviewWorker:
    def __init__(
        self,
        storage,
        reviewer,
        committer,
        *,
        maintenance=(),
        clock=time.time,
        review_config=None,
        on_extract_committed=None,
    ):
        self._storage, self._reviewer, self._committer = storage, reviewer, committer
        self._maintenance = tuple(maintenance)
        self._clock = clock
        self._review = review_config or MemoryReviewConfig()
        self._on_extract_committed = on_extract_committed
        self._wakeup = threading.Event()
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="memory-worker", daemon=True
        )
        self._thread.start()

    def stop(self, timeout=None):
        self._running = False
        self._wakeup.set()
        if self._thread:
            self._thread.join(self._review.shutdown_grace if timeout is None else timeout)

    def notify(self, *args, **kwargs):
        self._wakeup.set()

    def _loop(self):
        while self._running:
            try:
                self.process_pending()
            except Exception:
                logger.exception("记忆后台处理失败")
            self._wakeup.wait(self._review.poll_interval)
            self._wakeup.clear()

    def process_pending(self):
        self._storage.review_scheduler.flush_due(now=int(self._clock() * 1000))
        processed = 0
        while True:
            jobs = self._storage.memory_jobs
            job = jobs.claim(job_type="extract", now=int(self._clock() * 1000))
            if job is None:
                self._maintain()
                return processed
            stop = threading.Event()

            def renew():
                while not stop.wait(self._review.lease_seconds * self._review.renewal_ratio):
                    try:
                        jobs.renew(job, now=int(self._clock() * 1000))
                    except Exception:
                        return

            thread = threading.Thread(target=renew, daemon=True)
            thread.start()
            result = None
            summary = None
            committed = False
            job_session_id = job.input.get("session_id")
            try:
                from .memory_trace import MemoryRecorder
                from agent.core.storage.sqlite.memory_jobs import attempt_run_id
                recorder = MemoryRecorder(self._storage.memory_traces.get(attempt_run_id(job)),
                    on_change=lambda run: self._storage.memory_traces.record_job(job, run, now=int(self._clock()*1000)))
                turns = tuple(
                    self._storage.executions.get_record(identity)
                    for identity in job.input["turn_ids"]
                )
                sessions = tuple(
                    self._storage.sessions.get_session(turn.session_id)
                    if turn
                    else None
                    for turn in turns
                )
                if any(turn is None for turn in turns) or any(
                    session is None for session in sessions
                ):
                    raise LookupError("提取来源缺失")
                if any(session.scope_key != job.scope_key for session in sessions):
                    raise ValueError("提取来源跨身份")
                if job_session_id is not None and (
                    any(turn.session_id != job_session_id for turn in turns)
                    or any(session.session_id != job_session_id for session in sessions)
                ):
                    raise ValueError("提取来源跨会话")
                unique_sessions = tuple(dict.fromkeys(turn.session_id for turn in turns))
                if len(unique_sessions) > 1:
                    if job_session_id is not None:
                        raise ValueError("提取来源包含多个会话")
                    self._split_legacy_multisesion_job(job, turns)
                    committed = True
                else:
                    with recorder.activate():
                        result = self._reviewer.review_batch(turns, sessions)
                    summary = self._committer.commit(job, result, now=int(self._clock() * 1000))
                    committed = True
            except Exception as exc:
                try:
                    jobs.fail(
                        job,
                        f"{type(exc).__name__}: {exc}",
                        available_at=int(
                            (self._clock() + self._review.backoff_seconds) * 1000
                        ),
                        max_attempts=self._review.max_attempts,
                        now=int(self._clock() * 1000),
                    )
                except Exception:
                    logger.exception("提取任务失去领取凭证")
            finally:
                stop.set()
                thread.join()
            if committed:
                if summary is not None and self._on_extract_committed is not None:
                    try:
                        self._on_extract_committed(job, summary)
                    except Exception:
                        logger.exception("提取完成回调通知失败，不影响已提交任务")
                try:
                    self._storage.review_scheduler.flush_backlog(
                        scope_key=job.scope_key, session_id=job_session_id
                    )
                except Exception:
                    logger.exception("提取提交后积压检查失败，不影响已提交任务")
            processed += 1
            self._maintain()

    def _split_legacy_multisesion_job(self, job, turns):
        """将升级前无 session_id 的跨会话遗留提取任务按会话拆分为标准单会话任务。"""
        import uuid
        from agent.core.storage.sqlite.codec import dumps
        from agent.core.storage.sqlite.memory_jobs import (
            enqueue_memory_job,
            finish_memory_job,
            require_memory_claim,
        )

        now = int(self._clock() * 1000)
        grouped: dict[str, list] = {}
        for turn in turns:
            grouped.setdefault(turn.session_id, []).append(turn)
        child_job_ids = []
        with self._storage.db.write() as conn:
            require_memory_claim(conn, job, now)
            trigger = job.input.get("trigger", "flush")
            for session_id, session_turns in grouped.items():
                ordered = sorted(
                    session_turns,
                    key=lambda t: (
                        t.sequence_no if getattr(t, "sequence_no", None) is not None else 0,
                        t.finished_at,
                        t.turn_id,
                    ),
                )
                turn_ids = [t.turn_id for t in ordered]
                identity = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        dumps(["extract", job.scope_key, session_id, turn_ids]),
                    )
                )
                child, _ = enqueue_memory_job(
                    conn,
                    scope_key=job.scope_key,
                    job_type="extract",
                    identity=identity,
                    input={
                        "trigger": trigger,
                        "session_id": session_id,
                        "turn_ids": turn_ids,
                    },
                    now=now,
                )
                child_job_ids.append(child.job_id)
            finish_memory_job(conn, job, {"split_into": child_job_ids}, now)

    def _maintain(self):
        for step in self._maintenance:
            try:
                step.run_once()
            except Exception:
                logger.exception("记忆维护失败，不重跑提取")
