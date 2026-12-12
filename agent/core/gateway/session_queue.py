"""同一会话一次只执行一个任务，不同会话共用线程池。"""
from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable


class SessionQueue:
    def __init__(self, workers: int):
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gw-in")
        self._idle = threading.Condition()
        # key 在表中 = 该会话有任务正在执行；deque 里是按到达顺序排在它后面的任务
        self._pending: dict[str, deque[tuple[Callable, Future]]] = {}

    # ================= 核心：按 session_key 排队 =================
    def submit(self, session_key: str, job: Callable) -> Future:
        """同 key 按到达顺序串行；排队的任务不占 worker，空闲 key 才提交线程池。"""
        future = Future()
        with self._idle:
            if session_key in self._pending:
                self._pending[session_key].append((job, future))
                return future
            self._pending[session_key] = deque()
        self._submit(session_key, job, future)
        return future

    def _submit(self, session_key: str, job: Callable, future: Future) -> None:
        try:
            self._executor.submit(self._run_job, session_key, job, future)
        except RuntimeError as exc:  # 线程池已 shutdown
            with self._idle:
                waiting = self._pending.pop(session_key)
                self._idle.notify_all()
            future.set_exception(exc)
            for _, pending in waiting:
                pending.set_exception(exc)

    def _run_job(self, session_key: str, job: Callable, future: Future) -> None:
        try:
            future.set_result(job())
        except Exception as exc:
            future.set_exception(exc)
        finally:
            with self._idle:
                waiting = self._pending[session_key]
                following = waiting.popleft() if waiting else None
                if following is None:
                    del self._pending[session_key]
                    self._idle.notify_all()
            if following is not None:
                self._submit(session_key, *following)

    def drain(self) -> None:
        with self._idle:
            self._idle.wait_for(lambda: not self._pending)
        self._executor.shutdown(wait=True)

    def status(self) -> dict:
        with self._idle:
            return {
                "busy_sessions": len(self._pending),
                "queued": sum(len(waiting) for waiting in self._pending.values()),
            }
