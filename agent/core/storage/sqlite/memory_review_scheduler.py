"""用原始轮次的待安排标记攒批；不复制一张轮次队列表。"""
from __future__ import annotations
import threading
import uuid
from .codec import dumps, milliseconds
from .memory_jobs import enqueue_memory_job
from agent.types.memory.review_scheduler import MemoryScheduleConfig


class SqliteMemoryReviewScheduler:
    def __init__(self, database, *, config=None):
        self.db, self.config = database, config or MemoryScheduleConfig()
        self._busy = {}
        self._activity = {}
        self._session_busy = {}
        self._session_activity = {}
        self._lock = threading.Lock()

    def activity(self, scope_key, *, running, session_id=None, now=None):
        now = milliseconds() if now is None else now
        with self._lock:
            self._busy[scope_key] = max(
                0, self._busy.get(scope_key, 0) + (1 if running else -1)
            )
            self._activity[scope_key] = now
            if session_id:
                key = (scope_key, session_id)
                self._session_busy[key] = max(
                    0, self._session_busy.get(key, 0) + (1 if running else -1)
                )
                self._session_activity[key] = now

    def idle(self, scope_key, seconds, now):
        with self._lock:
            if self._busy.get(scope_key, 0):
                return False
            observed = self._activity.get(scope_key, 0)
        with self.db.read() as conn:
            latest = conn.execute(
                "SELECT coalesce(max(t.finished_at),0) FROM turns t JOIN sessions s USING(session_id) WHERE s.scope_key=?",
                (scope_key,),
            ).fetchone()[0]
        return now - max(observed, latest) >= int(seconds * 1000)

    def session_idle(self, scope_key, session_id, seconds, now, *, conn=None):
        key = (scope_key, session_id)
        with self._lock:
            if self._session_busy.get(key, 0):
                return False
            observed = self._session_activity.get(key, 0)
        sql = (
            "SELECT coalesce(max(t.finished_at),0) FROM turns t "
            "JOIN sessions s USING(session_id) WHERE s.scope_key=? AND t.session_id=?"
        )
        if conn is not None:
            latest = conn.execute(sql, (scope_key, session_id)).fetchone()[0]
        else:
            with self.db.read() as read_conn:
                latest = read_conn.execute(sql, (scope_key, session_id)).fetchone()[0]
        return now - max(observed, latest) >= int(seconds * 1000)

    def session_threshold(self, conn, scope_key, session_id) -> int:
        if self.config.batch_turns <= 1:
            return 1
        cap = (self.config.batch_turns - 1).bit_length()
        completed = conn.execute(
            "SELECT count(*) FROM ("
            "SELECT 1 FROM memory_jobs "
            "WHERE scope_key=? AND job_type='extract' AND status='completed' "
            "AND json_extract(input_json, '$.session_id')=? LIMIT ?)",
            (scope_key, session_id, cap),
        ).fetchone()[0]
        return min(self.config.batch_turns, 1 << completed)

    @staticmethod
    def _has_in_flight(conn, scope_key, session_id) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM memory_jobs "
                "WHERE scope_key=? AND job_type='extract' AND status IN ('pending','running') "
                "AND json_extract(input_json, '$.session_id')=? LIMIT 1",
                (scope_key, session_id),
            ).fetchone()
            is not None
        )

    def record_turn(self, conn, scope_key, session_id, *, status):
        if self.config.automatic and status == "completed" and session_id:
            self.flush_session(
                conn,
                scope_key,
                session_id,
                trigger_type="cadence",
                allow_in_flight=False,
                require_threshold=True,
                max_turns=self.config.batch_turns,
            )

    def flush_session(
        self,
        conn,
        scope_key,
        session_id,
        *,
        trigger_type="flush",
        allow_in_flight=False,
        require_threshold=False,
        max_turns=None,
        drain_all=False,
        idle_seconds=None,
        now=None,
    ):
        if not session_id:
            return None
        if not allow_in_flight and self._has_in_flight(conn, scope_key, session_id):
            return None
        if idle_seconds is not None:
            moment = milliseconds() if now is None else now
            if not self.session_idle(scope_key, session_id, idle_seconds, moment, conn=conn):
                return None
        rows = conn.execute(
            "SELECT t.turn_id FROM turns t JOIN sessions s USING(session_id) "
            "WHERE s.scope_key=? AND t.session_id=? AND t.memory_pending=1 "
            "ORDER BY t.sequence_no ASC, t.turn_id ASC",
            (scope_key, session_id),
        ).fetchall()
        if not rows:
            return None
        if require_threshold and len(rows) < self.session_threshold(conn, scope_key, session_id):
            return None
        all_turn_ids = [row[0] for row in rows]
        chunk_size = max_turns if max_turns is not None else len(all_turn_ids)
        chunks = (
            [all_turn_ids[i : i + chunk_size] for i in range(0, len(all_turn_ids), chunk_size)]
            if drain_all
            else [all_turn_ids[:chunk_size]]
        )
        last_job = None
        for turn_ids in chunks:
            if not turn_ids:
                continue
            identity = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    dumps(["extract", scope_key, session_id, turn_ids]),
                )
            )
            job, _ = enqueue_memory_job(
                conn,
                scope_key=scope_key,
                job_type="extract",
                identity=identity,
                input={"trigger": trigger_type, "session_id": session_id, "turn_ids": turn_ids},
            )
            conn.executemany(
                "UPDATE turns SET memory_pending=0 WHERE turn_id=?",
                ((value,) for value in turn_ids),
            )
            last_job = job
        return last_job

    def flush_scope(self, conn, scope_key, *, trigger_type="flush"):
        sessions = [
            row[0]
            for row in conn.execute(
                "SELECT t.session_id FROM turns t JOIN sessions s USING(session_id) "
                "WHERE s.scope_key=? AND t.memory_pending=1 "
                "GROUP BY t.session_id ORDER BY min(t.finished_at), t.session_id",
                (scope_key,),
            ).fetchall()
        ]
        last_job = None
        for session_id in sessions:
            job = self.flush_session(
                conn,
                scope_key,
                session_id,
                trigger_type=trigger_type,
                allow_in_flight=True,
                max_turns=self.config.batch_turns,
                drain_all=True,
            )
            if job is not None:
                last_job = job
        return last_job

    def flush_backlog(self, *, scope_key=None, session_id=None):
        if not self.config.automatic:
            return 0
        with self.db.write() as conn:
            if scope_key is not None and session_id is not None:
                targets = [(scope_key, session_id)]
            else:
                where = "WHERE t.memory_pending=1"
                args = []
                if scope_key is not None:
                    where += " AND s.scope_key=?"
                    args.append(scope_key)
                targets = conn.execute(
                    "SELECT s.scope_key, t.session_id FROM turns t JOIN sessions s USING(session_id) "
                    + where
                    + " GROUP BY s.scope_key, t.session_id ORDER BY min(t.finished_at), s.scope_key, t.session_id",
                    tuple(args),
                ).fetchall()
            enqueued = 0
            for s_key, sess_id in targets:
                if (
                    self.flush_session(
                        conn,
                        s_key,
                        sess_id,
                        trigger_type="backlog",
                        allow_in_flight=False,
                        require_threshold=True,
                        max_turns=self.config.batch_turns,
                    )
                    is not None
                ):
                    enqueued += 1
            return enqueued

    def flush_due(self, *, now=None):
        if not self.config.automatic:
            return 0
        now = milliseconds() if now is None else now
        with self.db.read() as conn:
            targets = conn.execute(
                "SELECT s.scope_key, t.session_id FROM turns t JOIN sessions s USING(session_id) "
                "WHERE t.memory_pending=1 "
                "GROUP BY s.scope_key, t.session_id ORDER BY min(t.finished_at), s.scope_key, t.session_id"
            ).fetchall()
        enqueued = 0
        with self.db.write() as conn:
            for scope_key, session_id in targets:
                job = self.flush_session(
                    conn,
                    scope_key,
                    session_id,
                    trigger_type="backlog",
                    allow_in_flight=False,
                    require_threshold=True,
                    max_turns=self.config.batch_turns,
                )
                if job is None:
                    job = self.flush_session(
                        conn,
                        scope_key,
                        session_id,
                        trigger_type="idle",
                        allow_in_flight=False,
                        require_threshold=False,
                        max_turns=self.config.batch_turns,
                        idle_seconds=self.config.idle_seconds,
                        now=now,
                    )
                if job is not None:
                    enqueued += 1
        return enqueued

    def flush_all(self):
        enqueued = 0
        with self.db.write() as conn:
            targets = conn.execute(
                "SELECT s.scope_key, t.session_id FROM turns t JOIN sessions s USING(session_id) "
                "WHERE t.memory_pending=1 "
                "GROUP BY s.scope_key, t.session_id ORDER BY min(t.finished_at), s.scope_key, t.session_id"
            ).fetchall()
            for scope_key, session_id in targets:
                rows_before = conn.execute(
                    "SELECT count(*) FROM memory_jobs WHERE scope_key=? AND job_type='extract'",
                    (scope_key,),
                ).fetchone()[0]
                self.flush_session(
                    conn,
                    scope_key,
                    session_id,
                    trigger_type="shutdown",
                    allow_in_flight=True,
                    max_turns=self.config.batch_turns,
                    drain_all=True,
                )
                rows_after = conn.execute(
                    "SELECT count(*) FROM memory_jobs WHERE scope_key=? AND job_type='extract'",
                    (scope_key,),
                ).fetchone()[0]
                enqueued += max(0, rows_after - rows_before)
        return enqueued
