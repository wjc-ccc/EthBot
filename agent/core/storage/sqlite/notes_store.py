"""独立 SQLite 任务看板存储（data/notes.db），与运行库 agent.db 彻底隔离。"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

from agent.types.notes import (
    BOARD_ITEM_KINDS,
    BOARD_ITEM_PRIORITIES,
    BOARD_ITEM_STATUSES,
    BoardItem,
    BoardItemCreate,
    BoardItemUpdate,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS board_items (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK(kind IN ('badcase', 'idea')),
    status TEXT NOT NULL CHECK(status IN ('todo', 'in_progress', 'to_verify', 'done')),
    priority TEXT NOT NULL CHECK(priority IN ('low', 'medium', 'high')),
    title TEXT NOT NULL CHECK(length(trim(title)) > 0),
    problem TEXT NOT NULL DEFAULT '',
    solution TEXT NOT NULL DEFAULT '',
    evaluation TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(tags_json) AND json_type(tags_json) = 'array'),
    session_id TEXT NOT NULL DEFAULT '',
    turn_id TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    completed_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_board_items_status_updated
    ON board_items(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_board_items_kind_updated
    ON board_items(kind, updated_at DESC);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


def _py_casefold(value: object) -> str:
    return "" if value is None else str(value).casefold()


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_item(row: sqlite3.Row) -> BoardItem:
    raw_tags = json.loads(row["tags_json"]) if row["tags_json"] else []
    return BoardItem(
        id=row["id"],
        kind=row["kind"],
        status=row["status"],
        priority=row["priority"],
        title=row["title"],
        problem=row["problem"],
        solution=row["solution"],
        evaluation=row["evaluation"],
        tags=raw_tags if isinstance(raw_tags, list) else [],
        session_id=row["session_id"],
        turn_id=row["turn_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        completed_at=row["completed_at"],
    )


class NotesStore:
    """线程安全的任务看板存储；每次操作后及时释放连接，避免句柄锁文件。"""

    def __init__(self, db_path: str | Path, *, timeout_seconds: float = 5.0):
        self.path = Path(db_path).resolve()
        self.timeout_seconds = timeout_seconds
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.path),
            timeout=self.timeout_seconds,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.create_function("py_casefold", 1, _py_casefold)
        return conn

    def _initialize(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
                conn.commit()

    def close(self) -> None:
        """短连接模型无持久句柄，保留空方法以匹配生命周期约定。"""

    def list_items(
        self,
        *,
        kind: str | None = None,
        status: str | None = None,
        priority: str | None = None,
        tag: str | None = None,
        q: str | None = None,
    ) -> dict:
        if kind and kind not in BOARD_ITEM_KINDS:
            raise ValueError(f"invalid kind: {kind}")
        if status and status not in BOARD_ITEM_STATUSES:
            raise ValueError(f"invalid status: {status}")
        if priority and priority not in BOARD_ITEM_PRIORITIES:
            raise ValueError(f"invalid priority: {priority}")

        base_clauses: list[str] = []
        base_params: list[object] = []
        if kind:
            base_clauses.append("kind = ?")
            base_params.append(kind)
        if priority:
            base_clauses.append("priority = ?")
            base_params.append(priority)
        tag_clean = (tag or "").strip()
        if tag_clean:
            base_clauses.append(
                "EXISTS (SELECT 1 FROM json_each(tags_json) WHERE json_each.value = ?)"
            )
            base_params.append(tag_clean)
        q_clean = (q or "").strip()
        if q_clean:
            pattern = f"%{_escape_like(q_clean.casefold())}%"
            searchable = (
                "py_casefold(title) LIKE ? ESCAPE '\\' OR "
                "py_casefold(problem) LIKE ? ESCAPE '\\' OR "
                "py_casefold(solution) LIKE ? ESCAPE '\\' OR "
                "py_casefold(evaluation) LIKE ? ESCAPE '\\' OR "
                "py_casefold(tags_json) LIKE ? ESCAPE '\\' OR "
                "py_casefold(session_id) LIKE ? ESCAPE '\\' OR "
                "py_casefold(turn_id) LIKE ? ESCAPE '\\'"
            )
            base_clauses.append(f"({searchable})")
            base_params.extend([pattern] * 7)

        base_where = " WHERE " + " AND ".join(base_clauses) if base_clauses else ""

        item_clauses = list(base_clauses)
        item_params = list(base_params)
        if status:
            item_clauses.append("status = ?")
            item_params.append(status)
        item_where = " WHERE " + " AND ".join(item_clauses) if item_clauses else ""

        counts = {"all": 0, **{name: 0 for name in BOARD_ITEM_STATUSES}}
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            for row in conn.execute(
                f"SELECT status, COUNT(*) AS cnt FROM board_items{base_where} GROUP BY status",
                base_params,
            ):
                if row["status"] in counts:
                    counts[row["status"]] = int(row["cnt"])
                    counts["all"] += int(row["cnt"])

            rows = conn.execute(
                f"SELECT * FROM board_items{item_where} "
                "ORDER BY CASE WHEN status = 'done' THEN 1 ELSE 0 END ASC, "
                "CASE WHEN status = 'done' THEN COALESCE(completed_at, updated_at) ELSE updated_at END DESC, "
                "created_at DESC, rowid DESC",
                item_params,
            ).fetchall()

        items = [_row_to_item(row).model_dump(mode="json") for row in rows]
        return {"items": items, "counts": counts}

    def get_item(self, item_id: str) -> BoardItem | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM board_items WHERE id = ?",
                (item_id,),
            ).fetchone()
            return _row_to_item(row) if row is not None else None

    def create_item(self, data: BoardItemCreate) -> BoardItem:
        now = _now_ms()
        item_id = uuid.uuid4().hex[:12]
        completed_at = now if data.status == "done" else None
        item = BoardItem(
            id=item_id,
            kind=data.kind,
            status=data.status,
            priority=data.priority,
            title=data.title,
            problem=data.problem,
            solution=data.solution,
            evaluation=data.evaluation,
            tags=list(data.tags),
            session_id=data.session_id,
            turn_id=data.turn_id,
            created_at=now,
            updated_at=now,
            completed_at=completed_at,
        )
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                with conn:
                    conn.execute(
                        "INSERT INTO board_items("
                        "id, kind, status, priority, title, problem, solution, evaluation, "
                        "tags_json, session_id, turn_id, created_at, updated_at, completed_at"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            item.id,
                            item.kind,
                            item.status,
                            item.priority,
                            item.title,
                            item.problem,
                            item.solution,
                            item.evaluation,
                            json.dumps(item.tags, ensure_ascii=False),
                            item.session_id,
                            item.turn_id,
                            item.created_at,
                            item.updated_at,
                            item.completed_at,
                        ),
                    )
        return item

    def update_item(self, item_id: str, patch: BoardItemUpdate) -> BoardItem | None:
        fields = patch.model_fields_set
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                with conn:
                    row = conn.execute(
                        "SELECT * FROM board_items WHERE id = ?",
                        (item_id,),
                    ).fetchone()
                    if row is None:
                        return None
                    existing = _row_to_item(row)
                    if not fields:
                        return existing

                    updates = {name: getattr(patch, name) for name in fields}
                    now = _now_ms()
                    new_status = updates.get("status", existing.status)
                    if new_status == "done" and existing.status != "done":
                        completed_at = now
                    elif new_status != "done" and existing.status == "done":
                        completed_at = None
                    else:
                        completed_at = existing.completed_at

                    merged = existing.model_copy(
                        update={
                            **updates,
                            "updated_at": now,
                            "completed_at": completed_at,
                        }
                    )
                    conn.execute(
                        "UPDATE board_items SET "
                        "kind=?, status=?, priority=?, title=?, problem=?, solution=?, evaluation=?, "
                        "tags_json=?, session_id=?, turn_id=?, updated_at=?, completed_at=? "
                        "WHERE id=?",
                        (
                            merged.kind,
                            merged.status,
                            merged.priority,
                            merged.title,
                            merged.problem,
                            merged.solution,
                            merged.evaluation,
                            json.dumps(merged.tags, ensure_ascii=False),
                            merged.session_id,
                            merged.turn_id,
                            merged.updated_at,
                            merged.completed_at,
                            item_id,
                        ),
                    )
                    return merged

    def delete_item(self, item_id: str) -> bool:
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                with conn:
                    cursor = conn.execute(
                        "DELETE FROM board_items WHERE id = ?",
                        (item_id,),
                    )
                    return cursor.rowcount > 0
