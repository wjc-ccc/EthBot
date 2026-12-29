"""L0 verbatim episode persistence, backfill, and embedding cache in SQLite."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sqlite3

from agent.core.memory.memory_embedding import MemoryEmbeddingError, validate_vector
from agent.types.memory.scope import IdentityScope, is_personal_scope
from .codec import dumps, milliseconds

_MIN_REALISTIC_MS = 946_684_800_000  # 2000-01-01T00:00:00Z
_EXCLUDED_ASSISTANT_SOURCES = frozenset(
    {"system_injected", "failed_turn_partial", "gateway_generated"}
)
_SEARCH_USER_CHARS = 1600
_SEARCH_ASSISTANT_CHARS = 1100
_DISPLAY_USER_CHARS = 900
_DISPLAY_ASSISTANT_CHARS = 550


@dataclass(frozen=True)
class MemoryEpisode:
    episode_id: str
    scope_key: str
    session_id: str
    turn_id: str
    user_message_id: str
    source_message_ids: tuple[str, ...]
    occurred_at: int
    search_text: str
    display_text: str
    embedding: dict | None = None
    updated_at: int = 0


def _format_date_prefix(occurred_at: int, user_text: str) -> str:
    if occurred_at < _MIN_REALISTIC_MS:
        return ""
    stripped = user_text.lstrip()
    if stripped.startswith("[") and "]" in stripped[:48]:
        return ""
    dt = datetime.fromtimestamp(occurred_at / 1000.0, timezone.utc)
    return f"[{dt.strftime('%Y-%m-%d')}] "


def _truncate(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def build_episode_texts(
    user_text: str,
    assistant_texts: tuple[str, ...] | list[str],
    *,
    occurred_at: int,
) -> tuple[str, str]:
    """Construct compact search and display texts for an L0 episode."""
    user_clean = (user_text or "").strip()
    asst_clean = "\n".join(t.strip() for t in assistant_texts if (t or "").strip()).strip()
    prefix = _format_date_prefix(occurred_at, user_clean)

    search_parts = []
    if user_clean:
        search_parts.append(prefix + _truncate(user_clean, _SEARCH_USER_CHARS))
    if asst_clean:
        search_parts.append("Assistant: " + _truncate(asst_clean, _SEARCH_ASSISTANT_CHARS))
    search_text = "\n".join(search_parts).strip()

    display_parts = []
    if user_clean:
        display_parts.append(prefix + _truncate(user_clean, _DISPLAY_USER_CHARS))
    if asst_clean:
        display_parts.append("Assistant: " + _truncate(asst_clean, _DISPLAY_ASSISTANT_CHARS))
    display_text = "\n".join(display_parts).strip()
    return search_text, display_text


def upsert_episode(conn: sqlite3.Connection, session, turn, *, scope: IdentityScope) -> bool:
    """Persist an L0 verbatim episode for a completed personal-scope turn."""
    if getattr(turn, "status", None) != "completed" or not is_personal_scope(scope):
        return False
    user_msg = next(
        (
            m
            for m in session.messages
            if m.message_id == turn.user_message_id
            and m.turn_id == turn.turn_id
            and m.role == "user"
            and m.source_type != "system_injected"
            and m.status != "failed"
        ),
        None,
    )
    if user_msg is None or not (user_msg.content_text or "").strip():
        return False
    asst_msgs = [
        m
        for m in session.messages
        if m.turn_id == turn.turn_id
        and m.role == "assistant"
        and m.status != "failed"
        and m.source_type not in _EXCLUDED_ASSISTANT_SOURCES
        and (m.content_text or "").strip()
    ]
    occurred_at = int(getattr(user_msg, "created_at", None) or getattr(turn, "started_at", 0) or 0)
    search_text, display_text = build_episode_texts(
        user_msg.content_text or "",
        [m.content_text or "" for m in asst_msgs],
        occurred_at=occurred_at,
    )
    if not search_text:
        return False
    source_ids = [user_msg.message_id, *(m.message_id for m in asst_msgs)]
    now = milliseconds()
    existing = conn.execute(
        "SELECT search_text, embedding_json FROM memory_episodes WHERE episode_id=?",
        (turn.turn_id,),
    ).fetchone()
    embedding_json = existing[1] if (existing is not None and existing[0] == search_text) else None
    conn.execute(
        "INSERT INTO memory_episodes ("
        "episode_id, scope_key, session_id, turn_id, user_message_id, "
        "source_message_ids_json, occurred_at, search_text, display_text, embedding_json, updated_at"
        ") VALUES (?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(episode_id) DO UPDATE SET "
        "scope_key=excluded.scope_key, session_id=excluded.session_id, "
        "user_message_id=excluded.user_message_id, source_message_ids_json=excluded.source_message_ids_json, "
        "occurred_at=excluded.occurred_at, search_text=excluded.search_text, "
        "display_text=excluded.display_text, embedding_json=excluded.embedding_json, "
        "updated_at=excluded.updated_at",
        (
            turn.turn_id,
            scope.storage_key,
            turn.session_id,
            turn.turn_id,
            user_msg.message_id,
            dumps(source_ids),
            occurred_at,
            search_text,
            display_text,
            embedding_json,
            now,
        ),
    )
    return True


def backfill_episodes(conn: sqlite3.Connection, *, scope_key: str | None = None) -> int:
    """Idempotently populate memory_episodes for completed turns not yet indexed."""
    where = "WHERE t.status='completed' AND e.episode_id IS NULL"
    args: list[str] = []
    if scope_key is not None:
        where += " AND s.scope_key=?"
        args.append(scope_key)
    missing = conn.execute(
        "SELECT t.turn_id, t.session_id, s.scope_key, t.user_message_id, t.started_at "
        "FROM turns t JOIN sessions s ON s.session_id=t.session_id "
        "LEFT JOIN memory_episodes e ON e.turn_id=t.turn_id "
        + where
        + " ORDER BY t.finished_at ASC, t.turn_id ASC",
        tuple(args),
    ).fetchall()
    if not missing:
        return 0
    inserted = 0
    now = milliseconds()
    for turn_id, session_id, s_key, user_message_id, started_at in missing:
        msgs = conn.execute(
            "SELECT message_id, role, content_text, source_type, status, created_at "
            "FROM messages WHERE turn_id=? ORDER BY seq_id ASC",
            (turn_id,),
        ).fetchall()
        user_row = next(
            (
                row
                for row in msgs
                if row[0] == user_message_id
                and row[1] == "user"
                and row[3] != "system_injected"
                and row[4] != "failed"
            ),
            None,
        )
        if user_row is None or not (user_row[2] or "").strip():
            continue
        asst_rows = [
            row
            for row in msgs
            if row[1] == "assistant"
            and row[4] != "failed"
            and row[3] not in _EXCLUDED_ASSISTANT_SOURCES
            and (row[2] or "").strip()
        ]
        occurred_at = int(user_row[5] or started_at or 0)
        search_text, display_text = build_episode_texts(
            user_row[2] or "",
            [r[2] or "" for r in asst_rows],
            occurred_at=occurred_at,
        )
        if not search_text:
            continue
        source_ids = [user_row[0], *(r[0] for r in asst_rows)]
        conn.execute(
            "INSERT OR IGNORE INTO memory_episodes ("
            "episode_id, scope_key, session_id, turn_id, user_message_id, "
            "source_message_ids_json, occurred_at, search_text, display_text, embedding_json, updated_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                turn_id,
                s_key,
                session_id,
                turn_id,
                user_row[0],
                dumps(source_ids),
                occurred_at,
                search_text,
                display_text,
                None,
                now,
            ),
        )
        inserted += 1
    return inserted


def _row_to_episode(row) -> MemoryEpisode:
    return MemoryEpisode(
        episode_id=row[0],
        scope_key=row[1],
        session_id=row[2],
        turn_id=row[3],
        user_message_id=row[4],
        source_message_ids=tuple(json.loads(row[5])),
        occurred_at=int(row[6]),
        search_text=row[7],
        display_text=row[8],
        embedding=json.loads(row[9]) if row[9] else None,
        updated_at=int(row[10]),
    )


def query_episodes(
    conn: sqlite3.Connection,
    scope_key: str,
    *,
    exclude_session_id: str | None = None,
) -> tuple[MemoryEpisode, ...]:
    if exclude_session_id:
        rows = conn.execute(
            "SELECT episode_id, scope_key, session_id, turn_id, user_message_id, "
            "source_message_ids_json, occurred_at, search_text, display_text, embedding_json, updated_at "
            "FROM memory_episodes WHERE scope_key=? AND session_id<>? "
            "ORDER BY occurred_at ASC, episode_id ASC",
            (scope_key, exclude_session_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT episode_id, scope_key, session_id, turn_id, user_message_id, "
            "source_message_ids_json, occurred_at, search_text, display_text, embedding_json, updated_at "
            "FROM memory_episodes WHERE scope_key=? "
            "ORDER BY occurred_at ASC, episode_id ASC",
            (scope_key,),
        ).fetchall()
    return tuple(_row_to_episode(row) for row in rows)


def query_all_episodes(
    conn: sqlite3.Connection,
    *,
    scope_key: str | None = None,
) -> tuple[MemoryEpisode, ...]:
    where = ""
    args: tuple[str, ...] = ()
    if scope_key is not None:
        where = "WHERE scope_key=? "
        args = (scope_key,)
    rows = conn.execute(
        "SELECT episode_id, scope_key, session_id, turn_id, user_message_id, "
        "source_message_ids_json, occurred_at, search_text, display_text, embedding_json, updated_at "
        "FROM memory_episodes "
        + where
        + "ORDER BY embedding_json IS NOT NULL, scope_key, occurred_at ASC, episode_id ASC",
        args,
    ).fetchall()
    return tuple(_row_to_episode(row) for row in rows)


def put_episode_embedding(
    conn: sqlite3.Connection,
    episode_id: str,
    *,
    scope_key: str,
    expected_search_text: str,
    model: str,
    vector: tuple[float, ...] | list[float],
) -> bool:
    cur = conn.execute(
        "UPDATE memory_episodes SET embedding_json=?, updated_at=? "
        "WHERE episode_id=? AND scope_key=? AND search_text=?",
        (
            dumps({"model": model, "vector": list(vector)}),
            milliseconds(),
            episode_id,
            scope_key,
            expected_search_text,
        ),
    )
    return cur.rowcount > 0


def cached_episode_embedding(
    episode: MemoryEpisode,
    model: str,
    *,
    dimensions: int | None = None,
) -> tuple[float, ...] | None:
    cache = episode.embedding
    if not isinstance(cache, Mapping) or cache.get("model") != model:
        return None
    try:
        return validate_vector(cache.get("vector"), dimensions=dimensions)
    except (MemoryEmbeddingError, TypeError, OverflowError):
        return None
