"""L2 consolidated persona & chronological preference-evolution digest storage in SQLite."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import sqlite3

from .codec import milliseconds
from .memory_store import query_user_memories

_MIN_REALISTIC_MS = 946_684_800_000  # 2000-01-01T00:00:00Z


@dataclass(frozen=True)
class MemoryDigest:
    scope_key: str
    content: str
    source_card_count: int
    source_fingerprint: str
    revision: int
    updated_at: int


def read_memory_digest(conn: sqlite3.Connection, scope_key: str) -> MemoryDigest | None:
    row = conn.execute(
        "SELECT scope_key, content, source_card_count, source_fingerprint, revision, updated_at "
        "FROM memory_digests WHERE scope_key=?",
        (scope_key,),
    ).fetchone()
    if row is None:
        return None
    return MemoryDigest(
        scope_key=row[0],
        content=row[1],
        source_card_count=int(row[2]),
        source_fingerprint=row[3],
        revision=int(row[4]),
        updated_at=int(row[5]),
    )


def put_memory_digest(
    conn: sqlite3.Connection,
    scope_key: str,
    content: str,
    *,
    source_card_count: int,
    source_fingerprint: str,
) -> MemoryDigest:
    now = milliseconds()
    existing = read_memory_digest(conn, scope_key)
    revision = (existing.revision + 1) if existing is not None else 1
    conn.execute(
        "INSERT INTO memory_digests ("
        "scope_key, content, source_card_count, source_fingerprint, revision, updated_at"
        ") VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(scope_key) DO UPDATE SET "
        "content=excluded.content, source_card_count=excluded.source_card_count, "
        "source_fingerprint=excluded.source_fingerprint, revision=excluded.revision, "
        "updated_at=excluded.updated_at",
        (scope_key, content, int(source_card_count), source_fingerprint, revision, now),
    )
    return MemoryDigest(
        scope_key=scope_key,
        content=content,
        source_card_count=int(source_card_count),
        source_fingerprint=source_fingerprint,
        revision=revision,
        updated_at=now,
    )


def message_chronology_map(conn: sqlite3.Connection, scope_key: str) -> dict[str, tuple[int, int]]:
    """Map message_id -> (order_index_1based, created_at_ms) in strict chronological order."""
    rows = conn.execute(
        "SELECT m.message_id, m.created_at FROM messages m "
        "JOIN sessions s ON s.session_id=m.session_id "
        "WHERE s.scope_key=? AND m.role='user' AND m.source_type<>'system_injected' "
        "ORDER BY m.created_at ASC, m.seq_id ASC, m.message_id ASC",
        (scope_key,),
    ).fetchall()
    return {
        row[0]: (idx, int(row[1] or 0))
        for idx, row in enumerate(rows, 1)
    }


def card_chronological_key(
    card,
    msg_map: dict[str, tuple[int, int]],
) -> tuple[int, int, str]:
    """Return (earliest_msg_order, earliest_created_ms, card_id) for chronological sorting."""
    best_order = 10**9
    best_ts = 0
    for ref in getattr(card, "source_refs", ()):
        if getattr(ref, "source_type", None) == "message" and ref.source_id in msg_map:
            order, ts = msg_map[ref.source_id]
            if order < best_order:
                best_order = order
                best_ts = ts
    if best_order == 10**9 and getattr(card, "updated_at", None) is not None:
        best_ts = int(card.updated_at.timestamp() * 1000)
    return (best_order, best_ts, card.card_id)


def chronological_cards_for_digest(
    conn: sqlite3.Connection,
    scope_key: str,
) -> tuple[list[tuple[int, int, object]], str]:
    """Return chronologically ordered active+superseded cards and deterministic fingerprint."""
    cards = query_user_memories(
        conn,
        "scope_key=? AND status IN ('active','superseded')",
        (scope_key,),
    )
    if not cards:
        return [], ""
    msg_map = message_chronology_map(conn, scope_key)
    ordered = sorted(cards, key=lambda c: card_chronological_key(c, msg_map))
    hasher = hashlib.sha256()
    enriched: list[tuple[int, int, object]] = []
    for c in ordered:
        order, ts, _ = card_chronological_key(c, msg_map)
        enriched.append((order, ts, c))
        hasher.update(
            json.dumps(
                [c.card_id, c.revision, c.status.value, order],
                separators=(",", ":"),
            ).encode("utf-8")
        )
    return enriched, hasher.hexdigest()[:16]


def format_chronological_tag(order: int, ts_ms: int) -> str:
    parts = []
    if 0 < order < 10**9:
        parts.append(f"#{order}")
    if ts_ms >= _MIN_REALISTIC_MS:
        dt = datetime.fromtimestamp(ts_ms / 1000.0, timezone.utc)
        parts.append(dt.strftime("%Y-%m-%d"))
    return " ".join(parts)


def chronological_l0_l1_timeline(
    conn: sqlite3.Connection,
    scope_key: str,
) -> tuple[list[dict], int, str]:
    """Build unified chronological timeline of L1 cards + complementary L0 episodes."""
    from agent.core.memory.experience_rendering import card_text
    from .memory_episodes import query_episodes

    ordered_cards, card_fp = chronological_cards_for_digest(conn, scope_key)
    episodes = query_episodes(conn, scope_key)
    msg_map = message_chronology_map(conn, scope_key)

    active_count = sum(1 for _, _, c in ordered_cards if c.status.value == "active")
    l1_text_by_msg: dict[str, int] = {}
    items: list[tuple[int, int, int, dict]] = []

    for seq_idx, (order, ts_ms, card) in enumerate(ordered_cards, 1):
        tag = format_chronological_tag(order, ts_ms) or f"#{seq_idx}"
        text = " ".join(card_text(card).split())
        for ref in getattr(card, "source_refs", ()):
            if getattr(ref, "source_type", None) == "message":
                l1_text_by_msg[ref.source_id] = l1_text_by_msg.get(ref.source_id, 0) + len(text)
        items.append(
            (
                order,
                ts_ms,
                0,
                {
                    "tag": tag,
                    "layer": "L1",
                    "kind": card.kind.value,
                    "subject": card.payload.get("subject") or "user",
                    "superseded": card.status.value == "superseded",
                    "text": text,
                },
            )
        )

    ep_hasher = hashlib.sha256()
    ep_hasher.update(card_fp.encode("utf-8"))
    for ep_idx, ep in enumerate(episodes, 1):
        ep_hasher.update(ep.episode_id.encode("utf-8"))
        # Extract user portion of display_text (before Assistant: if any) for compact L2 coverage
        user_part = ep.display_text.split("\nAssistant:", 1)[0].strip()
        user_clean = " ".join(user_part.split())
        if len(user_clean) < 15:
            continue
        covered_len = l1_text_by_msg.get(ep.user_message_id, 0)
        # Include L0 episode if not covered by L1 OR if raw user utterance has substantial detail omitted by L1
        if covered_len == 0 or len(user_clean) > covered_len + 60:
            order, ts_ms = msg_map.get(ep.user_message_id, (10**8 + ep_idx, ep.occurred_at))
            tag = format_chronological_tag(order, ts_ms) or f"#{ep_idx}"
            snippet = user_clean if len(user_clean) <= 220 else (user_clean[:219].rstrip() + "…")
            items.append(
                (
                    order,
                    ts_ms,
                    1,
                    {
                        "tag": tag,
                        "layer": "L0",
                        "kind": "episode",
                        "subject": "utterance",
                        "superseded": False,
                        "text": snippet,
                    },
                )
            )

    items.sort(key=lambda row: (row[0], row[1], row[2]))
    return [row[3] for row in items], active_count, ep_hasher.hexdigest()[:16]

