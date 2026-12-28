"""分词后的卡片在内存 FTS5 中评分，不建立持久化搜索表。"""
from __future__ import annotations
from collections import OrderedDict
from agent.types.memory.retrieval import MemoryRetrievalConfig
import sqlite3
import threading
from .retrieval_terms import _terms, _entity_match, _contains
from .experience_rendering import card_text


def _card_subject_allowed(card, requested: set[str]) -> bool:
    if not requested:
        return True
    subject = card.payload.get("subject")
    if not subject or subject in requested or subject in {"user", "assistant"}:
        return True
    blob = " ".join((card_text(card), *card.keywords))
    return any(_contains(blob, req) for req in requested if req)


class MemoryBM25:
    def __init__(self, *, config: MemoryRetrievalConfig | None = None):
        self.config = config or MemoryRetrievalConfig()
        self._cache = OrderedDict()
        self._lock = threading.RLock()

    def _encoded(self, text):
        return [
            "t" + value.encode("utf-8").hex() for value in _terms(text, unique=False, config=self.config)
        ]

    @staticmethod
    def _card_fields(card) -> tuple[str, str, str, str]:
        payload = card.payload or {}
        raw_subject = str(payload.get("subject") or "").strip()
        subject = "" if raw_subject.casefold() in {"user", "assistant"} else raw_subject
        keywords = " ".join(card.keywords)
        raw_attr = str(payload.get("attribute") or "").strip()
        attribute = raw_attr.replace("_", " ").replace("-", " ")
        body_parts = [
            str(v)
            for k, v in payload.items()
            if k not in {"subject", "attribute"} and v is not None and str(v).strip()
        ]
        if not body_parts:
            body_parts = [str(v) for v in payload.values() if v is not None and str(v).strip()]
        body = " ".join(body_parts)
        return subject, keywords, attribute, body

    def rank(self, cards, query):
        if not cards:
            return []
        scopes = {card.scope_key for card in cards}
        if len(scopes) != 1:
            raise ValueError("检索索引不能混合身份")
        tokens = self._encoded(query)
        if not tokens:
            return []
        key = (
            next(iter(scopes)),
            tuple(
                (c.card_id, tuple(sorted(c.payload.items())), tuple(c.keywords))
                for c in cards
            ),
        )
        with self._lock:
            conn = self._cache.get(key)
            if conn is None:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn.execute(
                    "CREATE VIRTUAL TABLE cards USING fts5(identity UNINDEXED,subject,keywords,attribute,body)"
                )
                rows = []
                for c in cards:
                    subj, kws, attr, body = self._card_fields(c)
                    rows.append(
                        (
                            c.card_id,
                            " ".join(self._encoded(subj)),
                            " ".join(self._encoded(kws)),
                            " ".join(self._encoded(attr)),
                            " ".join(self._encoded(body)),
                        )
                    )
                conn.executemany(
                    "INSERT INTO cards(identity,subject,keywords,attribute,body) VALUES (?,?,?,?,?)",
                    rows,
                )
                self._cache[key] = conn
                if len(self._cache) > self.config.bm25_cache_size:
                    self._cache.popitem(last=False)[1].close()
            self._cache.move_to_end(key)
            match = " OR ".join('"' + token + '"' for token in dict.fromkeys(tokens))
            values = dict(
                conn.execute(
                    "SELECT identity,-bm25(cards,0,?,?,?,?) FROM cards WHERE cards MATCH ?",
                    (
                        self.config.bm25_subject_weight,
                        self.config.bm25_keyword_weight,
                        self.config.bm25_attribute_weight,
                        self.config.bm25_body_weight,
                        match,
                    ),
                )
            )
        requested = {c.payload.get("subject") for c in cards if _entity_match(c, query)}
        found = [
            (card, values[card.card_id] * (1.15 if _entity_match(card, query) else 1.0))
            for card in cards
            if card.card_id in values and _card_subject_allowed(card, requested)
        ]
        return sorted(
            found,
            key=lambda row: (-row[1], row[0].card_id),
        )


class EpisodeBM25:
    """In-memory FTS5 BM25 scorer for L0 verbatim episodes."""

    def __init__(self, *, config: MemoryRetrievalConfig | None = None):
        self.config = config or MemoryRetrievalConfig()
        self._cache = OrderedDict()
        self._lock = threading.RLock()

    def _encoded(self, text: str) -> list[str]:
        return [
            "t" + value.encode("utf-8").hex()
            for value in _terms(text, unique=False, config=self.config)
        ]

    def rank(self, episodes, query: str):
        if not episodes:
            return []
        scopes = {ep.scope_key for ep in episodes}
        if len(scopes) != 1:
            raise ValueError("检索索引不能混合身份")
        tokens = self._encoded(query)
        if not tokens:
            return []
        key = (
            next(iter(scopes)),
            len(episodes),
            episodes[-1].episode_id,
            max(ep.updated_at for ep in episodes),
        )
        with self._lock:
            conn = self._cache.get(key)
            if conn is None:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn.execute(
                    "CREATE VIRTUAL TABLE episodes USING fts5(identity UNINDEXED,body)"
                )
                conn.executemany(
                    "INSERT INTO episodes(identity,body) VALUES (?,?)",
                    (
                        (ep.episode_id, " ".join(self._encoded(ep.search_text)))
                        for ep in episodes
                    ),
                )
                self._cache[key] = conn
                if len(self._cache) > self.config.bm25_cache_size:
                    self._cache.popitem(last=False)[1].close()
            self._cache.move_to_end(key)
            match = " OR ".join('"' + token + '"' for token in dict.fromkeys(tokens))
            values = dict(
                conn.execute(
                    "SELECT identity,-bm25(episodes,0,1.0) FROM episodes WHERE episodes MATCH ?",
                    (match,),
                )
            )
        found = [(ep, float(values[ep.episode_id])) for ep in episodes if ep.episode_id in values]
        return sorted(found, key=lambda row: (-row[1], -row[0].occurred_at, row[0].episode_id))


_INDEX = MemoryBM25()


def bm25_cards(cards, query):
    return _INDEX.rank(tuple(cards), query)

