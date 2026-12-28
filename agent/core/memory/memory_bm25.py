"""分词后的卡片与结构化 Chunk 在内存 FTS5 中评分，不建立持久化搜索表。"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import sqlite3
import threading

from agent.types.memory.pipeline import MemoryChunkItem
from agent.types.memory.retrieval import MemoryRetrievalConfig
from .retrieval_terms import _terms, _entity_match


class MemoryBM25:
    def __init__(self, *, config: MemoryRetrievalConfig | None = None):
        self.config = config or MemoryRetrievalConfig()
        self._cache = OrderedDict()
        self._chunk_cache = OrderedDict()
        self._lock = threading.RLock()

    def _encoded(self, text: str) -> list[str]:
        return [
            "t" + value.encode("utf-8").hex()
            for value in _terms(text, unique=False, config=self.config)
        ]

    def _encoded_terms(self, terms: Sequence[str]) -> list[str]:
        encoded: list[str] = []
        for term in terms:
            encoded.extend(self._encoded(term))
        return encoded

    def rank(
        self,
        cards,
        query: str,
        *,
        extra_terms: Sequence[str] = (),
        apply_subject_filter: bool = True,
        prioritize_entity: bool = True,
    ):
        if not cards:
            return []
        scopes = {card.scope_key for card in cards}
        if len(scopes) != 1:
            raise ValueError("检索索引不能混合身份")
        base_tokens = self._encoded(query)
        extra_tokens = self._encoded_terms(extra_terms) if extra_terms else []
        tokens = list(dict.fromkeys((*base_tokens, *extra_tokens)))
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
                conn.executemany(
                    "INSERT INTO cards(identity,subject,keywords,attribute,body) VALUES (?,?,?,?,?)",
                    (
                        (
                            c.card_id,
                            " ".join(self._encoded(str(c.payload.get("subject") or ""))),
                            " ".join(self._encoded(" ".join(c.keywords))),
                            " ".join(self._encoded(str(c.payload.get("attribute") or ""))),
                            " ".join(self._encoded(" ".join(c.payload.values()))),
                        )
                        for c in cards
                    ),
                )
                self._cache[key] = conn
                if len(self._cache) > self.config.bm25_cache_size:
                    self._cache.popitem(last=False)[1].close()
            self._cache.move_to_end(key)

            # 原始词面查询与扩展词分开计分，避免改写扩展词稀释原词精确匹配得分。
            weights = (
                self.config.bm25_subject_weight,
                self.config.bm25_keyword_weight,
                self.config.bm25_attribute_weight,
                self.config.bm25_body_weight,
            )
            values: dict[str, float] = {}
            if base_tokens:
                base_match = " OR ".join('"' + tok + '"' for tok in dict.fromkeys(base_tokens))
                for identity, raw_score in conn.execute(
                    "SELECT identity,-bm25(cards,0,?,?,?,?) FROM cards WHERE cards MATCH ?",
                    (*weights, base_match),
                ):
                    values[identity] = float(raw_score)
            extra_only = [tok for tok in dict.fromkeys(extra_tokens) if tok not in set(base_tokens)]
            if extra_only:
                extra_match = " OR ".join('"' + tok + '"' for tok in extra_only)
                for identity, raw_score in conn.execute(
                    "SELECT identity,-bm25(cards,0,?,?,?,?) FROM cards WHERE cards MATCH ?",
                    (*weights, extra_match),
                ):
                    values[identity] = values.get(identity, 0.0) + 0.65 * float(raw_score)

        if apply_subject_filter:
            requested = {c.payload.get("subject") for c in cards if _entity_match(c, query)}
            found = [
                (card, values[card.card_id])
                for card in cards
                if card.card_id in values
                and (
                    not requested
                    or not card.payload.get("subject")
                    or card.payload.get("subject") in requested
                    or card.payload.get("subject") in {"user", "assistant"}
                )
            ]
        else:
            found = [(card, values[card.card_id]) for card in cards if card.card_id in values]

        if prioritize_entity:
            return sorted(
                found,
                key=lambda row: (not _entity_match(row[0], query), -row[1], row[0].card_id),
            )
        return sorted(found, key=lambda row: (-row[1], row[0].card_id))

    def rank_chunks(
        self,
        chunks: Sequence[MemoryChunkItem],
        query: str,
        *,
        extra_terms: Sequence[str] = (),
    ) -> list[tuple[MemoryChunkItem, float]]:
        """对 L0 文档/历史/工具输出的结构化 Chunk 执行带标题加权的内存 FTS5 BM25 排序。"""
        if not chunks:
            return []
        base_tokens = self._encoded(query)
        extra_tokens = self._encoded_terms(extra_terms) if extra_terms else []
        tokens = list(dict.fromkeys((*base_tokens, *extra_tokens)))
        if not tokens:
            return []

        key = tuple((c.chunk_id, c.heading_path, c.content) for c in chunks)
        with self._lock:
            conn = self._chunk_cache.get(key)
            if conn is None:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn.execute(
                    "CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED,heading,body)"
                )
                conn.executemany(
                    "INSERT INTO chunks(chunk_id,heading,body) VALUES (?,?,?)",
                    (
                        (
                            c.chunk_id,
                            " ".join(self._encoded(" ".join(c.heading_path))),
                            " ".join(self._encoded(c.content)),
                        )
                        for c in chunks
                    ),
                )
                self._chunk_cache[key] = conn
                if len(self._chunk_cache) > self.config.bm25_cache_size:
                    self._chunk_cache.popitem(last=False)[1].close()
            self._chunk_cache.move_to_end(key)

            values: dict[str, float] = {}
            if base_tokens:
                base_match = " OR ".join('"' + tok + '"' for tok in dict.fromkeys(base_tokens))
                for chunk_id, raw_score in conn.execute(
                    "SELECT chunk_id,-bm25(chunks,0,?,?) FROM chunks WHERE chunks MATCH ?",
                    (self.config.bm25_keyword_weight, self.config.bm25_body_weight, base_match),
                ):
                    values[chunk_id] = float(raw_score)
            extra_only = [tok for tok in dict.fromkeys(extra_tokens) if tok not in set(base_tokens)]
            if extra_only:
                extra_match = " OR ".join('"' + tok + '"' for tok in extra_only)
                for chunk_id, raw_score in conn.execute(
                    "SELECT chunk_id,-bm25(chunks,0,?,?) FROM chunks WHERE chunks MATCH ?",
                    (self.config.bm25_keyword_weight, self.config.bm25_body_weight, extra_match),
                ):
                    values[chunk_id] = values.get(chunk_id, 0.0) + 0.65 * float(raw_score)

        by_id = {c.chunk_id: c for c in chunks}
        ranked = [(by_id[cid], score) for cid, score in values.items() if cid in by_id]
        return sorted(ranked, key=lambda pair: (-pair[1], pair[0].source_ref, pair[0].chunk_index))


_INDEX = MemoryBM25()


def bm25_cards(cards, query):
    return _INDEX.rank(tuple(cards), query)
