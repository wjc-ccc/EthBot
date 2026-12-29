"""HippoRAG 2-inspired lightweight Entity-Bridge & 1-hop Local PPR graph expansion.

Pure Python, zero external graph database, <5ms per query. Builds a lightweight
bipartite graph between memory nodes (L1 cards & L0 episodes) and normalized
entity/topic nodes with hub dampening ``1 / log(1 + df)`` so high-DF hubs
(such as generic speakers or recurring stopwords) do not flood 1-hop expansion.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import re

from agent.types.memory.retrieval import MemoryRetrievalConfig
from .experience_rendering import card_text
from .retrieval_terms import _terms

_CAP_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]{2,}\b")
_GENERIC_SUBJECTS = frozenset({"user", "assistant", "utterance", "system"})
_MONTH_WORDS = frozenset(
    {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    }
)


def extract_bridge_entities(
    text: str,
    *,
    subject: str | None = None,
    keywords: Iterable[str] = (),
    attribute: str | None = None,
    config: MemoryRetrievalConfig | None = None,
) -> dict[str, float]:
    """Extract normalized entity/topic bridge nodes with field-calibrated weights."""
    cfg = config or MemoryRetrievalConfig()
    weights: dict[str, float] = {}

    def _add(token: str, weight: float) -> None:
        norm = token.strip().casefold()
        if not norm or norm in _GENERIC_SUBJECTS or norm in cfg.stop_terms or norm in cfg.generic_terms:
            return
        if norm.isascii() and len(norm) < 3:
            return
        if norm.isdigit():
            return
        if weight > weights.get(norm, 0.0):
            weights[norm] = weight

    if subject:
        subj_clean = str(subject).strip()
        if subj_clean and subj_clean.casefold() not in _GENERIC_SUBJECTS:
            _add(subj_clean, 2.0)
            for tok in _terms(subj_clean, config=cfg):
                _add(tok, 1.8)

    for kw in keywords:
        kw_clean = str(kw or "").strip()
        if not kw_clean:
            continue
        _add(kw_clean, 1.65)
        for tok in _terms(kw_clean, config=cfg):
            _add(tok, 1.45)

    if attribute:
        attr_clean = str(attribute).replace("_", " ").replace("-", " ")
        for tok in _terms(attr_clean, config=cfg):
            _add(tok, 1.35)

    if text:
        for match in _CAP_ENTITY_RE.finditer(text):
            word = match.group(0).strip("'-")
            if word and word.casefold() not in _MONTH_WORDS:
                _add(word, 1.25)
        for tok in _terms(text, config=cfg):
            if tok not in _MONTH_WORDS:
                _add(tok, 1.0)

    return weights


@dataclass(frozen=True)
class GraphExpansionResult:
    scores: dict[str, float]
    bridge_entities: tuple[str, ...]
    expanded_count: int


class EntityBridgeGraph:
    """In-memory bipartite memory <-> entity/topic graph for 1-hop local PPR."""

    def __init__(self, node_entities: Mapping[str, Mapping[str, float]]) -> None:
        self._node_entities: dict[str, dict[str, float]] = {
            nid: dict(ents) for nid, ents in node_entities.items() if ents
        }
        self._inverted: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self._node_norm: dict[str, float] = {}
        for nid, ents in self._node_entities.items():
            total_w = sum(ents.values()) or 1.0
            self._node_norm[nid] = total_w
            for ent, w in ents.items():
                self._inverted[ent].append((nid, w))
        self._num_nodes = len(self._node_entities)
        self._df: dict[str, int] = {ent: len(postings) for ent, postings in self._inverted.items()}

    @classmethod
    def from_memories(
        cls,
        *,
        cards: Iterable = (),
        episodes: Iterable = (),
        config: MemoryRetrievalConfig | None = None,
    ) -> "EntityBridgeGraph":
        cfg = config or MemoryRetrievalConfig()
        node_entities: dict[str, dict[str, float]] = {}
        for card in cards:
            payload = card.payload or {}
            node_entities[f"card:{card.card_id}"] = extract_bridge_entities(
                card_text(card),
                subject=payload.get("subject"),
                keywords=card.keywords,
                attribute=payload.get("attribute"),
                config=cfg,
            )
        for ep in episodes:
            node_entities[f"ep:{ep.episode_id}"] = extract_bridge_entities(
                ep.search_text,
                config=cfg,
            )
        return cls(node_entities)

    def hub_weight(self, entity: str) -> float:
        """Hub dampening 1 / log(1 + df) with strong suppression for corpus-wide hubs."""
        df = self._df.get(entity, 0)
        if df < 2:
            return 0.0
        base = 1.0 / math.log(1.0 + df)
        if self._num_nodes >= 10:
            ratio = df / self._num_nodes
            if ratio > 0.60:
                return 0.0
            if ratio > 0.40:
                return base * 0.25
        return base

    def expand_ppr(
        self,
        seed_scores: Mapping[str, float],
        *,
        query: str = "",
        config: MemoryRetrievalConfig | None = None,
        max_seeds: int = 10,
        max_entities: int = 32,
    ) -> GraphExpansionResult:
        """Run 1-hop Personalized PageRank expansion from top seed memory nodes."""
        if not seed_scores or self._num_nodes < 2:
            return GraphExpansionResult(scores={}, bridge_entities=(), expanded_count=0)

        cfg = config or MemoryRetrievalConfig()
        query_ents = set(extract_bridge_entities(query, config=cfg)) if query else set()

        # Select top-K positive seeds present in graph
        sorted_seeds = sorted(
            ((nid, float(sc)) for nid, sc in seed_scores.items() if sc > 0.0 and nid in self._node_entities),
            key=lambda pair: (-pair[1], pair[0]),
        )[: max(1, max_seeds)]
        if not sorted_seeds:
            return GraphExpansionResult(scores={}, bridge_entities=(), expanded_count=0)

        seed_total = sum(sc for _, sc in sorted_seeds) or 1.0

        # Step 1: Push seed mass to shared entity/topic bridge nodes
        entity_mass: dict[str, float] = defaultdict(float)
        for nid, sc in sorted_seeds:
            norm_seed = sc / seed_total
            node_w_sum = self._node_norm[nid]
            for ent, ew in self._node_entities[nid].items():
                hw = self.hub_weight(ent)
                if hw <= 0.0:
                    continue
                q_boost = 1.35 if ent in query_ents else 1.0
                entity_mass[ent] += norm_seed * (ew / node_w_sum) * hw * q_boost

        if not entity_mass:
            return GraphExpansionResult(scores={}, bridge_entities=(), expanded_count=0)

        top_entities = sorted(entity_mass.items(), key=lambda pair: (-pair[1], pair[0]))[:max_entities]

        # Step 2: Pull 1-hop PPR mass from top bridge entities to connected memory nodes
        raw_ppr: dict[str, float] = defaultdict(float)
        seed_set = {nid for nid, _ in sorted_seeds}
        for ent, emass in top_entities:
            postings = self._inverted.get(ent, ())
            deg_norm = math.sqrt(len(postings)) or 1.0
            for nid, ew in postings:
                raw_ppr[nid] += emass * (ew / deg_norm)

        if not raw_ppr:
            return GraphExpansionResult(scores={}, bridge_entities=(), expanded_count=0)

        max_ppr = max(raw_ppr.values()) or 1.0
        norm_scores = {nid: val / max_ppr for nid, val in raw_ppr.items() if val > 0.0}
        expanded_new = sum(1 for nid in norm_scores if nid not in seed_set)
        return GraphExpansionResult(
            scores=norm_scores,
            bridge_entities=tuple(ent for ent, _ in top_entities[:12]),
            expanded_count=expanded_new,
        )
