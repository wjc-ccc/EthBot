"""MemR3-inspired Stage 1 Query-Intent Analysis & Adaptive Retrieval Routing.

Purely structural, zero-hardcoding conversational intent detector that classifies
general personal-assistant query patterns (multi-hop/list aggregation, temporal or
preference evolution/reason, recommendation/ideation, direct fact recall) to adapt
candidate pool breadth, HippoRAG 2 PPR expansion weight, and Stage 6 scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

_TEMPORAL_RE = re.compile(
    r"(\b(when|date|year|month|week|day|yesterday|tomorrow|ago|before|after|during|"
    r"recently|previously|initially|originally|used to|no longer|anymore|latest|current|"
    r"last|first|since|until|\d{4}|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b|"
    r"什么时候|哪天|何时|之前|后来|最近|上次|以前|曾经|现在)",
    re.IGNORECASE,
)

_CHANGE_REASON_RE = re.compile(
    r"(\b(why|reason|because|stopped|discontinued|switched|changed|stepped back|"
    r"withdrew|paused|abandoned|gave up|no longer|anymore|initially|originally|"
    r"used to|instead|burnout|overwhelmed|frustrat\w*|unappreciated|evolution|history)\b|"
    r"为什么|原因|因为|放弃|停止|不再|改变|转向|疲惫)",
    re.IGNORECASE,
)

_LIST_AGGREGATION_RE = re.compile(
    r"(\b(what\s+(?:[\w/-]+\s+)?(activities|items|things|events|books|movies|artists|bands|songs|hobbies|"
    r"places|traits|qualities|sports|classes|workshops|topics|games|pets|animals|foods)\b|"
    r"what\s+do\s+[\w'\s]{1,30}\s+(like|enjoy|love|prefer|do)\b|"
    r"what\s+[\w/\s]{1,25}\s+(has|have|did)\s+[\w'\s]{1,25}\s+(done|seen|bought|visited|tried|attended|participated|read|watched|made)\b|"
    r"which\s+[\w\s]{1,20}\s+(has|have|did)\b|\blist\s+all\b|\ball\s+the\b)|"
    r"哪些|都有什么|做过什么|买过什么|去过哪些)",
    re.IGNORECASE,
)

_RECOMMEND_IDEATION_RE = re.compile(
    r"(\b(suggest\w*|recommend\w*|ideas?|tips?|advice|new\s+ways?|new\s+channels?|"
    r"expand\s+my|explore\s+new|what\s+do\s+you\s+think|should\s+i|how\s+can\s+i|"
    r"any\s+(cool|good|fresh|creative|effective|new|thought-provoking)?\s*(ideas?|suggestions?|tips?|recommendations?|perspectives?|ways?)|"
    r"looking\s+(to|for)\s+(a\s+new|new|some|ways)|trying\s+to\s+decide)\b|"
    r"推荐|建议|有什么想法|有什么好主意|怎么才能|帮我选|应该怎么)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryIntent:
    primary_intent: str
    has_temporal_cue: bool
    has_change_or_reason_cue: bool
    wants_list_or_aggregation: bool
    wants_recommendation_or_ideas: bool
    l1_pool_limit: int = 14
    l0_pool_limit: int = 10
    ppr_weight_multiplier: float = 1.0
    preference_boost: float = 1.0


def analyze_query_intent(query: str) -> QueryIntent:
    """Classify general personal-agent conversational intent without dataset-specific rules."""
    text = (query or "").strip()
    has_temporal = bool(_TEMPORAL_RE.search(text))
    has_change = bool(_CHANGE_REASON_RE.search(text))
    wants_list = bool(_LIST_AGGREGATION_RE.search(text))
    wants_rec = bool(_RECOMMEND_IDEATION_RE.search(text))

    if wants_list:
        return QueryIntent(
            primary_intent="multi_hop_list",
            has_temporal_cue=has_temporal,
            has_change_or_reason_cue=has_change,
            wants_list_or_aggregation=True,
            wants_recommendation_or_ideas=wants_rec,
            l1_pool_limit=22,
            l0_pool_limit=14,
            ppr_weight_multiplier=1.35,
            preference_boost=1.0,
        )
    if has_change:
        return QueryIntent(
            primary_intent="evolution_or_reason",
            has_temporal_cue=has_temporal,
            has_change_or_reason_cue=True,
            wants_list_or_aggregation=False,
            wants_recommendation_or_ideas=wants_rec,
            l1_pool_limit=16,
            l0_pool_limit=10,
            ppr_weight_multiplier=1.15,
            preference_boost=1.08,
        )
    if wants_rec:
        return QueryIntent(
            primary_intent="recommendation_or_ideation",
            has_temporal_cue=has_temporal,
            has_change_or_reason_cue=False,
            wants_list_or_aggregation=False,
            wants_recommendation_or_ideas=True,
            l1_pool_limit=16,
            l0_pool_limit=10,
            ppr_weight_multiplier=1.10,
            preference_boost=1.12,
        )
    return QueryIntent(
        primary_intent="fact_recall",
        has_temporal_cue=has_temporal,
        has_change_or_reason_cue=False,
        wants_list_or_aggregation=False,
        wants_recommendation_or_ideas=False,
        l1_pool_limit=14,
        l0_pool_limit=10,
        ppr_weight_multiplier=1.0,
        preference_boost=1.04,
    )
