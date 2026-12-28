"""阶段 3：实体保护型 Query 改写与表达鸿沟桥接器。

职责：
1. 支持 off / rule / llm 三档可冻结改写模式，方便消融与回归评测；
2. 改写前提取并锁定关键实体（项目名、路径、错误码、版本号、标识符），改写后强制核验并自动补回丢失实体；
3. 识别单项目限定与跨项目对比意图，为阶段 4 精细化主体路由提供显式依据。
"""
from __future__ import annotations

from collections import OrderedDict
import json
import logging
import re
import threading
from collections.abc import Sequence

from agent.types.memory.pipeline import MemoryQueryRewriteItem
from agent.types.memory.retrieval import MemoryRetrievalConfig
from .retrieval_terms import _contains, _terms

logger = logging.getLogger(__name__)

REWRITE_VERSION = "memory-rewrite-v2"

_REFERENCE_RE = re.compile(r"\b(?:card|message|tool|document|manual|scene):[A-Za-z0-9_.:-]+\b", re.IGNORECASE)
_CODE_ENTITY_RE = re.compile(
    r"(?:[A-Za-z]:[/\\])?[A-Za-z0-9_./-]*[/_.-][A-Za-z0-9_./-]+|\b[A-Z]{2,}[A-Z0-9_-]{1,}\b|\b(?:v\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*)\b"
)
_QUOTED_RE = re.compile(r"[【「\"`']([^】」\"`']{2,40})[】」\"`']")

_CROSS_PROJECT_CUES = (
    "对比",
    "比较",
    "区别",
    "差异",
    "不同",
    "所有项目",
    "各个项目",
    "全部项目",
    "哪些项目",
    "几个项目",
    "跨项目",
    "统一梳理",
    "一起汇总",
    "分别",
)

_TEMPORAL_PATTERNS = (
    re.compile(
        r"\b(?:when\s+did|what\s+date|what\s+year|what\s+month|how\s+long\s+ago|how\s+many\s+(?:days|weeks|months|years)|which\s+(?:came|happened)\s+first|before\s+or\s+after|chronological|timeline|earliest\s+to\s+latest|latest\s+to\s+earliest|order\s+of\s+the)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:什么时候|哪一天|哪天|哪年|哪个月|多久以前|隔了多久|先后顺序|时间线|从早到晚)"),
)

_EVOLUTION_PATTERNS = (
    re.compile(
        r"\b(?:used\s+to|stopped\s+\w+ing|stepped\s+back|changed\s+my\s+mind|shifted\s+from|switched\s+from|why\s+did\s+(?:i|you)\s+(?:stop|switch|change|update|leave|step\s+back)|preference\s+evolution|previous(?:ly)?\s+(?:update|prefer|like|enjoy)|reason(?:s)?\s+behind)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:以前喜欢|之前喜欢|为什么改|为何放弃|偏好变化|偏好演化|演变过程|之前为什么|更新原因)"),
)

_MULTI_HOP_EN_PATTERNS = (
    re.compile(
        r"\b(?:how\s+many\b|in\s+total|altogether|list\s+all|both\s+\w+\s+and|compare|difference\s+between|all\s+the\s+\w+\s+(?:i|she|he|they)|what\s+activities|what\s+attributes|what\s+personality\s+traits)\b",
        re.IGNORECASE,
    ),
)

_CHITCHAT_PATTERNS = (
    re.compile(r"^(?:你好|嗨|hi|hello|早上好|晚上好|谢谢|辛苦了)[！!。.\s]*$", re.IGNORECASE),
    re.compile(r"(?:吃什么|吃火锅|吃烧烤|午饭|晚饭|早餐|天气怎么样)"),
    re.compile(r"^(?:帮我)?(?:算一下|计算)\s*\d+\s*(?:[+\-*/×÷]|乘以|除以|加上|减去)\s*\d+"),
)

# 通用工程口语与中英表达鸿沟桥接词典（仅追加领域通用规范检索词，不删除原 query 词面）。
_SYNONYM_BRIDGES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("微软桌面", "win电脑", "windows电脑", "微软系统"), ("Windows", "桌面环境")),
    (("自动校验", "跑校验", "跑单测", "单元检测", "单测报错"), ("pytest", "单元测试", "测试")),
    (("锁库", "写库锁", "写入锁", "sqlite锁", "并发写报错"), ("SQLite", "WAL", "database is locked", "busy_timeout")),
    (("向量查不全", "召回率骤降", "召回率低", "low recall"), ("向量索引", "HNSW", "IVFFlat", "召回率")),
    (("硬盘快满", "磁盘快满", "磁盘满", "磁盘水位", "硬盘报警"), ("磁盘", "使用率", "告警", "存储")),
    (("超时退回", "退回纯关键词", "向量超时", "embedding超时"), ("embedding", "timeout", "向量", "BM25", "超时")),
    (("打包编译失败", "容器编译", "镜像编译失败"), ("Docker", "镜像", "编译", "wheel")),
    (("缓存雪崩", "同时过期", "集中失效"), ("Redis", "TTL", "缓存", "过期")),
    (("硬排", "挤出", "实体命中置顶"), ("RRF", "融合", "排序", "Top-N")),
    (("oomkilled", "退出码 137", "内存溢出"), ("OOMKilled", "内存", "limits", "容器")),
    (("索引重建卡死", "建索卡死", "中止索引", "取消建索"), ("PostgreSQL", "索引", "CREATE INDEX", "中止")),
    (("灾备演练", "容灾演练"), ("RTO", "灾备", "切换", "演练")),
    (("接口路径", "哪个端点", "什么请求头", "鉴权头"), ("API", "endpoint", "header", "鉴权", "接口")),
    (("发布前检查", "上线检查", "代码审查"), ("风险", "阻断", "审查", "检查")),
)


def _extract_protected_entities(query: str, known_subjects: Sequence[str] = ()) -> tuple[str, ...]:
    """抽取原 query 中不可在改写中丢失的关键实体、标识符与项目名。"""
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        cleaned = value.strip()
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            found.append(cleaned)

    for match in _REFERENCE_RE.findall(query):
        add(match)
    for subject in known_subjects:
        if subject and subject not in {"user", "assistant"} and _contains(query, subject):
            add(subject)
    for match in _CODE_ENTITY_RE.findall(query):
        if len(match) >= 2:
            add(match)
    for match in _QUOTED_RE.findall(query):
        add(match)
    return tuple(found)


def _detect_subjects(text: str, known_subjects: Sequence[str]) -> tuple[str, ...]:
    matched: list[str] = []
    seen: set[str] = set()
    for subject in known_subjects:
        if not subject or subject in {"user", "assistant"}:
            continue
        if _contains(text, subject):
            key = subject.casefold()
            if key not in seen:
                seen.add(key)
                matched.append(subject)
    return tuple(matched)


def _detect_cross_project(query: str, mentioned_subjects: Sequence[str]) -> bool:
    if len(mentioned_subjects) >= 2:
        return True
    if any(cue in query for cue in _CROSS_PROJECT_CUES) and len(mentioned_subjects) != 1:
        return True
    return False


def _detect_intent(query: str, *, is_cross_project: bool, has_exact_ref: bool) -> str:
    if has_exact_ref:
        return "multi_hop" if is_cross_project else "keyword"
    if any(pattern.search(query.strip()) for pattern in _CHITCHAT_PATTERNS):
        return "chitchat"
    if any(pattern.search(query) for pattern in _EVOLUTION_PATTERNS):
        return "evolution"
    if any(pattern.search(query) for pattern in _TEMPORAL_PATTERNS):
        return "temporal"
    if _CODE_ENTITY_RE.search(query):
        return "multi_hop" if is_cross_project else "keyword"
    if is_cross_project or any(pattern.search(query) for pattern in _MULTI_HOP_EN_PATTERNS):
        return "multi_hop"
    # 纯口语或无明显 ASCII 实体时归为 hybrid/semantic
    if any(cue in query for cue in ("怎么", "如何", "怎么办", "怎么修", "推荐")):
        return "semantic"
    return "hybrid"


def _extract_sub_queries(query: str, mentioned_subjects: Sequence[str], lexical_terms: Sequence[str]) -> tuple[str, ...]:
    """对多跳/多主体/复合长问句提取最多 3 条高聚焦子查询，提升跨会话召回率。"""
    subs: list[str] = []
    seen: set[str] = {query.strip().casefold()}

    def add(q: str) -> None:
        cleaned = " ".join(q.split()).strip(" ?？.,，;；")
        if len(cleaned) >= 4 and cleaned.casefold() not in seen and len(subs) < 3:
            seen.add(cleaned.casefold())
            subs.append(cleaned)

    # 1. 多主体对比/聚合查询：为每个主体生成独立聚焦子查询
    if len(mentioned_subjects) >= 2:
        topic_terms = [t for t in lexical_terms if all(t.casefold() != s.casefold() for s in mentioned_subjects)][:5]
        topic_str = " ".join(topic_terms)
        for subj in mentioned_subjects[:3]:
            add(f"{subj} {topic_str}".strip())

    # 2. 多句复合问句（如 PersonaMem 长陈述 + 提问，或含并列从句的 LongMemEval 题）
    sentences = [s.strip() for s in re.split(r"[.?!。？！\n]+", query) if len(s.strip()) >= 12]
    if len(sentences) >= 2:
        for sent in sentences[:3]:
            add(sent)

    # 3. 高信息密度核心词串兜底（过滤长问句修饰语）
    if len(lexical_terms) >= 5 and not subs:
        add(" ".join(lexical_terms[:8]))

    return tuple(subs)


def _extract_json_object(raw: str) -> dict | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class MemoryQueryRewriter:
    """实体保护型 Query 改写器，支持 off / rule / llm 三档模式并带内存 LRU 缓存。"""

    version = REWRITE_VERSION

    def __init__(
        self,
        *,
        mode: str = "rule",
        model=None,
        config: MemoryRetrievalConfig | None = None,
        cache_size: int = 256,
    ) -> None:
        self.mode = mode if mode in {"off", "rule", "llm"} else "rule"
        self._model = model
        self.config = config or MemoryRetrievalConfig()
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[tuple[str, str, tuple[str, ...]], MemoryQueryRewriteItem] = OrderedDict()
        self._lock = threading.RLock()

    def rewrite(
        self,
        query: str,
        *,
        known_subjects: Sequence[str] = (),
        mode: str | None = None,
    ) -> MemoryQueryRewriteItem:
        active_mode = (mode or self.mode).strip().lower()
        if active_mode not in {"off", "rule", "llm"}:
            active_mode = "rule"
        clean_query = (query or "").strip()
        subjects_key = tuple(sorted({s for s in known_subjects if s and s not in {"user", "assistant"}}))
        if not clean_query:
            return MemoryQueryRewriteItem(
                mode=active_mode,
                version=self.version,
                original_query="",
                rewritten_query="",
                lexical_terms=(),
                semantic_query="",
                query_intent="chitchat",
            )

        cache_key = (active_mode, clean_query, subjects_key)
        if self._cache_size > 0:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    return cached

        # 精确引用（如 card:xxx / message:xxx）直接走精确锚定，绝不改写。
        has_exact_ref = bool(_REFERENCE_RE.fullmatch(clean_query))
        protected = _extract_protected_entities(clean_query, subjects_key)
        mentioned = _detect_subjects(clean_query, subjects_key)
        is_cross = _detect_cross_project(clean_query, mentioned)
        base_terms = _terms(clean_query, config=self.config)

        if active_mode == "off" or has_exact_ref:
            item = MemoryQueryRewriteItem(
                mode="off" if active_mode == "off" else active_mode,
                version=self.version,
                original_query=clean_query,
                rewritten_query=clean_query,
                lexical_terms=base_terms,
                semantic_query=clean_query,
                query_intent="keyword" if has_exact_ref else _detect_intent(
                    clean_query, is_cross_project=is_cross, has_exact_ref=False
                ),
                protected_entities=protected,
                retained_entities=protected,
                dropped_entities=(),
                mentioned_subjects=mentioned,
                is_cross_project=is_cross,
            )
        elif active_mode == "llm" and self._model is not None:
            item = self._rewrite_llm(
                clean_query,
                subjects_key=subjects_key,
                protected=protected,
                base_terms=base_terms,
                base_mentioned=mentioned,
                base_cross=is_cross,
            )
        else:
            item = self._rewrite_rule(
                clean_query,
                subjects_key=subjects_key,
                protected=protected,
                base_terms=base_terms,
                mentioned=mentioned,
                is_cross=is_cross,
            )

        if self._cache_size > 0:
            with self._lock:
                self._cache[cache_key] = item
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return item

    def _rewrite_rule(
        self,
        query: str,
        *,
        subjects_key: tuple[str, ...],
        protected: tuple[str, ...],
        base_terms: tuple[str, ...],
        mentioned: tuple[str, ...],
        is_cross: bool,
    ) -> MemoryQueryRewriteItem:
        lowered = query.casefold()
        extra_terms: list[str] = []
        for triggers, expansions in _SYNONYM_BRIDGES:
            if any(trigger.casefold() in lowered for trigger in triggers):
                extra_terms.extend(expansions)

        # 合并原词与扩展词（原词优先去重），确保不冲淡原始精确关键词。
        combined_terms = list(base_terms)
        seen_terms = {t.casefold() for t in combined_terms}
        for exp in extra_terms:
            for tok in _terms(exp, config=self.config) or (exp,):
                if tok.casefold() not in seen_terms:
                    seen_terms.add(tok.casefold())
                    combined_terms.append(tok)

        extra_unique = list(dict.fromkeys(extra_terms))
        if extra_unique:
            rewritten = f"{query} {' '.join(extra_unique)}"
            semantic = f"{query}（相关技术关键词：{'、'.join(extra_unique[:6])}）"
        else:
            rewritten = query
            semantic = query

        intent = _detect_intent(query, is_cross_project=is_cross, has_exact_ref=False)
        sub_queries = _extract_sub_queries(query, mentioned, combined_terms)
        return MemoryQueryRewriteItem(
            mode="rule",
            version=self.version,
            original_query=query,
            rewritten_query=rewritten,
            lexical_terms=tuple(combined_terms),
            semantic_query=semantic,
            sub_queries=sub_queries,
            query_intent=intent,
            protected_entities=protected,
            retained_entities=protected,
            dropped_entities=(),
            mentioned_subjects=mentioned,
            is_cross_project=is_cross,
        )

    def _rewrite_llm(
        self,
        query: str,
        *,
        subjects_key: tuple[str, ...],
        protected: tuple[str, ...],
        base_terms: tuple[str, ...],
        base_mentioned: tuple[str, ...],
        base_cross: bool,
    ) -> MemoryQueryRewriteItem:
        """调用主模型做实体保护型语义改写，后置校验并自动补回丢失实体；失败时降级 rule。"""
        # 纯闲聊快速走规则判断，节省不必要 LLM 延迟
        if any(pattern.search(query) for pattern in _CHITCHAT_PATTERNS):
            return self._rewrite_rule(
                query,
                subjects_key=subjects_key,
                protected=protected,
                base_terms=base_terms,
                mentioned=base_mentioned,
                is_cross=base_cross,
            )

        sys_prompt = (
            "你是记忆检索 Query 改写器。任务：将用户口语或中英混合问题改写为高召回、低噪声的检索表达，"
            "必须严格保留所有给定 protected_entities（项目名、人名、路径、错误码、版本号、标识符），严禁凭空编造不存在的实体。\n"
            "重要约束：semantic_query 必须保持客观、纯净的主题表述，严禁在句首或句尾添加“查询/查找/检索/获取/记录/信息/详情”等元动作模板词，"
            "如果原问题本身已经清晰或涉及未知外部事物，应尽量贴近原问题语义，不要强行向记忆系统词汇靠拢。\n"
            "只输出严格 JSON：\n"
            '{"rewritten_query": "保留全部关键实体的规范检索句", '
            '"semantic_query": "不含元动作模板词的纯净语义表述", '
            '"sub_queries": ["多跳/跨会话/复合问题可选拆出1-3条聚焦子查询，简单题返回空数组"], '
            '"lexical_terms": ["3到8个高区分度中英关键词"], '
            '"query_intent": "keyword|semantic|hybrid|multi_hop|temporal|evolution|chitchat", '
            '"is_cross_project": true/false}'
        )
        user_payload = json.dumps(
            {
                "query": query,
                "protected_entities": list(protected),
                "known_projects": list(subjects_key),
            },
            ensure_ascii=False,
        )
        try:
            from agent.core.model.call_options import structured_call_options

            resp = self._model.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_payload},
                ],
                **structured_call_options(self._model),
            )
            parsed = _extract_json_object(getattr(resp, "text", "") or "")
            if not parsed:
                raise ValueError("invalid_rewrite_json")

            rewritten = str(parsed.get("rewritten_query") or query).strip()
            semantic = str(parsed.get("semantic_query") or rewritten).strip()
            raw_terms = parsed.get("lexical_terms")
            llm_terms = [str(t).strip() for t in raw_terms if str(t).strip()] if isinstance(raw_terms, list) else []
            raw_subs = parsed.get("sub_queries")
            llm_subs = [str(s).strip() for s in raw_subs if str(s).strip()] if isinstance(raw_subs, list) else []

            # 实体保护校验：若 LLM 丢失任何保护实体，强制补回以确保 100% 实体留存。
            combined_check = f"{rewritten} {semantic} {' '.join(llm_terms)}".casefold()
            missing = [ent for ent in protected if ent.casefold() not in combined_check]
            if missing:
                rewritten = f"{rewritten} {' '.join(missing)}".strip()
                llm_terms.extend(missing)

            # 同步融合规则桥接词（低噪声兜底）与原始词面
            rule_view = self._rewrite_rule(
                query,
                subjects_key=subjects_key,
                protected=protected,
                base_terms=base_terms,
                mentioned=base_mentioned,
                is_cross=base_cross,
            )
            merged_terms = list(base_terms)
            seen = {t.casefold() for t in merged_terms}
            for candidate in (*llm_terms, *rule_view.lexical_terms):
                for tok in _terms(candidate, config=self.config) or (candidate,):
                    if tok.casefold() not in seen:
                        seen.add(tok.casefold())
                        merged_terms.append(tok)

            merged_subs = list(dict.fromkeys([*llm_subs, *rule_view.sub_queries]))[:3]
            raw_intent = str(parsed.get("query_intent") or "").strip().lower()
            valid_intents = {"keyword", "semantic", "hybrid", "multi_hop", "temporal", "evolution", "chitchat"}
            intent = raw_intent if raw_intent in valid_intents else rule_view.query_intent
            # 若规则明确检测到时间线或偏好演化意图，优先保留专用路由
            if rule_view.query_intent in {"temporal", "evolution"} and intent not in {"temporal", "evolution"}:
                intent = rule_view.query_intent
            # 只有原 query 实际提及已知项目才纳入主体路由，避免改写发散误触发单项目隔离。
            mentioned = base_mentioned
            is_cross = bool(parsed.get("is_cross_project")) or base_cross
            final_check = f"{rewritten} {semantic} {' '.join(merged_terms)}".casefold()
            retained = tuple(ent for ent in protected if ent.casefold() in final_check)
            dropped = tuple(ent for ent in protected if ent.casefold() not in final_check)
            return MemoryQueryRewriteItem(
                mode="llm",
                version=self.version,
                original_query=query,
                rewritten_query=rewritten,
                lexical_terms=tuple(merged_terms),
                semantic_query=semantic,
                sub_queries=tuple(merged_subs),
                query_intent=intent,
                protected_entities=protected,
                retained_entities=retained,
                dropped_entities=dropped,
                mentioned_subjects=mentioned,
                is_cross_project=is_cross,
            )
        except Exception as exc:
            logger.warning("LLM Query 改写失败，已降级 rule 模式：%s", exc)
            return self._rewrite_rule(
                query,
                subjects_key=subjects_key,
                protected=protected,
                base_terms=base_terms,
                mentioned=base_mentioned,
                is_cross=base_cross,
            )
