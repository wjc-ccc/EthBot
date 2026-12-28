"""可选、有界向量适配器；支持后台四类卡片向量化与在线短超时语义查询。"""
from __future__ import annotations

import hashlib
import math
import os
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.memory.categories import UserCardKind, UserCardStatus

_OPENCODE_HOST = "opencode.ai"
_OPENCODE_GO_PREFIX = "/inference/go"
_OPENCODE_EMBEDDING_PATHS = frozenset({"/inference/go/openai/v1", "/inference/go/openai/v1/embeddings"})
_MAIN_PROVIDER_ENV_PAIRS = (
    ("DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY"),
    ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"),
    ("DOUBAO_BASE_URL", "DOUBAO_API_KEY"),
)


class MemoryEmbeddingError(ValueError):
    """向量服务不可用或数据无效时，由维护层或检索层记录后降级继续主流程。"""


def card_embedding_text(card) -> str:
    """按卡片类别与 payload 生成语言中性可读向量文本，仅依赖 kind/payload/keywords。"""
    from .experience_rendering import experience_content

    if card.kind is UserCardKind.REUSABLE_EXPERIENCE:
        lines = []
        subject = card.payload.get("subject")
        if subject:
            lines.append(str(subject))
        lines.append(experience_content(card.payload))
        outcome_status = card.payload.get("outcome_status")
        if outcome_status:
            lines.append(str(outcome_status))
        if card.keywords:
            lines.append(" ".join(card.keywords))
        return "\n".join(line for line in lines if line)

    subject = str(card.payload.get("subject") or "").strip()
    attribute = str(card.payload.get("attribute") or "").replace("_", " ").strip()
    content = str(card.payload.get("content") or "").strip()
    parts = []
    if subject and subject.casefold() not in {"user", "assistant"}:
        parts.append(f"{subject} ({attribute}): {content}" if attribute else f"{subject}: {content}")
    else:
        parts.append(f"{attribute}: {content}" if attribute else content)
    if card.keywords:
        parts.append(" ".join(card.keywords))
    return "\n".join(part for part in parts if part)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise MemoryEmbeddingError("embedding dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.hypot(*a)
    norm_b = math.hypot(*b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    value = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, value))


def validate_vector(value, *, dimensions: int | None = None, max_dimensions: int | None = None) -> tuple[float, ...]:
    max_dimensions = MemoryExperienceConfig().embedding_max_dimensions if max_dimensions is None else max_dimensions
    if not isinstance(value, (tuple, list)) or not value or len(value) > max_dimensions:
        raise MemoryEmbeddingError("embedding must be a nonempty bounded vector")
    if dimensions is not None and len(value) != dimensions:
        raise MemoryEmbeddingError("embedding dimension mismatch")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise MemoryEmbeddingError("embedding values must be finite numbers")
    try:
        vector = tuple(float(item) for item in value)
    except OverflowError as exc:
        raise MemoryEmbeddingError("embedding values must be finite numbers") from exc
    if any(not math.isfinite(item) for item in vector):
        raise MemoryEmbeddingError("embedding values must be finite numbers")
    if math.hypot(*vector) == 0:
        raise MemoryEmbeddingError("embedding must have nonzero norm")
    return vector


class OpenAIEmbedding:
    """复用 httpx 的 OpenAI 兼容适配器；每次只发送一次请求。"""

    def __init__(self, base_url: str, api_key: str, model: str, *,
                 batch_size: int | None = None,
                 timeout_seconds: float | None = None, dimensions: int | None = None,
                 client=None, config: MemoryExperienceConfig | None = None):
        self.config = config or MemoryExperienceConfig()
        batch_size = self.config.embedding_batch_size if batch_size is None else batch_size
        timeout_seconds = self.config.embedding_timeout_seconds if timeout_seconds is None else timeout_seconds
        parsed = urlsplit(base_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise MemoryEmbeddingError("invalid embedding base URL")
        if not api_key.strip() or not model.strip():
            raise MemoryEmbeddingError("embedding credentials and model are required")
        if (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0
                or dimensions is not None and (isinstance(dimensions, bool)
                    or not isinstance(dimensions, int) or dimensions < 1 or dimensions > self.config.embedding_max_dimensions)):
            raise MemoryEmbeddingError("invalid embedding limits")
        self.endpoint = base_url.rstrip("/")
        if not self.endpoint.endswith("/embeddings"):
            self.endpoint += "/embeddings"
        self.model = model.strip()
        self._api_key = api_key.strip()
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.dimensions = dimensions
        self._client = client

    @classmethod
    def from_env(cls, *, config=None, environ: Mapping[str, str] | None = None, client=None):
        """不猜测提供商或模型；缺少任一配置时完全禁用 HTTP 请求。"""
        env = os.environ if environ is None else environ
        values = [env.get("MEMORY_EMBEDDING_" + name, "").strip()
                  for name in ("BASE_URL", "API_KEY", "MODEL")]
        if not all(values):
            return None
        return cls(*values, config=config, client=client)

    def embed_batch(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        texts = self._check_input(texts)
        if not texts:
            return ()
        body = self._request({"model": self.model, "input": list(texts)})
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise MemoryEmbeddingError("embedding response count mismatch")
        ordered = {}
        dimensions = self.dimensions
        for row in data:
            if not isinstance(row, dict):
                raise MemoryEmbeddingError("invalid embedding row")
            index = row.get("index")
            if (isinstance(index, bool) or not isinstance(index, int)
                    or not 0 <= index < len(texts) or index in ordered):
                raise MemoryEmbeddingError("invalid embedding response index")
            vector = validate_vector(row.get("embedding"), dimensions=dimensions)
            dimensions = len(vector)
            ordered[index] = vector
        self.dimensions = dimensions
        return tuple(ordered[index] for index in range(len(texts)))

    def _check_input(self, texts):
        texts = tuple(texts)
        if (len(texts) > self.batch_size or any(not isinstance(text, str) or not text for text in texts)):
            raise MemoryEmbeddingError("invalid embedding batch")
        return texts

    def _request(self, payload):
        from agent.core.model.request_context import provider_headers

        sender = self._client or httpx
        started = time.time()
        body, error = None, None
        headers = {**provider_headers(self.endpoint), "Authorization": "Bearer " + self._api_key}
        try:
            response = sender.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
            body = response.json()
            response.raise_for_status()
            return body
        except Exception as exc:
            # 提供商响应及请求头可能包含私有输入或密钥，不将其写入日志。
            error = "embedding request failed"
            raise MemoryEmbeddingError(error) from exc
        finally:
            from agent.types.perception.trace import ModelCallSnapshot
            from .memory_trace import record_model_call
            finished = time.time()
            record_model_call(ModelCallSnapshot(attempt=1, purpose="embedding", provider=getattr(self, "provider", "openai-compatible"),
                model=self.model, started_at=started, finished_at=finished, duration_ms=max(0, int((finished-started)*1000)),
                error=error, usage=body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}))


class ArkEmbedding(OpenAIEmbedding):
    """方舟 Agent Plan 多模态接口；每张卡独立请求，避免多卡混成一个向量。"""
    provider = "ark"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.endpoint += "/multimodal"

    def embed_batch(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        texts = self._check_input(texts)
        vectors = []
        dimensions = self.dimensions
        for text in texts:
            body = self._request({"model": self.model, "encoding_format": "float",
                                  "input": [{"type": "text", "text": text}]})
            data = body.get("data") if isinstance(body, dict) else None
            vector = validate_vector(data.get("embedding") if isinstance(data, dict) else None,
                                     dimensions=dimensions)
            dimensions = len(vector)
            vectors.append(vector)
        self.dimensions = dimensions
        return tuple(vectors)


def _parse_clean_url(raw: str):
    value = raw.strip()
    if not value:
        return None
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    path = parsed.path or ""
    lowered_path = path.lower()
    if ".." in path or "\\" in path or "%2e" in lowered_path or "//" in path:
        return None
    return parsed.scheme.lower(), parsed.hostname.lower(), port, path.rstrip("/")


def _is_ark_endpoint(scheme: str, host: str, port: int | None, path: str) -> bool:
    if scheme != "https" or port not in (None, 443):
        return False
    if not (host == "volces.com" or host.endswith(".volces.com")):
        return False
    return path == "/api/plan" or path.startswith("/api/plan/")


def _is_opencode_go_origin(scheme: str, host: str, port: int | None, path: str) -> bool:
    return (
        scheme == "https"
        and host == _OPENCODE_HOST
        and port in (None, 443)
        and (path == _OPENCODE_GO_PREFIX or path.startswith(_OPENCODE_GO_PREFIX + "/"))
    )


def _is_opencode_go_embedding(scheme: str, host: str, port: int | None, path: str) -> bool:
    return (
        scheme == "https"
        and host == _OPENCODE_HOST
        and port in (None, 443)
        and path in _OPENCODE_EMBEDDING_PATHS
    )


def build_embedding_from_env(
    *,
    config: MemoryExperienceConfig | None = None,
    environ: Mapping[str, str] | None = None,
    client=None,
    timeout_seconds: float | None = None,
):
    """按严格解析后的端点与凭据构造向量客户端；缺项返回 None，密钥冲突抛出异常。"""
    env = os.environ if environ is None else environ
    base_url = env.get("MEMORY_EMBEDDING_BASE_URL", "").strip()
    model = env.get("MEMORY_EMBEDDING_MODEL", "").strip()
    if not base_url or not model:
        return None
    parsed = _parse_clean_url(base_url)
    if parsed is None:
        return None
    scheme, host, port, path = parsed
    api_key = env.get("MEMORY_EMBEDDING_API_KEY", "").strip()
    if not api_key and _is_opencode_go_embedding(scheme, host, port, path):
        reused_keys: set[str] = set()
        for url_var, key_var in _MAIN_PROVIDER_ENV_PAIRS:
            candidate_url = env.get(url_var, "").strip()
            candidate_key = env.get(key_var, "").strip()
            if not candidate_url or not candidate_key:
                continue
            candidate_parsed = _parse_clean_url(candidate_url)
            if candidate_parsed is not None and _is_opencode_go_origin(*candidate_parsed):
                reused_keys.add(candidate_key)
        if len(reused_keys) > 1:
            raise MemoryEmbeddingError(
                "conflicting OpenCode Go API keys; set MEMORY_EMBEDDING_API_KEY explicitly"
            )
        if len(reused_keys) == 1:
            api_key = next(iter(reused_keys))
    if not api_key:
        return None
    cls = ArkEmbedding if _is_ark_endpoint(scheme, host, port, path) else OpenAIEmbedding
    return cls(
        base_url,
        api_key,
        model,
        config=config,
        client=client,
        timeout_seconds=timeout_seconds,
    )


def cached_embedding(card,model,*,dimensions=None):
    cache=card.embedding
    if not isinstance(cache,Mapping) or cache.get('model')!=model: return None
    try: return validate_vector(cache.get('vector'),dimensions=dimensions)
    except (MemoryEmbeddingError,TypeError,OverflowError): return None


def valid_experience(card):
    return card.kind is UserCardKind.REUSABLE_EXPERIENCE and card.status is UserCardStatus.ACTIVE
