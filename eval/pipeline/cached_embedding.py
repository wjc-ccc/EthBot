"""评测专用向量缓存、离线确定性向量器与 OpenCode Go 模型装配。"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from agent.core.memory.memory_embedding import (
    MemoryEmbeddingError,
    build_embedding_from_env,
    validate_vector,
)
from agent.core.model.baseStructure import BaseModel as AgentBaseModel
from agent.core.model.deepseek import DeepSeekModel
from agent.core.model.request_context import provider_headers
from agent.types.memory.experience import MemoryExperienceConfig
from agent.types.model import ModelConfig

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
import array
import sqlite3

DEFAULT_OPENCODE_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding-8b"
DEFAULT_EVAL_LLM_MODEL = "deepseek-v4.1-flash"
DEFAULT_EMBEDDING_CACHE_PATH = Path(__file__).resolve().parents[1] / ".cache" / "embeddings_cache.db"

# 离线冒烟测试用的轻量双语概念桶，使 --offline 模式在零网络下仍具备基础跨表达相似度。
_OFFLINE_CONCEPT_BUCKETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("concept_deploy", ("部署", "发布", "上线", "发版", "镜像", "端口", "deploy", "release", "port", "docker", "k8s")),
    ("concept_error", ("报错", "错误", "异常", "故障", "告警", "超时", "失败", "崩溃", "error", "timeout", "504", "502", "exception", "fail")),
    ("concept_database", ("数据库", "sqlite", "postgres", "postgresql", "mysql", "迁移", "表结构", "索引", "schema", "db", "sql")),
    ("concept_cache", ("缓存", "redis", "ttl", "命中率", "cache", "evict", "内存")),
    ("concept_preference", ("偏好", "习惯", "风格", "格式", "语言", "简体中文", "英文", "风险点", "简洁", "prefer", "style", "tone")),
    ("concept_profile", ("身份", "角色", "岗位", "背景", "工程师", "负责", "架构师", "时区", "profile", "role", "timezone")),
    ("concept_test", ("测试", "单测", "回归", "pytest", "验收", "校验", "coverage", "test", "ci")),
    ("concept_path", ("路径", "目录", "输出", "文件", "配置", "toml", "yaml", "json", "path", "dir", "config", "artifacts")),
    ("concept_schedule", ("截止", "时间", "周报", "周期", "排期", "日期", "星期", "deadline", "schedule", "weekly")),
    ("concept_rollback", ("回滚", "恢复", "降级", "备份", "快照", "rollback", "restore", "backup", "fallback")),
    ("concept_security", ("权限", "鉴权", "隔离", "密钥", "token", "secret", "auth", "acl", "scope", "安全")),
    ("concept_review", ("审查", "评审", "代码审查", "review", "pr", "diff", "风险")),
)


def _load_project_env() -> None:
    """按需加载仓库根目录 .env，不覆盖调用方已显式注入的环境变量。"""
    env_file = _REPO_ROOT / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stable_bucket_and_sign(feature: str, dimensions: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "big")
    bucket = raw % dimensions
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


class OfflineDeterministicEmbedding:
    """纯离线确定性语义哈希向量器，供单元测试与 --offline 冒烟模式零网络运行。"""

    def __init__(
        self,
        *,
        model: str = "offline-deterministic-v1",
        dimensions: int = 256,
        batch_size: int = 64,
    ) -> None:
        if dimensions < 16:
            raise ValueError("dimensions 必须 >= 16")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size

    def _extract_features(self, text: str) -> list[tuple[str, float]]:
        normalized = " ".join(text.casefold().split())
        features: list[tuple[str, float]] = []

        # 1. 英文/数字标识符与路径词元
        for token in re.findall(r"[a-z0-9_./+#:-]{2,}", normalized):
            features.append((f"tok:{token}", 2.0))
            if len(token) >= 4:
                for idx in range(len(token) - 2):
                    features.append((f"tri:{token[idx : idx + 3]}", 0.5))

        # 2. 中文字符 2-gram 与 3-gram，不依赖外部词典也可稳定切分
        for segment in re.findall(r"[\u4e00-\u9fff]+", normalized):
            if len(segment) == 1:
                features.append((f"zh1:{segment}", 0.8))
                continue
            for idx in range(len(segment) - 1):
                features.append((f"zh2:{segment[idx : idx + 2]}", 1.5))
            for idx in range(len(segment) - 2):
                features.append((f"zh3:{segment[idx : idx + 3]}", 1.8))

        # 3. 轻量跨语言概念桶，拉近同义问法与文档表述的余弦距离
        for concept_name, triggers in _OFFLINE_CONCEPT_BUCKETS:
            if any(trigger in normalized for trigger in triggers):
                features.append((f"concept:{concept_name}", 3.5))

        if not features:
            features.append((f"raw:{normalized or 'empty'}", 1.0))
        return features

    def _embed_one(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self.dimensions
        for feature, weight in self._extract_features(text):
            bucket, sign = _stable_bucket_and_sign(feature, self.dimensions)
            vec[bucket] += sign * weight
        norm = math.hypot(*vec)
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        return tuple(value / norm for value in vec)

    def embed_batch(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        text_tuple = tuple(texts)
        if not text_tuple:
            return ()
        return tuple(self._embed_one(text) for text in text_tuple)


class CachedEmbeddingService:
    """带磁盘持久化缓存、自动分批与瞬时超时重试的向量服务包装器。"""

    def __init__(
        self,
        inner,
        *,
        cache_path: Path | str | None = DEFAULT_EMBEDDING_CACHE_PATH,
        batch_size: int | None = None,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.8,
    ) -> None:
        self._inner = inner
        self.model: str = str(getattr(inner, "model"))
        inner_batch = getattr(inner, "batch_size", 8)
        self.batch_size: int = max(1, int(batch_size or inner_batch or 8))
        self.dimensions: int | None = getattr(inner, "dimensions", None)
        self.cache_path: Path | None = Path(cache_path) if cache_path is not None else None
        self.max_retries: int = max(0, int(max_retries))
        self.retry_backoff_seconds: float = max(0.0, float(retry_backoff_seconds))
        self._lock = threading.RLock()
        self._cache: dict[str, dict[str, tuple[float, ...]]] = {}
        self._use_sqlite: bool = (
            self.cache_path is not None and self.cache_path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}
        )
        self._conn: sqlite3.Connection | None = None
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.remote_calls: int = 0
        self._load_cache()

    def _init_sqlite(self) -> sqlite3.Connection:
        assert self.cache_path is not None
        if self._conn is None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.cache_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings ("
                "model TEXT NOT NULL, digest TEXT NOT NULL, vec BLOB NOT NULL, "
                "PRIMARY KEY (model, digest))"
            )
            conn.commit()
            self._conn = conn
        return self._conn

    @staticmethod
    def _pack_vec(vec: Sequence[float]) -> bytes:
        return array.array("f", vec).tobytes()

    @staticmethod
    def _unpack_vec(blob: bytes) -> tuple[float, ...]:
        arr = array.array("f")
        arr.frombytes(blob)
        return tuple(float(v) for v in arr)

    def _load_cache(self) -> None:
        if self.cache_path is None:
            return
        if self._use_sqlite:
            conn = self._init_sqlite()
            # 若 SQLite 为空且同目录存在旧版 JSON 缓存，执行一次性自动迁移
            row_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            legacy_json = self.cache_path.with_suffix(".json")
            if row_count == 0 and legacy_json.is_file():
                try:
                    raw = json.loads(legacy_json.read_text(encoding="utf-8"))
                    entries = raw.get("entries") if isinstance(raw, dict) and isinstance(raw.get("entries"), dict) else raw
                    if isinstance(entries, dict):
                        batch_rows = []
                        for model_key, bucket in entries.items():
                            if not isinstance(model_key, str) or not isinstance(bucket, dict):
                                continue
                            for digest, vector in bucket.items():
                                if isinstance(digest, str) and isinstance(vector, list) and vector:
                                    batch_rows.append((model_key, digest, self._pack_vec(vector)))
                        if batch_rows:
                            conn.executemany(
                                "INSERT OR REPLACE INTO embeddings(model, digest, vec) VALUES (?,?,?)",
                                batch_rows,
                            )
                            conn.commit()
                            logger.info("已将 %d 条旧 JSON 向量迁移至 SQLite 缓存: %s", len(batch_rows), self.cache_path)
                except (OSError, json.JSONDecodeError, UnicodeError, TypeError, ValueError):
                    pass
            return
        if not self.cache_path.is_file():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            logger.warning("向量缓存文件读取失败，已忽略并从空缓存启动: %s", self.cache_path)
            return
        if not isinstance(raw, dict):
            return
        entries = raw.get("entries") if isinstance(raw.get("entries"), dict) else raw
        if not isinstance(entries, dict):
            return
        for model_key, bucket in entries.items():
            if not isinstance(model_key, str) or not isinstance(bucket, dict):
                continue
            model_cache = self._cache.setdefault(model_key, {})
            for digest, vector in bucket.items():
                if isinstance(digest, str) and isinstance(vector, list) and vector:
                    model_cache[digest] = tuple(float(v) for v in vector)

    def _save_cache(self, new_entries: dict[str, tuple[float, ...]] | None = None) -> None:
        if self.cache_path is None:
            return
        if self._use_sqlite:
            if not new_entries:
                return
            conn = self._init_sqlite()
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings(model, digest, vec) VALUES (?,?,?)",
                [(self.model, digest, self._pack_vec(vec)) for digest, vec in new_entries.items()],
            )
            conn.commit()
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            m: {d: list(v) for d, v in bucket.items()}
            for m, bucket in self._cache.items()
        }
        payload = json.dumps(
            {"version": 1, "entries": serializable},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.cache_path.name}.",
            suffix=".tmp",
            dir=self.cache_path.parent,
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
            os.replace(temp_name, self.cache_path)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(temp_name)
            raise

    def _call_inner_with_retry(self, chunk: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                self.remote_calls += 1
                vectors = self._inner.embed_batch(chunk)
                if len(vectors) != len(chunk):
                    raise MemoryEmbeddingError("向量返回条数与输入批次不一致")
                validated = tuple(validate_vector(vec) for vec in vectors)
                if validated:
                    self.dimensions = len(validated[0])
                return validated
            except (MemoryEmbeddingError, httpx.HTTPError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self.retry_backoff_seconds * (attempt + 1)
                logger.warning(
                    "向量请求瞬时失败(第 %d/%d 次)，%.1fs 后重试: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    delay,
                    type(exc).__name__,
                )
                if delay > 0:
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def embed_batch(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        items = tuple(texts)
        if not items:
            return ()
        if any(not isinstance(text, str) or not text for text in items):
            raise MemoryEmbeddingError("向量输入必须全部为非空字符串")

        digests = [_text_sha256(text) for text in items]
        results: dict[str, tuple[float, ...]] = {}
        missing_pairs: list[tuple[str, str]] = []
        seen_missing: set[str] = set()

        with self._lock:
            model_bucket = self._cache.setdefault(self.model, {})
            if self._use_sqlite:
                to_check = list({d for d in digests if d not in model_bucket})
                if to_check:
                    conn = self._init_sqlite()
                    for start in range(0, len(to_check), 400):
                        chunk = to_check[start : start + 400]
                        marks = ",".join("?" for _ in chunk)
                        for d, blob in conn.execute(
                            f"SELECT digest, vec FROM embeddings WHERE model=? AND digest IN ({marks})",
                            (self.model, *chunk),
                        ).fetchall():
                            model_bucket[d] = self._unpack_vec(blob)
            for text, digest in zip(items, digests):
                cached = model_bucket.get(digest)
                if cached is not None:
                    self.cache_hits += 1
                    vec = cached if isinstance(cached, tuple) else validate_vector(cached)
                    self.dimensions = len(vec)
                    results[digest] = vec
                else:
                    self.cache_misses += 1
                    if digest not in seen_missing:
                        seen_missing.add(digest)
                        missing_pairs.append((digest, text))

        if missing_pairs:
            new_entries: dict[str, tuple[float, ...]] = {}
            for start in range(0, len(missing_pairs), self.batch_size):
                batch_slice = missing_pairs[start : start + self.batch_size]
                batch_vectors = self._call_inner_with_retry([text for _, text in batch_slice])
                for (digest, _), vec in zip(batch_slice, batch_vectors):
                    results[digest] = vec
                    new_entries[digest] = vec

            with self._lock:
                model_bucket = self._cache.setdefault(self.model, {})
                model_bucket.update(new_entries)
                self._save_cache(new_entries)

        return tuple(results[digest] for digest in digests)


class EvalOpenCodeLLM(DeepSeekModel):
    """指向 OpenCode Go 端点的 DeepSeekModel 兼容评测客户端，默认冻结 temperature=0 以确保评测可复现。"""

    name = "deepseek"

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EVAL_LLM_MODEL,
        base_url: str = DEFAULT_OPENCODE_BASE_URL,
        api_key: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        config: ModelConfig | None = None,
    ) -> None:
        AgentBaseModel.__init__(self)
        if not api_key.strip():
            raise ValueError("缺少评测模型 API Key")
        self.config = config or ModelConfig(
            openai_timeout_seconds=timeout_seconds,
            openai_max_retries=max_retries,
        )
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.client = OpenAI(
            api_key=api_key.strip(),
            base_url=self.base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
            default_headers=provider_headers(self.base_url),
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None, **kwargs):
        kwargs.setdefault("temperature", self.temperature)
        return super().chat(messages, tools=tools, **kwargs)


def build_eval_embedding(
    *,
    offline: bool = False,
    cache_path: Path | None = None,
    timeout_seconds: float = 30.0,
    model: str | None = None,
    base_url: str | None = None,
    batch_size: int = 8,
    max_retries: int = 2,
    disable_cache: bool = False,
) -> CachedEmbeddingService | OfflineDeterministicEmbedding:
    """构造评测用向量服务；offline=True 时零网络且不依赖磁盘缓存目录。"""
    if offline:
        offline_embedder = OfflineDeterministicEmbedding()
        if cache_path is not None and not disable_cache:
            return CachedEmbeddingService(
                offline_embedder,
                cache_path=cache_path,
                batch_size=offline_embedder.batch_size,
                max_retries=0,
            )
        return offline_embedder

    _load_project_env()
    resolved_base_url = (
        base_url
        or os.environ.get("MEMORY_EMBEDDING_BASE_URL", "")
        or DEFAULT_OPENCODE_BASE_URL
    ).strip()
    resolved_model = (
        model
        or os.environ.get("MEMORY_EMBEDDING_MODEL", "")
        or DEFAULT_EMBEDDING_MODEL
    ).strip()

    # 仅在临时内存字典内装配环境变量，绝不修改全局进程环境，也不打印或持久化密钥。
    env_override = dict(os.environ)
    env_override["MEMORY_EMBEDDING_BASE_URL"] = resolved_base_url
    env_override["MEMORY_EMBEDDING_MODEL"] = resolved_model
    if not env_override.get("MEMORY_EMBEDDING_API_KEY", "").strip():
        fallback_key = env_override.get("DEEPSEEK_API_KEY", "").strip()
        if fallback_key:
            env_override["MEMORY_EMBEDDING_API_KEY"] = fallback_key

    exp_config = MemoryExperienceConfig(
        embedding_batch_size=batch_size,
        embedding_timeout_seconds=timeout_seconds,
    )
    inner = build_embedding_from_env(
        config=exp_config,
        environ=env_override,
        timeout_seconds=timeout_seconds,
    )
    if inner is None:
        raise RuntimeError(
            "未配置向量服务凭据（MEMORY_EMBEDDING_API_KEY 或 DEEPSEEK_API_KEY），"
            "请配置后重试或使用 --offline 模式。"
        )
    effective_cache = None if disable_cache else (cache_path or DEFAULT_EMBEDDING_CACHE_PATH)
    return CachedEmbeddingService(
        inner,
        cache_path=effective_cache,
        batch_size=batch_size,
        max_retries=max_retries,
    )


def build_eval_llm(
    *,
    model_name: str = DEFAULT_EVAL_LLM_MODEL,
    base_url: str = DEFAULT_OPENCODE_BASE_URL,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
) -> EvalOpenCodeLLM:
    """构造指向 OpenCode Go 的 DeepSeekModel 兼容评测客户端（30s 超时 + 2 次重试）。"""
    _load_project_env()
    api_key = (
        os.environ.get("DEEPSEEK_API_KEY", "").strip()
        or os.environ.get("MEMORY_EMBEDDING_API_KEY", "").strip()
    )
    if not api_key:
        raise RuntimeError(
            "未配置主模型/裁判模型凭据（DEEPSEEK_API_KEY 或 MEMORY_EMBEDDING_API_KEY），"
            "请配置后重试或使用 --skip-llm / --offline 模式。"
        )
    return EvalOpenCodeLLM(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )
