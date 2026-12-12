"""读操作各用独立只读连接。写操作串行复用一个连接，每次单独提交。"""
from __future__ import annotations

from agent.types.storage import StorageConfig
import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path


def _py_casefold(value) -> str:
    return "" if value is None else str(value).casefold()


def connect(db_path: str | Path, *, config: StorageConfig | None = None) -> sqlite3.Connection:
    config = config or StorageConfig()
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=config.timeout_seconds, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.create_function("py_casefold", 1, _py_casefold)
    return conn


class Database:
    """写锁覆盖整个事务，包括提交或回滚。"""

    def __init__(self, path: str | Path, *, config: StorageConfig | None = None):
        self.config = config or StorageConfig()
        self.path = Path(path).resolve()
        self._write_lock = threading.RLock()
        self._writer = None

    @contextmanager
    def read(self):
        uri = self.path.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=self.config.timeout_seconds)) as conn:
            conn.create_function("py_casefold", 1, _py_casefold)
            yield conn

    @contextmanager
    def write(self):
        with self._write_lock:
            if self._writer is None:
                self._writer = connect(self.path, config=self.config)
            conn = self._writer
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def close(self):
        with self._write_lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
