"""
项目日志包：保留标准库 logging API，并提供 setup_logging / get_logger。

入口文件：
    from logging.loggingTool import setup_logging
    setup_logging()

业务文件：
    import logging
    logger = logging.getLogger(__name__)
"""
import importlib.util
import sysconfig
from pathlib import Path

from .loggingTool import get_logger, setup_logging


def _load_stdlib_logging():
    """从标准库路径直接加载 logging，避免与当前包名冲突。"""
    path = Path(sysconfig.get_path("stdlib")) / "logging" / "__init__.py"
    spec = importlib.util.spec_from_file_location("_stdlib_logging", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_stdlib_logging = _load_stdlib_logging()

for _name in dir(_stdlib_logging):
    if _name.startswith("_"):
        continue
    if _name not in ("setup_logging", "get_logger"):
        globals()[_name] = getattr(_stdlib_logging, _name)

__all__ = ["setup_logging", "get_logger", *getattr(_stdlib_logging, "__all__", [])]
