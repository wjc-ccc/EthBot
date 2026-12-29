"""Markdown 文档里的相对链接必须指向仓库内真实存在的路径。"""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SKIP_DIRS = {".git", ".venv", ".pytest_cache", "node_modules", "data"}
DOCS = tuple(
    sorted(
        p for p in ROOT.rglob("*.md")
        if not _SKIP_DIRS.intersection(p.relative_to(ROOT).parts)
    )
)
_LINK = re.compile(r"\]\(([^)#]+)\)")


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_markdown_relative_links_exist(path):
    text = path.read_text(encoding="utf-8")
    for target in _LINK.findall(text):
        target = target.strip()
        if "://" in target or target.startswith(("#", "mailto:")):
            continue
        assert (ROOT / target).exists(), f"{path.relative_to(ROOT)} 引用了不存在的路径: {target}"
