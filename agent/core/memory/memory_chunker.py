"""L0/L1 结构化切片与超长文档大纲生成器。

职责：
1. 按 Markdown 标题层级切分文档，原子化保留问答对（Q/A）、Markdown 表格与围栏代码块，避免拆散答案；
2. 为 L0 对话与工具输出提供按行边界带重叠的切片，并保留精准原始字符偏移（offset）；
3. 为超长项目知识文档生成紧凑大纲索引（对标 TencentDB Agent Memory Wiki 索引思路），按需工具下钻。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from agent.types.memory.items import UserMemoryItem
from agent.types.memory.pipeline import MemoryChunkItem

CHUNK_VERSION = "memory-chunk-v1"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*```")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")


@dataclass(frozen=True)
class _MarkdownSection:
    heading_path: tuple[str, ...]
    start_offset: int
    end_offset: int
    raw_text: str


def _split_markdown_sections(content: str) -> list[_MarkdownSection]:
    """按标题层级扫描 Markdown 文档，忽略围栏代码块内部的 `#` 注释行。"""
    if not content:
        return []
    lines = content.splitlines(keepends=True)
    sections: list[_MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    in_fence = False

    cur_start = 0
    cur_lines: list[str] = []
    cur_path: tuple[str, ...] = ()
    pos = 0

    for line in lines:
        stripped = line.rstrip("\r\n")
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            cur_lines.append(line)
            pos += len(line)
            continue

        heading_match = None if in_fence else _HEADING_RE.match(stripped)
        if heading_match:
            if cur_lines and "".join(cur_lines).strip():
                sections.append(
                    _MarkdownSection(
                        heading_path=cur_path,
                        start_offset=cur_start,
                        end_offset=pos,
                        raw_text="".join(cur_lines),
                    )
                )
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            cur_path = tuple(item[1] for item in heading_stack)
            cur_start = pos
            cur_lines = [line]
        else:
            cur_lines.append(line)
        pos += len(line)

    if cur_lines and "".join(cur_lines).strip():
        sections.append(
            _MarkdownSection(
                heading_path=cur_path,
                start_offset=cur_start,
                end_offset=pos,
                raw_text="".join(cur_lines),
            )
        )
    return sections


def _split_atomic_blocks(section_text: str, base_offset: int) -> list[tuple[int, str]]:
    """将单个标题小节拆为原子块：围栏代码块与 Markdown 表格绝不拆散。"""
    lines = section_text.splitlines(keepends=True)
    blocks: list[tuple[int, str]] = []
    in_fence = False
    in_table = False
    buf: list[str] = []
    buf_start = base_offset
    pos = base_offset

    def flush():
        nonlocal buf
        if buf:
            text = "".join(buf)
            if text.strip():
                blocks.append((buf_start, text))
            buf = []

    for line in lines:
        stripped = line.rstrip("\r\n")
        if _FENCE_RE.match(stripped):
            if not in_fence:
                if in_table:
                    flush()
                    in_table = False
                if not buf:
                    buf_start = pos
                buf.append(line)
                in_fence = True
            else:
                buf.append(line)
                in_fence = False
                flush()
            pos += len(line)
            continue

        if in_fence:
            buf.append(line)
            pos += len(line)
            continue

        if _TABLE_ROW_RE.match(stripped):
            if not in_table:
                if buf:
                    flush()
                buf_start = pos
                in_table = True
            buf.append(line)
            pos += len(line)
            continue

        if in_table:
            flush()
            in_table = False

        if not stripped.strip():
            if buf:
                buf.append(line)
                flush()
            pos += len(line)
            continue

        if not buf:
            buf_start = pos
        buf.append(line)
        pos += len(line)

    flush()
    return blocks


def _has_balanced_fences(text: str) -> bool:
    fence_lines = sum(1 for line in text.splitlines() if _FENCE_RE.match(line))
    return fence_lines % 2 == 0


def outline_markdown(
    content: str,
    *,
    title: str = "",
    reference: str | None = None,
    max_chars: int = 800,
) -> str:
    """将超长 Markdown 文档浓缩为结构化章节目录，供模型按需调用 memory_search / memory_read 下钻。"""
    sections = _split_markdown_sections(content)
    header_parts = [f"文档索引：{title}" if title else "文档索引"]
    if reference:
        header_parts.append(f"引用：{reference}")
    header_parts.append(f"全文长度：{len(content)} 字（按需用 memory_search / memory_read 读取章节原文）")
    lines = [" | ".join(header_parts)]

    for idx, section in enumerate(sections, start=1):
        if section.heading_path:
            label = " > ".join(section.heading_path)
        else:
            first_line = next((ln.strip() for ln in section.raw_text.splitlines() if ln.strip()), "")
            label = first_line[:60] or f"段落 {idx}"
        entry = f"- [{idx}] {label}（offset={section.start_offset}, len={len(section.raw_text)}）"
        trial = "\n".join((*lines, entry))
        if max_chars > 0 and len(trial) > max_chars:
            lines.append("...（其余章节可通过 memory_search 检索定位）")
            break
        lines.append(entry)
    return "\n".join(lines)


class MemoryChunker:
    """L0 文档/历史/工具输出与 L1 原子卡片的统一结构化切分器。"""

    version = CHUNK_VERSION

    def __init__(self, *, max_chars: int = 700, overlap_chars: int = 100) -> None:
        self.max_chars = max(120, int(max_chars))
        self.overlap_chars = max(0, min(int(overlap_chars), self.max_chars // 2))

    def chunk_card(self, card: UserMemoryItem) -> MemoryChunkItem:
        """L1/L3 记忆卡片保持单块原子完整，不拆散条件、动作与结论。"""
        from agent.core.prompt.renderers import render_card

        text = render_card(card)
        subject = card.payload.get("subject") or ""
        heading_path = tuple(part for part in (card.kind.value, subject) if part)
        return MemoryChunkItem(
            chunk_id=f"chunk:card:{card.card_id}:0",
            source_ref=f"card:{card.card_id}",
            source_type="card",
            chunk_index=0,
            heading_path=heading_path,
            content=text,
            offset=0,
            length=len(text),
            format_intact=True,
            metadata={"kind": card.kind.value, "subject": subject, "revision": card.revision},
        )

    def chunk_markdown(
        self,
        source_ref: str,
        content: str,
        *,
        title: str = "",
    ) -> tuple[MemoryChunkItem, ...]:
        """按 Markdown 标题层级与问答/表格/代码块原子边界切分文档。"""
        if not content or not content.strip():
            return ()

        sections = _split_markdown_sections(content)
        if not sections:
            return self.chunk_text(source_ref, "document", content)

        # 允许单个含代码块或表格的问答小节略微超出 max_chars，绝不拦腰截断代码块或表格。
        atomic_cap = int(self.max_chars * 1.8)
        chunks: list[MemoryChunkItem] = []

        for section in sections:
            section_text = section.raw_text.strip()
            if not section_text:
                continue
            prefix = f"[{' > '.join(section.heading_path)}]\n" if section.heading_path else ""

            if len(section_text) <= atomic_cap:
                body = section_text if section_text.startswith("#") else prefix + section_text
                chunks.append(
                    MemoryChunkItem(
                        chunk_id=f"chunk:{source_ref}:{len(chunks)}",
                        source_ref=source_ref,
                        source_type="document",
                        chunk_index=len(chunks),
                        heading_path=section.heading_path,
                        content=body,
                        offset=section.start_offset,
                        length=section.end_offset - section.start_offset,
                        format_intact=_has_balanced_fences(body),
                        metadata={"title": title},
                    )
                )
                continue

            # 仅对确实过长的多段落小节按原子块聚合切分，保留上级标题上下文。
            atomic_blocks = _split_atomic_blocks(section.raw_text, section.start_offset)
            acc_blocks: list[tuple[int, str]] = []
            acc_len = 0

            def emit(blocks_to_emit: list[tuple[int, str]]) -> None:
                if not blocks_to_emit:
                    return
                start_off = blocks_to_emit[0][0]
                joined = "".join(text for _, text in blocks_to_emit).strip()
                if not joined:
                    return
                body = joined if joined.startswith("#") else prefix + joined
                last_off, last_text = blocks_to_emit[-1]
                chunks.append(
                    MemoryChunkItem(
                        chunk_id=f"chunk:{source_ref}:{len(chunks)}",
                        source_ref=source_ref,
                        source_type="document",
                        chunk_index=len(chunks),
                        heading_path=section.heading_path,
                        content=body,
                        offset=start_off,
                        length=max(len(joined), (last_off + len(last_text)) - start_off),
                        format_intact=_has_balanced_fences(body),
                        metadata={"title": title},
                    )
                )

            for blk_off, blk_text in atomic_blocks:
                if acc_blocks and acc_len + len(blk_text) > self.max_chars:
                    emit(acc_blocks)
                    acc_blocks = []
                    acc_len = 0
                acc_blocks.append((blk_off, blk_text))
                acc_len += len(blk_text)
            emit(acc_blocks)

        return tuple(chunks)

    def chunk_text(
        self,
        source_ref: str,
        source_type: str,
        content: str,
        *,
        heading_path: tuple[str, ...] = (),
        metadata: dict | None = None,
    ) -> tuple[MemoryChunkItem, ...]:
        """为 L0 对话原文或工具输出按行边界切分，保留错误码与关键指标完整。"""
        if not content or not content.strip():
            return ()
        resolved_type = source_type if source_type in {"card", "document", "message", "tool"} else "document"
        if len(content) <= self.max_chars:
            return (
                MemoryChunkItem(
                    chunk_id=f"chunk:{source_ref}:0",
                    source_ref=source_ref,
                    source_type=resolved_type,
                    chunk_index=0,
                    heading_path=heading_path,
                    content=content.strip(),
                    offset=0,
                    length=len(content),
                    format_intact=_has_balanced_fences(content),
                    metadata=dict(metadata or {}),
                ),
            )

        chunks: list[MemoryChunkItem] = []
        offset = 0
        total = len(content)
        while offset < total:
            end = min(total, offset + self.max_chars)
            if end < total:
                newline_pos = content.rfind("\n", offset + self.max_chars // 2, end)
                if newline_pos > offset:
                    end = newline_pos + 1
            piece = content[offset:end].strip()
            if piece:
                chunks.append(
                    MemoryChunkItem(
                        chunk_id=f"chunk:{source_ref}:{len(chunks)}",
                        source_ref=source_ref,
                        source_type=resolved_type,
                        chunk_index=len(chunks),
                        heading_path=heading_path,
                        content=piece,
                        offset=offset,
                        length=end - offset,
                        format_intact=_has_balanced_fences(piece),
                        metadata=dict(metadata or {}),
                    )
                )
            if end >= total:
                break
            offset = max(offset + 1, end - self.overlap_chars)
        return tuple(chunks)
