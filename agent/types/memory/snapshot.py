"""单个 Turn 使用的不可变 Memory 快照。"""
from __future__ import annotations
from html import escape
from pydantic import BaseModel, ConfigDict, Field
from agent.types.memory.trace import MemoryStep
from agent.types.memory.layers import MemoryLayer
from agent.types.memory.scope import IdentityScope
from agent.types.perception.snapshot import ContextBlock
from agent.types.prompt import PromptConfig


# 职责：携带文档正文、经验召回、来源版本和非致命诊断，并自己渲染成上下文块。
# 边界：不读取文件，也不决定上下文优先级；render 只读快照字段。
# 关联：MemoryContextLoader 创建快照，PerceptionBuilder 调用 render。

def _sanitize(text: str) -> str:
    from agent.core.memory.experience_rendering import sanitize_memory_tags
    return sanitize_memory_tags(text)


class MemoryDiagnostic(BaseModel):
    """冻结过程中产生的非致命诊断，不参与上下文决策。"""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str = ""


class ExperienceEntry(BaseModel):
    """选入本轮注入段的一条命中；没有卡片版本的命中也会渲染。"""

    model_config = ConfigDict(frozen=True)

    reference: str
    match_reason: str
    content: str
    kind: str
    card_id: str | None = None
    revision: int | None = None

    def render(self) -> str:
        from agent.core.memory.experience_rendering import experience_entry
        return experience_entry(self.reference, self.match_reason, self.content)


## 转化为markdown快照
class MarkdownBookSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    layer: MemoryLayer
    type: str
    scope: IdentityScope
    content: str
    content_hash: str


class LoadedDocument(BaseModel):
    """本轮已加载的一份手册及其注入来源名。"""

    model_config = ConfigDict(frozen=True)

    source: str
    book: MarkdownBookSnapshot
    reference: str | None = None


## 所有类型的memory的核心字段 用于按照存在情况提取对应路径下的记忆
class MemorySnapshot(BaseModel):
    """Memory → Perception 的稳定 Interface；同一 Turn 内不可变。"""

    model_config = ConfigDict(frozen=True)

    scope: IdentityScope
    session_id: str
    built_at: float
    diagnostics: tuple[MemoryDiagnostic, ...] = ()
    documents: tuple[LoadedDocument, ...] = ()
    pinned_preferences: tuple[ExperienceEntry, ...] = ()
    digest: str | None = None
    experience_entries: tuple[ExperienceEntry, ...] = ()
    trace_steps: tuple[MemoryStep, ...] = Field(default=(), exclude=True)
    prompts: PromptConfig = Field(default_factory=PromptConfig, exclude=True)

    def document_sections(self):
        return tuple((document, '<memory-layer layer="{}" source="{}">\n{}\n</memory-layer>'.format(
            document.book.layer.value, escape(document.source, quote=True), _sanitize(document.book.content)))
            for document in self.documents if document.book.content.strip())

    def render_pinned_preferences(self) -> str | None:
        from agent.core.memory.experience_rendering import preferences_block
        if not self.pinned_preferences:
            return None
        return preferences_block(
            [entry.render() for entry in self.pinned_preferences],
            note=self.prompts.memory_preferences_note,
        )

    def render_digest(self) -> str | None:
        from agent.core.memory.experience_rendering import digest_block
        if not self.digest or not self.digest.strip():
            return None
        return digest_block(self.digest.strip(), note=self.prompts.memory_digest_note)

    def render_manual(self) -> str:
        sections = [text for _, text in self.document_sections()]
        pinned = self.render_pinned_preferences()
        if pinned:
            sections.append(pinned)
        digest_section = self.render_digest()
        if digest_section:
            sections.append(digest_section)
        prompt = "<memory-context>\n" + self.prompts.memory_context_note
        if pinned or digest_section:
            prompt += (
                "\n[Personalization Principle: "
                "(1) When the user shares a personal update or experience connected to remembered "
                "facts or prior experiences, naturally reference that remembered personal context "
                "rather than replying generically. "
                "(2) When referencing preference evolution, stay concise and faithful to exact "
                "initial-to-latest attitudes and reasons.]"
            )
        if sections:
            prompt += "\n\n" + "\n\n".join(sections)
        return prompt + "\n</memory-context>"

    def render_experience(self) -> str | None:
        from agent.core.memory.experience_rendering import episodes_block, experience_block, facts_block
        if not self.experience_entries:
            return None
        facts = [
            entry.render()
            for entry in self.experience_entries
            if entry.kind not in {"reusable_experience", "episode"}
        ]
        experiences = [
            entry.render()
            for entry in self.experience_entries
            if entry.kind == "reusable_experience"
        ]
        episodes = [
            entry.render()
            for entry in self.experience_entries
            if entry.kind == "episode"
        ]
        blocks = []
        if facts:
            blocks.append(facts_block(facts, note=self.prompts.memory_facts_note))
        if experiences:
            blocks.append(experience_block(experiences, note=self.prompts.memory_experience_note))
        if episodes:
            blocks.append(episodes_block(episodes, note=self.prompts.memory_episodes_note))
        return "\n\n".join(blocks) if blocks else None

    def render(self) -> tuple[ContextBlock, ...]:
        """手册作为固定上下文；轮次经验由 Loop 写入带来源标记的会话消息。"""
        return (ContextBlock(kind="memory_manual", content=self.render_manual()),)
