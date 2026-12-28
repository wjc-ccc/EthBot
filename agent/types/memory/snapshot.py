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


from agent.types.memory.pipeline import MemorySceneItem


## 所有类型的memory的核心字段 用于按照存在情况提取对应路径下的记忆
class MemorySnapshot(BaseModel):
    """Memory → Perception 的稳定 Interface；同一 Turn 内不可变。"""

    model_config = ConfigDict(frozen=True)

    scope: IdentityScope
    session_id: str
    built_at: float
    diagnostics: tuple[MemoryDiagnostic, ...] = ()
    documents: tuple[LoadedDocument, ...] = ()
    pinned_profiles: tuple[ExperienceEntry, ...] = ()
    pinned_preferences: tuple[ExperienceEntry, ...] = ()
    scene_entries: tuple[MemorySceneItem, ...] = ()
    experience_entries: tuple[ExperienceEntry, ...] = ()
    episode_entries: tuple[ExperienceEntry, ...] = ()
    inline_project_doc_max_chars: int = Field(default=1600, exclude=True)
    trace_steps: tuple[MemoryStep, ...] = Field(default=(), exclude=True)
    prompts: PromptConfig = Field(default_factory=PromptConfig, exclude=True)

    def document_sections(self):
        from pathlib import Path
        from agent.core.memory.memory_chunker import outline_markdown

        sections = []
        for document in self.documents:
            content = document.book.content
            if not content.strip():
                continue
            rendered_body = content
            # 超长项目知识文档改以结构化大纲注入，避免每轮全量灌注挤占上下文预算。
            if (
                document.book.layer is MemoryLayer.PROJECT
                and self.inline_project_doc_max_chars > 0
                and len(content) > self.inline_project_doc_max_chars
            ):
                rendered_body = outline_markdown(
                    content,
                    title=Path(document.book.path).name,
                    reference=document.reference,
                    max_chars=min(900, self.inline_project_doc_max_chars),
                )
            sections.append(
                (
                    document,
                    '<memory-layer layer="{}" source="{}">\n{}\n</memory-layer>'.format(
                        document.book.layer.value,
                        escape(document.source, quote=True),
                        _sanitize(rendered_body),
                    ),
                )
            )
        return tuple(sections)

    def render_pinned_profiles(self) -> str | None:
        from agent.core.memory.experience_rendering import persona_block
        if not self.pinned_profiles:
            return None
        return persona_block(
            [entry.render() for entry in self.pinned_profiles],
            note=self.prompts.memory_persona_note,
        )

    def render_pinned_preferences(self) -> str | None:
        from agent.core.memory.experience_rendering import preferences_block
        if not self.pinned_preferences:
            return None
        return preferences_block(
            [entry.render() for entry in self.pinned_preferences],
            note=self.prompts.memory_preferences_note,
        )

    def render_scenes(self) -> str | None:
        from agent.core.memory.experience_rendering import scenes_block
        if not self.scene_entries:
            return None
        return scenes_block(
            [scene.render() for scene in self.scene_entries],
            note=self.prompts.memory_scenes_note,
        )

    def render_manual(self) -> str:
        sections = [text for _, text in self.document_sections()]
        persona = self.render_pinned_profiles()
        if persona:
            sections.append(persona)
        pinned = self.render_pinned_preferences()
        if pinned:
            sections.append(pinned)
        scenes = self.render_scenes()
        if scenes:
            sections.append(scenes)
        prompt = "<memory-context>\n" + self.prompts.memory_context_note
        if sections:
            prompt += "\n\n" + "\n\n".join(sections)
        return prompt + "\n</memory-context>"

    def render_experience(self) -> str | None:
        from agent.core.memory.experience_rendering import (
            episodes_block,
            experience_block,
            facts_block,
        )
        if not self.experience_entries and not self.episode_entries:
            return None
        facts = [entry.render() for entry in self.experience_entries if entry.kind != "reusable_experience"]
        experiences = [entry.render() for entry in self.experience_entries if entry.kind == "reusable_experience"]
        episodes = [entry.render() for entry in self.episode_entries]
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
