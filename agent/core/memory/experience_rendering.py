"""召回与冻结使用同一段完整卡片文本和围栏预算。"""
import re

from agent.types.prompt import PromptConfig

_FENCE_TAGS = (
    "memory-context",
    "memory-layer",
    "memory-persona",
    "memory-preferences",
    "memory-scenes",
    "memory-facts",
    "memory-experiences",
    "memory-episodes",
)


def sanitize_memory_tags(text: str) -> str:
    for tag in _FENCE_TAGS:
        text = re.sub(rf"</{tag}\s*>", f"&lt;/{tag}&gt;", text, flags=re.IGNORECASE)
        text = re.sub(rf"<{tag}(?=[\s>/]|$)", f"&lt;{tag}", text, flags=re.IGNORECASE)
    return text


def experience_entry(reference: str, reason: str, content: str) -> str:
    content = sanitize_memory_tags(content)
    return f"[{reference}; {reason}]\n{content}"


def persona_block(entries, *, note=None) -> str:
    note = PromptConfig().memory_persona_note if note is None else note
    return "<memory-persona>\n" + note + "\n" + "\n\n".join(entries) + "\n</memory-persona>"


def preferences_block(entries, *, note=None) -> str:
    note = PromptConfig().memory_preferences_note if note is None else note
    return "<memory-preferences>\n" + note + "\n" + "\n\n".join(entries) + "\n</memory-preferences>"


def scenes_block(entries, *, note=None) -> str:
    note = PromptConfig().memory_scenes_note if note is None else note
    sanitized = [sanitize_memory_tags(entry) for entry in entries]
    return "<memory-scenes>\n" + note + "\n" + "\n".join(sanitized) + "\n</memory-scenes>"


def facts_block(entries, *, note=None) -> str:
    note = PromptConfig().memory_facts_note if note is None else note
    return "<memory-facts>\n" + note + "\n" + "\n\n".join(entries) + "\n</memory-facts>"


def experience_block(entries, *, note=None) -> str:
    note = PromptConfig().memory_experience_note if note is None else note
    return "<memory-experiences>\n" + note + "\n" + "\n\n".join(entries) + "\n</memory-experiences>"


def episodes_block(entries, *, note=None) -> str:
    note = PromptConfig().memory_episodes_note if note is None else note
    return "<memory-episodes>\n" + note + "\n" + "\n\n".join(entries) + "\n</memory-episodes>"


def experience_content(values) -> str:
    """经验正文从唯一的结构化正文生成。"""
    return "\n".join(
        f"{label}：{values[name]}"
        for label, name in (
            ("条件", "applicability"),
            ("动作", "action"),
            ("结果", "outcome"),
            ("限制", "limitations"),
        )
    )


def card_text(card) -> str:
    return (
        experience_content(card.payload)
        if card.kind.value == "reusable_experience"
        else card.payload["content"]
    )


def card_references(card) -> tuple[str, ...]:
    return tuple(
        ("tool" if ref.source_type == "tool_call" else ref.source_type)
        + ":"
        + ref.source_id
        for ref in card.source_refs
    )


def card_maturity(card, prior=None) -> float:
    from agent.types.memory.experience import MemoryExperienceConfig
    prior = MemoryExperienceConfig().maturity_prior if prior is None else prior
    return (card.helpful_count - card.harmful_count) / (
        card.helpful_count + card.harmful_count + prior
    )
