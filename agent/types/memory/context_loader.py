"""Module policy defaults; values are validated and immutable."""
from __future__ import annotations
from dataclasses import dataclass
from agent.types.config import positive_int as _positive_int, finite_number




@dataclass(frozen=True)
class MemoryContextConfig:
    """每轮注入模型的 L3 画像/偏好、L2 场景索引、L1 卡片与 L0 协同对话片段上限。"""

    directory: str = "memory"
    experience_limit: int = 8
    recall_max_chars: int = 3200
    pinned_profile_limit: int = 10
    pinned_profile_max_chars: int = 1500
    pinned_preference_limit: int = 14
    pinned_preference_max_chars: int = 1800
    scene_index_limit: int = 10
    scene_index_max_chars: int = 800
    episode_limit: int = 5
    episode_max_chars: int = 3400
    inline_project_doc_max_chars: int = 1600
    project_filenames: tuple[str, ...] = ("project.md", "AGENTS.md", "CLAUDE.md")
    policy_filenames: tuple[str, ...] = ("POLICY.md",)

    def __post_init__(self) -> None:
        _positive_int("experience_limit", self.experience_limit, minimum=0)
        _positive_int("recall_max_chars", self.recall_max_chars, minimum=0)
        _positive_int("pinned_profile_limit", self.pinned_profile_limit, minimum=0)
        _positive_int("pinned_profile_max_chars", self.pinned_profile_max_chars, minimum=0)
        _positive_int("pinned_preference_limit", self.pinned_preference_limit, minimum=0)
        _positive_int("pinned_preference_max_chars", self.pinned_preference_max_chars, minimum=0)
        _positive_int("scene_index_limit", self.scene_index_limit, minimum=0)
        _positive_int("scene_index_max_chars", self.scene_index_max_chars, minimum=0)
        _positive_int("episode_limit", self.episode_limit, minimum=0)
        _positive_int("episode_max_chars", self.episode_max_chars, minimum=0)
        _positive_int("inline_project_doc_max_chars", self.inline_project_doc_max_chars, minimum=0)
