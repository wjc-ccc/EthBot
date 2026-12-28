"""Module policy defaults; values are validated and immutable."""
from __future__ import annotations
from dataclasses import dataclass
from agent.types.config import positive_int as _positive_int, finite_number




@dataclass(frozen=True)
class MemoryContextConfig:
    """每轮注入模型的常驻偏好与按需卡片条数上限。"""

    directory: str = "memory"
    experience_limit: int = 10
    pinned_preference_limit: int = 8
    pinned_preference_max_chars: int = 1200
    episode_limit: int = 8
    episode_max_chars: int = 4000
    project_filenames: tuple[str, ...] = ("project.md", "AGENTS.md", "CLAUDE.md")
    policy_filenames: tuple[str, ...] = ("POLICY.md",)

    def __post_init__(self) -> None:
        _positive_int("experience_limit", self.experience_limit, minimum=0)
        _positive_int("pinned_preference_limit", self.pinned_preference_limit, minimum=0)
        _positive_int("pinned_preference_max_chars", self.pinned_preference_max_chars, minimum=0)
        _positive_int("episode_limit", self.episode_limit, minimum=0)
        _positive_int("episode_max_chars", self.episode_max_chars, minimum=0)
