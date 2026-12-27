"""action / policy 数据契约。"""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToolPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    when_to_use: str = Field(min_length=1)
    when_not_to_use: str = Field(min_length=1)
    effect: Literal["read", "write"] = "read"
    category: Literal["read", "edit", "shell", "domain"] = "read"
    risk: Literal["low", "medium", "high", "critical"] = "low"
    permission: Literal["any", "user", "owner", "admin"] = "any"
    max_calls_per_turn: int = Field(default=8, ge=1)
    timeout_s: float = Field(default=30, gt=0)
    requires_approval: bool = False
    deferred_commit: bool = False
    target_fields: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _default_category_from_effect(cls, values):
        """未显式指定 category 时，写操作默认归入 domain，读操作归入 read。"""
        if isinstance(values, dict) and values.get("category") is None:
            effect = values.get("effect", "read")
            return {**values, "category": "domain" if effect == "write" else "read"}
        return values
