"""action / permission 权限模式与规则数据契约。"""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from agent.types.config import PolicyConfig

PermissionMode = Literal["default", "acceptEdits", "plan", "dontAsk", "bypassPermissions"]
RuleEffect = Literal["allow", "deny"]
PermissionBehavior = Literal["allow", "ask", "deny"]
RuleSource = Literal["project", "local", "config"]
DecisionSource = Literal["rule", "mode", "policy", "approver"]

PERMISSION_MODES: tuple[PermissionMode, ...] = (
    "default",
    "acceptEdits",
    "plan",
    "dontAsk",
    "bypassPermissions",
)


class PermissionRuleItem(PolicyConfig):
    """单条已解析的权限规则。"""

    raw: str = Field(min_length=1)
    effect: RuleEffect
    tool: str = Field(min_length=1)
    specifier: str | None = None
    source: RuleSource = "config"


class PermissionConfig(PolicyConfig):
    """声明式权限配置；单层未指定 default_mode 时不覆盖下层。"""

    default_mode: PermissionMode | None = None
    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    additional_directories: tuple[str, ...] = ()
    permissions_file: str | None = None


class PermissionDecision(PolicyConfig):
    """单次工具调用的权限裁决结论。"""

    behavior: PermissionBehavior
    mode: PermissionMode
    source: DecisionSource
    matched_rule: PermissionRuleItem | None = None
    reason: str = ""
    suggested_rule: str | None = None

    def to_trace_dict(self) -> dict:
        """转为可序列化的事件与审计载荷。"""
        return {
            "mode": self.mode,
            "behavior": self.behavior,
            "source": self.source,
            "matched_rule": self.matched_rule.raw if self.matched_rule is not None else None,
            "rule_source": self.matched_rule.source if self.matched_rule is not None else None,
            "reason": self.reason,
            "suggested_rule": self.suggested_rule,
        }
