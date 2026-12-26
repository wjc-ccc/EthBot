"""Action 权限裁决引擎与管理器（Mode + Allow/Deny 核心逻辑）。"""
from __future__ import annotations

import re
from collections.abc import Sequence

from agent.types.action.permission import (
    PermissionConfig,
    PermissionDecision,
    PermissionMode,
    PermissionRuleItem,
    RuleEffect,
    RuleSource,
)
from agent.types.action.policy import ToolPolicy

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_.*-]+$")


def parse_rule(raw: str, *, effect: RuleEffect, source: RuleSource = "config") -> PermissionRuleItem:
    """解析整工具级权限规则（ToolName 或 *）。"""
    if not isinstance(raw, str):
        raise ValueError("权限规则必须是字符串")
    text = raw.strip()
    if not text:
        raise ValueError("权限规则不能为空")
    if "(" in text or ")" in text:
        raise ValueError(f"当前阶段暂不支持带参数说明符的规则: {raw!r}")
    if not _TOOL_NAME_RE.fullmatch(text):
        raise ValueError(f"权限规则工具名不合法: {raw!r}")
    return PermissionRuleItem(raw=text, effect=effect, tool=text.lower(), specifier=None, source=source)


def _needs_approval(policy: ToolPolicy) -> bool:
    """判断工具调用在无显式规则时是否需要审批。"""
    return (
        policy.requires_approval
        or policy.risk in {"high", "critical"}
        or policy.category in {"edit", "shell"}
    )


class PermissionEngine:
    """无状态权限裁决引擎，严格执行 deny -> plan -> allow -> mode 优先级。"""

    def evaluate(
        self,
        request,
        policy: ToolPolicy,
        invocation,
        *,
        mode: PermissionMode,
        allow_rules: Sequence[PermissionRuleItem],
        deny_rules: Sequence[PermissionRuleItem],
    ) -> PermissionDecision:
        tool_name = str(request.name or "").strip().lower()

        # Step 1: 显式 deny 规则永远最高优先级，即使 bypassPermissions 也不绕过。
        denied = self._match_tool_rules(tool_name, deny_rules)
        if denied is not None:
            return PermissionDecision(
                behavior="deny",
                mode=mode,
                source="rule",
                matched_rule=denied,
                reason=f"命中拒绝规则 {denied.raw}",
            )

        # Step 2: plan 模式下拦截所有写操作，避免日常 allow 规则击穿只读规划态。
        if mode == "plan" and policy.effect == "write":
            return PermissionDecision(
                behavior="deny",
                mode=mode,
                source="mode",
                reason="plan 模式仅允许只读操作",
            )

        # Step 3: 显式 allow 规则。
        allowed = self._match_tool_rules(tool_name, allow_rules)
        if allowed is not None:
            return PermissionDecision(
                behavior="allow",
                mode=mode,
                source="rule",
                matched_rule=allowed,
                reason=f"命中允许规则 {allowed.raw}",
            )

        # Step 4: 按 5 种权限模式执行默认兜底。
        return self._fallback_by_mode(tool_name, policy, mode)

    @staticmethod
    def _match_tool_rules(tool_name: str, rules: Sequence[PermissionRuleItem]) -> PermissionRuleItem | None:
        for rule in rules:
            if rule.tool == "*" or rule.tool == tool_name:
                return rule
        return None

    @staticmethod
    def _fallback_by_mode(tool_name: str, policy: ToolPolicy, mode: PermissionMode) -> PermissionDecision:
        needs_approval = _needs_approval(policy)
        if mode == "bypassPermissions":
            return PermissionDecision(
                behavior="allow",
                mode=mode,
                source="mode",
                reason="bypassPermissions 模式放行",
            )
        if mode == "plan":
            if needs_approval:
                return PermissionDecision(
                    behavior="ask",
                    mode=mode,
                    source="policy",
                    reason="高风险或需审批操作需要确认",
                    suggested_rule=tool_name,
                )
            return PermissionDecision(
                behavior="allow",
                mode=mode,
                source="mode",
                reason="plan 模式放行只读操作",
            )
        if mode == "acceptEdits":
            if policy.category == "edit" and policy.risk not in {"high", "critical"}:
                return PermissionDecision(
                    behavior="allow",
                    mode=mode,
                    source="mode",
                    reason="acceptEdits 模式放行文件编辑",
                )
            if not needs_approval:
                return PermissionDecision(
                    behavior="allow",
                    mode=mode,
                    source="mode",
                    reason="默认放行免审批操作",
                )
            return PermissionDecision(
                behavior="ask",
                mode=mode,
                source="mode",
                reason="acceptEdits 模式下该操作需要审批",
                suggested_rule=tool_name,
            )
        if mode == "default":
            if not needs_approval:
                return PermissionDecision(
                    behavior="allow",
                    mode=mode,
                    source="mode",
                    reason="默认放行免审批操作",
                )
            return PermissionDecision(
                behavior="ask",
                mode=mode,
                source="mode",
                reason="default 模式下该操作需要审批",
                suggested_rule=tool_name,
            )
        # dontAsk 模式：除默认免审批与显式 allow 外一律直接拒绝，不挂起等待。
        if not needs_approval:
            return PermissionDecision(
                behavior="allow",
                mode=mode,
                source="mode",
                reason="默认放行免审批操作",
            )
        return PermissionDecision(
            behavior="deny",
            mode=mode,
            source="mode",
            reason="dontAsk 模式下拒绝未授权操作",
            suggested_rule=tool_name,
        )


class PermissionManager:
    """管理生效权限模式与规则集合，驱动 PermissionEngine 完成裁决。"""

    def __init__(self, config: PermissionConfig | None = None):
        effective = config or PermissionConfig()
        self._mode: PermissionMode = effective.default_mode or "default"
        self._deny_rules: tuple[PermissionRuleItem, ...] = tuple(
            parse_rule(raw, effect="deny", source="config") for raw in effective.deny
        )
        self._allow_rules: tuple[PermissionRuleItem, ...] = tuple(
            parse_rule(raw, effect="allow", source="config") for raw in effective.allow
        )
        self._engine = PermissionEngine()

    @property
    def mode(self) -> PermissionMode:
        return self._mode

    @property
    def allow_rules(self) -> tuple[PermissionRuleItem, ...]:
        return self._allow_rules

    @property
    def deny_rules(self) -> tuple[PermissionRuleItem, ...]:
        return self._deny_rules

    def evaluate(self, request, policy: ToolPolicy, invocation) -> PermissionDecision:
        return self._engine.evaluate(
            request,
            policy,
            invocation,
            mode=self._mode,
            allow_rules=self._allow_rules,
            deny_rules=self._deny_rules,
        )
