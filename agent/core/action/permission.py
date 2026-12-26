"""Action 权限裁决引擎与管理器（Mode + Allow/Deny 核心逻辑）。"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from agent.core.action.rules import PATH_TOOLS, BashMatcher, PathMatcher, TargetMatcher, parse_rule
from agent.core.tools.local_support import cwd_for
from agent.types.action.permission import (
    PermissionConfig,
    PermissionDecision,
    PermissionMode,
    PermissionRuleItem,
)
from agent.types.action.policy import ToolPolicy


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
        workspace_root: Path | None = None,
        session_cwd: Path | None = None,
        additional_directories: Sequence[Path] = (),
    ) -> PermissionDecision:
        tool_name = str(request.name or "").strip().lower()
        args = request.arguments if isinstance(request.arguments, dict) else {}
        effective_cwd = (session_cwd or Path.cwd()).resolve(strict=False)
        effective_workspace = (workspace_root or effective_cwd).resolve(strict=False)

        # Step 1: 显式 deny 规则永远最高优先级，即使 bypassPermissions 也不绕过。
        denied = self._match_rules(
            tool_name,
            args,
            policy,
            deny_rules,
            workspace_root=effective_workspace,
            session_cwd=effective_cwd,
            require_all_subcommands=False,
        )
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
        allowed = self._match_rules(
            tool_name,
            args,
            policy,
            allow_rules,
            workspace_root=effective_workspace,
            session_cwd=effective_cwd,
            require_all_subcommands=True,
        )
        if allowed is not None:
            return PermissionDecision(
                behavior="allow",
                mode=mode,
                source="rule",
                matched_rule=allowed,
                reason=f"命中允许规则 {allowed.raw}",
            )

        # Step 4: 按 5 种权限模式执行默认兜底。
        return self._fallback_by_mode(
            tool_name,
            args,
            policy,
            mode,
            workspace_root=effective_workspace,
            session_cwd=effective_cwd,
            additional_directories=additional_directories,
        )

    @staticmethod
    def _match_rules(
        tool_name: str,
        args: dict,
        policy: ToolPolicy,
        rules: Sequence[PermissionRuleItem],
        *,
        workspace_root: Path,
        session_cwd: Path,
        require_all_subcommands: bool,
    ) -> PermissionRuleItem | None:
        applicable = [rule for rule in rules if rule.tool == "*" or rule.tool == tool_name]
        if not applicable:
            return None

        if tool_name == "bash":
            command = args.get("command") if isinstance(args.get("command"), str) else ""
            return BashMatcher.matches_rules(
                command,
                applicable,
                require_all_subcommands=require_all_subcommands,
            )

        target_path = (
            PathMatcher.extract_path(tool_name, args, session_cwd=session_cwd)
            if tool_name in PATH_TOOLS
            else None
        )
        targets = TargetMatcher.extract_targets(args, policy) if tool_name not in PATH_TOOLS else ()

        for rule in applicable:
            if rule.specifier is None:
                return rule
            if tool_name in PATH_TOOLS:
                if PathMatcher.matches_specifier(
                    target_path,
                    rule.specifier,
                    workspace_root=workspace_root,
                    session_cwd=session_cwd,
                ):
                    return rule
            else:
                if TargetMatcher.matches_specifier(targets, rule.specifier):
                    return rule
        return None

    @staticmethod
    def _suggest_rule(
        tool_name: str,
        args: dict,
        policy: ToolPolicy,
        *,
        workspace_root: Path,
        session_cwd: Path,
    ) -> str:
        if tool_name == "bash":
            command = args.get("command") if isinstance(args.get("command"), str) else ""
            return BashMatcher.suggest_rule(command)
        if tool_name in PATH_TOOLS:
            target_path = PathMatcher.extract_path(tool_name, args, session_cwd=session_cwd)
            return PathMatcher.suggest_rule(tool_name, target_path, workspace_root=workspace_root)
        targets = TargetMatcher.extract_targets(args, policy)
        return TargetMatcher.suggest_rule(tool_name, targets)

    @classmethod
    def _fallback_by_mode(
        cls,
        tool_name: str,
        args: dict,
        policy: ToolPolicy,
        mode: PermissionMode,
        *,
        workspace_root: Path,
        session_cwd: Path,
        additional_directories: Sequence[Path],
    ) -> PermissionDecision:
        needs_approval = _needs_approval(policy)
        suggested = cls._suggest_rule(
            tool_name,
            args,
            policy,
            workspace_root=workspace_root,
            session_cwd=session_cwd,
        )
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
                    suggested_rule=suggested,
                )
            return PermissionDecision(
                behavior="allow",
                mode=mode,
                source="mode",
                reason="plan 模式放行只读操作",
            )
        if mode == "acceptEdits":
            if policy.category == "edit" and policy.risk not in {"high", "critical"}:
                target_path = (
                    PathMatcher.extract_path(tool_name, args, session_cwd=session_cwd)
                    if tool_name in PATH_TOOLS
                    else None
                )
                allowed_dirs = (workspace_root, session_cwd, *additional_directories)
                if target_path is None or PathMatcher.is_within_allowed_dirs(target_path, allowed_dirs):
                    return PermissionDecision(
                        behavior="allow",
                        mode=mode,
                        source="mode",
                        reason="acceptEdits 模式放行工作区内文件编辑",
                    )
                return PermissionDecision(
                    behavior="ask",
                    mode=mode,
                    source="mode",
                    reason="acceptEdits 模式下工作区外文件编辑需要审批",
                    suggested_rule=suggested,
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
                suggested_rule=suggested,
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
                suggested_rule=suggested,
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
            suggested_rule=suggested,
        )


class PermissionManager:
    """管理生效权限模式与规则集合，驱动 PermissionEngine 完成裁决。"""

    def __init__(self, config: PermissionConfig | None = None, *, workspace_root: Path | None = None):
        effective = config or PermissionConfig()
        self._workspace_root = (workspace_root or Path.cwd()).resolve(strict=False)
        self._mode: PermissionMode = effective.default_mode or "default"
        self._deny_rules: tuple[PermissionRuleItem, ...] = tuple(
            parse_rule(raw, effect="deny", source="config") for raw in effective.deny
        )
        self._allow_rules: tuple[PermissionRuleItem, ...] = tuple(
            parse_rule(raw, effect="allow", source="config") for raw in effective.allow
        )
        self._additional_directories: tuple[Path, ...] = tuple(
            PathMatcher.canonicalize(raw, base_dir=self._workspace_root)
            for raw in effective.additional_directories
            if isinstance(raw, str) and raw.strip()
        )
        self._engine = PermissionEngine()

    @property
    def mode(self) -> PermissionMode:
        return self._mode

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    @property
    def allow_rules(self) -> tuple[PermissionRuleItem, ...]:
        return self._allow_rules

    @property
    def deny_rules(self) -> tuple[PermissionRuleItem, ...]:
        return self._deny_rules

    @property
    def additional_directories(self) -> tuple[Path, ...]:
        return self._additional_directories

    def evaluate(self, request, policy: ToolPolicy, invocation) -> PermissionDecision:
        session_id = getattr(invocation, "session_id", "") or ""
        session_cwd = cwd_for(session_id) if session_id else self._workspace_root
        return self._engine.evaluate(
            request,
            policy,
            invocation,
            mode=self._mode,
            allow_rules=self._allow_rules,
            deny_rules=self._deny_rules,
            workspace_root=self._workspace_root,
            session_cwd=session_cwd,
            additional_directories=self._additional_directories,
        )
