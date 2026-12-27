"""Action 权限裁决引擎与管理器（Mode + Allow/Deny 核心逻辑）。"""
from __future__ import annotations

from collections.abc import Sequence
import json
import logging
from pathlib import Path

from agent.core.action.rules import PATH_TOOLS, BashMatcher, PathMatcher, TargetMatcher, parse_rule
from agent.core.tools.local_support import cwd_for
from agent.types.action.permission import (
    ApprovalRequest,
    ApprovalResponse,
    PermissionApprover,
    PermissionConfig,
    PermissionDecision,
    PermissionMode,
    PermissionRuleItem,
    RuleSource,
)
from agent.types.action.policy import ToolPolicy

logger = logging.getLogger(__name__)


def _load_permission_file(path: Path, *, required: bool) -> PermissionConfig | None:
    """读取并校验声明式权限 JSON 文件；文件存在但损坏时立即抛错。"""
    if not path.exists():
        if required:
            raise ValueError(f"权限配置文件不存在: {path}")
        return None
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
        payload = json.loads(raw_text)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"无法读取权限配置文件 {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"权限配置文件必须是 JSON 对象: {path}")
    try:
        return PermissionConfig.model_validate(payload)
    except Exception as exc:
        raise ValueError(f"权限配置文件校验失败 {path}: {exc}") from exc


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
    """加载并合并静态三层声明式配置（project < local < config），驱动裁决与可选单次审批。"""

    def __init__(
        self,
        config: PermissionConfig | None = None,
        *,
        workspace_root: Path | None = None,
        data_root: Path | None = None,
        approver: PermissionApprover | None = None,
        load_files: bool = True,
    ):
        effective = config or PermissionConfig()
        self._workspace_root = (workspace_root or Path.cwd()).resolve(strict=False)
        self._approver = approver

        layers: list[tuple[RuleSource, PermissionConfig, Path, str]] = []
        if load_files:
            if workspace_root is not None:
                project_path = self._workspace_root / ".ethbot" / "permissions.json"
                project_cfg = _load_permission_file(project_path, required=False)
                if project_cfg is not None:
                    layers.append(("project", project_cfg, self._workspace_root, str(project_path)))
            if data_root is not None:
                data_dir = Path(data_root).resolve(strict=False)
                data_path = data_dir / "permissions.json"
                data_cfg = _load_permission_file(data_path, required=False)
                if data_cfg is not None:
                    layers.append(("local", data_cfg, self._workspace_root, str(data_path)))
            if workspace_root is not None:
                local_path = self._workspace_root / ".ethbot" / "permissions.local.json"
                local_cfg = _load_permission_file(local_path, required=False)
                if local_cfg is not None:
                    layers.append(("local", local_cfg, self._workspace_root, str(local_path)))
            if effective.permissions_file:
                custom_path = PathMatcher.canonicalize(effective.permissions_file, base_dir=self._workspace_root)
                custom_cfg = _load_permission_file(custom_path, required=True)
                if custom_cfg is not None:
                    layers.append(("local", custom_cfg, custom_path.parent, str(custom_path)))

        if config is not None:
            layers.append(("config", effective, self._workspace_root, "runtime_config"))

        mode: PermissionMode = "default"
        deny_rules: list[PermissionRuleItem] = []
        allow_rules: list[PermissionRuleItem] = []
        additional_dirs: list[Path] = []
        seen_dirs: set[Path] = set()
        loaded_sources: list[str] = []

        for source, layer_cfg, base_dir, label in layers:
            loaded_sources.append(f"{source}:{label}")
            if layer_cfg.default_mode is not None:
                mode = layer_cfg.default_mode
            for raw in layer_cfg.deny:
                deny_rules.append(parse_rule(raw, effect="deny", source=source))
            for raw in layer_cfg.allow:
                allow_rules.append(parse_rule(raw, effect="allow", source=source))
            for raw_dir in layer_cfg.additional_directories:
                if isinstance(raw_dir, str) and raw_dir.strip():
                    resolved = PathMatcher.canonicalize(raw_dir, base_dir=base_dir)
                    if resolved not in seen_dirs:
                        seen_dirs.add(resolved)
                        additional_dirs.append(resolved)

        self._mode: PermissionMode = mode
        self._deny_rules: tuple[PermissionRuleItem, ...] = tuple(deny_rules)
        self._allow_rules: tuple[PermissionRuleItem, ...] = tuple(allow_rules)
        self._additional_directories: tuple[Path, ...] = tuple(additional_dirs)
        self._loaded_sources: tuple[str, ...] = tuple(loaded_sources)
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

    @property
    def loaded_sources(self) -> tuple[str, ...]:
        return self._loaded_sources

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

    def resolve(self, decision: PermissionDecision, request, invocation) -> PermissionDecision:
        """若裁决为 ask 且挂载了单次审批器，则请求单次确认；异常时按 fail-closed 拒绝。"""
        if decision.behavior != "ask" or self._approver is None:
            return decision
        approval_req = ApprovalRequest(
            tool_name=str(request.name or ""),
            arguments=dict(request.arguments) if isinstance(request.arguments, dict) else {},
            mode=decision.mode,
            reason=decision.reason,
            suggested_rule=decision.suggested_rule,
            session_id=getattr(invocation, "session_id", "") or "",
            turn_id=getattr(invocation, "turn_id", "") or "",
            actor_id=getattr(invocation, "actor_id", "") or "",
        )
        try:
            response = self._approver.approve(approval_req)
            if not isinstance(response, ApprovalResponse):
                raise TypeError("审批器返回值必须是 ApprovalResponse")
        except Exception as exc:
            logger.exception("权限审批器调用失败 tool=%s", request.name)
            return PermissionDecision(
                behavior="deny",
                mode=decision.mode,
                source="approver",
                reason=f"审批调用失败: {exc}",
                suggested_rule=decision.suggested_rule,
            )
        if response.approved:
            return PermissionDecision(
                behavior="allow",
                mode=decision.mode,
                source="approver",
                reason=response.reason or "单次审批通过",
                suggested_rule=decision.suggested_rule,
            )
        return PermissionDecision(
            behavior="deny",
            mode=decision.mode,
            source="approver",
            reason=response.reason or "单次审批拒绝",
            suggested_rule=decision.suggested_rule,
        )
