"""Action 权限规则解析、确定性 Glob 编译与参数级匹配器。"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

from agent.types.action.permission import PermissionRuleItem, RuleEffect, RuleSource
from agent.types.action.policy import ToolPolicy

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_.*-]+$")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:/")

PATH_TOOLS: frozenset[str] = frozenset({"read_file", "write_file", "edit_file", "glob", "grep"})


def parse_rule(raw: str, *, effect: RuleEffect, source: RuleSource = "config") -> PermissionRuleItem:
    """解析权限规则，支持 ToolName、* 以及 ToolName(specifier)。"""
    if not isinstance(raw, str):
        raise ValueError("权限规则必须是字符串")
    text = raw.strip()
    if not text:
        raise ValueError("权限规则不能为空")

    open_idx = text.find("(")
    if open_idx == -1:
        if ")" in text:
            raise ValueError(f"权限规则存在多余右括号: {raw!r}")
        if not _TOOL_NAME_RE.fullmatch(text):
            raise ValueError(f"权限规则工具名不合法: {raw!r}")
        return PermissionRuleItem(
            raw=text,
            effect=effect,
            tool=text.lower(),
            specifier=None,
            source=source,
        )

    if not text.endswith(")"):
        raise ValueError(f"权限规则括号未闭合或存在尾随字符: {raw!r}")
    tool_part = text[:open_idx].strip()
    if not tool_part or not _TOOL_NAME_RE.fullmatch(tool_part):
        raise ValueError(f"权限规则工具名不合法: {raw!r}")
    if tool_part == "*":
        raise ValueError(f"通配工具 * 不支持参数说明符: {raw!r}")
    specifier = text[open_idx + 1 : -1].strip()
    if not specifier:
        raise ValueError(f"权限规则参数说明符不能为空: {raw!r}")
    return PermissionRuleItem(
        raw=text,
        effect=effect,
        tool=tool_part.lower(),
        specifier=specifier,
        source=source,
    )


def _expand_braces(pattern: str) -> list[str]:
    """展开单层或多层花括号选项，例如 *.{json,yaml}。"""
    match = re.search(r"\{([^{}]+)\}", pattern)
    if match is None:
        return [pattern]
    prefix, suffix = pattern[: match.start()], pattern[match.end() :]
    expanded: list[str] = []
    for option in match.group(1).split(","):
        expanded.extend(_expand_braces(prefix + option + suffix))
    return expanded


def _compile_single_glob(pattern: str, *, slash_aware: bool) -> str:
    """将不含花括号的 glob 串转为确定性正则片段。"""
    parts: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        if slash_aware and pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*" if slash_aware else ".*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]" if slash_aware else ".")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return "".join(parts)


def glob_to_regex(
    pattern: str,
    *,
    case_insensitive: bool = False,
    slash_aware: bool = True,
) -> re.Pattern[str]:
    """编译确定性 glob 正则：slash_aware=True 时 * 不跨 / 且 **/ 支持零层与多层目录。"""
    branches = [_compile_single_glob(item, slash_aware=slash_aware) for item in _expand_braces(pattern)]
    body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    flags = re.IGNORECASE if case_insensitive else 0
    return re.compile(rf"\A{body}\Z", flags)


def _norm_posix(path: Path) -> str:
    """统一为 POSIX 路径串；Windows 下做大小写归一化防绕过。"""
    text = path.as_posix()
    if len(text) > 1 and not _WINDOWS_DRIVE_RE.fullmatch(text):
        text = text.rstrip("/")
    return text.casefold() if os.name == "nt" else text


def _relative_posix(target: Path, base: Path) -> str | None:
    """若 target 位于 base 目录之下，返回规范相对路径，否则返回 None。"""
    target_norm = _norm_posix(target)
    base_norm = _norm_posix(base)
    if target_norm == base_norm:
        return ""
    prefix = base_norm if base_norm.endswith("/") else base_norm + "/"
    if not target_norm.startswith(prefix):
        return None
    return target_norm[len(prefix) :]


class PathMatcher:
    """文件系统工具路径规范化、Claude Code 四类前缀匹配与工作区边界判定。"""

    @staticmethod
    def canonicalize(raw: str | Path, *, base_dir: Path) -> Path:
        candidate = Path(str(raw).strip()).expanduser()
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        return candidate.resolve(strict=False)

    @classmethod
    def extract_path(cls, tool_name: str, arguments: dict, *, session_cwd: Path) -> Path | None:
        if not isinstance(arguments, dict):
            return None
        if tool_name in {"read_file", "write_file", "edit_file"}:
            raw = arguments.get("file_path")
            if isinstance(raw, str) and raw.strip():
                return cls.canonicalize(raw, base_dir=session_cwd)
            return None
        if tool_name in {"glob", "grep"}:
            raw = arguments.get("path")
            if isinstance(raw, str) and raw.strip():
                return cls.canonicalize(raw, base_dir=session_cwd)
            return session_cwd.resolve(strict=False)
        return None

    @classmethod
    def matches_specifier(
        cls,
        target: Path | None,
        specifier: str,
        *,
        workspace_root: Path,
        session_cwd: Path,
    ) -> bool:
        if target is None:
            return False
        spec = specifier.strip().replace("\\", "/")
        if not spec:
            return False

        case_insensitive = os.name == "nt"
        target_resolved = target.resolve(strict=False)
        target_norm = _norm_posix(target_resolved)
        ws_resolved = workspace_root.resolve(strict=False)
        cwd_resolved = session_cwd.resolve(strict=False)

        # 1. 绝对路径前缀：//path 或 Windows 盘符路径（如 D:/secrets/**）
        if spec.startswith("//"):
            rest = spec[2:]
            pattern = rest if _WINDOWS_DRIVE_RE.match(rest) else "/" + spec.lstrip("/")
            if case_insensitive:
                pattern = pattern.casefold()
            return glob_to_regex(pattern, case_insensitive=case_insensitive).fullmatch(target_norm) is not None

        if _WINDOWS_DRIVE_RE.match(spec):
            pattern = spec.casefold() if case_insensitive else spec
            return glob_to_regex(pattern, case_insensitive=case_insensitive).fullmatch(target_norm) is not None

        # 2. 用户家目录前缀：~/...
        if spec == "~" or spec.startswith("~/"):
            home_norm = _norm_posix(Path.home().resolve(strict=False)).rstrip("/")
            pattern = home_norm if spec == "~" else f"{home_norm}/{spec[2:]}"
            if case_insensitive:
                pattern = pattern.casefold()
            return glob_to_regex(pattern, case_insensitive=case_insensitive).fullmatch(target_norm) is not None

        # 3. 项目根相对前缀：/...
        if spec.startswith("/"):
            rel_pattern = spec.lstrip("/")
            rel = _relative_posix(target_resolved, ws_resolved)
            if rel is None:
                return False
            if case_insensitive:
                rel_pattern = rel_pattern.casefold()
            return glob_to_regex(rel_pattern, case_insensitive=case_insensitive).fullmatch(rel) is not None

        # 4. 相对路径 / 递归通配模式：./... 或 path/... 或 **/.env 或 *.env
        rel_pattern = spec[2:] if spec.startswith("./") else spec
        if case_insensitive:
            rel_pattern = rel_pattern.casefold()
        compiled = glob_to_regex(rel_pattern, case_insensitive=case_insensitive)

        for base in (ws_resolved, cwd_resolved):
            rel = _relative_posix(target_resolved, base)
            if rel is not None and compiled.fullmatch(rel) is not None:
                return True

        # 不含斜杠时匹配文件名（覆盖任意目录），以 **/ 开头时也对全路径生效，避免工作区外敏感文件绕过。
        if "/" not in rel_pattern:
            name = target_resolved.name.casefold() if case_insensitive else target_resolved.name
            if compiled.fullmatch(name) is not None:
                return True
        if rel_pattern.startswith("**/"):
            full_no_leading = target_norm.lstrip("/")
            if compiled.fullmatch(full_no_leading) is not None:
                return True
        return False

    @staticmethod
    def is_within_allowed_dirs(target: Path, allowed_dirs: Sequence[Path]) -> bool:
        target_resolved = target.resolve(strict=False)
        for directory in allowed_dirs:
            if _relative_posix(target_resolved, directory.resolve(strict=False)) is not None:
                return True
        return False

    @staticmethod
    def suggest_rule(tool_name: str, target: Path | None, *, workspace_root: Path) -> str:
        if target is None:
            return tool_name
        target_resolved = target.resolve(strict=False)
        ws_resolved = workspace_root.resolve(strict=False)
        try:
            rel = target_resolved.relative_to(ws_resolved).as_posix()
            return f"{tool_name}(/{rel})"
        except ValueError:
            posix = target_resolved.as_posix()
            if _WINDOWS_DRIVE_RE.match(posix):
                return f"{tool_name}(//{posix})"
            return f"{tool_name}(//{posix.lstrip('/')})"


class TargetMatcher:
    """业务/子操作工具的参数目标提取与 glob 匹配器。"""

    @staticmethod
    def extract_targets(arguments: dict, policy: ToolPolicy) -> tuple[str, ...]:
        if not isinstance(arguments, dict):
            return ()
        fields = policy.target_fields
        if fields:
            parts: list[str] = []
            for field_name in fields:
                value = arguments.get(field_name)
                if isinstance(value, str):
                    cleaned = value.strip()
                    if cleaned:
                        parts.append(cleaned)
                elif isinstance(value, (int, float, bool)):
                    parts.append(str(value))
            if not parts:
                return ()
            # 多字段生成递进候选：如 schedule(add, mail) -> ("add", "add:mail")
            return tuple(":".join(parts[: idx + 1]) for idx in range(len(parts)))

        fallback = arguments.get("operation") or arguments.get("action")
        if isinstance(fallback, str) and fallback.strip():
            return (fallback.strip(),)
        return ()

    @staticmethod
    def matches_specifier(targets: tuple[str, ...], specifier: str) -> bool:
        if not targets:
            return False
        pattern = specifier.strip()
        if not pattern:
            return False
        compiled = glob_to_regex(pattern, case_insensitive=False, slash_aware=False)
        return any(compiled.fullmatch(item) is not None for item in targets)

    @staticmethod
    def suggest_rule(tool_name: str, targets: tuple[str, ...]) -> str:
        if targets:
            return f"{tool_name}({targets[-1]})"
        return tool_name
