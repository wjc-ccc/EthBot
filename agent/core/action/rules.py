"""Action 权限规则解析、确定性 Glob 编译与参数级匹配器。"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from collections.abc import Sequence
from pathlib import Path

from agent.types.action.permission import PermissionRuleItem, RuleEffect, RuleSource
from agent.types.action.policy import ToolPolicy

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_.*-]+$")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:/")
_ENV_PREFIX_RE = re.compile(r"""^(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|"[^"]*"|\S+)\s+)+""")
_UNSAFE_CMD_HEADS: frozenset[str] = frozenset({"iex", "invoke-expression", "invoke-command", "icm"})
_SUBCOMMAND_CLIS: frozenset[str] = frozenset(
    {"git", "npm", "pnpm", "yarn", "uv", "pip", "docker", "kubectl", "cargo", "go", "gh"}
)
_SHELL_ESCAPE_TARGETS: frozenset[str] = frozenset(" \t\r\n&|;><()$`\"'\\")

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


@dataclass(frozen=True)
class _BashAnalysis:
    full: str
    subcommands: tuple[str, ...]
    embedded: tuple[str, ...]
    has_unsafe_construct: bool


def _normalize_command(command: str) -> str:
    """折叠多余空白，便于精确与词边界比较。"""
    return " ".join(command.strip().split())


def _extract_command_subst(text: str, start: int) -> tuple[str, int, bool]:
    """从 $( 处提取命令替换体，返回 (内部文本, 结束位置下一索引, 是否正常闭合)。"""
    depth = 1
    i = start + 2
    n = len(text)
    in_single = False
    in_double = False
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start + 2 : i].strip(), i + 1, True
        i += 1
    return text[start + 2 :].strip(), n, False


def _is_fd_merge(text: str, gt_index: int) -> bool:
    """判断 > 是否仅为纯流合并（>&1 / >&2），不涉及写文件。"""
    if gt_index + 2 >= len(text):
        return False
    if text[gt_index + 1] != "&" or text[gt_index + 2] not in {"1", "2"}:
        return False
    after = gt_index + 3
    if after >= len(text):
        return True
    return text[after] in " \t\r\n;|&)"


def _strip_env_prefix(command: str) -> str | None:
    """剥离前导环境变量赋值与 env 包装，仅用于从严 deny 检查。"""
    text = command.strip()
    changed = False
    while True:
        match = _ENV_PREFIX_RE.match(text)
        if match:
            text = text[match.end() :].lstrip()
            changed = True
            continue
        if text.startswith("env ") or text.startswith("env\t"):
            text = text[3:].lstrip()
            changed = True
            continue
        break
    return text if changed and text else None


def _compile_bash_specifier(specifier: str) -> re.Pattern[str]:
    """将 Bash specifier 编译为正则：保留末尾 ' *' 词边界与 \\* 字面星号。"""
    spec = _normalize_command(specifier)
    parts: list[str] = []
    i = 0
    n = len(spec)
    while i < n:
        if spec[i] == "\\" and i + 1 < n and spec[i + 1] == "*":
            parts.append(re.escape("*"))
            i += 2
        elif i == n - 2 and spec[i:] == " *":
            parts.append("(?: .*)?")
            i += 2
        elif spec[i] == "*":
            parts.append(".*")
            i += 1
        else:
            parts.append(re.escape(spec[i]))
            i += 1
    return re.compile(rf"\A{''.join(parts)}\Z")


class BashMatcher:
    """Bash/PowerShell 命令拆分、危险构造防护、词边界通配与非对称 allow/deny 匹配器。"""

    @classmethod
    def analyze(cls, command: str) -> _BashAnalysis:
        text = command.strip()
        if not text:
            return _BashAnalysis(full="", subcommands=(), embedded=(), has_unsafe_construct=True)

        subcommands: list[str] = []
        embedded: list[str] = []
        buf: list[str] = []
        in_single = False
        in_double = False
        unsafe = False

        def flush() -> None:
            piece = "".join(buf).strip()
            buf.clear()
            if piece:
                subcommands.append(piece)

        i = 0
        n = len(text)
        while i < n:
            ch = text[i]

            if in_single:
                buf.append(ch)
                if ch == "'":
                    in_single = False
                i += 1
                continue

            if in_double:
                if ch == "\\" and i + 1 < n:
                    buf.append(text[i : i + 2])
                    i += 2
                    continue
                if ch == '"':
                    in_double = False
                    buf.append(ch)
                    i += 1
                    continue
                if ch == "$" and i + 1 < n and text[i + 1] == "(":
                    unsafe = True
                    inner, end_idx, _ = _extract_command_subst(text, i)
                    if inner:
                        embedded.append(inner)
                    buf.append(text[i:end_idx])
                    i = end_idx
                    continue
                if ch == "`":
                    unsafe = True
                    close_idx = text.find("`", i + 1)
                    if close_idx != -1:
                        inner = text[i + 1 : close_idx].strip()
                        if inner:
                            embedded.append(inner)
                        buf.append(text[i : close_idx + 1])
                        i = close_idx + 1
                    else:
                        buf.append(ch)
                        i += 1
                    continue
                buf.append(ch)
                i += 1
                continue

            # 引号外词法扫描
            if ch == "\\" and i + 1 < n and text[i + 1] in _SHELL_ESCAPE_TARGETS:
                buf.append(text[i : i + 2])
                i += 2
                continue
            if ch == "'":
                in_single = True
                buf.append(ch)
                i += 1
                continue
            if ch == '"':
                in_double = True
                buf.append(ch)
                i += 1
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                unsafe = True
                inner, end_idx, _ = _extract_command_subst(text, i)
                if inner:
                    embedded.append(inner)
                buf.append(text[i:end_idx])
                i = end_idx
                continue
            if ch == "`":
                unsafe = True
                close_idx = text.find("`", i + 1)
                if close_idx != -1:
                    inner = text[i + 1 : close_idx].strip()
                    if inner:
                        embedded.append(inner)
                    buf.append(text[i : close_idx + 1])
                    i = close_idx + 1
                else:
                    buf.append(ch)
                    i += 1
                continue
            if ch in {"<", ">"} and i + 1 < n and text[i + 1] == "(":
                unsafe = True
                buf.append(text[i : i + 2])
                i += 2
                continue
            if text.startswith("&&", i) or text.startswith("||", i):
                flush()
                i += 2
                continue
            if ch in {";", "|", "\n", "\r"}:
                flush()
                i += 1
                continue
            if ch == "&":
                # 单独的 & 可能是后台运行符或 PowerShell 调用运算符；均视为不安全并作为拆分边界。
                unsafe = True
                flush()
                i += 1
                continue
            if ch == ">":
                if _is_fd_merge(text, i):
                    buf.append(text[i : i + 3])
                    i += 3
                    continue
                unsafe = True
                buf.append(ch)
                i += 1
                continue
            if ch in {"(", "{"} and not "".join(buf).strip():
                unsafe = True
                buf.append(ch)
                i += 1
                continue

            buf.append(ch)
            i += 1

        flush()
        if in_single or in_double or not subcommands:
            unsafe = True
        for sub in subcommands:
            head = sub.split(maxsplit=1)[0].strip("'\"").lower()
            if head in _UNSAFE_CMD_HEADS:
                unsafe = True
                break
        return _BashAnalysis(
            full=text,
            subcommands=tuple(subcommands),
            embedded=tuple(embedded),
            has_unsafe_construct=unsafe,
        )

    @classmethod
    def split_commands(cls, command: str) -> tuple[list[str], bool]:
        analysis = cls.analyze(command)
        return list(analysis.subcommands), analysis.has_unsafe_construct

    @staticmethod
    def matches_specifier(command: str, specifier: str) -> bool:
        cmd = _normalize_command(command)
        spec = _normalize_command(specifier)
        if not cmd or not spec:
            return False
        if spec == "*":
            return True
        return _compile_bash_specifier(spec).fullmatch(cmd) is not None

    @classmethod
    def _deny_candidates(cls, command: str) -> list[str]:
        analysis = cls.analyze(command)
        candidates: list[str] = []
        seen: set[str] = set()

        def push(item: str) -> None:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                candidates.append(cleaned)

        push(analysis.full)
        for sub in analysis.subcommands:
            push(sub)
            stripped = _strip_env_prefix(sub)
            if stripped:
                push(stripped)
        for emb in analysis.embedded:
            push(emb)
            sub_analysis = cls.analyze(emb)
            for sub in sub_analysis.subcommands:
                push(sub)
                stripped = _strip_env_prefix(sub)
                if stripped:
                    push(stripped)
        return candidates

    @classmethod
    def matches_rules(
        cls,
        command: str,
        rules: Sequence[PermissionRuleItem],
        *,
        require_all_subcommands: bool,
    ) -> PermissionRuleItem | None:
        if not rules:
            return None
        for rule in rules:
            if rule.specifier is None or _normalize_command(rule.specifier) == "*":
                return rule

        if not command or not command.strip():
            return None

        if not require_all_subcommands:
            candidates = cls._deny_candidates(command)
            for rule in rules:
                if rule.specifier is None:
                    return rule
                if any(cls.matches_specifier(cand, rule.specifier) for cand in candidates):
                    return rule
            return None

        analysis = cls.analyze(command)
        if analysis.has_unsafe_construct or not analysis.subcommands:
            return None

        first_matched: PermissionRuleItem | None = None
        for sub in analysis.subcommands:
            matched_for_sub = next(
                (rule for rule in rules if rule.specifier is not None and cls.matches_specifier(sub, rule.specifier)),
                None,
            )
            if matched_for_sub is None:
                return None
            if first_matched is None:
                first_matched = matched_for_sub
        return first_matched

    @classmethod
    def suggest_rule(cls, command: str) -> str:
        analysis = cls.analyze(command)
        sample = analysis.subcommands[0] if analysis.subcommands else command.strip()
        tokens = sample.split()
        if not tokens:
            return "bash"
        head = tokens[0].strip("'\"")
        if not head:
            return "bash"
        if head.lower() in _SUBCOMMAND_CLIS and len(tokens) >= 2:
            second = tokens[1].strip("'\"")
            if second and not second.startswith("-"):
                return f"bash({head} {second} *)"
        return f"bash({head} *)"
