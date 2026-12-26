"""验证规则解析、确定性 glob 编译、PathMatcher 与 TargetMatcher。"""
from pathlib import Path
import os

import pytest

from agent.core.action.rules import BashMatcher, PathMatcher, TargetMatcher, glob_to_regex, parse_rule
from agent.types.action.policy import ToolPolicy
from agent.types.builtin_tools import (
    BindMailboxToolPolicy,
    MemoryEditToolPolicy,
    ScheduleToolPolicy,
    UseSkillToolPolicy,
)


def test_parse_rule_supports_tool_wildcard_and_nested_parentheses():
    r1 = parse_rule("Bash", effect="allow")
    assert r1.tool == "bash" and r1.specifier is None and r1.raw == "Bash"

    r2 = parse_rule("*", effect="deny", source="project")
    assert r2.tool == "*" and r2.specifier is None and r2.source == "project"

    r3 = parse_rule('Bash(python -c "print(1)")', effect="allow")
    assert r3.tool == "bash" and r3.specifier == 'python -c "print(1)"'

    r4 = parse_rule("read_file(**/.env)", effect="deny")
    assert r4.tool == "read_file" and r4.specifier == "**/.env"


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "bad tool", "bash()", "bash(  )", "bash(git *", "bash)extra", "*(foo)", "bash(a)tail"],
)
def test_parse_rule_rejects_malformed_syntax(raw):
    with pytest.raises(ValueError):
        parse_rule(raw, effect="allow")


def test_glob_to_regex_semantics():
    env_re = glob_to_regex("**/.env")
    assert env_re.fullmatch(".env")
    assert env_re.fullmatch("config/.env")
    assert env_re.fullmatch("a/b/.env")
    assert not env_re.fullmatch("a/.env.local")

    single_level = glob_to_regex("src/*.py")
    assert single_level.fullmatch("src/main.py")
    assert not single_level.fullmatch("src/sub/main.py")

    recursive = glob_to_regex("src/**/*.{json,yaml}")
    assert recursive.fullmatch("src/a.json")
    assert recursive.fullmatch("src/nested/b.yaml")
    assert not recursive.fullmatch("src/nested/b.toml")

    flat = glob_to_regex("*@163.com", slash_aware=False)
    assert flat.fullmatch("user/a@163.com")


def test_path_matcher_four_prefixes_and_traversal_defense(tmp_path):
    workspace = tmp_path / "repo"
    sub = workspace / "src"
    outside = tmp_path / "outside"
    sub.mkdir(parents=True)
    outside.mkdir(parents=True)

    # 1. 项目根前缀 /...
    assert PathMatcher.matches_specifier(
        sub / "app.py", "/src/**/*.py", workspace_root=workspace, session_cwd=sub
    )
    assert not PathMatcher.matches_specifier(
        outside / "app.py", "/src/**/*.py", workspace_root=workspace, session_cwd=sub
    )

    # 2. 绝对路径前缀 // 与 盘符路径
    outside_secret = outside / "secret.key"
    posix = outside_secret.resolve(strict=False).as_posix()
    abs_spec = f"//{posix}" if os.name == "nt" else f"//{posix.lstrip('/')}"
    assert PathMatcher.matches_specifier(
        outside_secret, abs_spec, workspace_root=workspace, session_cwd=workspace
    )
    if os.name == "nt":
        assert PathMatcher.matches_specifier(
            outside_secret,
            str(outside_secret).upper().replace("\\", "/"),
            workspace_root=workspace,
            session_cwd=workspace,
        )

    # 3. 家目录前缀 ~/
    home_ssh = Path.home() / ".ssh" / "id_rsa"
    assert PathMatcher.matches_specifier(
        home_ssh, "~/.ssh/**", workspace_root=workspace, session_cwd=workspace
    )

    # 4. 相对与递归通配（含工作区外敏感文件与 .. 穿越归一化）
    traversed = PathMatcher.extract_path(
        "read_file",
        {"file_path": str(sub / ".." / ".." / "outside" / ".env")},
        session_cwd=sub,
    )
    assert traversed == (outside / ".env").resolve(strict=False)
    assert PathMatcher.matches_specifier(
        traversed, "**/.env", workspace_root=workspace, session_cwd=sub
    )
    assert PathMatcher.matches_specifier(
        workspace / ".env", "**/.env", workspace_root=workspace, session_cwd=sub
    )
    assert PathMatcher.matches_specifier(
        outside / "prod.key", "*.key", workspace_root=workspace, session_cwd=workspace
    )
    assert PathMatcher.matches_specifier(
        sub / "app.py", "./src/*.py", workspace_root=workspace, session_cwd=workspace
    )


def test_path_matcher_glob_grep_defaults_to_session_cwd_and_prefix_collision_guard(tmp_path):
    repo = tmp_path / "repo"
    evil = tmp_path / "repo_evil"
    repo.mkdir()
    evil.mkdir()

    assert PathMatcher.extract_path("grep", {"pattern": "foo"}, session_cwd=repo) == repo.resolve(strict=False)
    assert PathMatcher.extract_path("glob", {"pattern": "*.py"}, session_cwd=repo) == repo.resolve(strict=False)
    assert PathMatcher.is_within_allowed_dirs(repo / "a.py", [repo])
    assert not PathMatcher.is_within_allowed_dirs(evil / "a.py", [repo])
    assert PathMatcher.suggest_rule("edit_file", repo / "src" / "a.py", workspace_root=repo) == "edit_file(/src/a.py)"


def test_target_matcher_extracts_single_and_compound_business_targets():
    mem_policy = MemoryEditToolPolicy.action_contract.policy
    mem_targets = TargetMatcher.extract_targets({"operation": "card_delete"}, mem_policy)
    assert mem_targets == ("card_delete",)
    assert TargetMatcher.matches_specifier(mem_targets, "card_delete")
    assert TargetMatcher.matches_specifier(mem_targets, "card_*")
    assert not TargetMatcher.matches_specifier(mem_targets, "manual_*")

    sched_policy = ScheduleToolPolicy.action_contract.policy
    sched_targets = TargetMatcher.extract_targets({"action": "add", "kind": "mail"}, sched_policy)
    assert sched_targets == ("add", "add:mail")
    assert TargetMatcher.matches_specifier(sched_targets, "add")
    assert TargetMatcher.matches_specifier(sched_targets, "add:mail")
    assert not TargetMatcher.matches_specifier(sched_targets, "add:prompt")
    assert TargetMatcher.suggest_rule("schedule", sched_targets) == "schedule(add:mail)"

    skill_targets = TargetMatcher.extract_targets(
        {"skill_name": "weekly_report"}, UseSkillToolPolicy.action_contract.policy
    )
    assert TargetMatcher.matches_specifier(skill_targets, "weekly_*")

    mail_targets = TargetMatcher.extract_targets(
        {"address": "alice@163.com"}, BindMailboxToolPolicy.action_contract.policy
    )
    assert TargetMatcher.matches_specifier(mail_targets, "*@163.com")
    assert not TargetMatcher.matches_specifier(mail_targets, "*@126.com")

    generic_policy = ToolPolicy(when_to_use="测试", when_not_to_use="线上")
    assert TargetMatcher.extract_targets({"operation": "sync"}, generic_policy) == ("sync",)


def test_bash_matcher_word_boundary_exact_and_wildcards():
    assert BashMatcher.matches_specifier("git diff", "git diff *")
    assert BashMatcher.matches_specifier("git diff HEAD~1", "git diff *")
    assert not BashMatcher.matches_specifier("git difftool", "git diff *")
    assert not BashMatcher.matches_specifier("git diff_other", "git diff *")

    assert BashMatcher.matches_specifier("git status", "git status")
    assert not BashMatcher.matches_specifier("git status -s", "git status")

    assert BashMatcher.matches_specifier("git checkout main", "git * main")
    assert BashMatcher.matches_specifier("git -C repo diff HEAD", "git * diff *")
    assert not BashMatcher.matches_specifier("git -C repo difftool", "git * diff *")

    assert BashMatcher.matches_specifier("echo *", r"echo \*")
    assert not BashMatcher.matches_specifier("echo abc", r"echo \*")


def test_bash_matcher_splits_compound_commands_and_preserves_quotes_and_windows_paths():
    subs, unsafe = BashMatcher.split_commands('git status && echo "a && b" | pytest tests\\action\\test_tools.py')
    assert not unsafe
    assert subs == ["git status", 'echo "a && b"', r"pytest tests\action\test_tools.py"]

    multiline_subs, multiline_unsafe = BashMatcher.split_commands("git status\npytest -q")
    assert not multiline_unsafe
    assert multiline_subs == ["git status", "pytest -q"]


@pytest.mark.parametrize(
    "command",
    [
        "git status && whoami",
        "git status; whoami",
        "git status || whoami",
        "git status | cat",
        "git status > out.txt",
        "git status >> out.txt",
        "git status 2> err.txt",
        "echo $(whoami)",
        'echo "$(whoami)"',
        "echo `id`",
        "diff <(git status) <(git diff)",
        'echo "unterminated',
        "FOO=1 git status",
        "(git status)",
        "iex 'git status'",
        "git status & whoami",
    ],
)
def test_bash_allow_blocks_compound_bypass_and_unsafe_constructs(command):
    allow_rules = (
        parse_rule("bash(git status *)", effect="allow"),
        parse_rule("bash(echo *)", effect="allow"),
        parse_rule("bash(diff *)", effect="allow"),
    )
    assert BashMatcher.matches_rules(command, allow_rules, require_all_subcommands=True) is None


def test_bash_allow_accepts_all_covered_subcommands_and_fd_merge():
    allow_rules = (
        parse_rule("bash(git status *)", effect="allow"),
        parse_rule("bash(pytest *)", effect="allow"),
    )
    matched = BashMatcher.matches_rules(
        "git status && pytest tests\\action -q 2>&1",
        allow_rules,
        require_all_subcommands=True,
    )
    assert matched is not None
    assert matched.raw == "bash(git status *)"


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /tmp/x",
        "git status && rm -rf /",
        "git status; rm -rf /",
        "git status & rm -rf /",
        "FOO=1 BAR=2 rm -rf /",
        "env FOO=1 rm -rf /",
        'echo "$(rm -rf /)"',
        "echo `rm -rf /`",
    ],
)
def test_bash_deny_catches_compound_env_prefix_and_embedded_substitutions(command):
    deny_rules = (parse_rule("bash(rm -rf *)", effect="deny"),)
    matched = BashMatcher.matches_rules(command, deny_rules, require_all_subcommands=False)
    assert matched is not None
    assert matched.raw == "bash(rm -rf *)"


def test_bash_suggest_rule():
    assert BashMatcher.suggest_rule('git commit -m "fix"') == "bash(git commit *)"
    assert BashMatcher.suggest_rule("pytest tests/action -q") == "bash(pytest *)"
    assert BashMatcher.suggest_rule("   ") == "bash"
